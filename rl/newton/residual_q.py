"""Step 2 of the Q-learning plan: a small bounded correction on the FROZEN controller (policy s5c + contact stop + recovery), trained with
off-policy Q-learning (after ResFiT, arXiv 2509.19301): critic ensemble with LayerNorm, n-step returns, target = min of two random members,
actor = mean of all. Deterministic actor + correlated exploration noise, a different size in every world.
  actor    what the robot has: student inputs, the controller's own action and state
  critic   the same + true simulator state + the error of the target position (hiding that error broke the earlier critic, rl/qplan)
  active   only after contact is confirmed (lift, carry, release): `gate()`. Elsewhere the correction is 0
Trains WITHOUT pictures: the wrist camera and the holding check are replaced by their measured errors (Sight). Accept only on tests with pictures.
    CLUTTER_DIVERSE=1 BOTTLE_SHARE=0.25 $PY residual_q.py --tag rq0 --seed 0
Out: <tag>.pt = the actor with the best DEVELOPMENT score (never the lowest loss), <tag>_log.jsonl"""
import argparse, copy, json, os, time
import torch, torch.nn as nn, torch.nn.functional as F
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  must come first
from clutter_env import ClutterEnv, EP_LEN
from distill_clutter_student import LowNet, Senses
from policies import Norm
from recover import Recover
from wrist_servo import HERE, cue_error

DEV_SEED, NJ = 7001, 6  # development scenes; the acceptance test uses other seeds


def net(i, o, h):
    L = []
    for k in h: L += [nn.Linear(i, k), nn.LayerNorm(k), nn.SiLU()]; i = k
    return nn.Sequential(*L, nn.Linear(i, o))


class Actor(nn.Module):
    def __init__(self, n_in, bound=0.4):
        super().__init__(); self.norm, self.f = Norm(n_in), net(n_in, NJ, (256, 256)); self.register_buffer("bound", torch.tensor(bound))
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)  # starts as exactly the frozen controller

    def forward(self, x): return torch.tanh(self.f(self.norm(x)))


class Critics(nn.Module):
    def __init__(self, n_in, k=5):
        super().__init__(); self.norm, self.q = Norm(n_in), nn.ModuleList(net(n_in + NJ, 1, (512, 512, 256)) for _ in range(k))

    def forward(self, x, u): x = torch.cat([self.norm(x), u], 1); return torch.cat([q(x) for q in self.q], 1)


def gate(cs): return (cs.state == 2) & (cs.left == 0)
def actor_obs(sn, cs, a): return torch.cat([sn.low(), a, F.one_hot(cs.state.clamp(0, 4), 5).float(), (cs.left[:, None] / 4).float(), cs.n_try[:, None] / 2], 1)
def apply(a, u, actor): b = a.clone(); b[:, :NJ] = (a[:, :NJ] + actor.bound * u).clamp(-1, 1); return b


class Sight:
    """stands in for wrist camera + holding check: moves the believed target position, answers 'is it on the cup?'. Errors ~ measured ones"""
    def __init__(self, env, sn): self.e, self.sn = env, sn; n, d = env.n, env.dev; self.b, self.c0, self.u, self.k = torch.zeros(n, 3, device=d), torch.zeros(n, 3, device=d), torch.ones(n, device=d), torch.zeros(n, device=d)

    def __call__(self, cs):
        e, sn = self.e, self.sn; first = e.t == 0
        if bool(first.any()):
            sn.low(); heavy = 1 + 3 * (torch.rand(e.n, 1, device=e.dev) < 0.06).float()  # a few much worse worlds (95th percentile of the network ~10 mm)
            self.b = torch.where(first[:, None], torch.randn(e.n, 3, device=e.dev) * 0.0018 * heavy, self.b); self.u = torch.where(first, torch.rand(e.n, device=e.dev), self.u); cs.state[first] = 0
        m = ((cs.state < 2) & ~e.ever | (cs.state == 4)) & (e.t > 1); z = e.o_top + self.b + torch.randn(e.n, 3, device=e.dev) * 0.002
        sn.cue[m] += 0.4 * (z - sn.cue)[m]

    def held(self, up, h): e = self.e; wrong = torch.where(e.latched, self.u < 0.003, self.u < 0.07); return torch.where(up, (e.latched ^ wrong).float(), torch.ones(e.n, device=e.dev))


def controller(env):
    sn = Senses(env); pi = LowNet(sn.low().shape[1]).to(env.dev); pi.load_state_dict(torch.load(HERE / "s5c_student_low.pt")); pi.eval()
    S = Sight(env, sn); cs = Recover(env, sn, lambda o: pi(o).clamp(-1, 1), held_fn=S.held); sn.cue_err_fn = cue_error(env, .030, .020)
    def base(): S(cs); return cs()
    return sn, cs, base


@torch.no_grad()
def evaluate(env, actor, seed, eps):
    """first episode of every world, always the same scenes"""
    env.g.manual_seed(seed); torch.manual_seed(seed); sn, cs, base = controller(env); env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev)); env.evaluating = True
    first = torch.zeros(env.n, dtype=torch.bool, device=env.dev); o = {k: torch.zeros(env.n, device=env.dev) for k in ("success", "sealed", "crushed", "dropped", "t_seal", "t_rel", "t", "slot", "ep_vmax")}; tgt = env.target.clone(); lying = env.lying[env.ar, tgt].clone()
    for _ in range(EP_LEN + 1):
        a = base()
        if actor is not None: a = apply(a, actor(actor_obs(sn, cs, a)) * gate(cs)[:, None], actor)
        _, done, info = env.step(a); new = done & ~first
        for k in o: o[k][new] = info[k][new].float()
        first |= done
        if bool(first.all()): break
    env.evaluating = False; ok = (o["success"] > .5) & (o["slot"] == tgt); r = lambda x: round(float(x), 4); c = (o["t_rel"] - o["t_seal"])[ok].mean() / 10
    from clutter_env import TYPE_NAMES
    d = dict(placed=r(ok.float().mean()), carry_s=r(c), total_s=r(o["t"][ok].mean() / 10), over44=int((torch.rad2deg(o["ep_vmax"]) > 44).sum()), crushed=int(o["crushed"].sum()), gripped_but_failed=int((~ok & (o["sealed"] > .5)).sum()))
    if "bottle" in TYPE_NAMES: b = (tgt == TYPE_NAMES.index("bottle")) & ~lying; d["standing_bottle"] = [r(ok[b].float().mean()), int(b.sum())]
    return d, ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument
    A("--tag", default="rq0"); A("--seed", type=int, default=0); A("--nworld", type=int, default=2048); A("--steps", type=int, default=5000, help="decisions per world"); A("--bound", type=float, default=0.2, help="largest correction, in units of 30 deg/s; the VITA line's residual at 0.25 ran rougher and pressed too hard")
    A("--updates", type=int, default=4); A("--batch", type=int, default=4096); A("--nstep", type=int, default=3); A("--gamma", type=float, default=0.99); A("--lr", type=float, default=3e-4); A("--ring", type=int, default=400, help="decisions kept per world")
    A("--warm", type=int, default=300, help="decisions before the critic learns"); A("--actor_from", type=int, default=600); A("--time_cost", type=float, default=0.05, help="extra cost per decision"); A("--eval_every", type=int, default=500); A("--mem", type=float, default=0.4)
    a = ap.parse_args(); torch.cuda.set_per_process_memory_fraction(a.mem); torch.manual_seed(a.seed); T0 = time.time()
    env = (diverse_env.DiverseEnv if os.environ.get("CLUTTER_DIVERSE") == "1" else ClutterEnv)(a.nworld, seed=100 + a.seed); n, dev = env.n, env.dev; logf = open(HERE / f"{a.tag}_log.jsonl", "w")
    def log(**d): d["min"] = round((time.time() - T0) / 60, 1); print(json.dumps(d), flush=True); logf.write(json.dumps(d) + "\n"); logf.flush()
    share = getattr(env, "bottle_share", 0)
    def dev_test(net_):  # natural mix of targets; separate random streams, so that training is not repeated after every test
        s, c = env.g.get_state(), torch.cuda.get_rng_state(); 
        if share: env.bottle_share = 0
        r = evaluate(env, net_, DEV_SEED, 1); env.g.set_state(s); torch.cuda.set_rng_state(c)
        if share: env.bottle_share = share
        return r
    base_r, base_ok = dev_test(None); log(stage="base", **base_r, args=vars(a))
    sn, cs, base = controller(env); env.reset(torch.ones(n, dtype=torch.bool, device=dev))
    with torch.no_grad():
        b = base(); xa = actor_obs(sn, cs, b); priv = lambda: torch.cat([env.obs_priv(), sn.cue - env.o_top], 1); na, nc = xa.shape[1], priv().shape[1]
    actor, critic = Actor(na, a.bound).to(dev), Critics(na + nc).to(dev); tgt_c = copy.deepcopy(critic).requires_grad_(False); M = a.ring
    oa, oc = torch.optim.AdamW(actor.f.parameters(), a.lr, weight_decay=1e-4), torch.optim.AdamW(critic.q.parameters(), a.lr, weight_decay=1e-4)
    X, U, R, D, G = torch.zeros(M, n, na + nc, device=dev), torch.zeros(M, n, NJ, device=dev), torch.zeros(M, n, device=dev), torch.zeros(M, n, device=dev), torch.zeros(M, n, device=dev)
    sig = torch.linspace(0, 0.5, n, device=dev)[torch.randperm(n, device=dev)][:, None]; eps = torch.zeros(n, NJ, device=dev); best = (-1.0, None); stat = dict(ep=0, ok=0); go = 0
    for it in range(a.steps):
        i = go % M; go += 1
        with torch.no_grad():
            b = base(); x = actor_obs(sn, cs, b); g = gate(cs).float()
            eps = 0.8 * eps + 0.6 * torch.randn_like(eps); u = ((actor(x) if it >= a.actor_from else 0) + sig * eps).clamp(-1, 1) * g[:, None]  # noise holds for ~0.5 s: single jerks only shake the arm
            X[i], U[i], G[i] = torch.cat([x, priv()], 1), u, g; was, viol = env.latched.clone(), env.ep_viol.clone()
            r, done, info = env.step(apply(b, u, actor)); r = r - a.time_cost
            r = r - 0.05 * (env.ep_viol - viol).clamp(min=0) - 2.0 * (was & ~env.latched & (env.suction > .5) & ~done).float()  # ticks above the speed limit; grip torn off
            R[i], D[i] = r, done.float(); stat["ep"] += int(done.sum()); stat["ok"] += int((info["success"] & done).sum())
        if it == a.warm:  # input scaling from the first decisions, then fixed
            f = X[:it].flatten(0, 1); f = f[torch.randperm(len(f), device=dev)[:200000]]; actor.norm.fit(f[:, :na]); critic.norm.fit(f); tgt_c.norm.fit(f)
        if it > a.warm:
            full = min(go, M)
            for k in range(a.updates):
                j = torch.randint(0, full - a.nstep, (2 * a.batch,), device=dev); t = (go - full + j) % M; w = torch.randint(0, n, (2 * a.batch,), device=dev)
                s = torch.argsort(G[t, w], descending=True, stable=True)[:a.batch]; q = torch.randperm(2 * a.batch, device=dev)[:a.batch // 4]; s = torch.cat([s[:a.batch - len(q)], q]); t, w = t[s], w[s]  # mostly lift / carry, a quarter from anywhere
                with torch.no_grad():
                    ret, live = torch.zeros(len(t), device=dev), torch.ones(len(t), device=dev)
                    for m in range(a.nstep): tm = (t + m) % M; ret += a.gamma**m * live * R[tm, w]; live *= 1 - D[tm, w]
                    tn = (t + a.nstep) % M; xn = X[tn, w]; un = (actor(xn[:, :na]) + (0.1 * torch.randn(len(t), NJ, device=dev)).clamp(-0.2, 0.2)).clamp(-1, 1) * G[tn, w][:, None]
                    y = ret + a.gamma**a.nstep * live * tgt_c(xn, un)[:, torch.randperm(len(critic.q), device=dev)[:2]].min(1).values
                xb = X[t, w]; Q = critic(xb, U[t, w]); lc = F.smooth_l1_loss(Q, y[:, None].expand_as(Q)); oc.zero_grad(set_to_none=True); lc.backward(); nn.utils.clip_grad_norm_(critic.q.parameters(), 10.0); oc.step()
                with torch.no_grad(): torch._foreach_lerp_(list(tgt_c.q.parameters()), list(critic.q.parameters()), 0.005)
            if it >= a.actor_from:
                on = G[t, w] > .5; xb = xb[on]; ua = actor(xb[:, :na]); critic.requires_grad_(False); la = -critic(xb, ua).mean() + 0.02 * ua.pow(2).mean(); oa.zero_grad(set_to_none=True); la.backward(); nn.utils.clip_grad_norm_(actor.f.parameters(), 1.0); oa.step(); critic.requires_grad_(True)
        if it > a.warm and (it + 1) % 100 == 0: log(it=it + 1, decisions=(it + 1) * n, train_ok=round(stat["ok"] / max(stat["ep"], 1), 4), q=round(float(Q.mean()), 2), y=round(float(y.mean()), 2), loss=round(float(lc), 4), size=round(float(ua.abs().mean()), 3) if it >= a.actor_from else 0); stat = dict(ep=0, ok=0)
        if it >= a.actor_from and (it + 1) % a.eval_every == 0:
            d, ok = dev_test(actor); tol = max(1, n // 1000); fine = d["over44"] <= base_r["over44"] + tol and d["crushed"] <= base_r["crushed"] + tol; score = d["placed"] - 0.02 * (d["carry_s"] - base_r["carry_s"]) - (0 if fine else 1)  # 1 s of carry counts as 2 points of success
            log(stage="dev", it=it + 1, **d, repaired=int((ok & ~base_ok).sum()), broken=int((~ok & base_ok).sum()), score=round(score, 4))
            torch.save(dict(sd=actor.state_dict(), n_in=na, dev=d, it=it + 1, args=vars(a)), HERE / f"{a.tag}_last.pt")
            if score > best[0]: best = (score, it + 1); torch.save(dict(sd=actor.state_dict(), n_in=na, dev=d, it=it + 1, args=vars(a)), HERE / f"{a.tag}.pt")
            sn, cs, base = controller(env); env.reset(torch.ones(n, dtype=torch.bool, device=dev)); D[i] = 1.0  # the test ended every running episode
    log(stage="end", best=best, base=base_r)
