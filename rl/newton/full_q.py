"""Stage 2: Q-learning over the ENTIRE episode, on top of the single network of one_full.py (frozen). Same method as residual_q.py (ensemble of critics, n-step, bounded correction), but
  where    every decision: approach, creep, contact, lift, carry, release, and on to the next object. Commands of all joints AND the valve
  horizon  the value runs on into the next object of the same scene (`chained`), so a good end pose for the next pick is worth something
  actor    inputs of the network + its command, phase and memory; critic: the same + true simulator state
  bound    0.2 of full speed, 0.02 near the object before the grip (see correct()), valve 1.5 on the logit
usage: CLUTTER_DIVERSE=1 full_q.py --base onef0.pt --tag fq0 --minutes 90"""
import argparse, copy, json, time, torch, torch.nn as nn, torch.nn.functional as F
import full_run as FR, one_full as OF, residual_q as RQ
from clutter_env import NJ, TIP_R
NA, HERE, CAP = OF.NA, OF.HERE, .92  # CAP: largest joint command, keeps the drive below 44 deg/s


class Actor(nn.Module):
    def __init__(self, n_in): super().__init__(); self.norm, self.f = RQ.Norm(n_in), RQ.net(n_in, NA, (512, 256)); nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)
    def forward(self, x): return torch.tanh(self.f(self.norm(x)))


class Critics(nn.Module):
    def __init__(self, n_in, k=5): super().__init__(); self.norm, self.q = RQ.Norm(n_in), nn.ModuleList(RQ.net(n_in + NA, 1, (512, 512, 256)) for _ in range(k))
    def forward(self, x, u): x = torch.cat([self.norm(x), u], 1); return torch.cat([q(x) for q in self.q], 1)


def obs(x, mu, lg, h): return torch.cat([x, mu.clamp(-3, 3), lg.softmax(1), h], 1)
def correct(x, mu, lg, u, bound, near_b=.02, near_h=.06, cap=CAP, low_all=False, valve=1.5, j6=1.0):
    """x[:, 40] = target height minus cup height (Senses.low): near the object, before the grip, only 0.02 (about 5 mm/s at the cup). First run (fq0) had 0.07 in the creep only, and crushed 260 instead of 6 boxes"""
    ph = lg.argmax(1); near = (ph == 1) | ((torch.ones_like(ph, dtype=torch.bool) if low_all else (ph == 0) | (ph == 4)) & (-x[:, 40] - TIP_R < near_h)); b = torch.where(near, near_b, bound)[:, None] * torch.tensor([1.0] * (NJ - 1) + [j6], device=x.device); return torch.cat([(mu[:, :NJ].clamp(-1, 1) + b * u[:, :NJ]).clamp(-cap, cap), torch.where(mu[:, NJ:] + valve * u[:, NJ:] > 0, 1.0, -1.0)], 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--base", default="onef0.pt"); A("--tag", default="fq0"); A("--seed", type=int, default=0); A("--n", type=int, default=2048); A("--minutes", type=float, default=90); A("--bound", type=float, default=.2); A("--updates", type=int, default=4); A("--batch", type=int, default=4096); A("--nstep", type=int, default=5); A("--gamma", type=float, default=.99); A("--lr", type=float, default=3e-4); A("--ring", type=int, default=400); A("--warm", type=int, default=250); A("--actor_from", type=int, default=600); A("--time_cost", type=float, default=.03); A("--eval_every", type=int, default=500); A("--near_b", type=float, default=.02); A("--near_h", type=float, default=.06); A("--cap", type=float, default=CAP); A("--low_all", type=int, default=0); A("--valve", type=float, default=1.5); A("--j6", type=float, default=1.0); A("--viol", type=float, default=.2)
    a = ap.parse_args(); KW = dict(near_b=a.near_b, near_h=a.near_h, cap=a.cap, low_all=bool(a.low_all), valve=a.valve, j6=a.j6); torch.cuda.set_per_process_memory_fraction(.5); torch.manual_seed(a.seed); t0 = time.time(); env = FR.Cell()(a.n, seed=500 + a.seed); n, dev = env.n, env.dev; logf = open(HERE / f"{a.tag}_log.jsonl", "w")
    def say(**d): d["min"] = round((time.time() - t0) / 60, 1); print(json.dumps(d), flush=True); logf.write(json.dumps(d) + "\n"); logf.flush()
    k = torch.load(HERE / a.base, weights_only=False); net = OF.OnePolicy(k["n_in"]).to(dev); net.load_state_dict(k["sd"]); net.eval().requires_grad_(False)
    base_r = OF.evaluate(env, OF.net_drive(env, net), 88002); say(stage="base", **base_r, args=vars(a))
    def begin(): env.reset(torch.ones(n, dtype=torch.bool, device=dev)); return OF.Inputs(env), torch.zeros(n, OF.NH, device=dev)
    I, h = begin()
    @torch.no_grad()
    def look():
        global h
        f = env.t == 0; x = I(); mu, lg, h = net(x, h * ~f[:, None]); I.phase = lg.argmax(1); tcp = env.tcp; return x, mu, lg, obs(x, mu, lg, h), torch.cat([env.obs_priv(), I.sn.cue - env.o_top, env.bin_xy - tcp[:, :2], env.bin_half, env.bin_top[:, None], I.b * 100, env.n_chain[:, None] / 6], 1)
    x, mu, lg, xa, xp = look(); na, nc = xa.shape[1], xp.shape[1]; actor, critic = Actor(na).to(dev), Critics(na + nc).to(dev); tgt = copy.deepcopy(critic).requires_grad_(False); oa, oc = torch.optim.AdamW(actor.f.parameters(), a.lr, weight_decay=1e-4), torch.optim.AdamW(critic.q.parameters(), a.lr, weight_decay=1e-4)
    M = a.ring; X, U, R, D = torch.zeros(M, n, na + nc, device=dev, dtype=torch.float16), torch.zeros(M, n, NA, device=dev), torch.zeros(M, n, device=dev), torch.zeros(M, n, device=dev); sig = torch.linspace(0, .5, n, device=dev)[torch.randperm(n, device=dev)][:, None]; eps = torch.zeros(n, NA, device=dev); best = (-1.0, None); st = dict(ep=0, ok=0); it = 0
    while (time.time() - t0) / 60 < a.minutes:
        i = it % M
        with torch.no_grad():
            if it: x, mu, lg, xa, xp = look()
            eps = .8 * eps + .6 * torch.randn_like(eps); u = ((actor(xa) if it >= a.actor_from else 0) + sig * eps).clamp(-1, 1); X[i], U[i] = torch.cat([xa, xp], 1).clamp(-6e4, 6e4), u; act = correct(x, mu, lg, u, a.bound, **KW); I.last = act.clone(); was, viol = env.latched.clone(), env.ep_viol.clone(); v = (env.kin.jacobian(env.fk_now)[:, :3] @ env.jqd[:, :NJ, None])[..., 0].norm(dim=1); high = env.tcp[:, 2] - env.bin_top - env.o_size[:, 2]
            r, done, info = env.step(act); lost = was & ~env.latched & ~info.get("chained", done); r = r - a.time_cost - a.viol * (env.ep_viol - viol).clamp(min=0) - 2.0 * (lost & (env.suction > .5) & ~done).float() - (lost & (env.suction < .5)).float() * (3.0 * (v - .05).clamp(0, .3) + 3.0 * (high - .10).clamp(0, .2)) - 12.0 * info["crushed"].float() - 3.0 * info["dropped"].float() - 60.0 * (env.x_pl - .006).clamp(0, .004)  # over the speed limit; grip torn off; let go fast or from high up
            R[i], D[i] = r, (done & ~info["chained"]).float(); st["ep"] += int(done.sum()); st["ok"] += int((info["success"] & done).sum())
        it += 1
        if it == a.warm: f = X[:it].flatten(0, 1)[torch.randperm(it * n, device=dev)[:200000]].float(); actor.norm.fit(f[:, :na]); critic.norm.fit(f); tgt.norm.fit(f)
        if it <= a.warm: continue
        full = min(it, M)
        for _ in range(a.updates):
            j = torch.randint(0, full - a.nstep, (a.batch,), device=dev); t = (it - full + j) % M; w = torch.randint(0, n, (a.batch,), device=dev)
            with torch.no_grad():
                ret, live = torch.zeros(a.batch, device=dev), torch.ones(a.batch, device=dev)
                for m in range(a.nstep): tm = (t + m) % M; ret += a.gamma**m * live * R[tm, w]; live *= 1 - D[tm, w]
                xn = X[(t + a.nstep) % M, w].float(); un = (actor(xn[:, :na]) + (.1 * torch.randn(a.batch, NA, device=dev)).clamp(-.2, .2)).clamp(-1, 1); y = ret + a.gamma**a.nstep * live * tgt(xn, un)[:, torch.randperm(5, device=dev)[:2]].min(1).values
            xb = X[t, w].float(); Q = critic(xb, U[t, w]); lc = F.smooth_l1_loss(Q, y[:, None].expand_as(Q)); oc.zero_grad(set_to_none=True); lc.backward(); nn.utils.clip_grad_norm_(critic.q.parameters(), 10.0); oc.step()
            with torch.no_grad(): torch._foreach_lerp_(list(tgt.q.parameters()), list(critic.q.parameters()), .005)
        if it >= a.actor_from: ua = actor(xb[:, :na]); critic.requires_grad_(False); la = -critic(xb, ua).mean() + .02 * ua.pow(2).mean(); oa.zero_grad(set_to_none=True); la.backward(); nn.utils.clip_grad_norm_(actor.f.parameters(), 1.0); oa.step(); critic.requires_grad_(True)
        if it % 100 == 0: say(it=it, train_ok=round(st["ok"] / max(st["ep"], 1), 4), q=round(float(Q.mean()), 2), loss=round(float(lc), 4), size=round(float(ua.abs().mean()), 3) if it >= a.actor_from else 0); st = dict(ep=0, ok=0)
        if it >= a.actor_from and it % a.eval_every == 0:
            g, c = env.g.get_state(), torch.cuda.get_rng_state(); d = OF.evaluate(env, OF.net_drive(env, net, lambda x, mu, lg, h: correct(x, mu, lg, actor(obs(x, mu, lg, h)), a.bound, **KW)), 88002); env.g.set_state(g); torch.cuda.set_rng_state(c)
            bad = d["over44"] > base_r["over44"] + 3 or d["crushed"] > base_r["crushed"] + 5; score = d["placed"] + .02 * ((base_r["sec"] or 15) - (d["sec"] or 15)) - bad; say(stage="dev", it=it, **d, score=round(score, 4)); sd = dict(sd=actor.state_dict(), n_in=na, base=a.base, bound=a.bound, kw=KW, dev=d, it=it); torch.save(sd, HERE / f"{a.tag}_last.pt")
            if score > best[0]: best = (score, it); torch.save(sd, HERE / f"{a.tag}.pt")
            I, h = begin(); D[(it - 1) % M] = 1.0
    say(stage="end", best=best, base=base_r)
