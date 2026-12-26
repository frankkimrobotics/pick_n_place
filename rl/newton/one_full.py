"""ONE network for the whole run (any start pose -> object -> box -> next object). Stage 1: imitation of full_run.FullRun with DAgger. Stage 2 = full_q.py.
  inputs   Senses.low() with the target as the CAMERA gives it, box as measured (centre, half sizes, wall height), torque residual + how noisy this arm's torque is, answer of the holding check, last command
  memory   GRU, cleared for every object
  outputs  7 commands + phase (0 approach, 1 creep, 2 contact / carry, 3 gave up, 4 going back). When the network drives, ITS phase switches camera steering and holding check: no rule of the controller is left in the loop
Outside, as rules: the safety filter in the environment (speed, acceleration, joint limits, walls, mast).
usage: CLUTTER_DIVERSE=1 one_full.py --tag onef0 --minutes 60"""
import argparse, json, math, time, torch, torch.nn as nn, torch.nn.functional as F
import full_run as FR, lift_rule, residual_q as RQ
from clutter_env import NJ, TIP_R
from distill_clutter_student import TAU_NOISE
from policies import Norm
HERE, NH, NA = RQ.HERE, 256, NJ + 1
HOLD2 = False  # True: holding check as it really behaves: no answer (0.5) before 35 mm of lift or above 180 mm, one decision late, in-between values, also asked while going back. Networks trained so carry hold2 in their file; use_net() sets it


def use_net(k): global HOLD2; HOLD2 = bool(k.get("hold2", False)); return k


class Answer:
    """stand-in for hold_check.Held, error rates measured in camera runs (2026-12-26): per picture 5 % / 6 % in-between values, per lift 0.5 % / 3 % wrong"""
    def __init__(self, env): n, d = env.n, env.dev; z = lambda t=torch.float32: torch.zeros(n, dtype=t, device=d); self.e, self.has, self.ok, self.lat, self.h0, self.last, self.u = env, z(torch.bool), z(torch.bool), z(torch.bool), z(), z() - 9, z()

    def __call__(self, up, h):
        e = self.e; r = lambda: torch.rand(e.n, device=e.dev); go = up & (e.t == self.last + 1); self.has &= go; self.ok &= go; wrong = torch.where(self.lat, self.u < .005, self.u < .03); y = self.lat ^ wrong; p = torch.where(y, 1 - .02 * r(), .02 * r()); p = torch.where(r() < .055, r(), p); p = torch.where(self.ok, p, .5)
        new = up & ~self.has; self.h0 = torch.where(new, h, self.h0); self.u = torch.where(new, r(), self.u); self.has |= new; d = h - self.h0; self.ok = up & ~new & (d > .035) & (d < .18); self.lat = e.latched.clone(); self.last = torch.where(up, e.t.float(), self.last); return p


class OnePolicy(nn.Module):
    def __init__(self, n_in):
        super().__init__(); self.norm = Norm(n_in); self.inp = nn.Sequential(nn.Linear(n_in, 512), nn.SiLU(), nn.Linear(512, NH), nn.SiLU()); self.gru = nn.GRUCell(NH, NH); self.out = nn.Sequential(nn.Linear(2 * NH, 256), nn.SiLU(), nn.Linear(256, NA + 5))

    def forward(self, x, h): z = self.inp(self.norm(x).clamp(-8, 8)); h = self.gru(z, h); y = self.out(torch.cat([z, h], 1)); return y[:, :NA], y[:, NA:], h


def act_of(mu): return torch.cat([mu[:, :NJ].clamp(-1, 1), torch.where(mu[:, NJ:] > 0, 1.0, -1.0)], 1)


class Inputs:
    """camera and holding check are the measured-error stand-ins of residual_q.Sight, switched by `phase`"""
    def __init__(self, env):
        n, d = env.n, env.dev; self.e, self.sn = env, RQ.Senses(env); self.sn.cue_err_fn = RQ.cue_error(env, .030, .020); self.last, self.gm, self.phase = torch.zeros(n, NA, device=d), torch.ones(n, NJ, device=d), torch.zeros(n, dtype=torch.long, device=d)
        self.b, self.u = torch.zeros(n, 3, device=d), torch.ones(n, device=d); self.ans = Answer(env)

    def __call__(self):
        e, sn = self.e, self.sn; f = e.t == 0
        if bool(f.any()):
            sn.low(); m = f[:, None]; heavy = 1 + 3 * (torch.rand(e.n, 1, device=e.dev) < .06).float(); self.b = torch.where(m, torch.randn(e.n, 3, device=e.dev) * .0018 * heavy, self.b); self.u = torch.where(f, torch.rand(e.n, device=e.dev), self.u)
            self.last[f] = 0; self.phase[f] = 0; self.gm = torch.where(m, 1 + (torch.rand_like(self.gm) * 2 - 1) * .10, self.gm)
        steer = ((self.phase < 2) | (self.phase == 4)) & (e.t > 1) & ~(e.latched & HOLD2); z = e.o_top + self.b + torch.randn(e.n, 3, device=e.dev) * .002; sn.cue[steer] += .4 * (z - sn.cue)[steer]
        low = sn.low(); tcp = e.kin.tcp(low[:, :NJ])[0]; up = ((self.phase == 2) | (self.phase == 3)) & (tcp[:, 2] - TIP_R - sn.cue[:, 2] > .030); wrong = torch.where(e.latched, self.u < .003, self.u < .07); self.held = torch.where(up, (e.latched ^ wrong).float(), torch.ones_like(self.u))
        if HOLD2: h = tcp[:, 2] - TIP_R - sn.cue[:, 2]; self.held = self.ans((self.phase >= 2) & (h > .030), h)
        r = e.res_avg + torch.randn(e.n, NJ, device=e.dev) * TAU_NOISE * e.tau_mult / math.sqrt(10) - e.grav_avg * self.gm
        return torch.cat([low, e.box_in(tcp), r / 2.0, e.tau_mult.log(), self.held[:, None], self.last], 1)


class Teacher:
    def __init__(self, env):
        self.sn, self.cs, self.base = FR.controller(env, "rule"); self.sm = lift_rule.Smooth(self.cs, .9, .6)
        self.on = torch.zeros(env.n, device=env.dev); self.e = env
        if HOLD2: self.cs.held_fn = lambda up, h: torch.where(up & (h > .068), env.latched.float(), 1.0)  # the teacher knows the truth, from the height on at which the network can know it
    def __call__(self):
        if HOLD2:  # sealed for 5 decisions but still searching: carry it. Without this the copy learns to go back with the object on the cup
            e, cs, sn = self.e, self.cs, self.sn; self.on = torch.where(e.latched & (e.t > 0), self.on + 1, 0.0); m = (self.on >= 5) & ((cs.state < 2) | (cs.state == 4)); z = e.tcp[:, 2] - TIP_R
            if bool(m.any()): sn.cue[:, 2] = torch.where(m & (cs.state < 2), torch.minimum(z, sn.cue[:, 2]), sn.cue[:, 2]); cs.state[m] = 2; cs.left[m] = 0; cs.miss[m] = 0; cs.idle[m] = 0
        a = self.sm(self.base()).clamp(-1, 1); return a, self.cs.state.clone()


@torch.no_grad()
def evaluate(env, drive, seed, steps=300):
    """whole runs. `drive`(first mask) -> action. Every pick that ENDS within the window counts, plus how many objects per arm and minute"""
    keep = env.chain_p; env.chain_p = 1.0; act = drive(); env.g.manual_seed(seed); torch.manual_seed(seed); env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev)); R = []; kind = env.start_kind.clone(); tgt = env.target.clone(); real = (env.bin_top - .21).abs() < .0101; y0 = env.o_p[:, 1].abs().clone()
    for _ in range(steps):
        a = act(); p = (kind, tgt, real, y0); _, d, i = env.step(a)
        if bool(d.any()): R.append(torch.stack([(i["success"] & (i["slot"] == p[1])).float(), i["sealed"].float(), i["t"] / 10, p[0].float(), p[2].float(), p[3], torch.rad2deg(i["ep_vmax"]), i["crushed"].float(), i["dropped"].float(), i["timeout"].float()], 1)[d]); kind, tgt, real, y0 = torch.where(d, env.start_kind, kind), torch.where(d, env.target, tgt), torch.where(d, (env.bin_top - .21).abs() < .0101, real), torch.where(d, env.o_p[:, 1].abs(), y0)
    env.chain_p = keep; R = torch.cat(R); ok = R[:, 0] > .5; m = lambda s: round(float(ok[s].float().mean()), 4) if bool(s.any()) else None; al = R[:, 0] > -1
    return dict(picks=len(R), placed=m(al), gripped=round(float(R[:, 1].mean()), 4), sec=round(float(R[ok, 2].mean()), 2) if bool(ok.any()) else None, per_min=round(float(ok.sum()) / env.n / (steps / 600), 2), old_pose=m(R[:, 3] == 0), over_box=m(R[:, 3] == 1), anywhere=m(R[:, 3] == 2), next_object=m(R[:, 3] == 3), real_box=m(R[:, 4] > .5), far_y=m(R[:, 5] > .2), over44=int((R[:, 6] > 44).sum()), crushed=int(R[:, 7].sum()), dropped=int(R[:, 8].sum()), timeout=int(R[:, 9].sum()))


def teacher_drive(env):
    def mk(): T = Teacher(env); return lambda: T()[0]
    return mk


def net_drive(env, net, corr=None):
    """the network alone; corr(x, mu, logits, h) -> action, for full_q.py"""
    def mk():
        I = Inputs(env); S = dict(h=torch.zeros(env.n, NH, device=env.dev))
        def act():
            f = env.t == 0; x = I(); mu, lg, S["h"] = net(x, S["h"] * ~f[:, None]); I.phase = lg.argmax(1); a = act_of(mu) if corr is None else corr(x, mu, lg, S["h"]); I.last = a.clone(); return a
        return act
    return mk


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); A = ap.add_argument; A("--tag", default="onef0"); A("--n", type=int, default=2048); A("--minutes", type=float, default=60); A("--chunk", type=int, default=25); A("--lr", type=float, default=7e-4); A("--seed", type=int, default=0); A("--eval_every", type=int, default=40); A("--updates", type=int, default=30); A("--ring", type=int, default=40); A("--batch", type=int, default=768); A("--init", default=""); A("--late", type=float, default=0.0, help="extra weight of decisions after 11 s: second tries, missed contacts"); A("--hold2", action="store_true", help="real behaviour of the holding check + teacher that knows the truth"); A("--push", default="", help="full_q.py result: drive with its correction (and with random pushes) while the teacher labels")
    a_ = ap.parse_args(); HOLD2 = a_.hold2; torch.cuda.set_per_process_memory_fraction(.45); torch.manual_seed(a_.seed); t0 = time.time(); env = FR.Cell()(a_.n, seed=300 + a_.seed); n, dev = env.n, env.dev; log = open(HERE / f"{a_.tag}_log.jsonl", "w")
    def say(**d): d["min"] = round((time.time() - t0) / 60, 1); print(json.dumps(d), flush=True); log.write(json.dumps(d) + "\n"); log.flush()
    if not a_.init: say(controller=evaluate(env, teacher_drive(env), 88001))
    if a_.push:
        import full_q as FQ
        qk = torch.load(HERE / a_.push, weights_only=False); ok_ = torch.load(HERE / qk["base"], weights_only=False); old = OnePolicy(ok_["n_in"]).to(dev); old.load_state_dict(ok_["sd"]); old.eval().requires_grad_(False); qa = FQ.Actor(qk["n_in"]).to(dev); qa.load_state_dict(qk["sd"]); qa.eval().requires_grad_(False); QKW = dict(near_b=.02, near_h=.08, cap=.88, low_all=True, valve=0.0)
        class Push:
            """the correction learned on the old network, applied to the new one"""
            def __init__(s): s.h = torch.zeros(n, NH, device=dev)
            def __call__(s, x): mu, lg, s.h = old(x, s.h * ~(env.t == 0)[:, None]); return qa(FQ.obs(x, mu, lg, s.h))
        def pushed_drive():
            P_ = Push(); return net_drive(env, net, lambda x, mu, lg, h: FQ.correct(x, mu, lg, P_(x), qk["bound"], **QKW))()
    def begin(): env.reset(torch.ones(n, dtype=torch.bool, device=dev)); return Teacher(env), Inputs(env), torch.zeros(n, NH, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)
    T, I, h, drive = begin(); net = OnePolicy(I().shape[1]).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a_.lr, weight_decay=1e-4); buf, it, best = [], 0, -1.0
    if a_.push: Pu, amp, rnd, eps = Push(), torch.zeros(n, 1, device=dev), torch.zeros(n, 1, dtype=torch.bool, device=dev), torch.zeros(n, NA, device=dev)
    if a_.init: net.load_state_dict(torch.load(HERE / a_.init, weights_only=False)["sd"])
    while (time.time() - t0) / 60 < a_.minutes:
        own = 0.9 if a_.init else min(1.0, max(0.0, (it - 8) / 50)) * 0.9; X, Y, P, R, V = [], [], [], [], []; h0 = h.clone()
        with torch.no_grad():
            for _ in range(a_.chunk):
                f = env.t == 0; drive = torch.where(f, torch.rand(n, device=dev) < own, drive); a, ph = T(); x = I(); mu, lg, h = net(x, h * ~f[:, None]); I.phase = torch.where(drive, lg.argmax(1), ph); u = torch.where(drive[:, None], act_of(mu), a)
                if a_.push:  # a third undisturbed, the others 30-100 % of the learned correction or of slowly changing random pushes
                    z = torch.rand(n, 1, device=dev); amp = torch.where(f[:, None], ((z - .33) / .67).clamp(min=0) * .7 + .3 * (z > .33), amp); rnd = torch.where(f[:, None], torch.rand(n, 1, device=dev) < .35, rnd); eps = .9 * eps + .44 * torch.randn_like(eps); q_ = Pu(x)
                    u = torch.where(drive[:, None] & (amp > 0), FQ.correct(x, mu, torch.where(drive[:, None], lg, F.one_hot(ph, lg.shape[1]).float()), amp * torch.where(rnd, eps.clamp(-1, 1), q_), qk["bound"], **QKW), u)
                I.last = u.clone(); X.append(x); Y.append(a); P.append(ph); R.append(f); V.append(1 + a_.late * (env.t > 110).float()); env.step(u)
        X, Y, P, R, V = map(torch.stack, (X, Y, P, R, V))
        if it == 0 and not a_.init: S = X.flatten(0, 1); net.norm.mean.copy_(S.mean(0)); net.norm.std.copy_(S.std(0).clamp(min=.02))
        lr = a_.lr * .5 * (1 + math.cos(math.pi * min(1, (time.time() - t0) / 60 / a_.minutes))) + 1e-5; [g.update(lr=lr) for g in opt.param_groups]; L = []; buf = (buf + [(h0, X, Y, P, R, V)])[-a_.ring:]
        for u_ in range(a_.updates):
            b0, bX, bY, bP, bR, bV = buf[len(buf) - 1 if u_ % 3 == 0 else int(torch.randint(len(buf), (1,)))]; i = torch.randperm(n, device=dev)[:a_.batch]; hh, l = b0[i], 0.0
            for k in range(a_.chunk):
                mu, lg, hh = net(bX[k, i], hh * ~bR[k, i][:, None]); y = bY[k, i]; v = bV[k, i]; w = (1.0 + 2.0 * (bP[k, i] == 1).float()) * v; l = l + (F.smooth_l1_loss(mu[:, :NJ], y[:, :NJ], beta=.05, reduction="none").mean(1) * w).mean() + .1 * F.binary_cross_entropy_with_logits(mu[:, NJ], (y[:, NJ] > 0).float(), weight=v) + .05 * (F.cross_entropy(lg, bP[k, i], reduction="none") * v).mean()
            l = l / a_.chunk; opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); L.append(l.item())
        with torch.no_grad():
            hh = h0
            for k in range(a_.chunk): _, _, hh = net(X[k], hh * ~R[k][:, None])
            h = hh
        it += 1
        if it % 10 == 0: say(it=it, loss=round(sum(L) / len(L), 5), own=round(own, 2))
        if it % a_.eval_every == 0:
            d = evaluate(env, net_drive(env, net), 88001); say(it=it, net=d); sd = dict(sd=net.state_dict(), n_in=X.shape[-1], it=it, dev=d, hold2=HOLD2); torch.save(sd, HERE / f"{a_.tag}_last.pt")
            sc = d["placed"]
            if a_.push: d2 = evaluate(env, pushed_drive, 88001); say(it=it, pushed=d2); sd["pushed"] = d2; sc = (sc + d2["placed"]) / 2 - .001 * (d["crushed"] + d2["crushed"]) / 2; Pu = Push()
            if sc > best: best = sc; torch.save(sd, HERE / f"{a_.tag}.pt")
            T, I, h, drive = begin()
    say(done=it, best=best)
