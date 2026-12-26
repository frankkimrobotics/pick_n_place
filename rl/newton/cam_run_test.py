"""Whole runs with the REAL camera networks (wrist position + holding check) on rendered pictures; nothing is simulated by error models here.
usage: CLUTTER_DIVERSE=1 cam_run_test.py N SEED WHO[,WHO..] [decisions]     WHO = teacher | net:onef0.pt | q:fq0.pt
The wrist network only gets pictures in which the target can be in view (projected inside the picture, cup within 0.25 m): it was never trained on views from over the box."""
import json, os, sys, time, types, torch
import full_run as FR, one_full as OF, residual_q as RQ, lift_rule, wrist_servo as W
from clutter_env import CAM_WRIST, NJ, TIP_R
from hold_check import Held, HoldNet
if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(.45); torch.backends.cudnn.benchmark = True; N, seed, who = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3].split(","); steps = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    env = FR.Cell()(N, seed=seed, cameras=dict(wrist=CAM_WRIST)); dev = env.dev
    load = lambda n, f: (n.to(dev).to(memory_format=torch.channels_last), n.load_state_dict(torch.load(W.HERE / f)), n.eval())[0]
    sv, hn = load(W.ServoNet(), "wrist_servo_v4.pt"), load(HoldNet(), "hold_check_v3.pt"); STAT = []

    def servo(sn, cs):
        ws = W.WristServo(env, sn, cs, sv, "net"); k = [0]
        def call():
            if bool((env.t == 0).any()): sn.low(); ws.cue0 = torch.where((env.t == 0)[:, None], sn.cue, ws.cue0)
            px = ws.geom(env.jq[:, :NJ])[3]; far = (sn.cue - env.tcp).norm(dim=1) > .25; ws.skip = far | (px[:, 0] < 8) | (px[:, 0] > 312) | (px[:, 1] < 8) | (px[:, 1] > 232); ws(); k[0] += 1
            if k[0] % 10 == 0: env.resample_lights()
            m = (cs.state == 1) & ~env.ever; STAT.append((sn.cue - env.o_top)[m])
        return call

    class CamInputs(OF.Inputs):
        def __init__(self, env):
            super().__init__(env); self.cs = types.SimpleNamespace(state=self.phase.clone(), restart=torch.zeros(env.n, dtype=torch.bool, device=dev)); self.ws, self.hold, self.old = servo(self.sn, self.cs), Held(env, hn), self.phase.clone()

        def __call__(self):
            e, sn = self.e, self.sn; f = e.t == 0
            if bool(f.any()): sn.low(); self.last[f] = 0; self.phase = torch.where(f, 0, self.phase); self.old = torch.where(f, 0, self.old); self.gm = torch.where(f[:, None], 1 + (torch.rand_like(self.gm) * 2 - 1) * .10, self.gm)
            self.cs.state = self.phase.clone(); self.cs.restart = (self.phase == 4) & (self.old != 4); self.old = self.phase.clone(); self.ws(); low = sn.low(); tcp = e.kin.tcp(low[:, :NJ])[0]; h = tcp[:, 2] - TIP_R - sn.cue[:, 2]
            if not OF.HOLD2: up = ((self.phase == 2) | (self.phase == 3)) & (h > .030); self.held = torch.where(up, self.hold(up, h), 1.0)
            else: up = (self.phase >= 2) & (h > .030); p = self.hold(up, h); self.held = torch.where(self.hold.said, p, .5)
            r = e.res_avg + torch.randn(e.n, NJ, device=dev) * OF.TAU_NOISE * e.tau_mult / 10**.5 - e.grav_avg * self.gm; return torch.cat([low, e.box_in(tcp), r / 2.0, e.tau_mult.log(), self.held[:, None], self.last], 1)

    def teacher():
        OF.HOLD2 = False; T = OF.Teacher(env); sn, cs = T.sn, T.cs; cs.held_fn = Held(env, hn); ws = servo(sn, cs)
        def act():
            h = env.tcp[:, 2] - TIP_R - sn.cue[:, 2]; cs.f_on = torch.where(h < .018, FR.contact_level(env.tau_mult[:, 0]), 1e6); cs.v = torch.where(h < .012, .012, .02); ws(); return T.sm(cs()).clamp(-1, 1)
        return act

    def policy(spec):
        kind, f = spec.split(":"); k = torch.load(W.HERE / f, weights_only=False); corr = None
        if kind == "q":
            import full_q as Q; ac = Q.Actor(k["n_in"]).to(dev); ac.load_state_dict(k["sd"]); ac.eval(); b = k["bound"]; kw = k.get("kw", {}); corr = lambda x, mu, lg, h: Q.correct(x, mu, lg, ac(Q.obs(x, mu, lg, h)), b, **kw); k = torch.load(W.HERE / k["base"], weights_only=False)
        OF.use_net(k); net = OF.OnePolicy(k["n_in"]).to(dev); net.load_state_dict(k["sd"]); net.eval(); return OF.net_drive(env, net, corr)
    OF.Inputs = CamInputs
    if os.environ.get("DIAG"): import diag_pick as DP; DP.attach(env)
    for w in who:
        t0 = time.time(); STAT.clear(); r = OF.evaluate(env, teacher if w == "teacher" else policy(w), seed, steps); e = torch.cat(STAT) * 1000 if STAT else torch.zeros(1, 3); xy = e[:, :2].norm(dim=1); r["aim_mm_median_p95"] = [round(float(xy.median()), 1), round(float(xy.quantile(.95)), 1)]; print(w, json.dumps(r), f"{time.time() - t0:.0f} s", flush=True); os.environ.get("DIAG") and DP.save(f"{os.environ['DIAG']}_{w.split(':')[-1].split('.')[0]}_{seed}.pt")
