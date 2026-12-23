"""Stage 5 of the cascade: reinforcement learning on the STUDENT (image-free: joint readings, torque feedback, target cue,
forward kinematics), starting from the distilled weights.

Asymmetric PPO: the actor sees only the student's inputs; the critic sees the privileged state and starts from the teacher's
value network. An imitation term toward the teacher's action starts at full weight and fades out, so the policy does not
collapse while the critic adapts, and is then free to find what works without the signals the teacher had.

    $PY finetune_student_rl.py --init s3_student_low.pt --tag s5_student --iters 80
Out: <tag>_low.pt, <tag>_rl_log.jsonl
"""

import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from clutter_env import EP_LEN, ClutterEnv, evaluate
from distill_clutter_student import LowNet, Senses, loss_fn, widen
from policies import Teacher

HERE = Path(__file__).parent

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="s3_student_low.pt")
    ap.add_argument("--tag", default="s5_student")
    ap.add_argument("--teacher", default="clutter_teacher_v2_cartesian_carry.pt")
    ap.add_argument("--nworld", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--log_std", type=float, default=-3.2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bc0", type=float, default=2.0, help="imitation weight at the start")
    ap.add_argument("--bc_end", type=float, default=0.7, help="fraction of the run at which the imitation weight reaches 0")
    ap.add_argument("--bc_floor", type=float, default=0.5, help="imitation weight never drops below this")
    ap.add_argument("--vf_warm", type=int, default=20, help="iterations in which only the critic and the imitation term are trained")
    ap.add_argument("--cue_z", type=float, default=0.0, help="m, height error of the student's target cue, uniform +- (the teacher sees the true height)")
    ap.add_argument("--cue_xy", type=float, default=0.0, help="m, extra sideways error of the cue, uniform +- per axis")
    ap.add_argument("--cue_ramp", type=float, default=0.5, help="fraction of the run over which the cue error grows to full size")
    ap.add_argument("--tau_hist", type=int, default=0, help="earlier torque readings in the student's inputs")
    ap.add_argument("--stop_pen", type=float, default=0.0, help="extra reward penalty per decision on the plunger end stop")
    ap.add_argument("--skip_before", action="store_true")
    ap.add_argument("--burn", type=int, default=150, help="decisions run before the first update, so that the first batches hold every phase of the task")
    ap.add_argument("--press_pen", type=float, default=0.0, help="penalty per decision growing from 0 at 3 mm to this value at 10 mm of plunger compression, before the seal")
    ap.add_argument("--mem", type=float, default=0.4)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.manual_seed(0)
    env = ClutterEnv(a.nworld, seed=5)
    n, dev = env.n, env.dev
    sens = Senses(env, tau_hist=a.tau_hist)
    CUE = torch.tensor([a.cue_xy, a.cue_xy, a.cue_z], device=dev)
    teacher = Teacher(obs_dim=env.obs_priv().shape[1], hidden=(512, 256, 128)).to(dev)
    teacher.load_state_dict(torch.load(HERE / a.teacher))
    teacher.eval()
    critic = Teacher(obs_dim=env.obs_priv().shape[1] + 3, hidden=(512, 256, 128)).to(dev)  # only .value() is used and trained
    critic.load_state_dict(widen(widen(teacher.state_dict(), "pi", env.obs_priv().shape[1] + 3), "v", env.obs_priv().shape[1] + 3, 0.01))
    critic.norm.std[-3:] = 0.01
    priv_c = lambda: torch.cat([env.obs_priv(), sens.cue_err], 1)  # the critic also knows how wrong the student's cue is
    actor = LowNet(sens.low().shape[1]).to(dev)
    sd0 = torch.load(HERE / a.init)
    actor.load_state_dict(widen(torch.load(HERE / a.init), "pi", sens.low().shape[1]))
    with torch.no_grad():  # the widened network must start as exactly the checkpoint it came from
        old, x = LowNet(len(sd0["norm.mean"])).to(dev), sens.low()
        old.load_state_dict(sd0)
        assert (old(x[:, :len(sd0["norm.mean"])]) - actor(x)).abs().max() < 1e-4
        assert (critic.value(priv_c()) - teacher.value(env.obs_priv())).abs().mean() < 0.3
    log_std = torch.nn.Parameter(torch.full((7,), a.log_std, device=dev))
    opt = torch.optim.Adam([dict(params=actor.pi.parameters(), lr=a.lr), dict(params=[log_std], lr=a.lr),
                            dict(params=critic.v.parameters(), lr=1e-4)])
    logf = open(HERE / f"{a.tag}_rl_log.jsonl", "w")
    T0 = time.time()

    def log(d):
        d["t"] = round(time.time() - T0, 1)
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    det = lambda e: actor(sens.low()).clamp(-1, 1)

    def final(name):
        with torch.no_grad():
            for nm, dr in (("dr", True), ("nominal", False)):
                env.set_dr(dr)
                env.reset_stats()
                log(dict(stage=f"{name}_{nm}", **evaluate(env, det)))
                st = env.stats
                log(dict(stage=f"{name}_limits_{nm}", max_joint_speed_deg_s=round(float(torch.rad2deg(torch.tensor(st["max_qd"]))), 1),
                         max_torque_Nm=round(st["max_tau"], 1), min_wall_mm=round(st["min_wall"] * 1000, 1),
                         min_static_mm=round(st["min_static"] * 1000, 1), max_plunger_mm=round(st["max_x"] * 1000, 1)))
        env.set_dr(True)

    log(dict(stage="setup", init=a.init, nworld=n, iters=a.iters, log_std=a.log_std, bc0=a.bc0, bc_floor=a.bc_floor, vf_warm=a.vf_warm, lr=a.lr,
             cue_z=a.cue_z, cue_xy=a.cue_xy, cue_ramp=a.cue_ramp, tau_hist=a.tau_hist, stop_pen=a.stop_pen, press_pen=a.press_pen, burn=a.burn))
    if not a.skip_before:
        final("before")
    rollout, epochs, minib, gamma, lam, clip, vf_warm = 32, 4, 8, 0.99, 0.95, 0.2, a.vf_warm
    best = (-1.0, copy.deepcopy(actor.state_dict()))
    env.reset(torch.ones(n, dtype=torch.bool, device=dev))
    sens.low()  # reads the target cue while every world is at t = 0
    env.t.copy_(torch.randint(1, EP_LEN, (n,), device=dev))  # de-synchronise the episodes
    with torch.no_grad():
        for _ in range(a.burn):
            env.step(actor(sens.low()) + log_std.exp() * torch.randn(n, 7, device=dev))
    ep = dict(n=0, success=0)
    steps, t0 = 0, time.time()
    for it in range(a.iters):
        bc_w = max(a.bc_floor, a.bc0 * max(0.0, 1.0 - it / (a.bc_end * a.iters)))
        ramp = min(1.0, max(0.0, (it - vf_warm) / max(1.0, a.cue_ramp * a.iters)))
        sens.cue_err_max = CUE * ramp
        OL = torch.zeros(rollout, n, actor.norm.mean.shape[0], device=dev)
        OP = torch.zeros(rollout, n, env.obs_priv().shape[1] + 3, device=dev)
        A, TA = torch.zeros(rollout, n, 7, device=dev), torch.zeros(rollout, n, 7, device=dev)
        LP, R, D, V = (torch.zeros(rollout, n, device=dev) for _ in range(4))
        with torch.no_grad():
            for k in range(rollout):
                low, priv = sens.low(), env.obs_priv()
                d = torch.distributions.Normal(actor(low), log_std.exp())
                act = d.sample()
                OL[k], OP[k], A[k], LP[k], V[k] = low, torch.cat([priv, sens.cue_err], 1), act, d.log_prob(act).sum(-1), critic.value(torch.cat([priv, sens.cue_err], 1))
                TA[k] = teacher.mean(priv)
                R[k], done, info = env.step(act)
                R[k] -= a.stop_pen * ((env.x_pl > 0.0095) & ~done).float()
                R[k] -= a.press_pen * ((env.x_pl - 0.003) / 0.007).clamp(0, 1) * (~done & ~env.latched).float()
                D[k] = done.float()
                ep["n"] += int(done.sum())
                ep["success"] += int((info["success"] & done).sum())
            sens.low()  # keeps the cue of the worlds that have just reset
            last = critic.value(priv_c())
            adv, g = torch.zeros_like(R), torch.zeros(n, device=dev)
            for k in reversed(range(rollout)):
                nv = last if k == rollout - 1 else V[k + 1]
                delta = R[k] + gamma * nv * (1 - D[k]) - V[k]
                g = delta + gamma * lam * (1 - D[k]) * g
                adv[k] = g
            ret = adv + V
        steps += rollout * n
        ol, op, ac, ta, lp, ad, rt = OL.flatten(0, 1), OP.flatten(0, 1), A.flatten(0, 1), TA.flatten(0, 1), LP.flatten(), adv.flatten(), ret.flatten()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        for _ in range(epochs):
            for idx in torch.randperm(len(ol), device=dev).chunk(minib):
                mu = actor(ol[idx])
                d = torch.distributions.Normal(mu, log_std.exp())
                ratio = (d.log_prob(ac[idx]).sum(-1) - lp[idx]).exp()
                pl = -torch.min(ratio * ad[idx], ratio.clamp(1 - clip, 1 + clip) * ad[idx]).mean()
                vl = F.mse_loss(critic.value(op[idx]), rt[idx])
                bc = loss_fn(mu, ta[idx])  # the robust loss of the distillation: plain MSE let outliers drag the policy
                loss = (0.0 if it < vf_warm else 1.0) * pl + 0.5 * vl + bc_w * bc
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 0.5)
                opt.step()
        if it % 5 == 4 or it == a.iters - 1:
            log(dict(stage="student_ppo", iter=it + 1, steps=steps, sps=round(steps / (time.time() - t0)), bc_weight=round(bc_w, 3),
                     train_success=round(ep["success"] / max(1, ep["n"]), 4), train_eps=ep["n"], mean_r=round(float(R.mean()), 4),
                     vloss=round(float(vl), 4), dist_to_teacher=round(float(bc), 5), cue_ramp=round(ramp, 2), std=round(float(log_std.exp().mean()), 4)))
            if ramp < 1.0 and CUE.any():
                torch.save(actor.state_dict(), HERE / f"{a.tag}_ramp_low.pt")  # success is not comparable while the error still grows
            elif it >= 9 and ep["success"] / max(1, ep["n"]) > best[0]:  # the first episodes are cut short by the de-synchronisation
                best = (ep["success"] / max(1, ep["n"]), copy.deepcopy(actor.state_dict()))
                torch.save(best[1], HERE / f"{a.tag}_low.pt")
            ep = dict(n=0, success=0)
    actor.load_state_dict(best[1])  # the checkpoint with the best training success, not the last one
    log(dict(stage="best", train_success=round(best[0], 4)))
    sens.cue_err_max = torch.zeros(3, device=dev)
    final("after")
    if CUE.any():
        sens.cue_err_max = CUE
        final("after_cue_error")
