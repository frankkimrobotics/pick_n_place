"""Teacher: PPO on privileged state, bootstrapped by behaviour cloning of the scripted privileged expert.

(The repo's finding, rl/FINDINGS.md "bootstrap, don't search": the sustained low-speed press the suction needs is
not discovered by random exploration under the measured drive.)

    $PY train_teacher.py --nworld 4096 --iters 60
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from batch_env import ACT, EP_LEN, MyCobotBatchEnv, expert_action
from policies import Teacher, evaluate

HERE = Path(__file__).parent


def bc_bootstrap(env, net, log, rounds=3, steps=EP_LEN, epochs=40, expert_action=expert_action, evaluate=evaluate, noise=0.0):
    """DAgger on the expert: round 0 the expert acts, later the cloned actor acts; labels are always the expert's."""
    X, Y = [], []
    for rd in range(rounds):
        env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
        for _ in range(steps):
            obs = env.obs_priv()
            a_exp = expert_action(env)
            X.append(obs.clone())
            Y.append(a_exp)
            a = a_exp if rd == 0 else net.mean(obs).detach()
            if noise:  # executed action is perturbed, the label is not: the clone must recover from its own exploration noise
                a = a.clone()
                a[:, :6] += noise * torch.randn_like(a[:, :6])
            env.step(a)
        x, y = torch.cat(X), torch.cat(Y)
        if rd == 0:
            net.norm.fit(x)
        n_ep = epochs if rd == 0 else epochs // 2
        opt = torch.optim.Adam(net.pi.parameters(), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_ep * (len(x) // 8192 + 1), eta_min=5e-5)
        for ep in range(n_ep):
            perm = torch.randperm(len(x), device=x.device)
            tot = 0.0
            for i in range(0, len(x), 8192):
                idx = perm[i:i + 8192]
                loss = F.mse_loss(net.pi(net.norm(x[idx])), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(idx)
        ev = evaluate(env, lambda e: net.mean(e.obs_priv()))
        log(dict(stage="bc", round=rd, samples=len(x), loss=tot / len(x), **ev))
    return x


def ppo(env, net, log, iters, rollout=32, epochs=4, minibatches=8, gamma=0.99, lam=0.95, clip=0.2, lr=1e-4, vf_warm=4,
        ent=0.0, bc_x=None, tag="teacher"):
    n, dev = env.n, env.dev
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    env.reset(torch.ones(n, dtype=torch.bool, device=dev))
    env.t.copy_(torch.randint(0, EP_LEN, (n,), device=dev))  # de-synchronise the episodes
    ep = dict(n=0, success=0)
    t0, steps = time.time(), 0
    for it in range(iters):
        O = torch.zeros(rollout, n, env.obs_priv().shape[1], device=dev)
        A, LP, R, D, V = (torch.zeros(rollout, n, *s, device=dev) for s in ((ACT,), (), (), (), ()))
        with torch.no_grad():
            for k in range(rollout):
                obs = env.obs_priv()
                d = net.dist(obs)
                a = d.sample()
                O[k], A[k], LP[k], V[k] = obs, a, d.log_prob(a).sum(-1), net.value(obs)
                R[k], done, info = env.step(a)
                D[k] = done.float()
                ep["n"] += int(done.sum())
                ep["success"] += int((info["success"] & done).sum())
            last = net.value(env.obs_priv())
            adv, g = torch.zeros_like(R), torch.zeros(n, device=dev)
            for k in reversed(range(rollout)):
                nv = last if k == rollout - 1 else V[k + 1]
                delta = R[k] + gamma * nv * (1 - D[k]) - V[k]
                g = delta + gamma * lam * (1 - D[k]) * g
                adv[k] = g
            ret = adv + V
        steps += rollout * n
        o, a, lp, ad, rt = O.flatten(0, 1), A.flatten(0, 1), LP.flatten(), adv.flatten(), ret.flatten()
        ad = (ad - ad.mean()) / (ad.std() + 1e-8)
        for _ in range(epochs):
            perm = torch.randperm(len(o), device=dev)
            for idx in perm.chunk(minibatches):
                d = net.dist(o[idx])
                ratio = (d.log_prob(a[idx]).sum(-1) - lp[idx]).exp()
                pl = -torch.min(ratio * ad[idx], ratio.clamp(1 - clip, 1 + clip) * ad[idx]).mean()
                vl = F.mse_loss(net.value(o[idx]), rt[idx])
                loss = (0.0 if it < vf_warm else 1.0) * pl + 0.5 * vl - ent * d.entropy().sum(-1).mean()  # critic warm-up first
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()
        if it % 5 == 4 or it == iters - 1:
            log(dict(stage="ppo", iter=it + 1, steps=steps, sps=round(steps / (time.time() - t0)), mean_r=float(R.mean()),
                     train_success=ep["success"] / max(1, ep["n"]), train_eps=ep["n"], vloss=float(vl), std=float(net.log_std.exp().mean())))
            ep = dict(n=0, success=0)
            torch.save(net.state_dict(), HERE / f"{tag}.pt")
            if (it + 1) % 10 == 0:
                torch.save(net.state_dict(), HERE / f"{tag}_iter{it + 1:03d}.pt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--bc_rounds", type=int, default=3)
    ap.add_argument("--mem", type=float, default=0.35)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.manual_seed(0)
    env = MyCobotBatchEnv(a.nworld, seed=1)
    net = Teacher().to(env.dev)
    logf = open(HERE / "teacher_log.jsonl", "w")

    def log(d):
        d["t"] = round(time.time() - T0, 1)
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    T0 = time.time()
    env.push_model()
    log(dict(stage="dr_spread", **{k: [round(v[0], 5), round(v[1], 5)] for k, v in env.dr_report().items()}))
    log(dict(stage="expert_dr", **evaluate(env, expert_action)))
    torch.save(net.state_dict(), HERE / "teacher_init.pt")
    bc_bootstrap(env, net, log, rounds=a.bc_rounds)
    torch.save(net.state_dict(), HERE / "teacher_bc.pt")
    ppo(env, net, log, a.iters)
    torch.save(net.state_dict(), HERE / "teacher.pt")
    det = lambda e: net.mean(e.obs_priv())
    for name, dr in (("dr", True), ("nominal", False)):
        env.set_dr(dr)
        env.reset_stats()
        log(dict(stage=f"final_eval_{name}", **evaluate(env, det)))
        st = env.stats
        log(dict(stage=f"limits_final_policy_{name}", max_joint_speed_deg_s=round(float(torch.rad2deg(torch.tensor(st["max_qd"]))), 1),
                 max_torque_Nm=round(st["max_tau"], 1), torque_clip_hits=st["tausat"], min_wall_mm=round(st["min_wall"] * 1000, 1),
                 min_static_mm=round(st["min_static"] * 1000, 1), vel_clip_ticks_frac=round(st["vsat"] / max(1, st["ticks"]), 4),
                 ferror_clamp_steps=st["ferror"]))
        log(dict(stage=f"expert_{name}", **evaluate(env, expert_action)))
