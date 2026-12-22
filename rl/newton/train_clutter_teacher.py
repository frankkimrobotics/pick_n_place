"""Teacher for the cluttered env (clutter_env.py): scripted privileged expert -> behaviour cloning -> PPO on privileged state.

    $PY train_clutter_teacher.py --nworld 4096 --iters 60
Out: clutter_teacher*.pt, clutter_teacher_log.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import torch

from clutter_env import ClutterEnv, evaluate, expert_action
from policies import Teacher
from train_teacher import bc_bootstrap, ppo

HERE = Path(__file__).parent
TAG = "clutter_teacher"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--bc_rounds", type=int, default=5)
    ap.add_argument("--bc_noise", type=float, default=0.08, help="std of the joint-action noise executed while collecting cloning data")
    ap.add_argument("--mem", type=float, default=0.4)
    ap.add_argument("--init", default="", help="start PPO from this checkpoint and skip the cloning")
    ap.add_argument("--log_std", type=float, default=-3.2, help="exploration std exp(log_std) in action units; 0.2 (the single-box"
                    " setting) stops the policy from sealing on the 10 mm plunger, see README")
    ap.add_argument("--lr", type=float, default=3e-5)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.manual_seed(0)
    env = ClutterEnv(a.nworld, seed=1)
    obs_dim = env.obs_priv().shape[1]
    net = Teacher(log_std=a.log_std, obs_dim=obs_dim, hidden=(512, 256, 128)).to(env.dev)
    logf = open(HERE / f"{TAG}_log.jsonl", "a" if a.init else "w")
    T0 = time.time()

    def log(d):
        d["t"] = round(time.time() - T0, 1)
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    log(dict(stage="setup", nworld=a.nworld, obs_dim=obs_dim))
    log(dict(stage="expert_dr", **evaluate(env, expert_action)))
    if a.init:
        sd = torch.load(HERE / a.init)
        sd["log_std"] = torch.full_like(sd["log_std"], a.log_std)
        net.load_state_dict(sd)
        log(dict(stage="init_eval", ckpt=a.init, **evaluate(env, lambda e: net.mean(e.obs_priv()))))
    else:
        torch.save(net.state_dict(), HERE / f"{TAG}_init.pt")
        bc_bootstrap(env, net, log, rounds=a.bc_rounds, expert_action=expert_action, evaluate=evaluate, noise=a.bc_noise)
        torch.save(net.state_dict(), HERE / f"{TAG}_bc.pt")
    ppo(env, net, log, a.iters, tag=TAG, lr=a.lr)
    torch.save(net.state_dict(), HERE / f"{TAG}.pt")
    det = lambda e: net.mean(e.obs_priv())
    for name, dr in (("dr", True), ("nominal", False)):
        env.set_dr(dr)
        env.reset_stats()
        log(dict(stage=f"final_eval_{name}", **evaluate(env, det)))
        st = env.stats
        log(dict(stage=f"limits_final_policy_{name}", max_joint_speed_deg_s=round(float(torch.rad2deg(torch.tensor(st["max_qd"]))), 1),
                 max_torque_Nm=round(st["max_tau"], 1), torque_clip_hits=st["tausat"], min_wall_mm=round(st["min_wall"] * 1000, 1),
                 min_static_mm=round(st["min_static"] * 1000, 1), max_plunger_mm=round(st["max_x"] * 1000, 1),
                 end_stop_tick_frac=round(st["bottom_ticks"] / max(1, st["ticks"]), 5), ferror_clamp_steps=st["ferror"]))
        log(dict(stage=f"expert_{name}", **evaluate(env, expert_action)))
