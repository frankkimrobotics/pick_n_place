"""Student with and without the contact stop on scenes not used for tuning: standard evaluation + constraint monitor.
usage: contact_stop_eval.py SEED case [case ...]   case = dr|nominal : plain|stop [: height error mm, 'u20' = uniform +-20] [: torque noise x] [: gravity model error]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import contact_stop as C
from clutter_env import ClutterEnv, evaluate
from distill_clutter_student import LowNet, Senses
torch.cuda.set_per_process_memory_fraction(0.3)
N = 2048
seed = int(sys.argv[1])
env = ClutterEnv(N, seed=seed); dev = env.dev; noise0 = C.TAU_NOISE
orig, dz = env._sample_dr, [None]
def patched(mask, k):
    orig(mask, k)
    if dz[0] is not None:
        env.perc_bias[mask, 2] = (env._rand(k) * 2 - 1) * dz[0][1] if dz[0][0] == "u" else dz[0][1]
env._sample_dr = patched
with torch.no_grad():
    for case in sys.argv[2:]:
        dr, mode, *r = case.split(":")
        h = r[0] if r and r[0] else None
        dz[0] = None if h is None else (("u", float(h[1:]) / 1e3) if h[0] == "u" else ("f", float(h) / 1e3))
        env.set_dr(dr == "dr"); env.g.manual_seed(seed); torch.manual_seed(seed); env.reset_stats()
        sn = Senses(env)
        net = LowNet(sn.low().shape[1]).to(dev); net.load_state_dict(torch.load(HERE / "s5c_student_low.pt")); net.eval()
        act = lambda o: net(o).clamp(-1, 1)
        C.TAU_NOISE = noise0 * (float(r[1]) if len(r) > 1 and r[1] else 1.0)
        f = C.ContactStop(env, sn, act, model_err=float(r[2]) if len(r) > 2 else 0.10) if mode == "stop" else (lambda e: act(sn.low()))
        t = time.time(); res = evaluate(env, f); st = env.stats
        res = dict(case=case, seed=seed, secs=round(time.time() - t), **res, min_static_mm=round(1e3 * st["min_static"], 1), min_wall_mm=round(1e3 * st["min_wall"], 1))
        print(json.dumps(res), flush=True)
        with open(HERE / "contact_stop_eval.jsonl", "a") as fh: fh.write(json.dumps(res) + "\n")
