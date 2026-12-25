"""Same picks in both simulations. usage: pick_test.py lab|native N device seed out.npz policy[,policy]    policy = expert | student
student = s5c_student_low.pt + contact stop + recovery on the target position with a 3 mm error (no camera). One episode per world, first result counts."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
which, n, dev, seed, out, pols = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6].split(",")
from lab_env import LabClutterEnv
from clutter_env import EP_LEN, ClutterEnv, expert_action
import wrist_servo as W
from recover import Recover
if "cuda" in dev: torch.cuda.set_per_process_memory_fraction(0.4)
if dev == "cpu": _load = torch.load; torch.load = lambda f, **k: _load(f, **{**k, "map_location": "cpu"})  # smoke tests
MAX = int(os.environ.get("MAX_DEC", EP_LEN + 1)); env = (LabClutterEnv if which == "lab" else ClutterEnv)(n, device=dev, seed=seed); d = {}
sync = lambda: torch.cuda.synchronize() if "cuda" in dev else None
for pol in pols:
    env.g.manual_seed(seed); torch.manual_seed(seed); env.reset_stats()
    if pol == "student":
        sn = W.Senses(env); pi = W.LowNet(sn.low().shape[1]).to(env.dev); pi.load_state_dict(torch.load(W.HERE / "s5c_student_low.pt")); pi.eval(); cs = Recover(env, sn, lambda q, pi=pi: pi(q).clamp(-1, 1)); sn.cue_err_fn = lambda: (torch.rand(n, 3, device=env.dev, generator=env.g) * 2 - 1) * 0.003; act = cs
    else: act = lambda: expert_action(env)
    env.reset(torch.ones(n, dtype=torch.bool, device=env.dev)); env.evaluating = True
    o = {k: torch.zeros(n, device=env.dev) for k in ("success", "sealed", "timeout", "dropped", "crushed", "t_seal", "t_rel", "t", "slot", "ep_vmax", "ep_taumax", "x_max")}; tgt, first = env.target.clone(), torch.zeros(n, dtype=torch.bool, device=env.dev); size = env.size[env.ar, tgt].cpu().numpy(); jq = []; sync(); t0 = time.time()
    with torch.no_grad():
        for i in range(MAX):
            a = act(); jq.append(env.jq[:64].cpu().numpy().copy()); _, done, info = env.step(a); new = done & ~first
            for k in o: o[k][new] = info[k][new].float()
            first |= done
            if bool(first.all()): break
    sync(); dt = time.time() - t0; r = {k: v.cpu().numpy() for k, v in o.items()}; r.update(target=tgt.cpu().numpy(), size=size, jq=np.array(jq), seconds=dt, decisions=i + 1); d |= {f"{pol}/{k}": v for k, v in r.items()}
    ok = (r["success"] > .5) & (r["slot"] == r["target"]); print(f"{which:6s} {pol:8s} placed {ok.mean():.4f} of {n}  sealed {(r['sealed'] > .5).mean():.4f}  time {r['t'][ok].mean() / 10 if ok.any() else float('nan'):.2f} s  crushed {int(r['crushed'].sum())}  over 44 deg/s {int((np.degrees(r['ep_vmax']) > 44).sum())}  max torque {r['ep_taumax'].max():.1f}   {dt:.1f} s for {i + 1} decisions = {n * (i + 1) / dt:.0f} decisions/s = {50 * n * (i + 1) / dt / 1000:.0f}k physics steps/s", flush=True)
np.savez_compressed(out, **d)
