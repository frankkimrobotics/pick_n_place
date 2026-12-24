"""Closed loop: contact stop alone vs contact stop + wrist camera, same scenes. Sideways cue error 0/10/20/30 mm (one level per world,
random direction), height error uniform +-20 mm, everything else randomised as in training.
usage: wrist_servo_eval.py N SEED[,SEED..] MODE[,MODE..]     MODE = stop | servo | swap (images of another world: must fall back)"""
import json, math, sys, time
from pathlib import Path
import torch
from clutter_env import CAM_WRIST, ClutterEnv, evaluate
import wrist_servo as W
torch.cuda.set_per_process_memory_fraction(0.4)
torch.backends.cudnn.benchmark = True
N, seeds, modes = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")], sys.argv[3].split(",")
env = ClutterEnv(N, seed=seeds[0], cameras=dict(wrist=CAM_WRIST)); dev = env.dev
net = W.ServoNet().to(dev).to(memory_format=torch.channels_last)
net.load_state_dict(torch.load(W.HERE / "wrist_servo_div.pt")); net.eval()
LEV = torch.tensor([0.0, 0.010, 0.020, 0.030], device=dev)
lv = torch.arange(N, device=dev) % 4
pool = {}
with torch.no_grad():
    for mode in modes:
        for seed in seeds:
            env.g.manual_seed(seed); torch.manual_seed(seed); env.reset_stats()
            sn, cs, ws, act = W.make(env, net, "off" if mode == "stop" else "net")
            g = torch.Generator(device=dev).manual_seed(seed)
            th, z = torch.rand(N, generator=g, device=dev) * 2 * math.pi, (torch.rand(N, generator=g, device=dev) * 2 - 1) * 0.020
            err = torch.stack([LEV[lv] * th.cos(), LEV[lv] * th.sin(), z], 1)
            sn.cue_err_fn = lambda: err
            if mode == "swap":
                f0 = net.forward
                ws.net = lambda i, p, l: f0(i.roll(1, 0), p, l)
            ws.log = []
            first, ok, xy, zz, crushed = [torch.zeros(N, dtype=t, device=dev) for t in (torch.bool, torch.bool, torch.float, torch.float, torch.bool)]
            tgt0 = {}
            step0 = env.step
            def step(a):  # book-keeping on the first episode of every world
                e_ = sn.cue - env.o_top
                live = ~first & ~env.ever
                xy[live], zz[live] = e_[live, :2].norm(dim=1), e_[live, 2]
                tg = env.target.clone()
                r, done, info = step0(a)
                new = done & ~first
                ok[new] = info["success"][new] & (info["slot"][new] == tg[new]); crushed[new] = info["crushed"][new]
                first.logical_or_(done)
                ws.skip = first.clone()
                return r, done, info
            env.step = step
            t = time.time(); env.evaluating = True
            res = evaluate(env, act); env.step = step0
            pool.setdefault(mode, []).append((ok, xy, zz, crushed, torch.cat(ws.log) if ws.log else None, res, env.stats))
            print(mode, seed, json.dumps({k: res.get(k) for k in ("success", "sealed", "timeout", "dropped", "crushed", "time_s", "constraints")}), f"{time.time() - t:.0f} s", flush=True)
        P = pool[mode]; c = lambda j: torch.cat([p[j] for p in P]); L = lv.repeat(len(P))
        for k in range(4):
            m = L == k
            d = dict(mode=mode, sideways_mm=int(LEV[k] * 1000 + .5), n=int(m.sum()), placed_target=round(c(0)[m].float().mean().item(), 3), crushed=round(c(3)[m].float().mean().item(), 3),
                     cue_xy_at_press_mm=[round(1e3 * c(1)[m].quantile(q).item(), 1) for q in (0.5, 0.95)], under_5mm=round((c(1)[m] < 0.005).float().mean().item(), 3))
            print(json.dumps(d), flush=True); open(W.HERE / "wrist_servo_eval.jsonl", "a").write(json.dumps(dict(d, seeds=seeds)) + "\n")
        print(mode, "ALL", round(c(0).float().mean().item(), 3), "min static mm", round(1e3 * min(p[6]["min_static"] for p in P), 1), flush=True)
        if P[0][4] is not None:
            G = torch.cat([p[4] for p in P])
            for lo, hi in ((.10, .30), (.05, .10), (.02, .05), (-.02, .02)):
                m = (G[:, 0] >= lo) & (G[:, 0] < hi)
                if m.any(): print("  image estimate at height", lo, hi, "xy err median / p95 mm", [round(1e3 * G[m, 1:3].norm(dim=1).quantile(q).item(), 1) for q in (.5, .95)], flush=True)
