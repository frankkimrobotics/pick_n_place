"""Where do the policies fail? Per-episode record of every randomised parameter and scene descriptor next to the outcome,
then the placed rate per quintile (or category) of each factor, ranked by how much it moves the result.

    $PY failure_analysis.py --policy teacher|low|image [--episodes 8192]
Out: failure_<policy>.npz (raw per-episode table), failure_<policy>.json (ranked factors)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from clutter_env import CAM_WRIST, CAM_ZED, EP_LEN, TYPE_NAMES, ClutterEnv
from distill_clutter_student import ClutterStudent, LowNet, Senses
from policies import Teacher

HERE = Path(__file__).parent


def features(e):
    """one row per world, read right after the reset"""
    ar, t = e.ar, e.target
    g = lambda x: x[ar, t]
    f = {k: v.clone() for k, v in e.p.items()}
    pos = e.obj_p[ar, t]
    d = (e.obj_p[:, :, :2] - pos[:, None, :2]).norm(dim=2)
    d[~e.present] = 9.0
    d[ar, t] = 9.0
    f.update(
        target_type=t.float(), target_lying=g(e.lying).float(), target_mass=g(e.mass) if hasattr(e, "mass") else torch.zeros(e.n, device=e.dev),
        target_size_max=e.o_size.max(1).values, target_height=e.o_top[:, 2],
        target_radius_from_base=pos[:, :2].norm(dim=1), target_x=pos[:, 0], target_abs_y=pos[:, 1].abs(),
        n_objects=e.present.sum(1).float(), nearest_neighbour=d.min(1).values,
        bin_x=e.bin_xy[:, 0], bin_same_side_as_target=((e.bin_xy[:, 1] * pos[:, 1]) > 0).float(),
        target_to_bin=(e.bin_xy - pos[:, :2]).norm(dim=1),
        perception_offset_xy=e.perc_bias[:, :2].norm(dim=1), perception_offset_z=e.perc_bias[:, 2],
        encoder_bias=e.enc_bias.abs().max(1).values, pick_normal_tilt=torch.rad2deg(torch.acos(e.o_n[:, 2].clamp(-1, 1))))
    if e.cams:
        f.update(wrist_cam_shift=e.cam_jit["wrist"][:, :3].norm(dim=1), wrist_cam_rot=e.cam_jit["wrist"][:, 3:].norm(dim=1))
    return f


def rank(F, ok, min_n=40):
    """placed rate per quintile / category of each factor; z = (worst bin - rest) in standard errors"""
    out = []
    for k, x in F.items():
        u = np.unique(x)
        if len(u) <= 8:
            bins = [(str(TYPE_NAMES[int(v)]) if k == "target_type" else f"{v:.3g}", x == v) for v in u]
        else:
            q = np.quantile(x, [0, 0.2, 0.4, 0.6, 0.8, 1.0])
            bins = [(f"{q[i]:.3g}..{q[i + 1]:.3g}", (x >= q[i]) & ((x < q[i + 1]) if i < 4 else (x <= q[i + 1]))) for i in range(5)]
        rows = [(name, int(m.sum()), float(ok[m].mean())) for name, m in bins if m.sum() >= min_n]
        if len(rows) < 2:
            continue
        worst = min(rows, key=lambda r: r[2])
        m = next(mm for name, mm in bins if name == worst[0])
        p0, n0, p1, n1 = ok[m].mean(), m.sum(), ok[~m].mean(), (~m).sum()
        p = ok.mean()
        z = (p1 - p0) / np.sqrt(max(p * (1 - p), 1e-9) * (1 / n0 + 1 / n1))
        out.append(dict(factor=k, spread=round(max(r[2] for r in rows) - worst[2], 3), z=round(float(z), 1), worst_bin=worst[0],
                        worst_placed=round(worst[2], 3), rest_placed=round(float(p1), 3), bins=[(a, b, round(c, 3)) for a, b, c in rows]))
    return sorted(out, key=lambda r: -r["z"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("teacher", "low", "image"), required=True)
    ap.add_argument("--episodes", type=int, default=0)
    ap.add_argument("--tag", default="clutter_student")
    ap.add_argument("--teacher", default="clutter_teacher_v2_cartesian_carry.pt")
    a = ap.parse_args()
    img = a.policy == "image"
    torch.cuda.set_per_process_memory_fraction(0.4)
    n = 256 if img else 2048
    rounds = max(1, (a.episodes or (1024 if img else 8192)) // n)
    env = ClutterEnv(n, seed=31, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED) if img else None)
    dev = env.dev
    sens = Senses(env)
    if a.policy == "teacher":
        net = Teacher(obs_dim=env.obs_priv().shape[1], hidden=(512, 256, 128)).to(dev)
        net.load_state_dict(torch.load(HERE / a.teacher))
        act = lambda e: net.mean(e.obs_priv())
    elif a.policy == "low":
        net = LowNet(sens.low().shape[1]).to(dev)
        net.load_state_dict(torch.load(HERE / f"{a.tag}_low.pt"))
        act = lambda e: net(sens.low()).clamp(-1, 1)
    else:
        net = ClutterStudent(sens.low().shape[1]).to(dev)
        net.load_state_dict(torch.load(HERE / f"{a.tag}.pt"))

        def act(e):
            low = sens.low()
            return net(*sens.images(), low).clamp(-1, 1)
    net.eval()
    F, O = [], []
    with torch.no_grad():
        for r in range(rounds):
            env.reset(torch.ones(n, dtype=torch.bool, device=dev))
            sens.zed_prev = None
            if img:
                env.resample_lights()
            F.append({k: v.cpu().numpy() for k, v in features(env).items()})
            first = torch.zeros(n, dtype=torch.bool, device=dev)
            o = {k: torch.zeros(n, device=dev) for k in ("success", "sealed", "timeout", "dropped", "crushed", "t", "vmax", "x_max")}
            for i in range(EP_LEN + 1):
                _, done, info = env.step(act(env))
                new = done & ~first
                for k in ("success", "sealed", "timeout", "dropped", "crushed", "t", "x_max"):
                    o[k][new] = info[k][new].float()
                o["vmax"][new] = torch.rad2deg(info["ep_vmax"][new])
                first |= done
                if bool(first.all()):
                    break
            O.append({k: v.cpu().numpy() for k, v in o.items()})
            print(f"round {r + 1}/{rounds}: placed {float(o['success'].mean()):.3f}", flush=True)
    F = {k: np.concatenate([f[k] for f in F]).astype(np.float64) for k in F[0]}
    O = {k: np.concatenate([x[k] for x in O]) for k in O[0]}
    np.savez(HERE / f"failure_{a.policy}_{a.tag}.npz", **{f"f_{k}": v for k, v in F.items()}, **{f"o_{k}": v for k, v in O.items()})
    ok = O["success"] > 0.5
    res = dict(policy=a.policy, episodes=len(ok), placed=round(float(ok.mean()), 4), never_sealed=round(float((O["sealed"] < 0.5).mean()), 4),
               over_44dps=round(float((O["vmax"] > 44).mean()), 4), factors=rank(F, ok),
               factors_never_sealed=rank(F, O["sealed"] > 0.5)[:6], factors_over_44dps=rank(F, O["vmax"] <= 44)[:6])
    json.dump(res, open(HERE / f"failure_{a.policy}_{a.tag}.json", "w"), indent=1)
    print(f"{a.policy}: {len(ok)} episodes, placed {ok.mean():.3f}")
    for r in res["factors"][:10]:
        print(f"  {r['factor']:26s} z {r['z']:5.1f}  worst {r['worst_bin']:>18s}: {r['worst_placed']:.3f} vs rest {r['rest_placed']:.3f} | " + " ".join(f"{c:.2f}" for _, _, c in r["bins"]))
