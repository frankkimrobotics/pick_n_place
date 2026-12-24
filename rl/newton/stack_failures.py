"""Failure modes and time budget of the complete controller (policy s5c + contact stop + wrist camera), first episode of every world.
usage: stack_failures.py N SEED[,SEED..] MODE[,MODE..]    MODE = servo | recover (servo + recover.py + hold_check.py) | truth (exact target
position until contact: what perfect sight would give)
Sideways cue error uniform in a 30 mm disc, height +-20 mm, everything else randomised as in training. Out: stack_failures_<mode>.npz"""
import sys, time
import numpy as np, torch
import os
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  varied scenes, adds object slots; must come first
from clutter_env import CAM_WRIST, EP_LEN, TYPE_NAMES, ClutterEnv
from failure_analysis import features, rank
import wrist_servo as W
from hold_check import Held, HoldNet
from recover import Recover
torch.cuda.set_per_process_memory_fraction(0.4); torch.backends.cudnn.benchmark = True
N, seeds, modes = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")], sys.argv[3].split(",")
DIV = os.environ.get("CLUTTER_DIVERSE") == "1"; TAG = os.environ.get("TAG", "")
env = (diverse_env.DiverseEnv if DIV else ClutterEnv)(N, seed=seeds[0], cameras=dict(wrist=CAM_WRIST)); dev = env.dev
if os.environ.get("ONLY"): env.only_slot = TYPE_NAMES.index(os.environ["ONLY"])  # e.g. ONLY=bottle
net = W.ServoNet().to(dev).to(memory_format=torch.channels_last); net.load_state_dict(torch.load(W.HERE / os.environ.get("WRIST_NET", "wrist_servo_div.pt"))); net.eval()


def report(R):
    ok = R["success"] > .5; n = len(ok); right = R["slot"] == R["target"]
    sealed = R["sealed"] > .5; cr = R["crushed"] > .5
    mode = np.where(ok & right, "placed", np.where(ok, "wrong object placed", np.where(cr, "crushed", np.where(~sealed & (R["state"] == 0), "no seal: never got over target",
        np.where(~sealed & (R["state"] == 1), "no seal: still creeping", np.where(~sealed & (R["state"] == 3), "no seal: crept past, no contact felt", np.where(~sealed, "no seal: contact felt, no vacuum",
        np.where(R["dropped"] > .5, "dropped after seal", "sealed, ran out of time"))))))))
    good = mode == "placed"
    print(f"  episodes {n}  placed {good.mean():.3f}")
    for m in sorted(set(mode) - {"placed"}, key=lambda m: -(mode == m).sum()):
        k = mode == m; types = {TYPE_NAMES[int(t)]: int((R['target'][k] == t).sum()) for t in np.unique(R["target"][k])}
        print(f"  {m:40s} {k.sum():4d} {k.mean():6.1%}  {types}")
    for t in np.unique(R["target"]):
        k = R["target"] == t; print(f"  {TYPE_NAMES[int(t)]:12s} n {k.sum():4d} placed {good[k].mean():.3f}")
    for ly in (0, 1):
        k = (np.char.startswith(np.array([TYPE_NAMES[int(t)] for t in R["target"]]), "cyl")) & (R["f_target_lying"] == ly)
        if k.any(): print(f"  cylinder {'lying' if ly else 'standing'} n {k.sum()} placed {good[k].mean():.3f}")
    s = good; seg = dict(approach=R["t_creep"], creep=R["t_contact"] - R["t_creep"], contact_to_seal=R["t_seal"] - R["t_contact"], carry=R["t_rel"] - R["t_seal"], settle=R["t"] - R["t_rel"], total=R["t"])
    s = s & (R["t_creep"] > 0) & (R["t_contact"] > 0)
    print("  time of placed picks, s (mean / p90):", {k: (round(float(v[s].mean()) / 10, 2), round(float(np.quantile(v[s], .9)) / 10, 2)) for k, v in seg.items()})
    for r in rank({k[2:]: v for k, v in R.items() if k.startswith("f_")}, good)[:9]:
        print(f"  {r['factor']:24s} z {r['z']:4.1f} worst {r['worst_bin']:>18s} {r['worst_placed']:.2f} vs {r['rest_placed']:.2f}")


with torch.no_grad():
    for mode in modes:
        rows = []
        for seed in seeds:
            t0 = time.time(); env.g.manual_seed(seed); torch.manual_seed(seed); env.reset_stats()
            if mode == "recover":
                hn = HoldNet().to(dev).to(memory_format=torch.channels_last); hn.load_state_dict(torch.load(W.HERE / os.environ.get("HOLD_NET", "hold_check_div.pt"))); hn.eval(); held = Held(env, hn)
                sn, cs, ws, act = W.make(env, net, "net", Recover, held_fn=held)
            else: sn, cs, ws, act = W.make(env, net, "net" if mode == "servo" else "off")
            sn.cue_err_fn = (lambda e_=W.cue_error(env, .030, .020)(): e_)
            env.reset(torch.ones(N, dtype=torch.bool, device=dev)); env.resample_lights(); env.evaluating = True
            F = {f"f_{k}": v.cpu().numpy().astype(float) for k, v in features(env).items()}
            if DIV: L_ = env.look; t_ = env.target; F |= {f"f_{k}": v.cpu().numpy().astype(float) for k, v in dict(stacked=env.stacked[env.ar, t_], exposure=L_["exp"].mean(1), noise=L_["noise"], table_texture=L_["amt"][:, env.s_table[0]].abs().mean(1), target_texture=L_["amt"][env.ar, env.s_obj[t_]].abs().mean(1), light=torch.tensor([sum(q["color"]) / 3 for q in env.light], device=dev)[env.light_group], table_shade=env.m_color[:, env.s_table[0]].mean(1), target_shade=env.m_color[env.ar, env.s_obj[t_]].mean(1)).items()}
            tgt = env.target.clone(); first = torch.zeros(N, dtype=torch.bool, device=dev)
            keys = ("success", "sealed", "timeout", "dropped", "crushed", "t_seal", "t_rel", "t", "x_max", "slot")
            o = {k: torch.zeros(N, device=dev) for k in keys + ("vmax", "tries", "state", "retries", "t_creep", "t_contact", "xy_mm", "z_mm")}
            for i in range(EP_LEN + 1):
                if mode == "truth":  # act() draws the cue at t = 0, so correct it from the next decision on
                    m = (cs.state < 2) & ~env.ever & (env.t > 0); sn.cue[m] = env.o_top[m]
                a = act()
                live = ~first; st = cs.state
                k = live & (st == 1) & (o["t_creep"] == 0); o["t_creep"][k] = env.t[k].float()
                k = live & (st == 2) & (o["t_contact"] == 0); o["t_contact"][k] = env.t[k].float()
                o["state"][live], o["retries"][live] = st[live].float(), cs.retries[live]
                if mode == "recover": o["tries"][live] = cs.n_try[live]
                k = live & ~env.ever; d = sn.cue - env.o_top; o["xy_mm"][k], o["z_mm"][k] = 1e3 * d[k, :2].norm(dim=1), 1e3 * d[k, 2]
                _, done, info = env.step(a)
                new = done & ~first
                for q in keys: o[q][new] = info[q][new].float()
                o["vmax"][new] = torch.rad2deg(info["ep_vmax"][new])
                first |= done; ws.skip = first.clone()
                if bool(first.all()): break
            rows.append({**F, **{k: v.cpu().numpy() for k, v in o.items()}, "target": tgt.cpu().numpy()})
            R = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
            np.savez(W.HERE / f"stack_failures_{mode}{TAG}.npz", **R)
            print(f"{mode} seed {seed}: {time.time() - t0:.0f} s", flush=True); report(R)
            c = env.stats; print("  clearance mm", round(1e3 * c["min_static"], 1), round(1e3 * c["min_wall"], 1), "joint speed over 44 deg/s", round(float((R["vmax"] > 44).mean()), 4), "max", round(float(R["vmax"].max()), 1))
            if mode == "recover": q = torch.cat(held.pub); print("  held check: n", len(q), "held called empty", round(float((q[q[:, 1] > .5, 0] < .5).float().mean()), 4), "empty called held", round(float((q[q[:, 1] < .5, 0] >= .5).float().mean()), 4), "| tries", np.bincount(R["tries"].astype(int)).tolist())
            sys.stdout.flush()
