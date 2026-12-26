"""Step 1 of the Q-learning plan: why grips are lost, and in which phase a better controller would help (completion gain, arXiv 2611.25320).
usage: phase_gain.py N SEED[,SEED..] SWAP[,SWAP..]     SWAP = none | sight | carry | both | <tag> of a residual_q.py result
  sight   exact target position until contact          carry   the privileged scripted expert drives while an object is on the cup
Same scenes for every SWAP (same seed), so results are compared pick by pick. env: CLUTTER_DIVERSE, ONLY, TAG, WRIST_NET, HOLD_NET
Out: phase_gain<TAG>.npz with a trace of every decision."""
import os, sys, time
import numpy as np, torch
if os.environ.get("CLUTTER_IRREGULAR") == "1": import irregular_env  # noqa: E402
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  must come first
from clutter_env import BREAK_DIST, CAM_WRIST, EP_LEN, TYPE_NAMES, ClutterEnv, expert_action, quat_rot
import wrist_servo as W
from hold_check import Held, HoldNet
from recover import Recover
LIFT = os.environ.get("LIFT_RULE", "0") == "1"
SMOOTH = os.environ.get("SMOOTH", "")  # cap:slew:react of lift_rule.Smooth
RETRY = {k: (int if k in ("max_retry", "n_miss") else float)(v) for k, v in (q.split("=") for q in os.environ.get("RETRY", "").split(",") if q)}  # settings of recover.Recover, e.g. max_retry=5,n_miss=2
if LIFT or SMOOTH: import lift_rule

CH = ("latched", "suction", "valve_cmd", "state", "tries", "gap_mm", "obj_x", "obj_y", "obj_z", "lip_x", "lip_y", "lip_z", "blocked", "qd", "to_bin", "tilt", "held_slot")

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.4); torch.backends.cudnn.benchmark = True
    N, seeds, swaps = int(sys.argv[1]), [int(s) for s in sys.argv[2].split(",")], sys.argv[3].split(",")
    irr = os.environ.get("CLUTTER_IRREGULAR") == "1"; env = (irregular_env.IrregularEnv if irr else diverse_env.DiverseEnv if os.environ.get("CLUTTER_DIVERSE") == "1" else ClutterEnv)(N, seed=seeds[0], cameras=dict(wrist=CAM_WRIST)); dev = env.dev
    if os.environ.get("ONLY"): env.only_slot = TYPE_NAMES.index(os.environ["ONLY"])
    load = lambda net, f: (net.to(dev).to(memory_format=torch.channels_last), net.load_state_dict(torch.load(W.HERE / f)), net.eval())[0]
    net, hn = load(W.ServoNet(), os.environ.get("WRIST_NET", "wrist_servo_v4.pt")), load(HoldNet(), os.environ.get("HOLD_NET", "hold_check_v3.pt"))
    def residual(tag):
        import residual_q as RQ
        k = torch.load(W.HERE / f"{tag}.pt", weights_only=False); m = RQ.Actor(k["n_in"], k["args"]["bound"]).to(dev); m.load_state_dict(k["sd"]); m.eval(); print(f"{tag}: iteration {k['it']}, development {k['dev']}"); return RQ, m
    RES = {s: residual(s) for s in swaps if s not in ("none", "sight", "carry", "both")}
    keys = ("success", "sealed", "timeout", "dropped", "crushed", "t_seal", "t_rel", "t", "slot"); out = {}

    @torch.no_grad()
    def run(seed, swap):
        env.g.manual_seed(seed); torch.manual_seed(seed); env.reset_stats()
        sn, cs, ws, act = W.make(env, net, "net", Recover, held_fn=Held(env, hn), **RETRY); sm = lift_rule.Smooth(cs, *map(float, SMOOTH.split(":"))) if SMOOTH else None; sn.cue_err_fn = env.cue_fn(W.cue_error(env, .030, .020)) if irr else W.cue_error(env, .030, .020)
        env.reset(torch.ones(N, dtype=torch.bool, device=dev)); env.resample_lights(); env.evaluating = True
        o = {k: torch.zeros(N, device=dev) for k in keys + ("vmax",)}; o |= dict(target=env.target.clone(), lying=env.lying[env.ar, env.target].clone(), mass=env.mass[env.ar, env.target].clone(), size=env.size[env.ar, env.target].clone(), bin=env.bin_xy.clone())
        if irr: o |= dict(kind=env.odd("kind").clone(), com_mm=env.odd("com").clone(), pt=env.odd("pt").clone(), cen=env.odd("cen").clone(), parts=env.odd("parts").clone(), seal_l=torch.full((N, 3), float("nan"), device=dev), peeled=torch.zeros(N, device=dev))
        T = torch.full((EP_LEN + 1, N, len(CH)), float("nan"), device=dev); first = torch.zeros(N, dtype=torch.bool, device=dev)
        for i in range(EP_LEN + 1):
            if swap in ("sight", "both"): m = (cs.state < 2) & ~env.ever & (env.t > 0); sn.cue[m] = env.o_top[m]
            a = act()
            if swap in RES: RQ, m = RES[swap]; a = RQ.apply(a, m(RQ.actor_obs(sn, cs, a)) * RQ.gate(cs)[:, None], m)
            if swap in ("carry", "both"): a = torch.where(env.latched[:, None], expert_action(env, perceived=False), a)
            if LIFT: a, _ = lift_rule.lift(cs, a)
            if sm: a = sm(a)
            h = env.held; b = env.bq[env.ar, env.b_obj[h]]; anchor = b[:, :3] + quat_rot(b[:, 3:], env.anchor_l)
            row = [env.latched, env.suction, a[:, 6], cs.state, cs.n_try, 1e3 * (env.lip - anchor).norm(dim=1), *b[:, :3].T, *env.lip.T, env.blocked, torch.rad2deg(env.jqd[:, :6].abs().max(1).values), (b[:, :2] - env.bin_xy).norm(dim=1), quat_rot(b[:, 3:], env.normal_l)[:, 2], h]
            T[i] = torch.where(first[:, None], T[i], torch.stack([r.float() for r in row], 1))
            if irr: was = env.ever.clone()
            _, done, info = env.step(a); new = done & ~first
            if irr:
                s1 = env.ever & ~was & ~first & ~done; o["seal_l"] = torch.where(s1[:, None], env.anchor_l, o["seal_l"]); o["peeled"] = torch.where(~first & ~done & env.peeled, torch.ones_like(o["peeled"]), o["peeled"])
            for q in keys: o[q][new] = info[q][new].float()
            o["vmax"][new] = torch.rad2deg(info["ep_vmax"][new]); first |= done; ws.skip = first.clone()
            if bool(first.all()): break
        o["trace"] = T.transpose(0, 1); return {k: v.cpu().numpy() for k, v in o.items()}

    for swap in swaps:
        t0 = time.time(); R = [run(s, swap) for s in seeds]; R = {k: np.concatenate([r[k] for r in R]) for k in R[0]}; out[swap] = R
        ok = (R["success"] > .5) & (R["slot"] == R["target"]); up = ~R["lying"].astype(bool); c = (R["t_rel"] - R["t_seal"])[ok].mean() / 10
        print(f"{swap:6s} {time.time() - t0:.0f} s  placed {ok.mean():.4f}  upright {ok[up].mean():.3f} (n {up.sum()})  carry {c:.2f} s  total {R['t'][ok].mean() / 10:.2f} s  over 44 deg/s {(R['vmax'] > 44).sum()}  crushed {int(R['crushed'].sum())}")
        if swap != swaps[0]: B = out[swaps[0]]; b = (B["success"] > .5) & (B["slot"] == B["target"]); print(f"       against {swaps[0]}: repaired {(ok & ~b).sum()}, broken {(~ok & b).sum()}")
        # ---- grips lost before the bin
        T = R["trace"]; L = np.nan_to_num(T[:, :, 0]) > .5; lost = L[:, :-1] & ~L[:, 1:] & ~np.isnan(T[:, 1:, 0]); C = {}
        for w, t in zip(*np.where(lost)):
            x, y = T[w, t], T[w, t + 1]
            if x[14] < 0.12: continue  # over the bin: a normal release
            why = "valve closed by controller" if y[2] < 0 or x[2] < 0 else "crushed" if R["crushed"][w] > .5 else "pulled off (gap)"
            where = "near bin wall" if x[14] < 0.25 else "lift" if x[8] - np.nanmin(T[w, :, 8]) < 0.05 else "travel"
            k = (why, where, int(x[3])); C.setdefault(k, [0, 0]); C[k][0] += 1; C[k][1] += int(~ok[w])
        for k, (n, f) in sorted(C.items(), key=lambda q: -q[1][0]): print(f"       grip lost {n:4d}x, pick failed {f:4d}: {k[0]}, {k[1]}, controller state {k[2]}")
        fail = ~ok & (R["sealed"] > .5); held_end = np.array([L[w, max(int(R["t"][w]) - 1, 0)] for w in np.where(fail)[0]]); print(f"       failed after a grip: {fail.sum()}, of these still holding something at the end {int(held_end.sum())}")
        sys.stdout.flush(); np.savez_compressed(W.HERE / f"phase_gain{os.environ.get('TAG', '')}.npz", channels=np.array(CH), **{f"{s}/{k}": v for s, r in out.items() for k, v in r.items()})
