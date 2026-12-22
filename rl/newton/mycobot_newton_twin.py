"""MyCobot Pro 630 in Newton 1.9 under the pick_n_place twin constraints.

Scene   : rl/scenes/box_med.xml (the twin scene, real link inertias) with the table enlarged to a
          floor slab and a back wall at x = WALL_X.
Limits  : realsim.config REAL (drive velocity clip, accel limit, dead-time, following-error clamp,
          PD gains, torque clip, gravity comp, fitted armature / damping / friction) and
          realsim.safety.SafetyFilter (joint speed, joint limits, clearance to table / bin / back wall).
Outputs : mycobot_newton_twin.mp4, mycobot_newton_twin.npz, mycobot_newton_twin.png

Run:  $PY mycobot_newton_twin.py
"""

import argparse
import re
import sys
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import pyglet

pyglet.options["headless"] = True  # EGL offscreen

import mujoco  # noqa: E402
import warp as wp  # noqa: E402

import newton  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from realsim.config import make_cfg  # noqa: E402
from realsim.safety import SafetyFilter  # noqa: E402

HERE = Path(__file__).parent
NJ = 6
WALL_X = -0.20  # back wall plane [m]
WALL_MARGIN = 0.05  # clearance the filter keeps to the wall (real_rollout_zed --safe_wall default)
V_SAFE = np.radians(30.0)  # joint speed limit of the safety filter (repo default --safe_vlim)
A_SAFE = 0.0  # filter accel limit off (repo default); with it on, the held arm could not leave the wall again
MARGIN = 0.010  # arm-to-table/bin clearance kept by the filter (real_rollout_zed --safe_margin)
V_PLAN = np.radians(27.0)  # peak speed the reference is timed for
TABLE = dict(pos=(0.375, 0.0, -0.01), size=(0.575, 0.60, 0.01))  # x -0.20..0.95, y +-0.60, top z = 0

HOME = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
WAYPOINTS = [  # (label, hold [s], q [rad])
    ("home", 0.5, HOME),
    ("hover table", 0.4, [0.0, 0.45, 1.35, -0.23, -1.57, 0.0]),
    ("low left", 0.4, [0.25, 0.70, 1.30, -0.43, -1.57, 0.25]),
    ("low right", 0.4, [-0.30, 0.70, 1.30, -0.43, -1.57, -0.30]),
    ("lift", 0.3, [0.0, 0.30, 1.30, -0.03, -1.57, 0.0]),
    ("over bin", 0.5, [1.25, 0.20, 1.20, 0.17, -1.57, 1.25]),
    ("retract", 0.3, [0.0, 0.0, 0.60, 0.0, -1.57, 0.0]),
    ("lean into wall", 1.5, [0.0, -0.90, -0.50, 0.0, -1.57, 0.0]),  # would cross the wall: filter must stop it
    ("home", 1.0, HOME),
]


class Plan:
    """Min-jerk moves through WAYPOINTS, each one re-anchored at the command the filter actually reached."""

    def __init__(self):
        self.i, self.t0, self.T = 0, 0.0, 0.0
        self.a = self.b = np.array(WAYPOINTS[0][2], float)
        self.done = False

    def target(self, t, q_cmd):
        if t >= self.t0 + self.T + WAYPOINTS[self.i][1]:
            if self.i + 1 == len(WAYPOINTS):
                self.done = True
            else:
                self.i += 1
                self.a, self.b, self.t0 = np.array(q_cmd, float), np.array(WAYPOINTS[self.i][2], float), t
                self.T = max(0.8, 1.875 * np.abs(self.b - self.a).max() / V_PLAN)  # peak speed = 1.875 * dq / T
                print(f"t={t:6.2f}s  -> {WAYPOINTS[self.i][0]}  ({self.T:.1f} s)", flush=True)
        s = 1.0 if self.T == 0 else min(1.0, (t - self.t0) / self.T)
        return self.a + (10 * s**3 - 15 * s**4 + 6 * s**5) * (self.b - self.a)


def scene_xml(cfg, wall_geom):
    xml = (REPO / "rl/scenes/box_med.xml").read_text()
    xml = re.sub(r'meshdir="[^"]*"', f'meshdir="{REPO / "rl/scenes/meshes"}"', xml)
    p, s = TABLE["pos"], TABLE["size"]
    table = f'<geom name="table" type="box" pos="{p[0]} {p[1]} {p[2]}" size="{s[0]} {s[1]} {s[2]}" material="table"/>'
    if wall_geom:  # visual + object collider; the arm is kept off it by the safety filter
        table += (f'\n    <geom name="back_wall" type="box" pos="{WALL_X - 0.01} 0 0.45" size="0.01 0.60 0.45" '
                  'rgba="0.85 0.55 0.35 1"/>')
    xml, n = re.subn(r'<geom name="table"[^>]*/>', table, xml)
    assert n == 1
    arm = np.broadcast_to(np.asarray(cfg["armature"], float), NJ)
    for i in range(NJ):  # fitted joint physics of the twin
        xml, n = re.subn(
            rf'(<joint name="joint{i + 1}"[^>]*?)\s+damping="[^"]*"\s+armature="[^"]*"',
            rf'\1 damping="{cfg["damping"][i]}" armature="{arm[i]}" frictionloss="{cfg["frictionloss"][i]}"', xml)
        assert n == 1
    return xml


def clearances(filt, q):
    """(distance of the arm to the wall plane, distance to table / bin / floor), both raw [m]"""
    m, d = filt.m, filt.d
    d.qpos[:NJ] = q
    mujoco.mj_kinematics(m, d)
    ft = np.zeros(6)
    static = min(mujoco.mj_geomDistance(m, d, ga, gw, 0.30, ft) for ga in filt.arm for gw in filt.world)
    corn = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    wall = np.inf
    for g in filt.arm:
        R = d.geom_xmat[g].reshape(3, 3)
        xc = (d.geom_xpos[g] + R @ m.geom_aabb[g, :3])[0]
        wall = min(wall, float(xc + ((corn * m.geom_aabb[g, 3:]) @ R[0]).min()) - filt.wall_x)
    return wall, static


def simulate(args):
    cfg = make_cfg("real")
    dt_cmd, dt_phys = cfg["cmd_dt"], 0.002
    sub = round(dt_cmd / dt_phys)

    # --- CPU MuJoCo model: kinematics for the repo's safety filter (wall handled as the plane x = WALL_X)
    mj = mujoco.MjModel.from_xml_string(scene_xml(cfg, wall_geom=False))
    filt = SafetyFilter(mj, wall_x=WALL_X, margin=MARGIN, v_lim=V_SAFE, a_lim=A_SAFE, wall_margin=WALL_MARGIN)

    # --- Newton model: torque-controlled, so the MJCF actuators are dropped
    xml = re.sub(r"<actuator>.*?</actuator>", "", scene_xml(cfg, wall_geom=True), flags=re.S)
    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    builder.add_mjcf(xml, enable_self_collisions=True, collapse_fixed_joints=False)
    names = [lab.split("/")[-1] for lab in builder.joint_label]
    jidx = [names.index(f"joint{i + 1}") for i in range(NJ)]
    dofs = [builder.joint_qd_start[j] for j in jidx]
    coords = [builder.joint_q_start[j] for j in jidx]
    for d in dofs:
        builder.joint_target_ke[d] = 0.0
        builder.joint_target_kd[d] = 0.0
        builder.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
    model = builder.finalize()
    solver = newton.solvers.SolverMuJoCo(model)
    mjm = solver.mj_model
    print("solver dof armature   ", np.round(mjm.dof_armature[:NJ], 3))
    print("solver dof damping    ", np.round(mjm.dof_damping[:NJ], 3))
    print("solver dof frictionloss", np.round(mjm.dof_frictionloss[:NJ], 3))
    print("solver joint range [deg]", np.round(np.degrees(mjm.jnt_range[:NJ]), 0).tolist())
    mj_names = [mjm.joint(i).name for i in range(mjm.njnt)]
    print("solver joints:", mj_names[:8])
    assert all(f"joint{i + 1}" in mj_names[i] for i in range(NJ)) and list(mjm.jnt_dofadr[:NJ]) == list(range(NJ))
    assert np.allclose(mjm.dof_armature[:NJ], np.broadcast_to(cfg["armature"], NJ), atol=1e-4)
    assert np.allclose(mjm.dof_frictionloss[:NJ], cfg["frictionloss"], atol=1e-4)

    s0, s1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)
    joint_f = control.joint_f.numpy()

    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
    viewer.set_model(model)
    viewer.show_collision = True
    viewer.show_static = True
    viewer.set_camera(wp.vec3(1.15, -1.55, 0.95), pitch=-18.0, yaw=124.0)
    writer = imageio.get_writer(str(HERE / "mycobot_newton_twin.mp4"), fps=50, codec="libx264", quality=8,
                                macro_block_size=1)

    kp, kd = np.asarray(cfg["kp"], float), np.asarray(cfg["kd"], float)
    q_cmd = np.array(HOME, float)
    q_drive, v_drive = q_cmd.copy(), np.zeros(NJ)
    v_buf = deque([np.zeros(NJ)] * max(1, round(cfg["dead"] / dt_phys)), maxlen=max(1, round(cfg["dead"] / dt_phys)))
    q_prev = q_cmd.copy()
    da = cfg["amax"] * dt_phys
    log = {k: [] for k in ("t", "q_tgt", "q_cmd", "q", "qd", "v_cmd", "v_drive", "tau", "tau_peak", "clr", "tip", "alpha", "clr_wall", "clr_static")}
    stats = dict(vsat=0, tausat=0, ferror=0)
    why = {}

    plan, k = Plan(), -1
    while True:
        k += 1
        t = k * dt_cmd
        q_tgt = plan.target(t, q_cmd)
        if plan.done:
            break
        q_new, info = filt(q_cmd, q_tgt, dt_cmd)  # joint speed, joint limits, table / bin / back wall
        v_ref = (q_new - q_cmd) / dt_cmd
        q_cmd = q_new
        if info["why"]:
            why[info["why"]] = why.get(info["why"], 0) + 1

        q_fb = s0.joint_q.numpy()[coords].astype(float)
        qd_fb = (q_fb - q_prev) / dt_cmd  # robot_hal differentiates the position feedback
        q_prev = q_fb
        v_cmd = cfg["vff"] * v_ref - cfg["k0"] * (q_fb - q_cmd) - cfg["k1"] * (qd_fb - v_ref)  # Pi stream law
        stats["vsat"] += int(np.any(np.abs(v_cmd) >= 0.98 * cfg["vmax"]))
        v_cmd = np.clip(v_cmd, -cfg["vmax"], cfg["vmax"]) * cfg["vgain"]
        v_cmd = np.where((np.abs(v_drive) < 0.5 * cfg["breakaway"]) & (np.abs(v_cmd) < cfg["breakaway"]), 0.0, v_cmd)

        tau_peak = np.zeros(NJ)
        for _ in range(sub):
            v_buf.append(v_cmd)
            v_drive = v_drive + np.clip(v_buf[0] - v_drive, -da, da)  # dead-time, accel limit
            q_drive = q_drive + v_drive * dt_phys
            qj = s0.joint_q.numpy()[coords].astype(float)
            qdj = s0.joint_qd.numpy()[dofs].astype(float)
            lead = q_drive - qj
            over = np.abs(lead) > cfg["ferror"]
            if over.any():  # following-error clamp
                stats["ferror"] += 1
                q_drive = np.where(over, qj + np.clip(lead, -cfg["ferror"], cfg["ferror"]), q_drive)
                v_drive = np.where(over & (np.sign(v_drive) == np.sign(lead)), 0.0, v_drive)
            tau = kp * (q_drive - qj) - kd * (qdj - v_drive)
            if cfg["gravity_comp"]:
                tau = tau + solver.mjw_data.qfrc_bias.numpy()[0, :NJ]
            stats["tausat"] += int(np.any(np.abs(tau) > cfg["tau_max"]))
            tau = np.clip(tau, -cfg["tau_max"], cfg["tau_max"])
            tau_peak = np.maximum(tau_peak, np.abs(tau))
            joint_f[dofs] = tau
            control.joint_f.assign(joint_f)
            s0.clear_forces()
            solver.step(s0, s1, control, None, dt_phys)
            s0, s1 = s1, s0

        q_now = s0.joint_q.numpy()[coords].astype(float)
        clr, tip = filt.clearance(q_now)  # measured clearance of the simulated arm
        c_wall, c_static = clearances(filt, q_now)
        for key, val in zip(log, (t + dt_cmd, q_tgt, q_cmd, q_now, s0.joint_qd.numpy()[dofs].astype(float), v_cmd,
                                  v_drive, tau, tau_peak, clr, tip, info["alpha"], c_wall, c_static)):
            log[key].append(np.array(val, float))
        if k % 2 == 1:
            viewer.begin_frame(t)
            viewer.log_state(s0)
            viewer.end_frame()
            writer.append_data(viewer.get_frame().numpy())
        if k % 500 == 0:
            print(f"t={t:5.2f}s  clr={clr:.3f} m  why={info['why'] or '-'}", flush=True)
    writer.close()

    out = {k: np.array(v) for k, v in log.items()}
    out["limits"] = np.array([cfg["vmax"], cfg["tau_max"], V_SAFE, WALL_MARGIN, WALL_X, MARGIN])
    np.savez(HERE / "mycobot_newton_twin.npz", **out)
    print("filter events:", why, " counters:", filt.n)
    print("drive stats  :", stats)
    return out


def summarize(d):
    deg = np.degrees
    vmax, tau_max, _, wall_margin, wall_x, margin = d["limits"]
    print("\nper joint            ", "   ".join(f"J{i + 1:d}" for i in range(NJ)))
    print("peak |speed| [deg/s] ", np.round(deg(np.abs(d["qd"]).max(0)), 1), f" (drive clip {deg(vmax):.0f})")
    print("peak |torque| [N m]  ", np.round(d["tau_peak"].max(0), 1), f" (clip {tau_max:.0f})")
    print("rms track err [deg]  ", np.round(deg(np.sqrt(((d["q"] - d["q_cmd"]) ** 2).mean(0))), 3))
    print("max track err [deg]  ", np.round(deg(np.abs(d["q"] - d["q_cmd"]).max(0)), 3))
    print(f"min distance arm to back wall: {d['clr_wall'].min() * 1000:.1f} mm (filter keeps {wall_margin * 1000:.0f}); "
          f"to table/bin/floor: {d['clr_static'].min() * 1000:.1f} mm (filter keeps {margin * 1000:.0f})")
    blocked = d["alpha"] < 1.0
    print(f"filter slowed/blocked the reference on {blocked.sum()} of {len(blocked)} ticks"
          + (f", t = {d['t'][blocked].min():.2f}..{d['t'][blocked].max():.2f} s" if blocked.any() else ""))
    print(f"reference left unreached at the wall waypoint: max |q_tgt - q_cmd| = "
          f"{deg(np.abs(d['q_tgt'] - d['q_cmd']).max()):.1f} deg")


def plot(d):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # categorical slots 1-6, fixed order
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    t = d["t"]
    vmax, tau_max, v_safe, wall_margin, wall_x, margin = d["limits"]
    deg = np.degrees
    blocked = d["alpha"] < 1.0
    edges = np.flatnonzero(np.diff(np.r_[0, blocked.astype(int), 0]))
    spans = [(t[a], t[min(b, len(t) - 1)]) for a, b in zip(edges[::2], edges[1::2])]
    spans = [list(sp) for sp in spans]
    merged = []
    for sp in spans:  # merge gaps shorter than 0.2 s
        if merged and sp[0] - merged[-1][1] < 0.2:
            merged[-1][1] = sp[1]
        else:
            merged.append(sp)
    spans = merged
    fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=True, gridspec_kw=dict(hspace=0.32))

    def base(ax, title, ylabel):
        ax.set_title(title, loc="left", fontsize=11, color=INK, pad=6)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        for a0, a1 in spans:
            ax.axvspan(a0, a1, color="#ececec", lw=0)

    def limit(ax, y, text, va="bottom"):
        ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(t[-1], y, text, ha="right", va=va, fontsize=8.5, color=INK2)

    ax = axes[0]
    base(ax, "Joint position: measured (solid) vs requested path (dotted)", "deg")
    for i in range(NJ):
        ax.plot(t, deg(d["q_tgt"][:, i]), color=C[i], lw=1.2, ls=(0, (1, 2)))
        ax.plot(t, deg(d["q"][:, i]), color=C[i], lw=2, label=f"J{i + 1}")
    ax.legend(ncol=6, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.13), handlelength=1.4, columnspacing=1.6)
    if spans:
        a0, a1 = max(spans, key=lambda sp: sp[1] - sp[0])
        ax.text(0.5 * (a0 + a1), ax.get_ylim()[1], "grey: safety filter\nslows or holds the command",
                ha="center", va="top", fontsize=8.5, color=INK2)

    ax = axes[1]
    base(ax, "Joint speed", "deg/s")
    for i in range(NJ):
        ax.plot(t, deg(d["qd"][:, i]), color=C[i], lw=1.6)
    limit(ax, deg(vmax), f"drive clip +{deg(vmax):.0f}")
    limit(ax, -deg(vmax), f"drive clip −{deg(vmax):.0f}", va="top")
    ax.axhline(deg(v_safe), color=INK2, lw=0.8, ls=(0, (1, 3)))
    ax.axhline(-deg(v_safe), color=INK2, lw=0.8, ls=(0, (1, 3)))
    ax.text(t[0], deg(v_safe), f" filter speed limit ±{deg(v_safe):.0f}", ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.set_ylim(-deg(vmax) * 1.25, deg(vmax) * 1.25)

    ax = axes[2]
    base(ax, "Joint torque, peak per 10 ms tick (PD + gravity compensation, after the clip)", "N m")
    for i in range(NJ):
        ax.plot(t, np.sign(d["tau"][:, i]) * d["tau_peak"][:, i], color=C[i], lw=1.6)
    limit(ax, tau_max, f"clip +{tau_max:.0f}")
    limit(ax, -tau_max, f"clip −{tau_max:.0f}", va="top")
    ax.set_ylim(-tau_max * 1.2, tau_max * 1.2)

    ax = axes[3]
    base(ax, "Tracking error: measured minus filtered command", "deg")
    for i in range(NJ):
        ax.plot(t, deg(d["q"][:, i] - d["q_cmd"][:, i]), color=C[i], lw=1.6)

    ax = axes[4]
    base(ax, f"Distance of the simulated arm to the back wall (x = {wall_x:.2f} m) and to table / bin / floor", "mm")
    ax.plot(t, 1000 * d["clr_wall"], color=C[0], lw=2, label="to back wall")
    ax.plot(t, 1000 * d["clr_static"], color=C[1], lw=2, label="to table / bin / floor")
    ax.legend(frameon=False, loc="lower left", ncol=2, bbox_to_anchor=(0, 0.12))
    limit(ax, 1000 * wall_margin, f"wall margin {1000 * wall_margin:.0f} mm")
    limit(ax, 1000 * margin, f"table / bin margin {1000 * margin:.0f} mm")
    ax.set_ylim(0, None)
    ax.set_xlabel("time [s]")
    ax.set_xlim(t[0], t[-1])

    fig.suptitle("MyCobot Pro 630 in Newton 1.9 under the twin limits", x=0.125, ha="left", fontsize=14, y=0.955)
    fig.savefig(HERE / "mycobot_newton_twin.png", dpi=130, bbox_inches="tight", facecolor="white")
    print("wrote", HERE / "mycobot_newton_twin.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    data = dict(np.load(HERE / "mycobot_newton_twin.npz")) if a.plot_only else simulate(a)
    summarize(data)
    plot(data)
