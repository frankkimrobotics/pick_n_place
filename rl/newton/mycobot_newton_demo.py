"""MyCobot Pro 630 (frankkimrobotics/pick_n_place MJCF) in Newton 1.9: joint-space motion + video.

Run:  $PY mycobot_newton_demo.py [--out mycobot_newton.mp4]
"""

import argparse
import re
from pathlib import Path

import imageio
import pyglet

pyglet.options["headless"] = True  # EGL offscreen; the Xlib path fails on this display
import numpy as np
import warp as wp

import newton

REPO = Path(__file__).resolve().parents[2]
MJCF = REPO / "outputs/mujoco_sim/robot_sim.xml"
MESHES = REPO / "rl/scenes/meshes"  # the MJCF says meshdir="meshes", which only exists here

# joint-space waypoints [rad]: (hold time at arrival [s], q1..q6)
HOME = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
WAYPOINTS = [
    (0.5, HOME),
    (0.4, [0.0, 0.45, 1.35, -0.23, -1.57, 0.0]),  # hover over the table, cup pointing down
    (0.4, [0.25, 0.70, 1.30, -0.43, -1.57, 0.25]),  # lower, left side of the clutter
    (0.4, [-0.30, 0.70, 1.30, -0.43, -1.57, -0.30]),  # sweep to the right side
    (0.3, [0.0, 0.30, 1.30, -0.03, -1.57, 0.0]),  # lift
    (0.5, [1.25, 0.20, 1.20, 0.17, -1.57, 1.25]),  # over the place bin
    (0.6, HOME),
]
MOVE_T = 1.6  # seconds per move


def trajectory(t: float) -> np.ndarray:
    """Minimum-jerk blend between consecutive waypoints."""
    prev = np.array(WAYPOINTS[0][1])
    t -= WAYPOINTS[0][0]
    if t <= 0:
        return prev
    for hold, q in WAYPOINTS[1:]:
        q = np.array(q)
        if t < MOVE_T:
            s = t / MOVE_T
            s = 10 * s**3 - 15 * s**4 + 6 * s**5
            return prev + s * (q - prev)
        t -= MOVE_T
        if t < hold:
            return q
        t -= hold
        prev = q
    return prev


def total_time() -> float:
    return WAYPOINTS[0][0] + sum(MOVE_T + h for h, _ in WAYPOINTS[1:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "mycobot_newton.mp4"))
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=int, default=50)
    args = ap.parse_args()

    xml = MJCF.read_text()
    xml = re.sub(r'meshdir="[^"]*"', f'meshdir="{MESHES}"', xml)

    builder = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
    # self collisions on: the table, bin and objects come from the same file (robot geoms are visual-only)
    builder.add_mjcf(xml, enable_self_collisions=True, collapse_fixed_joints=False)

    # robot dofs = the six hinges named joint1..joint6
    labels = list(builder.joint_label)
    robot_dofs, robot_coords = [], []
    for i in range(1, 7):
        j = next(k for k, lab in enumerate(labels) if lab.split("/")[-1] == f"joint{i}")
        robot_dofs.append(builder.joint_qd_start[j])
        robot_coords.append(builder.joint_q_start[j])
    # stiffer than the file's kp=80 so the arm tracks the trajectory cleanly
    for d in robot_dofs:
        builder.joint_target_ke[d] = 2000.0
        builder.joint_target_kd[d] = 100.0
        builder.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)

    model = builder.finalize()
    print(f"bodies {model.body_count}  joints {model.joint_count}  dofs {model.joint_dof_count}  shapes {model.shape_count}")
    print("robot dofs:", robot_dofs, " device:", model.device)

    # forward-kinematics check of the waypoints (tcp height above the table top at z = 0)
    tcp = next(i for i, lab in enumerate(builder.body_label) if lab.endswith("/tcp"))
    fk = model.state()
    for _, q in WAYPOINTS:
        jq = model.joint_q.numpy()
        jq[robot_coords] = q
        newton.eval_fk(model, wp.array(jq, dtype=float, device=model.device), model.joint_qd, fk)
        print("waypoint", q, "tcp xyz", np.round(fk.body_q.numpy()[tcp][:3], 3))
    obj_bodies = [i for i, lab in enumerate(builder.body_label) if "object" in lab]

    solver = newton.solvers.SolverMuJoCo(model)
    s0, s1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, s0)

    viewer = newton.viewer.ViewerGL(width=args.width, height=args.height, headless=True)
    viewer.set_model(model)
    viewer.show_collision = True  # table, bin and objects are collider-only geoms
    viewer.show_static = True
    viewer.set_camera(wp.vec3(1.35, -1.0, 0.85), pitch=-20.0, yaw=141.0)

    substeps = 10
    frame_dt = 1.0 / args.fps
    sim_dt = frame_dt / substeps
    n_frames = int(round(total_time() * args.fps))
    target = control.joint_target_q.numpy()
    max_err = 0.0

    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=8, macro_block_size=1)
    t = 0.0
    for f in range(n_frames):
        for _ in range(substeps):
            q_ref = trajectory(t)
            target[robot_dofs] = q_ref
            control.joint_target_q.assign(target)
            s0.clear_forces()
            solver.step(s0, s1, control, None, sim_dt)
            s0, s1 = s1, s0
            t += sim_dt
        q_now = s0.joint_q.numpy()[robot_coords]
        max_err = max(max_err, float(np.abs(q_now - trajectory(t)).max()))
        viewer.begin_frame(t)
        viewer.log_state(s0)
        viewer.end_frame()
        writer.append_data(viewer.get_frame().numpy())
        if f % 100 == 0:
            print(f"frame {f}/{n_frames}  t={t:.2f}s")
    writer.close()
    print(f"wrote {args.out}  ({n_frames} frames, {total_time():.1f} s)  max joint tracking error {max_err:.4f} rad")
    print("object heights at the end [m]:", np.round(s0.body_q.numpy()[obj_bodies][:, 2], 3))
    if not np.isfinite(s0.joint_q.numpy()).all():
        raise SystemExit("NaN in final state")


if __name__ == "__main__":
    main()
