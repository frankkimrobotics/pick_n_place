"""Twin scene + ZED 2i and mast in Newton 1.9: render the ZED view with the batched camera sensor and an overview.

Run:  $PY zed_scene.py [--worlds 4]
Out:  zed_view.png (world 0, HD720), zed_views_batched.png (all worlds, small), zed_overview.png
"""

import argparse
import sys
from pathlib import Path

import imageio
import numpy as np
import pyglet

pyglet.options["headless"] = True

import warp as wp  # noqa: E402

import newton  # noqa: E402
from newton.sensors import SensorCamera  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from mycobot_common import make_colliders_visible, REPO, ZED_FOVY, ZED_POS, ZED_RES, cam_rotation, full_scene_xml  # noqa: E402

sys.path.insert(0, str(REPO))
from realsim.config import make_cfg  # noqa: E402


def unpack(color):
    """packed uint32 RGBA (view, H, W) -> uint8 (view, H, W, 3)"""
    a = color.numpy()
    return np.stack([(a >> s) & 0xFF for s in (0, 8, 16)], axis=-1).astype(np.uint8)


def build(worlds):
    one = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(one)
    one.add_mjcf(full_scene_xml(make_cfg("real")), enable_self_collisions=True, collapse_fixed_joints=False)
    make_colliders_visible(one)
    b = newton.ModelBuilder()
    b.replicate(one, worlds, spacing=(0.0, 0.0, 0.0))
    return b.finalize()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=4)
    a = ap.parse_args()

    model = build(a.worlds)
    state = model.state()
    q = model.joint_q.numpy().reshape(a.worlds, -1)
    q[:, :6] = [0.0, 0.45, 1.35, -0.23, -1.57, 0.0]  # hover over the table
    for w in range(a.worlds):  # shift the box per world to show the views are per-world
        q[w, 6] += 0.04 * w
        q[w, 7] += 0.05 * (w % 2)
    model.joint_q.assign(q.reshape(-1))
    newton.eval_fk(model, model.joint_q, model.joint_qd, state)
    print("cameras in the model:", [lab.split("/")[-1] for lab in model.camera_label][:6], "worlds:", model.world_count)

    # --- ZED view, full resolution, world 0 + small batched views of every world
    for tag, (W, H) in (("full", ZED_RES), ("batched", (160, 90))):
        cam = SensorCamera(model, cameras="*zed", width=W, height=H)
        cam.create_default_light()
        model.bvh_refit_shapes(state)
        color = cam.allocate_image_color(cam.view_count, W, H)
        cam.update(state, color_image=color)
        img = unpack(color)
        print(f"{tag}: views {cam.view_count} x {H}x{W}, mean {img.mean():.1f}, std {img.std():.1f}")
        if tag == "full":
            imageio.imwrite(HERE / "zed_view.png", img[0])
            Xc = wp.transform(*cam.compute_view_transforms(state).numpy()[0])
            print("sensor camera position world 0:", np.round(np.array(Xc.p), 4), "expected", ZED_POS)
            fwd = np.array(wp.quat_rotate(Xc.q, wp.vec3(0, 0, -1)))
            print("sensor view direction:", np.round(fwd, 3), "expected", np.round(-cam_rotation()[:, 2], 3), "fovy", ZED_FOVY)
        else:
            imageio.imwrite(HERE / "zed_views_batched.png", np.concatenate(list(img), axis=1))

    # --- overview with mast and camera housing
    viewer = newton.viewer.ViewerGL(width=1280, height=720, headless=True)
    viewer.set_model(model)
    viewer.show_collision = True
    viewer.show_static = True
    viewer.set_visible_worlds([0])
    viewer.set_camera(wp.vec3(1.55, -1.35, 1.05), pitch=-20.0, yaw=128.0)
    for _ in range(2):
        viewer.begin_frame(0.0)
        viewer.log_state(state)
        viewer.end_frame()
    imageio.imwrite(HERE / "zed_overview.png", viewer.get_frame().numpy())
    print("wrote zed_view.png zed_views_batched.png zed_overview.png")
