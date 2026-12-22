"""Shared scene pieces: twin scene (enlarged table, back wall) + ZED 2i camera and its mast.

ZED pose / intrinsics are the repo's calibrated sim camera (pick_n_place dataset_gen_zed.py, policy/rollout_sim_zed.py,
README: ZED 2i HD720 left, fx = fy = 523 px, v_fov 69.1 deg). Mast = realsim/mast.py (1 cm radius pillar under the camera,
from the ground plane z = -0.12 up to the camera).
"""

import re

import numpy as np

from mycobot_newton_twin import REPO, WALL_X, scene_xml  # noqa: F401  (re-exported)

# ---- from the repo -------------------------------------------------------------------------------------------
ZED_POS = np.array([0.6014, -0.0870, 0.6772])
ZED_XYAXES = np.array([0.0723, 0.9968, 0.0349, -0.9062, 0.0510, 0.4197])
ZED_FOVY = 69.1  # deg, vertical
ZED_RES = (1280, 720)  # HD720
MAST_R = 0.010
MAST_Z0 = -0.12
# ---- ASSUMED (not in the repo) ---------------------------------------------------------------------------------
ZED_BODY = (0.175, 0.030, 0.033)  # ZED 2i housing W x H x D [m], visual only, placed behind the left-eye pinhole
ZED_BASELINE = 0.120  # left eye sits half a baseline off the housing centre


def cam_rotation():
    """columns = camera x (right), y (up), z (backward); MuJoCo/OpenGL camera looks along -z"""
    x = ZED_XYAXES[:3] / np.linalg.norm(ZED_XYAXES[:3])
    y = ZED_XYAXES[3:] - x * (x @ ZED_XYAXES[3:])
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def mat2quat_wxyz(R):
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9))
    return q


def add_zed(xml, visible_mast=True):
    """insert the ZED camera, its housing (visual) and the mast (static collider) into the worldbody"""
    R = cam_rotation()
    q = mat2quat_wxyz(R)
    qs = " ".join(f"{v:.6f}" for v in q)
    body_c = ZED_POS + R @ np.array([0.5 * ZED_BASELINE, 0.0, 0.5 * ZED_BODY[2] + 0.025])  # 25 mm behind the pinhole: clear of the +-15 mm extrinsic jitter
    h = 0.5 * (ZED_POS[2] - MAST_Z0)
    alpha = 1.0 if visible_mast else 0.0
    add = f'''
    <camera name="zed" pos="{ZED_POS[0]} {ZED_POS[1]} {ZED_POS[2]}" quat="{qs}" fovy="{ZED_FOVY}"/>
    <geom name="zed_body" type="box" pos="{body_c[0]:.4f} {body_c[1]:.4f} {body_c[2]:.4f}" quat="{qs}"
          size="{ZED_BODY[0] / 2} {ZED_BODY[1] / 2} {ZED_BODY[2] / 2}" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0"/>
    <geom name="zed_mast" type="cylinder" pos="{ZED_POS[0]} {ZED_POS[1]} {MAST_Z0 + h:.4f}" size="{MAST_R} {h:.4f}"
          rgba="0.2 0.2 0.2 {alpha}"/>'''
    xml, n = re.subn(r'(<geom name="floor"[^>]*/>)', lambda m: m.group(1) + add, xml)
    assert n == 1
    return xml


def full_scene_xml(cfg, wall_geom=True, actuators=False):
    xml = add_zed(scene_xml(cfg, wall_geom=wall_geom))
    if not actuators:
        xml = re.sub(r"<actuator>.*?</actuator>", "", xml, flags=re.S)
    return xml


def make_colliders_visible(builder):
    """Camera sensors render only VISIBLE shapes; table, bin, wall and box are collider-only in the MJCF.
    The mast stays out of the renders, as in the repo (it stands under the ZED, and the policy was trained without it)."""
    import newton

    vis = int(newton.ShapeFlags.VISIBLE)
    builder.shape_flags = [f if "zed_mast" in lab else f | vis for f, lab in zip(builder.shape_flags, builder.shape_label)]


# ---- student camera input: PROVISIONAL (the RGB resolution is still open). Single place to change it; the env buffers,
# the distillation script and the student network (spatial-softmax head, resolution-agnostic) all read these.
STUDENT_CAM = dict(width=96, height=54, fovy=ZED_FOVY, crop=None)  # crop = (x0, y0, x1, y1) in pixels of the rendered image, or None


def student_cam_wh():
    return (STUDENT_CAM["width"], STUDENT_CAM["height"])
