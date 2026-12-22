"""Batched MyCobot Pro 630 suction pick -> place-in-bin env on Newton 1.9 (SolverMuJoCo), twin limits on the GPU.

N worlds of one model (builder.replicate). Everything per step is torch on the GPU, zero-copy on warp arrays.
Timing as in the repo: physics 2 ms, drive/command tick 10 ms, decision 100 ms (50 physics steps).

    $PY batch_env.py --nworld 256 --bench          # throughput
    $PY batch_env.py --nworld 256 --expert         # scripted privileged expert success
"""

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

wp.config.quiet = True
import newton  # noqa: E402

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from mycobot_common import STUDENT_CAM, ZED_FOVY, MAST_R, REPO, WALL_X, ZED_POS, full_scene_xml, make_colliders_visible  # noqa: E402

sys.path.insert(0, str(REPO))
from realsim.config import DR as CFG_DR  # noqa: E402
from realsim.config import make_cfg  # noqa: E402

NJ = 6
DT_PHYS, DT_CMD, DT_DEC = 0.002, 0.010, 0.100
SUB, TICKS = round(DT_CMD / DT_PHYS), round(DT_DEC / DT_CMD)
DQ_MAX = np.radians(2.5)  # per-decision joint delta (repo host executor dq_max) = 25 deg/s
V_FILT = np.radians(30.0)  # safety filter joint speed limit (repo --safe_vlim)
MARGIN, WALL_MARGIN, K_STOP, JL_MARGIN = 0.010, 0.05, 0.06, np.radians(2.0)
# suction (repo rl/env_warp.py constants)
SEAL_DIST, SEAL_TILT_COS, SEAL_VEL, F_MAX = 0.012, np.cos(np.radians(25.0)), 0.08, 20.0
SUC_K, SUC_C, SUC_KW, SUC_CW, BREAK_DIST = 600.0, 9.0, 0.05, 0.002, 0.03  # compliant attachment (ASSUMED gains)
OBJ_HALF = np.array([0.025, 0.025, 0.020])
OBJ_MASS = 0.05
BIN_XY, BIN_HALF, BIN_WALL_H = np.array([0.10, 0.40]), 0.145, 0.30
TABLE_X, TABLE_Y = (0.24, 0.52), (-0.16, 0.16)  # object spawn (repo env_warp)
Q_START = np.array([0.0, 0.45, 1.35, -0.23, -1.57, 0.0])  # hover over the table, cup down
EP_LEN = 150  # decisions (15 s, repo EP_LEN)
Z_CARRY, Z_RELEASE = 0.40, 0.36  # tcp heights: carry over the 0.30 m bin wall, release just above it
OBS_PRIV, OBS_PROP, ACT = 92, 26, 7
HOST_PROC = 0.030  # obs read -> command send inside one decision (realsim.config REAL host_proc)

# ---- domain randomisation: name -> (nominal, lo, hi, source, who sees the effect)
# Resampled per world at every reset when env.dr is True; the nominal column is used when env.dr is False.
DR_TABLE = {
    # drive / joint physics
    "dead":          (0.040, 0.030, 0.065, "realsim/config.py DR", "both"),          # s, command -> motion dead-time
    "vmax_mult":     (1.0, 0.9, 1.1, "realsim/config.py DR", "both"),                # drive velocity clip
    "amax_mult":     (1.0, 0.75, 1.15, "realsim/config.py DR", "both"),              # drive accel limit
    "gain_scale":    (1.0, 0.8, 1.2, "rl/env_warp.py gain_scale", "both"),           # PD kp, kd of the drive position loop
    "armature":      (0.191, 0.15, 0.23, "realsim/config.py DR", "both"),            # kg m^2, all 6 joints
    "damping_mult":  (1.0, 0.8, 1.2, "ASSUMED", "both"),                             # fitted viscous friction x
    "friction_mult": (1.0, 0.7, 1.3, "ASSUMED", "both"),                             # fitted Coulomb friction x
    # object
    "obj_hx":        (0.025, 0.015, 0.035, "dataset_gen_dr.py box", "both"),         # m half extents
    "obj_hy":        (0.025, 0.015, 0.035, "dataset_gen_dr.py box", "both"),
    "obj_hz":        (0.020, 0.012, 0.030, "dataset_gen_dr.py box", "both"),
    "obj_mass_mult": (1.0, 0.6, 1.6, "realsim/scene_dr.py", "both"),
    "obj_fric_mult": (1.0, 0.7, 1.3, "realsim/scene_dr.py", "both"),
    # suction
    "seal_dist_mult": (1.0, 0.8, 1.2, "rl/env_warp.py", "both"),
    "seal_vel_mult":  (1.0, 0.8, 1.2, "rl/env_warp.py", "both"),
    "suc_k_mult":     (1.0, 0.8, 1.2, "ASSUMED", "both"),                            # attachment stiffness
    "fmax_mult":      (1.0, 0.8, 1.2, "ASSUMED", "both"),                            # 20 N holding force
    "onset":          (0.30, 0.21, 0.39, "value realsim/config.py REAL, +-30 % ASSUMED", "both"),   # s vacuum build-up
    "release":        (0.15, 0.105, 0.195, "value realsim/config.py REAL, +-30 % ASSUMED", "both"),  # s residual vacuum
    # sensing / timing
    "infer":         (0.150, 0.110, 0.200, "realsim/config.py DR infer_mean", "both"),  # s obs -> action takes effect
    "zed_lat":       (0.090, 0.060, 0.130, "realsim/config.py DR", "student"),       # s, quantised to whole decisions (see README)
    "prop_age":      (0.0, 0.0, 1.0, "ASSUMED (fb_period 10 ms)", "student"),        # proprio 0 or 1 command tick old
    "enc_noise":     (0.0, 0.0, np.radians(0.04), "ASSUMED (posfb tracks 0.04 deg)", "both"),  # rad, per-read sigma
    # vision (student only)
    "cam_dx": (0.0, -0.015, 0.015, "dataset_gen_dr.py zed jitter", "student"), "cam_dy": (0.0, -0.015, 0.015, "dataset_gen_dr.py zed jitter", "student"),
    "cam_dz": (0.0, -0.015, 0.015, "dataset_gen_dr.py zed jitter", "student"),
    "cam_rx": (0.0, -np.radians(2), np.radians(2), "dataset_gen_dr.py zed jitter", "student"), "cam_ry": (0.0, -np.radians(2), np.radians(2), "dataset_gen_dr.py zed jitter", "student"),
    "cam_rz": (0.0, -np.radians(2), np.radians(2), "dataset_gen_dr.py zed jitter", "student"),
    "zoom":       (1.0, 0.97, 1.03, "ASSUMED; image-space stand-in for FOV", "student"),
    "brightness": (1.0, 0.7, 1.3, "realsim/scene_dr.py light range; image-space stand-in", "student"),
    "contrast":   (1.0, 0.8, 1.2, "ASSUMED", "student"),
    "pix_noise":  (0.0, 0.0, 4.0, "ASSUMED (repo cam_noise default 0)", "student"),  # sigma on the 0-255 scale
}
ENC_BIAS = np.radians(0.1)  # per-joint encoder bias U(+-0.1 deg), ASSUMED
COLOR_MULT = (0.88, 1.12)  # every shape, per channel (realsim/scene_dr.py)
OBJ_COLOR = (0.10, 0.97)  # object colour, uniform per channel (dataset_gen_dr.py)
PRIV_DR = ("dead", "vmax_mult", "amax_mult", "gain_scale", "armature", "damping_mult", "friction_mult", "obj_hx", "obj_hy", "obj_hz",
           "obj_mass_mult", "obj_fric_mult", "seal_dist_mult", "seal_vel_mult", "suc_k_mult", "fmax_mult", "onset", "release", "infer",
           "enc_noise")  # DR parameters the teacher is given (normalised); the student gets none
ARM_BODIES = ("link2", "link3", "link4", "link5", "link6", "camera_mount", "suction_cup")
PTS_PER_BODY = 24


def _rodrigues(axis, ang):
    """axis (3,), ang (N,) -> (N,3,3)"""
    K = torch.zeros(3, 3, device=ang.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    s, c = torch.sin(ang)[:, None, None], torch.cos(ang)[:, None, None]
    return torch.eye(3, device=ang.device) + s * K + (1 - c) * (K @ K)


class Kin:
    """Batched torch FK of the arm + link proxy points, taken from the compiled MuJoCo model."""

    def __init__(self, mj, dev):
        self.dev = dev
        f = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=dev)

        def T(name):
            b = mj.body(name)
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, b.quat)
            return f(R.reshape(3, 3)), f(b.pos)

        R0, p0 = T("base_link")
        R1, p1 = T("base")
        self.R_base, self.p_base = R0 @ R1, p0 + R0 @ p1
        self.links = [T(f"link{i}") for i in range(1, 7)]
        self.axes = [f(mj.joint(f"joint{i}").axis) for i in range(1, 7)]
        self.T_cm, self.T_sc, self.T_tcp = T("camera_mount"), T("suction_cup"), T("tcp")
        self.lo = f(mj.jnt_range[:NJ, 0]) + JL_MARGIN
        self.hi = f(mj.jnt_range[:NJ, 1]) - JL_MARGIN
        # proxy points: farthest-point-sampled mesh vertices in each arm body's frame
        rng = np.random.default_rng(0)
        pts, idx = [], []
        order = {"link2": 1, "link3": 2, "link4": 3, "link5": 4, "link6": 5, "camera_mount": 6, "suction_cup": 7}
        for g in range(mj.ngeom):
            bname = mj.body(mj.geom_bodyid[g]).name
            if bname not in ARM_BODIES or mj.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = mj.geom_dataid[g]
            v = mj.mesh_vert[mj.mesh_vertadr[mid]:mj.mesh_vertadr[mid] + mj.mesh_vertnum[mid]]
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, mj.geom_quat[g])
            v = mj.geom_pos[g] + v @ Rg.reshape(3, 3).T
            sel = [int(rng.integers(len(v)))]
            d = np.linalg.norm(v - v[sel[0]], axis=1)
            for _ in range(PTS_PER_BODY - 1):
                sel.append(int(d.argmax()))
                d = np.minimum(d, np.linalg.norm(v - v[sel[-1]], axis=1))
            pts.append(v[sel])
            idx += [order[bname]] * PTS_PER_BODY
        pts.append(np.zeros((1, 3)))  # the cup tip (tcp origin), with the tip sphere radius handled as margin
        idx.append(8)
        self.pts, self.pidx = f(np.concatenate(pts)), torch.tensor(idx, device=dev)
        # static world
        self.bin_c = f([mj.geom(n).pos for n in ("box_xm", "box_xp", "box_ym", "box_yp")])
        self.bin_h = f([mj.geom(n).size for n in ("box_xm", "box_xp", "box_ym", "box_yp")])
        self.mast_xy, self.mast_top = f(ZED_POS[:2]), float(ZED_POS[2])

    def fk(self, q):
        """q (N,6) -> R (N,9,3,3), p (N,9,3): link1..6, camera_mount, suction_cup, tcp; joint origins/axes for the Jacobian"""
        n = q.shape[0]
        R, p = self.R_base.expand(n, 3, 3), self.p_base.expand(n, 3)
        Rs, ps, zs = [], [], []
        for i in range(NJ):
            Rl, pl = self.links[i]
            p = p + (R @ pl)
            R = R @ Rl @ _rodrigues(self.axes[i], q[:, i])
            Rs.append(R)
            ps.append(p)
            zs.append(R @ self.axes[i])
        R6, p6 = R, p
        for Rl, pl in (self.T_cm, self.T_sc):
            Rs.append(R6 @ Rl)
            ps.append(p6 + R6 @ pl)
        Rs.append(Rs[7] @ self.T_tcp[0])
        ps.append(ps[7] + Rs[7] @ self.T_tcp[1])
        return torch.stack(Rs, 1), torch.stack(ps, 1), torch.stack(zs, 1)

    def tcp(self, q):
        R, p, z = self.fk(q)
        return p[:, 8], R[:, 8, :, 2], (R, p, z)  # position, cup axis (tcp +z, pointing out of the cup)

    def jacobian(self, fk):
        R, p, z = fk
        d = p[:, 8:9] - p[:, :NJ]
        return torch.cat([torch.cross(z, d, dim=-1), z], dim=-1).transpose(1, 2)  # (N,6,6): [v; w] = J qd

    def clearance(self, fk):
        """exact vertex distances: (to wall plane, to table/bin/mast), both raw [m]"""
        R, p, _ = fk
        P = (R[:, self.pidx] @ self.pts[None, :, :, None]).squeeze(-1) + p[:, self.pidx]  # (N,K,3)
        wall = P[..., 0].min(1).values - WALL_X
        table = P[..., 2].min(1).values
        dq = (P[:, :, None, :] - self.bin_c).abs() - self.bin_h  # (N,K,4,3) box SDF
        bins = (dq.clamp(min=0).norm(dim=-1) + dq.max(-1).values.clamp(max=0)).amin((1, 2))
        dm = (P[..., :2] - self.mast_xy).norm(dim=-1) - MAST_R
        dm = torch.where(P[..., 2] < self.mast_top, dm, torch.full_like(dm, 9.0)).min(1).values
        return wall, torch.minimum(torch.minimum(table, bins), dm)


def quat_mul(a, b):
    """xyzw"""
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_rot(q, v):
    """q (...,4) xyzw, v (...,3)"""
    u, w = q[..., :3], q[..., 3:4]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


class MyCobotBatchEnv:
    def __init__(self, nworld=256, device="cuda:0", seed=0, dr=True, camera=None):
        self.n, self.dev, self.dr = nworld, torch.device(device), dr
        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        cfg = self.cfg = make_cfg("real")
        xml = full_scene_xml(cfg)
        mj = mujoco.MjModel.from_xml_string(xml)
        self.kin = Kin(mj, self.dev)

        one = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(one)
        one.add_mjcf(xml, enable_self_collisions=True, collapse_fixed_joints=False)
        make_colliders_visible(one)
        names = [lab.split("/")[-1] for lab in one.body_label]
        self.b_obj, self.b_tcp, self.nb = names.index("object0"), names.index("tcp"), len(names)
        snames = [lab.split("/")[-1] for lab in one.shape_label]
        self.s_obj, self.ns = snames.index("g_object0"), len(snames)
        self.damp0 = torch.tensor(cfg["damping"], dtype=torch.float32, device=self.dev)
        self.fric0 = torch.tensor(cfg["frictionloss"], dtype=torch.float32, device=self.dev)
        for d in range(NJ):
            one.joint_target_ke[d] = one.joint_target_kd[d] = 0.0
            one.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
        b = newton.ModelBuilder()
        b.replicate(one, nworld, spacing=(0.0, 0.0, 0.0))  # replicate(): worlds are separated by world index, not by distance
        self.model = b.finalize(device=device)
        self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=128, nconmax=32)
        self.state, self.control = self.model.state(), self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)
        n = nworld
        self.jq = wp.to_torch(self.state.joint_q).view(n, -1)  # (N,13): 6 arm + object pos, quat xyzw
        self.jqd = wp.to_torch(self.state.joint_qd).view(n, -1)  # (N,12)
        self.bq = wp.to_torch(self.state.body_q).view(n, self.nb, 7)
        self.bqd = wp.to_torch(self.state.body_qd).view(n, self.nb, 6)
        self.bf = wp.to_torch(self.state.body_f).view(n, self.nb, 6)
        self.jf = wp.to_torch(self.control.joint_f).view(n, -1)
        self.bias = wp.to_torch(self.solver.mjw_data.qfrc_bias)
        # per-world model fields written by the DR (pushed to the solver with notify_model_changed)
        M = self.model
        self.m_arm = wp.to_torch(M.joint_armature).view(n, -1)
        self.m_fric = wp.to_torch(M.joint_friction).view(n, -1)
        self.m_damp = wp.to_torch(M.joint_damping).view(n, -1)
        self.m_mass, self.m_imass = wp.to_torch(M.body_mass).view(n, self.nb), wp.to_torch(M.body_inv_mass).view(n, self.nb)
        self.m_inertia = wp.to_torch(M.body_inertia).view(n, self.nb, 3, 3)
        self.m_iinertia = wp.to_torch(M.body_inv_inertia).view(n, self.nb, 3, 3)
        self.m_mu = wp.to_torch(M.shape_material_mu).view(n, self.ns)
        self.m_scale = wp.to_torch(M.shape_scale).view(n, self.ns, 3)
        self.m_color = wp.to_torch(M.shape_color).view(n, self.ns, 3)
        self.mu0, self.color0 = self.m_mu[0, self.s_obj].item(), self.m_color[0].clone()
        self.p = {k: torch.full((n,), float(v[0]), device=self.dev) for k, v in DR_TABLE.items()}
        self.enc_bias = torch.zeros(n, NJ, device=self.dev)
        self._dirty = False
        f = lambda a: torch.tensor(np.broadcast_to(np.asarray(a, float), (NJ,)).copy(), dtype=torch.float32, device=self.dev)
        self.kp, self.kd = f(cfg["kp"]), f(cfg["kd"])
        self.tau_max, self.ferror = float(cfg["tau_max"]), float(cfg["ferror"])
        self.k0, self.k1, self.vff, self.vgain, self.brk = cfg["k0"], cfg["k1"], cfg["vff"], cfg["vgain"], cfg["breakaway"]
        self.L = int(round(CFG_DR["dead"][1] / DT_PHYS)) + 2  # dead-time ring buffer (physics steps)
        z = lambda *s: torch.zeros(*s, device=self.dev)
        self.vbuf, self.ptr = z(n, self.L, NJ), 0
        self.dead = torch.full((n,), int(round(cfg["dead"] / DT_PHYS)), device=self.dev, dtype=torch.long)
        self.vmax, self.amax = torch.full((n, 1), cfg["vmax"], device=self.dev), torch.full((n, 1), cfg["amax"], device=self.dev)
        self.a1, self.a2 = z(n, ACT), z(n, ACT)  # actions decided 1 and 2 decisions ago (inference latency)
        self.a1[:, 6] = self.a2[:, 6] = -1.0
        self.on_time, self.off_time = z(n), torch.full((n,), 9.0, device=self.dev)
        self.q_tick_prev = z(n, NJ)
        self.half_w = torch.tensor(OBJ_HALF, dtype=torch.float32, device=self.dev).repeat(n, 1)
        self.frames = torch.zeros(n, dtype=torch.long, device=self.dev)  # student frames rendered since the reset
        self.img_age = torch.ones(n, dtype=torch.long, device=self.dev)
        self.q_tgt, self.q_cmd, self.q_drive, self.v_drive, self.q_prev = (z(n, NJ) for _ in range(5))
        self.latched, self.ever = torch.zeros(n, dtype=torch.bool, device=self.dev), torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.suction, self.t, self.prev_a = z(n), torch.zeros(n, dtype=torch.long, device=self.dev), z(n, ACT)
        self.phi, self.blocked, self.tip_prev = z(n), z(n), z(n, 3)
        self.bin_xy = torch.tensor(BIN_XY, dtype=torch.float32, device=self.dev)
        self.half = torch.tensor(OBJ_HALF, dtype=torch.float32, device=self.dev)
        self._st = {k: torch.zeros((), device=self.dev) for k in ("vsat", "tausat", "ferror", "ticks", "max_qd", "max_tau")}
        self._st.update(min_wall=torch.full((), 9.0, device=self.dev), min_static=torch.full((), 9.0, device=self.dev))
        self._ez = torch.tensor([0.0, 0.0, 1.0], device=self.dev)
        with wp.ScopedCapture() as cap:  # CUDA graph of one physics step: 10 ms -> 0.5 ms per step at 1024 worlds
            self.solver.step(self.state, self.state, self.control, None, DT_PHYS)
        self._graph = cap.graph
        self.cam = None
        if camera:
            from newton.sensors import SensorCamera

            self.cam_wh = camera
            self.cam = SensorCamera(self.model, cameras="*zed", width=camera[0], height=camera[1])
            if abs(STUDENT_CAM["fovy"] - ZED_FOVY) > 1e-6:  # other field of view than the calibrated ZED: explicit rays
                self.cam.set_camera_rays(SensorCamera.compute_camera_rays_pinhole(
                    camera[0], camera[1], fov=float(np.radians(STUDENT_CAM["fovy"])), device=self.model.device))
            self.cam.create_default_light()
            self.cam_img = self.cam.allocate_image_color(self.cam.view_count, camera[0], camera[1])
            assert self.cam.view_count == n
            self.cam_X0 = wp.to_torch(self.cam.compute_view_transforms(self.state)).view(n, 7).clone()  # pos, quat xyzw
            self.cam_X = self.cam_X0.clone()
            self.cam_X_wp = wp.from_torch(self.cam_X, dtype=wp.transformf)
            self.img_hist = torch.zeros(3, n, camera[1], camera[0], 3, dtype=torch.uint8, device=self.dev)
        self.reset(torch.ones(n, dtype=torch.bool, device=self.dev))

    @property
    def stats(self):
        return {k: float(v) for k, v in self._st.items()}

    # ------------------------------------------------------------------------------------------------ helpers
    def _rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.g)

    def _measure(self):
        q = self.jq[:, :NJ]
        self.tip, self.axis, self.fk_now = self.kin.tcp(q)
        self.c_wall, self.c_static = self.kin.clearance(self.fk_now)
        self.obj_p, self.obj_q = self.bq[:, self.b_obj, :3], self.bq[:, self.b_obj, 3:]
        self.obj_up = quat_rot(self.obj_q, torch.tensor([0.0, 0.0, 1.0], device=self.dev).expand(self.n, 3))
        self.top = self.obj_p + self.obj_up * self.half_w[:, 2:3]
        d = self.obj_p[:, :2] - self.bin_xy
        self.in_bin = (d.abs().max(1).values < BIN_HALF - 0.03) & (self.obj_p[:, 2] < 0.08)

    def reset(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        q0 = torch.tensor(Q_START, dtype=torch.float32, device=self.dev) + (self._rand(k, NJ) - 0.5) * np.radians(8.0)
        obj = torch.zeros(k, 7, device=self.dev)
        obj[:, 0] = TABLE_X[0] + self._rand(k) * (TABLE_X[1] - TABLE_X[0])
        obj[:, 1] = TABLE_Y[0] + self._rand(k) * (TABLE_Y[1] - TABLE_Y[0])
        obj[:, 2] = OBJ_HALF[2] + 0.001
        yaw = (self._rand(k) - 0.5) * np.pi
        obj[:, 5], obj[:, 6] = torch.sin(yaw / 2), torch.cos(yaw / 2)
        self.jq[mask] = torch.cat([q0, obj], 1)
        self.jqd[mask] = 0.0
        self.bq[mask, self.b_obj] = obj
        self.bqd[mask] = 0.0
        for a in (self.q_tgt, self.q_cmd, self.q_drive, self.q_prev):
            a[mask] = q0
        self.v_drive[mask] = 0.0
        self.vbuf[mask] = 0.0
        self.latched[mask] = False
        self.ever[mask] = False
        self.suction[mask] = 0.0
        self.t[mask] = 0
        self.prev_a[mask] = 0.0
        self.blocked[mask] = 0.0
        self._sample_dr(mask, k)
        obj[:, 2] = self.half_w[mask, 2] + 0.001
        self.jq[mask, NJ:] = obj
        self.bq[mask, self.b_obj] = obj
        self.a1[mask] = 0.0
        self.a2[mask] = 0.0
        self.a1[mask, 6] = -1.0
        self.a2[mask, 6] = -1.0
        self.on_time[mask] = 0.0
        self.off_time[mask] = 9.0
        self.q_tick_prev[mask] = q0
        self.frames[mask] = 0
        self._measure()
        self.tip_prev[mask] = self.bq[mask, self.b_tcp, :3] if False else self.tip[mask]
        self.phi[mask] = self._potential()[mask]

    def _sample_dr(self, mask, k):
        """per-world parameters, resampled at reset (nominal values when self.dr is False)"""
        for name, (nom, lo, hi, _, _) in DR_TABLE.items():
            self.p[name][mask] = lo + self._rand(k) * (hi - lo) if self.dr else nom
        p, c = self.p, self.cfg
        if self.dr:
            self.p["prop_age"][mask] = (self._rand(k) < 0.5).float()
            self.enc_bias[mask] = (self._rand(k, NJ) * 2 - 1) * ENC_BIAS
        else:
            self.enc_bias[mask] = 0.0
        self.dead[mask] = (p["dead"][mask] / DT_PHYS).round().long()
        self.vmax[mask, 0] = c["vmax"] * p["vmax_mult"][mask]
        self.amax[mask, 0] = c["amax"] * p["amax_mult"][mask]
        # action latency: the action decided at decision k takes over `infer` s after its observation, i.e. at tick
        # (infer - 0.1 s) of decision k+1; until then the action of decision k-1 is still running
        self.sw_tick = ((p["infer"] - DT_DEC) / DT_CMD).round().clamp(0, TICKS).long()
        # image age in decisions: camera latency + host processing, quantised to the 100 ms render period
        lat = p["zed_lat"] + HOST_PROC
        self.img_age[mask] = torch.where(self._rand(k) < ((lat[mask] - DT_DEC) / DT_DEC).clamp(0, 1), 2, 1) if self.dr else 1
        # model fields
        self.m_arm[mask, :NJ] = p["armature"][mask, None].expand(k, NJ)
        self.m_damp[mask, :NJ] = self.damp0 * p["damping_mult"][mask, None]
        self.m_fric[mask, :NJ] = self.fric0 * p["friction_mult"][mask, None]
        half = torch.stack([p["obj_hx"][mask], p["obj_hy"][mask], p["obj_hz"][mask]], 1)
        self.half_w[mask] = half
        m = OBJ_MASS * p["obj_mass_mult"][mask]
        I = m[:, None] / 3.0 * torch.stack([half[:, 1]**2 + half[:, 2]**2, half[:, 0]**2 + half[:, 2]**2, half[:, 0]**2 + half[:, 1]**2], 1)
        self.m_mass[mask, self.b_obj], self.m_imass[mask, self.b_obj] = m, 1.0 / m
        self.m_inertia[mask, self.b_obj] = torch.diag_embed(I)
        self.m_iinertia[mask, self.b_obj] = torch.diag_embed(1.0 / I)
        self.m_mu[mask, self.s_obj] = self.mu0 * p["obj_fric_mult"][mask]
        self.m_scale[mask, self.s_obj] = half
        if self.dr:  # appearance: every shape +-12 % per channel, object colour free
            col = self.color0 * (COLOR_MULT[0] + self._rand(k, self.ns, 3) * (COLOR_MULT[1] - COLOR_MULT[0]))
            col[:, self.s_obj] = OBJ_COLOR[0] + self._rand(k, 3) * (OBJ_COLOR[1] - OBJ_COLOR[0])
            self.m_color[mask] = col.clamp(0, 1)
        else:
            self.m_color[mask] = self.color0
        if self.cam is not None:  # real per-world extrinsics: position jitter + small rotation
            dp = torch.stack([p["cam_dx"][mask], p["cam_dy"][mask], p["cam_dz"][mask]], 1)
            rv = torch.stack([p["cam_rx"][mask], p["cam_ry"][mask], p["cam_rz"][mask]], 1)
            ang = rv.norm(dim=1, keepdim=True).clamp(min=1e-9)
            dq = torch.cat([rv / ang * torch.sin(ang / 2), torch.cos(ang / 2)], 1)  # xyzw
            q0 = self.cam_X0[mask, 3:]
            self.cam_X[mask, :3] = self.cam_X0[mask, :3] + dp
            self.cam_X[mask, 3:] = quat_mul(dq, q0)
        self._dirty = True

    def push_model(self):
        """apply the pending per-world model edits to the solver (in place: the captured physics graph stays valid)"""
        if self._dirty:
            F = newton.ModelFlags
            self.solver.notify_model_changed(F.JOINT_DOF_PROPERTIES | F.BODY_INERTIAL_PROPERTIES | F.SHAPE_PROPERTIES)
            self._dirty = False

    def set_dr(self, on):
        self.dr = bool(on)

    def reset_stats(self):
        for k, v in self._st.items():
            v.fill_(9.0 if k.startswith("min") else 0.0)

    def dr_report(self):
        """spread of every DR parameter across the worlds (and of what reached the solver)"""
        rows = {k: (float(v.min()), float(v.max())) for k, v in self.p.items()}
        mw = self.solver.mjw_model
        rows["solver.dof_armature[j1]"] = tuple(float(x) for x in torch.aminmax(wp.to_torch(mw.dof_armature)[:, 0]))
        rows["solver.dof_damping[j1]"] = tuple(float(x) for x in torch.aminmax(wp.to_torch(mw.dof_damping)[:, 0]))
        rows["solver.dof_frictionloss[j1]"] = tuple(float(x) for x in torch.aminmax(wp.to_torch(mw.dof_frictionloss)[:, 0]))
        rows["solver.body_mass[object]"] = tuple(float(x) for x in torch.aminmax(wp.to_torch(mw.body_mass)[:, -1]))
        rows["solver.geom_size_z[object]"] = tuple(float(x) for x in torch.aminmax(self.obj_geom_size()[:, 2]))
        rows["solver.geom_friction[object]"] = tuple(float(x) for x in torch.aminmax(self.obj_geom_fric()))
        rows["enc_bias_j1"] = tuple(float(x) for x in torch.aminmax(self.enc_bias[:, 0]))
        rows["action_switch_tick"] = tuple(float(x) for x in torch.aminmax(self.sw_tick))
        rows["image_age_decisions"] = tuple(float(x) for x in torch.aminmax(self.img_age))
        return rows

    def obj_geom_size(self):
        mw, mj = self.solver.mjw_model, self.solver.mj_model
        g = [i for i in range(mj.ngeom) if "g_object0" in mj.geom(i).name][0]
        return wp.to_torch(mw.geom_size).view(self.n, -1, 3)[:, g]

    def obj_geom_fric(self):
        mw, mj = self.solver.mjw_model, self.solver.mj_model
        g = [i for i in range(mj.ngeom) if "g_object0" in mj.geom(i).name][0]
        return wp.to_torch(mw.geom_friction).view(self.n, -1, 3)[:, g, 0]

    def _potential(self):
        d_reach = (self.tip - self.top).norm(dim=1)
        d_xy = (self.obj_p[:, :2] - self.bin_xy).norm(dim=1)
        lift = (self.obj_p[:, 2] / (Z_CARRY - 0.06)).clamp(0, 1)
        carry = 1.0 * lift + 2.0 * lift * (1 - (d_xy / 0.45).clamp(0, 1))  # lift first, then travel at height
        return torch.where(self.ever, carry, -d_reach)

    # ------------------------------------------------------------------------------------------------ step
    def _filter(self, q_step):
        """batched realsim.safety.SafetyFilter: speed, joint limits, clearance (wall / table / bin / mast)"""
        dq = q_step - self.q_cmd
        mx = dq.abs().max(1, keepdim=True).values
        dq = dq * torch.clamp(V_FILT * DT_CMD / mx.clamp(min=1e-9), max=1.0)
        qn = torch.maximum(torch.minimum(self.q_cmd + dq, torch.maximum(self.kin.hi, self.q_cmd)), torch.minimum(self.kin.lo, self.q_cmd))
        dq = qn - self.q_cmd

        def clr(q):
            p, _, fk = self.kin.tcp(q)
            w, s = self.kin.clearance(fk)
            return torch.minimum(s, w - (WALL_MARGIN - MARGIN)), p

        c0, p0 = clr(self.q_cmd)
        out, done = self.q_cmd.clone(), torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for al in (1.0, 0.5, 0.25):
            c1, p1 = clr(self.q_cmd + al * dq)
            ok = ((c1 >= MARGIN + K_STOP * (p1 - p0).norm(dim=1) / DT_CMD) | (c1 >= c0 + 1e-5)) & ~done
            out = torch.where(ok[:, None], self.q_cmd + al * dq, out)
            done |= ok
            if bool(done.all()):  # the smaller steps are only tried where the full step was refused
                break
        moving = dq.abs().max(1).values > 1e-7
        self.blocked += (~done & moving).float()
        return out

    def _suction_wrench(self):
        """force/torque-capped compliant attachment of the object's top centre to the cup tip"""
        ez = self._ez.expand(self.n, 3)
        tip, axis = self.bq[:, self.b_tcp, :3].clone(), quat_rot(self.bq[:, self.b_tcp, 3:], ez)  # solver body poses
        obj_p, obj_q = self.bq[:, self.b_obj, :3], self.bq[:, self.b_obj, 3:]
        up = quat_rot(obj_q, ez)
        top = obj_p + up * self.half_w[:, 2:3]
        v_tip = (tip - self.tip_prev) / DT_PHYS
        self.tip_prev = tip
        v_obj, w_obj = self.bqd[:, self.b_obj, :3], self.bqd[:, self.b_obj, 3:]
        v_top = v_obj + torch.cross(w_obj, top - obj_p, dim=-1)
        gap = tip - top
        dist = gap.norm(dim=1)
        p = self.p
        on = self.suction > 0.5
        self.on_time = torch.where(on, self.on_time + DT_PHYS, torch.zeros_like(self.on_time))
        self.off_time = torch.where(on, torch.zeros_like(self.off_time), self.off_time + DT_PHYS)
        seal = (on & (self.on_time >= p["onset"]) & ~self.latched & (dist < SEAL_DIST * p["seal_dist_mult"])
                & ((-axis * up).sum(1) > SEAL_TILT_COS) & ((v_tip - v_top).norm(dim=1) < SEAL_VEL * p["seal_vel_mult"]))
        hold = on | (self.off_time < p["release"])  # residual vacuum after the valve closes
        self.latched = (self.latched | seal) & hold & (dist < BREAK_DIST)
        F = (SUC_K * p["suc_k_mult"])[:, None] * gap + SUC_C * (v_tip - v_top)
        F = F * torch.clamp((F_MAX * p["fmax_mult"])[:, None] / F.norm(dim=1, keepdim=True).clamp(min=1e-6), max=1.0)
        tau = torch.cross(top - obj_p, F, dim=-1) + SUC_KW * torch.cross(up, -axis, dim=-1) - SUC_CW * w_obj
        m = self.latched[:, None].float()
        self.bf[:, self.b_obj, :3] = F * m
        self.bf[:, self.b_obj, 3:] = tau * m
        return seal

    def step(self, action):
        a = action.clamp(-1, 1)
        self.push_model()
        was_ever = self.ever.clone()
        self.blocked.zero_()
        new_seal = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        da = self.amax * DT_PHYS
        ar = torch.arange(self.n, device=self.dev)
        kp, kd = self.kp * self.p["gain_scale"][:, None], self.kd * self.p["gain_scale"][:, None]
        for k in range(TICKS):
            act = torch.where((k >= self.sw_tick)[:, None], self.a1, self.a2)  # inference latency
            self.suction = (act[:, 6] > 0).float()
            q_step = self.q_cmd + act[:, :NJ] * (DQ_MAX / TICKS)  # anchored on the filtered command: no wind-up when blocked
            q_new = self._filter(q_step)
            v_ref = (q_new - self.q_cmd) / DT_CMD
            self.q_cmd = q_new
            q_fb = self.jq[:, :NJ].clone()
            self.q_tick_prev = self.q_prev
            qd_fb = (q_fb - self.q_prev) / DT_CMD
            self.q_prev = q_fb
            v_cmd = self.vff * v_ref - self.k0 * (q_fb - self.q_cmd) - self.k1 * (qd_fb - v_ref)  # Pi stream law
            self._st["vsat"] += (v_cmd.abs() >= 0.98 * self.vmax).any(1).sum()
            v_cmd = torch.maximum(torch.minimum(v_cmd, self.vmax), -self.vmax) * self.vgain
            v_cmd = torch.where((self.v_drive.abs() < 0.5 * self.brk) & (v_cmd.abs() < self.brk), torch.zeros_like(v_cmd), v_cmd)
            for _ in range(SUB):
                self.vbuf[:, self.ptr] = v_cmd
                v_eff = self.vbuf[ar, (self.ptr - self.dead) % self.L]  # per-world dead-time
                self.ptr = (self.ptr + 1) % self.L
                self.v_drive = self.v_drive + torch.maximum(torch.minimum(v_eff - self.v_drive, da), -da)  # accel limit
                self.q_drive = self.q_drive + self.v_drive * DT_PHYS
                qj, qdj = self.jq[:, :NJ], self.jqd[:, :NJ]
                lead = self.q_drive - qj
                over = lead.abs() > self.ferror  # following-error clamp
                self.q_drive = torch.where(over, qj + lead.clamp(-self.ferror, self.ferror), self.q_drive)
                self.v_drive = torch.where(over & (torch.sign(self.v_drive) == torch.sign(lead)), torch.zeros_like(lead), self.v_drive)
                tau = kp * (self.q_drive - qj) - kd * (qdj - self.v_drive) + self.bias[:, :NJ]  # PD + gravity comp
                self._st["tausat"] += (tau.abs() > self.tau_max).any(1).sum()
                self._st["ferror"] += over.any(1).sum()
                self._st["max_tau"] = torch.maximum(self._st["max_tau"], tau.abs().max())
                self.jf[:, :NJ] = tau.clamp(-self.tau_max, self.tau_max)  # torque clip
                self.state.clear_forces()
                new_seal |= self._suction_wrench()
                wp.capture_launch(self._graph)
            self._st["ticks"] += self.n
            self._st["max_qd"] = torch.maximum(self._st["max_qd"], self.jqd[:, :NJ].abs().max())
        self.ever |= new_seal
        self.t += 1
        self._measure()
        self._st["min_wall"] = torch.minimum(self._st["min_wall"], self.c_wall.min())
        self._st["min_static"] = torch.minimum(self._st["min_static"], self.c_static.min())

        # ---- reward (potential-based progress + sparse terminals, see README)
        phi = self._potential()
        r = torch.where(self.ever == was_ever, 4.0 * (phi - self.phi), torch.zeros_like(phi))
        self.phi = phi
        r = r + 2.0 * (self.ever & ~was_ever).float()  # one-time seal bonus (gated on ~ever_sealed)
        r = r - 0.01 - 0.002 * (a[:, :NJ] - self.prev_a[:, :NJ]).pow(2).sum(1) - 0.02 * (self.blocked > 0).float()
        speed = self.bqd[:, self.b_obj, :3].norm(dim=1)
        success = self.ever & ~self.latched & self.in_bin & (speed < 0.2)
        dropped = self.ever & ~self.latched & ~self.in_bin & (self.obj_p[:, 2] < 0.06) & (speed < 0.2)
        off = (self.obj_p[:, 2] < -0.05) | (self.obj_p[:, :2].abs().max(1).values > 1.0)
        r = r + 10.0 * success.float() - 3.0 * (dropped | off).float()
        timeout = self.t >= EP_LEN
        done = success | dropped | off | timeout
        info = dict(success=success, sealed=self.ever.clone(), timeout=timeout & ~(success | dropped | off), dropped=dropped | off)
        self.prev_a = a.clone()
        self.a2, self.a1 = self.a1, a.clone()
        self.reset(done)
        return r, done, info

    # ------------------------------------------------------------------------------------------------ observations
    def _enc(self, q):
        return q + self.enc_bias + torch.randn(self.n, NJ, device=self.dev, generator=self.g) * self.p["enc_noise"][:, None]

    def obs_priv(self):
        """teacher: privileged simulator state incl. the DR parameters (92)"""
        q, qd = self.jq[:, :NJ], self.jqd[:, :NJ]
        dr = torch.stack([(self.p[k] - DR_TABLE[k][0]) / (0.5 * (DR_TABLE[k][2] - DR_TABLE[k][1])) for k in PRIV_DR], 1)
        return torch.cat([
            q, qd, self.q_cmd - q,  # 18 true joint state, command lead
            self.tip, self.axis,  # 6
            self.obj_p, self.obj_up, self.bqd[:, self.b_obj],  # 12 object pose + twist
            self.top - self.tip, torch.cat([self.bin_xy - self.obj_p[:, :2], (Z_CARRY - self.obj_p[:, 2:3])], 1),  # 6
            self.latched[:, None].float(), self.ever[:, None].float(), self.suction[:, None],  # 3 seal state
            (self.on_time[:, None] / 0.4).clamp(max=1), (self.off_time[:, None] / 0.2).clamp(max=1),  # 2 vacuum timers
            self.c_wall[:, None].clamp(max=0.3), self.c_static[:, None].clamp(max=0.3), self.in_bin[:, None].float(),  # 3 exact clearances
            self.a1, self.a2,  # 14 actions still in the latency pipeline
            (self.t[:, None] / EP_LEN).float(),  # 1
            (self.blocked[:, None] / TICKS),  # 1 safety filter activity
            self.enc_bias * 100,  # 6
            dr,  # 20 DR parameters
        ], 1)

    def obs_prop(self):
        """student proprioception as the real robot has it (26): encoder q (noise, bias, 0-1 tick old), qd estimate,
        command lead, suction command, previous action"""
        q_true = torch.where((self.p["prop_age"] > 0.5)[:, None], self.q_prev, self.jq[:, :NJ])
        q = self._enc(q_true)
        qd = (self.jq[:, :NJ] - self.q_prev) / DT_CMD
        return torch.cat([q, qd, self.q_cmd - q, self.suction[:, None], self.a1], 1)

    def render(self):
        """current ZED view per world, at the per-world (jittered) extrinsics -> uint8 (N,H,W,3)"""
        self.model.bvh_refit_shapes(self.state)
        self.cam.update(self.state, camera_transforms=self.cam_X_wp, color_image=self.cam_img)
        a = wp.to_torch(self.cam_img).view(self.n, self.cam_wh[1], self.cam_wh[0]).to(torch.int64)
        return torch.stack([(a >> s) & 0xFF for s in (0, 8, 16)], -1).to(torch.uint8)

    def student_image(self):
        """what the student sees: the frame that is `img_age` decisions old, with zoom / brightness / contrast / noise.
        Call exactly once per decision."""
        self.img_hist = torch.roll(self.img_hist, 1, 0)
        self.img_hist[0] = self.render()
        age = torch.minimum(self.img_age, self.frames)  # right after a reset only the fresh frame exists
        self.frames += 1
        img = self.img_hist[age.clamp(max=2), torch.arange(self.n, device=self.dev)].float()
        p = self.p
        H, W = img.shape[1:3]
        ys = torch.linspace(-1, 1, H, device=self.dev)
        xs = torch.linspace(-1, 1, W, device=self.dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack([gx, gy], -1)[None] / p["zoom"][:, None, None, None]
        img = torch.nn.functional.grid_sample(img.permute(0, 3, 1, 2), grid, mode="bilinear", padding_mode="border", align_corners=True)
        mean = img.mean((1, 2, 3), keepdim=True)
        img = ((img - mean) * p["contrast"][:, None, None, None] + mean) * p["brightness"][:, None, None, None]
        img = img + torch.randn(img.shape, device=self.dev, generator=self.g) * p["pix_noise"][:, None, None, None]
        img = img.clamp(0, 255).permute(0, 2, 3, 1).to(torch.uint8)
        if STUDENT_CAM["crop"]:
            x0, y0, x1, y1 = STUDENT_CAM["crop"]
            img = img[:, y0:y1, x0:x1]
        return img


# ---------------------------------------------------------------------------------------------------- scripted expert
def expert_action(env):
    """Privileged scripted pick -> carry -> release (stateless): Cartesian servo through a damped least-squares Jacobian."""
    n, dev = env.n, env.dev
    tip, axis, top = env.tip, env.axis, env.top
    tgt = torch.zeros(n, 3, device=dev)
    suc = torch.zeros(n, device=dev)
    exy = (top[:, :2] - tip[:, :2]).norm(dim=1)
    held = env.latched
    # pick
    above = top + torch.tensor([0.0, 0.0, 0.05], device=dev)
    descend = top + torch.tensor([0.0, 0.0, -0.004], device=dev)
    pick = ~held & ~env.ever
    tgt = torch.where((exy > 0.012)[:, None], above, descend)
    suc = torch.where(pick & (exy <= 0.05), torch.ones_like(suc), suc)  # pump on early: the vacuum needs ~0.3 s
    # carry: lift, travel at height, release over the bin
    dxy = (env.bin_xy - tip[:, :2])
    far = dxy.norm(dim=1) > 0.02
    high = tip[:, 2] > Z_CARRY - 0.05
    lift_t = torch.cat([tip[:, :2], torch.full((n, 1), Z_CARRY, device=dev)], 1)
    trav_t = torch.cat([env.bin_xy.expand(n, 2), torch.full((n, 1), Z_CARRY, device=dev)], 1)
    low_t = torch.cat([env.bin_xy.expand(n, 2), torch.full((n, 1), Z_RELEASE, device=dev)], 1)
    carry_t = torch.where(far[:, None], torch.where(high[:, None], trav_t, lift_t), low_t)
    tgt = torch.where(held[:, None], carry_t, tgt)
    release = held & ~far & (tip[:, 2] < Z_RELEASE + 0.015)
    suc = torch.where(held & ~release, torch.ones_like(suc), suc)
    # after the release (or a lost object): go back up and wait
    after = env.ever & ~held
    tgt = torch.where(after[:, None], torch.cat([tip[:, :2], torch.full((n, 1), Z_CARRY, device=dev)], 1), tgt)
    suc = torch.where(after, torch.zeros_like(suc), suc)

    err = tgt - tip
    v = err * 4.0
    v = v * torch.clamp(0.20 / v.norm(dim=1, keepdim=True).clamp(min=1e-6), max=1.0)  # <= 0.20 m/s
    v = torch.where((pick & (exy <= 0.012))[:, None], v.clamp(-0.06, 0.06), v)  # slow press: the seal has a speed gate
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
    w = 3.0 * torch.cross(axis, down, dim=-1)
    J = env.kin.jacobian(env.fk_now)
    y = torch.cat([v, w], 1)
    JT = J.transpose(1, 2)
    dq = (JT @ torch.linalg.solve(J @ JT + 2e-3 * torch.eye(6, device=dev), y[:, :, None])).squeeze(-1) * DT_DEC
    dq = dq - 0.3 * (env.q_cmd - env.jq[:, :NJ])  # do not let the command run ahead of the drive
    a = torch.zeros(n, ACT, device=dev)
    a[:, :NJ] = (dq / DQ_MAX).clamp(-1, 1)
    a[:, 6] = suc * 2 - 1
    return a


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, default=256)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    env = MyCobotBatchEnv(a.nworld, camera=(STUDENT_CAM["width"], STUDENT_CAM["height"]) if a.camera else None)
    if a.bench:
        env.step(torch.zeros(a.nworld, ACT, device=env.dev))
        steps = a.steps or 10
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps):
            env.step((torch.rand(a.nworld, ACT, device=env.dev) * 2 - 1))
            if a.camera:
                env.student_image()
        torch.cuda.synchronize()
        dt = time.time() - t
        print(f"nworld {a.nworld}  camera {a.camera}: {a.nworld * steps / dt:8.0f} decisions/s  "
              f"({a.nworld * steps * SUB * TICKS / dt:9.0f} physics steps/s, {dt / steps * 1000:.0f} ms per decision)")
    if a.expert:
        steps = a.steps or 2 * EP_LEN
        ep = dict(n=0, success=0, sealed=0, timeout=0, dropped=0)
        ret = 0.0
        for i in range(steps):
            r, done, info = env.step(expert_action(env))
            ret += float(r.mean())
            ep["n"] += int(done.sum())
            for k in ("success", "sealed", "timeout", "dropped"):
                ep[k] += int((info[k] & done).sum())
            if i % 20 == 0:
                print(f"step {i:4d} latched {int(env.latched.sum()):4d} ever {int(env.ever.sum()):4d} tip_z {float(env.tip[:, 2].mean()):.3f} "
                      f"episodes {ep}", flush=True)
        print("expert:", ep, f"success rate {ep['success'] / max(1, ep['n']):.3f}  mean reward/step {ret / steps:.3f}")
        print("limits:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in env.stats.items()},
              f" max joint speed {np.degrees(env.stats['max_qd']):.1f} deg/s")
