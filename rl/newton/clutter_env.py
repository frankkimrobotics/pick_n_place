"""Batched cluttered pick -> place-in-bin env (Newton 1.9, SolverMuJoCo): 8 object slots per world, the cup on a sprung
10 mm plunger, a crushable empty box, a can whose raised rim the cup has to sit inside, wrist camera 640x480 + ZED.

Twin drive, safety filter, timing and the drive / latency DR are the ones of batch_env.py (same code path, re-used).

    $PY clutter_env.py --nworld 256 --expert
    $PY clutter_env.py --nworld 256 --bench [--camera]
"""

import argparse
import os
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
import batch_env as B  # noqa: E402
from batch_env import (ACT, BIN_HALF, BIN_XY, CFG_DR, DQ_MAX, DT_CMD, DT_DEC, DT_PHYS, ENC_BIAS, EP_LEN, HOST_PROC, NJ,  # noqa: E402
                       SEAL_TILT_COS, SEAL_VEL, SUB, TABLE_X, TABLE_Y, TICKS, Z_CARRY, Z_RELEASE, Kin, make_cfg, quat_mul, quat_rot)
from clutter_scene import BOX, CAP, CYL, MAX_DEV, NECK_HL, NECK_R, PARK, PLUNGER, RIM_H, RIM_IN, RIM_R, SLOTS, SPH, TIP_R, K, clutter_xml, nominal_size  # noqa: E402
from mycobot_common import ZED_FOVY, make_colliders_visible  # noqa: E402

NQ_ARM = NJ + 1  # 6 joints + plunger
F_MAX = 20.0  # N holding force of the vacuum (repo rl/env_warp.py)
SUC_K, SUC_KW, SUC_W, BREAK_DIST = 600.0, 0.05, 120.0, 0.03  # compliant attachment: N/m, N m/rad, max bandwidth rad/s. ASSUMED
SEAT_TOL = 0.002  # m: lip counts as touching when the tip sphere is within this of the surface
BOTTOM_F = 50.0  # N added once the plunger is on its end stop (realsim README: ~5 N/mm past the stroke), ASSUMED
N_PRESENT = (3, 6)  # objects on the table per world
CAM_WRIST, CAM_ZED = (640, 480), (640, 360)  # wrist: user; ZED: provisional (half of HD720)
LIGHT_GROUPS = 4
SUC_IMPLICIT = os.environ.get("SUC_IMPLICIT", "1") == "1"  # 0 = the explicit suction spring used up to 2026-12-24 (unstable for light tall objects)
# ---- speed envelope. Command side = what the repo validated cuRoboV2-Fast against (validate_plans.py: 36 deg/s,
# 600 deg/s^2); measured side = docs/report-hardware-limits.md ("safe peak speed, all joints <= 44 deg/s").
# Measured on this twin drive (ramp test, J2): with the 40-65 ms dead-time and K0 = 10 the joint surges past the command
# after a velocity step; 36 deg/s at 600 deg/s^2 peaks at 55 deg/s, 32 deg/s at 200 deg/s^2 at 41.5. Hence:
V_CMD, A_CMD = np.radians(30.0), np.radians(150.0)  # joint command speed (repo --safe_vlim) / acceleration limits
DQ_ACT = np.radians(3.0)  # full-scale action = 3 deg per 100 ms decision = 30 deg/s
V_SAFE = np.radians(44.0)  # measured joint speed above this = constraint violation
BIN_WALL_TOP = 0.30
TIME_COST = 0.03  # reward per decision; makes cycle time an explicit objective
# place goal: bin centre per episode, either side of the table (nominal 0.10, +0.40)
BIN_X, BIN_ABS_Y = (0.08, 0.22), (0.36, 0.42)  # x < 0.08 puts the elbow inside the back-wall margin on the way in
# perception error on object positions as the policy gets them (camera <-> robot calibration, pixel resolution, robot
# absolute accuracy): a per-episode offset common to every object + per-frame noise per object. ASSUMED magnitudes.
PERC_BIAS = (0.005, 0.005, 0.003)  # m, uniform +- per axis
CAM_JIT = dict(zed=(0.015, np.radians(2.0)), wrist=(0.003, np.radians(1.0)))  # extrinsic error: +-pos [m], +-rot [rad] (wrist ASSUMED)

# ---- domain randomisation (drive / latency rows are batch_env's; object + plunger + light rows are new)
DR_TABLE = {k: v for k, v in B.DR_TABLE.items() if not k.startswith("obj_h")}
DR_TABLE.update({
    "plunger_k_mult":   (1.0, 0.8, 1.2, "ASSUMED", "both"),       # spring rate of the cup plunger
    "plunger_pre_mult": (1.0, 0.7, 1.3, "ASSUMED", "both"),       # preload
    "crush_f":          (18.0, 10.0, 28.0, "CALC", "both"),      # N the empty box's top face takes before creasing: 2 mm corrugated (user), box_sweep_2mm.py. Was a guess, 4-10
    "seat_mult":        (1.0, 0.7, 1.5, "ASSUMED", "both"),       # lip seating compression (1 mm nominal)
    "roll_fric":        (0.001, 0.0002, 0.002, "ASSUMED", "both"),  # m, rolling resistance of ball / cylinder / capsule: low = a push rolls it away
    "perc_noise":       (0.0, 0.0, 0.002, "ASSUMED", "both"),     # m, per-frame sigma on every object position
})
PRIV_DR = ("dead", "vmax_mult", "amax_mult", "gain_scale", "armature", "damping_mult", "friction_mult", "obj_mass_mult",
           "obj_fric_mult", "seal_vel_mult", "suc_k_mult", "fmax_mult", "onset", "release", "infer", "enc_noise",
           "plunger_k_mult", "plunger_pre_mult", "seat_mult", "roll_fric")
LIGHT_DR = dict(elev=(35.0, 80.0), intensity=(0.7, 1.3), ambient=(0.7, 1.4), tint=(0.92, 1.08))  # deg / multipliers (scene_dr.py ranges; elevation ASSUMED)


def quat_to_mat(q):
    """xyzw (...,4) -> (...,3,3)"""
    x, y, z, w = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


class ClutterEnv:
    only_box = False
    diverse = False  # diverse_env.py
    n_present = N_PRESENT

    def __init__(self, nworld=256, device="cuda:0", seed=0, dr=True, cameras=None, njmax=400, nconmax=128):
        self.n, self.dev, self.dr = nworld, torch.device(device), dr
        self.g = torch.Generator(device=self.dev).manual_seed(seed)
        cfg = self.cfg = make_cfg("real")
        xml = clutter_xml(cfg)
        mj = mujoco.MjModel.from_xml_string(xml)
        self.kin = Kin(mj, self.dev)
        n, dev = nworld, self.dev
        T = lambda a, dt=torch.float32: torch.tensor(np.asarray(a), dtype=dt, device=dev)

        self._build(xml, nworld, device, njmax, nconmax)
        names = [lab.split("/")[-1] for lab in self.model.body_label[:len(self.model.body_label) // n]]
        snames = [lab.split("/")[-1] for lab in self.model.shape_label[:len(self.model.shape_label) // n]]
        self.nb, self.ns = len(names), len(snames)
        self.b_tcp, self.b_tip = names.index("tcp"), names.index("plunger_tip")
        self.b_obj = T([names.index(s["name"]) for s in SLOTS], torch.long)
        self.s_obj = T([snames.index("g_" + s["name"]) for s in SLOTS], torch.long)
        self.s_rim = snames.index("g_can_rim")
        self.s_table = T([snames.index("table")], torch.long)
        self.s_bin = T([snames.index(g) for g in ("box_floor", "box_xm", "box_xp", "box_ym", "box_yp")], torch.long)
        assert bool((self.b_obj[1:] - self.b_obj[:-1] == 1).all())
        self.jq = wp.to_torch(self.state.joint_q).view(n, -1)  # (N, 7 + 7K): arm 6, plunger, objects (pos, quat xyzw)
        self.jqd = wp.to_torch(self.state.joint_qd).view(n, -1)  # (N, 7 + 6K)
        assert self.jq.shape[1] == NQ_ARM + 7 * K
        self.bq = wp.to_torch(self.state.body_q).view(n, self.nb, 7)
        self.bqd = wp.to_torch(self.state.body_qd).view(n, self.nb, 6)
        self.bf = wp.to_torch(self.state.body_f).view(n, self.nb, 6)
        self.jf = wp.to_torch(self.control.joint_f).view(n, -1)
        self.bias = wp.to_torch(self.solver.mjw_data.qfrc_bias)
        self.res_avg, self.grav_avg = torch.zeros(nworld, NJ, device=self.dev), torch.zeros(nworld, NJ, device=self.dev)  # joint torque / gravity torque averaged over the last decision (drive feedback is 100-200 Hz)
        M = self.model
        self.m_arm = wp.to_torch(M.joint_armature).view(n, -1)
        self.m_fric = wp.to_torch(M.joint_friction).view(n, -1)
        self.m_damp = wp.to_torch(M.joint_damping).view(n, -1)
        self.m_stiff = wp.to_torch(M.joint_stiffness).view(n, -1)
        self.m_rest = wp.to_torch(M.joint_rest_q).view(n, -1)
        self.m_mass, self.m_imass = wp.to_torch(M.body_mass).view(n, self.nb), wp.to_torch(M.body_inv_mass).view(n, self.nb)
        self.m_inertia = wp.to_torch(M.body_inertia).view(n, self.nb, 3, 3)
        self.m_iinertia = wp.to_torch(M.body_inv_inertia).view(n, self.nb, 3, 3)
        self.m_mu = wp.to_torch(M.shape_material_mu).view(n, self.ns)
        self.m_roll = wp.to_torch(M.shape_material_mu_rolling).view(n, self.ns)
        self.m_scale = wp.to_torch(M.shape_scale).view(n, self.ns, 3)
        self.m_color = wp.to_torch(M.shape_color).view(n, self.ns, 3)
        self.mu0, self.color0 = self.m_mu[0, self.s_obj].clone(), self.m_color[0].clone()
        self.damp0, self.fric0 = T(cfg["damping"]), T(cfg["frictionloss"])

        # ---- object slot constants (1,K)
        self.gt = T([s["geom"] for s in SLOTS], torch.long)[None]
        self.is_box, self.is_cyl, self.is_sph, self.is_cap = (self.gt == t for t in (BOX, CYL, SPH, CAP))
        self.has_rim = T([bool(s.get("rim")) for s in SLOTS], torch.bool)[None]
        self.flat = T([bool(s.get("flat")) for s in SLOTS], torch.bool)[None]  # never on its edge
        self.neck_i = [i for i, s in enumerate(SLOTS) if s.get("neck")]  # bottles: a neck with a cap on top of the cylinder
        self.s_neck = T([snames.index("g_" + SLOTS[i]["name"] + "_neck") for i in self.neck_i], torch.long)
        self.can_crush = T(["crush" in s for s in SLOTS], torch.bool)[None]
        self.CR = [i for i, s in enumerate(SLOTS) if "crush" in s][0]
        self.cardboard = T([i for i, s in enumerate(SLOTS) if s.get("cardboard")], torch.long)
        pad = lambda v: list(v) + [0.0] * (3 - len(v))
        self.sz_lo, self.sz_hi = T([pad(s["lo"]) for s in SLOTS]), T([pad(s["hi"]) for s in SLOTS])
        self.sz_nom = T([pad(nominal_size(s)) for s in SLOTS])
        self.mass_lo, self.mass_hi = T([s["mass"][0] for s in SLOTS]), T([s["mass"][1] for s in SLOTS])
        self.type_1h = torch.nn.functional.one_hot(self.gt[0], 4).float()  # (K,4)

        # ---- per-world state
        z = lambda *s: torch.zeros(*s, device=dev)
        zb = lambda *s: torch.zeros(*s, dtype=torch.bool, device=dev)
        self.p = {k: torch.full((n,), float(v[0]), device=dev) for k, v in DR_TABLE.items()}
        self.size = self.sz_nom.repeat(n, 1, 1).clone()  # (N,K,3)
        self.neck = z(n, K, 2)  # radius of the cap, height of neck + cap; 0 = none
        self.mass, self.I_mean = z(n, K), torch.full((n, K), 1e-5, device=dev)
        self.present, self.crushed, self.lying = zb(n, K), zb(n, K), zb(n, K)
        self.target = torch.zeros(n, dtype=torch.long, device=dev)
        self.held = torch.zeros(n, dtype=torch.long, device=dev)  # object in the cup (valid while latched), kept after release
        self.anchor_l, self.normal_l = z(n, 3), z(n, 3)
        self.enc_bias = z(n, NJ)
        self._dirty = False
        f = lambda a: T(np.broadcast_to(np.asarray(a, float), (NJ,)).copy())
        self.kp, self.kd = f(cfg["kp"]), f(cfg["kd"])
        self.tau_max, self.ferror = float(cfg["tau_max"]), float(cfg["ferror"])
        self.k0, self.k1, self.vff, self.vgain, self.brk = cfg["k0"], cfg["k1"], cfg["vff"], cfg["vgain"], cfg["breakaway"]
        # The Pi samples a B-spline reference at t + lead (0.045 s). This env has a ramp reference; extrapolating it linearly
        # by the lead made the surge and the reversal after a stop worse (ramp test), so no lead is applied here.
        self.lead = 0.0
        self.L = int(round(CFG_DR["dead"][1] / DT_PHYS)) + 2
        self.vbuf, self.ptr = z(n, self.L, NJ), 0
        self.dead = torch.full((n,), int(round(cfg["dead"] / DT_PHYS)), device=dev, dtype=torch.long)
        self.vmax, self.amax = torch.full((n, 1), cfg["vmax"], device=dev), torch.full((n, 1), cfg["amax"], device=dev)
        self.a1, self.a2 = z(n, ACT), z(n, ACT)
        self.on_time, self.off_time = z(n), torch.full((n,), 9.0, device=dev)
        self.q_tick_prev = z(n, NJ)
        self.q_tgt, self.q_cmd, self.q_drive, self.v_drive, self.q_prev = (z(n, NJ) for _ in range(5))
        self.v_ref_prev, self.q_start, self.q_seal, self.q_rel = z(n, NJ), z(n, NJ), z(n, NJ), z(n, NJ)
        self.ep_vmax, self.ep_viol, self.ep_taumax = z(n), z(n), z(n)
        self.t_seal, self.t_rel = torch.zeros(n, dtype=torch.long, device=dev), torch.zeros(n, dtype=torch.long, device=dev)
        self.latched, self.ever, self.crush_evt = zb(n), zb(n), zb(n)
        self.suction, self.t, self.prev_a = z(n), torch.zeros(n, dtype=torch.long, device=dev), z(n, ACT)
        self.phi, self.blocked, self.tip_prev, self.x_max = z(n), z(n), z(n, 3), z(n)
        self.bin_xy = T(BIN_XY).repeat(n, 1)  # (N,2) place goal
        self.goal_xy = self.bin_xy  # what the controller is told; full_run.py keeps it apart from the true centre
        self.bin_half, self.bin_top = torch.full((n, 2), BIN_HALF, device=dev), torch.full((n,), BIN_WALL_TOP, device=dev)  # inner half sizes, wall height
        self.ep_len = EP_LEN  # decisions until the time limit
        self.bin_z = 0.10  # an object lower than this between the walls is in the box
        self.m_xf = wp.to_torch(M.shape_transform).view(n, self.ns, 7)
        self.bin_xf0 = self.m_xf[0, self.s_bin, :2].clone()
        self.kin_bin0 = self.kin.bin_c.clone()  # (4,3) nominal wall centres for the safety filter
        self.perc_bias = z(n, 3)
        self._st = {k: torch.zeros((), device=dev) for k in ("vsat", "tausat", "ferror", "ticks", "max_qd", "max_tau", "max_x", "bottom_ticks")}
        self._st.update(min_wall=torch.full((), 9.0, device=dev), min_static=torch.full((), 9.0, device=dev))
        self._ez = T([0.0, 0.0, 1.0])
        self.ar = torch.arange(n, device=dev)
        self._capture()
        self.cams = {}
        if cameras:
            self._init_cameras(cameras)
        self.reset(torch.ones(n, dtype=torch.bool, device=dev))

    def _build(self, xml, nworld, device, njmax, nconmax):
        """model, solver, state and control. isaaclab_port/lab_env.py replaces this and _phys_step"""
        one = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(one)
        one.add_mjcf(xml, enable_self_collisions=True, collapse_fixed_joints=False)
        make_colliders_visible(one)
        for d in range(NJ):
            one.joint_target_ke[d] = one.joint_target_kd[d] = 0.0
            one.joint_target_mode[d] = int(newton.JointTargetMode.NONE)
        b = newton.ModelBuilder()
        b.replicate(one, nworld, spacing=(0.0, 0.0, 0.0))
        self.model = b.finalize(device=device)
        # several contact points per pair. With the default (one), cylinders sank into the table: pucks 10 mm, lying bottles 6, lying
        # cylinders 3, cans 2 (found 2026-12-24; every result before that has it). Boxes, balls and capsules were never affected
        self.solver = newton.solvers.SolverMuJoCo(self.model, njmax=njmax, nconmax=nconmax, enable_multiccd=True)
        self.state, self.control = self.model.state(), self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state)

    def _capture(self):
        with wp.ScopedCapture() as cap:
            self.solver.step(self.state, self.state, self.control, None, DT_PHYS)
        self._graph = cap.graph

    def _phys_step(self):
        wp.capture_launch(self._graph)

    @property
    def stats(self):
        return {k: float(v) for k, v in self._st.items()}

    def reset_stats(self):
        for k, v in self._st.items():
            v.fill_(9.0 if k.startswith("min") else 0.0)

    def set_dr(self, on):
        self.dr = bool(on)

    def _rand(self, *shape):
        return torch.rand(*shape, device=self.dev, generator=self.g)

    def _u(self, lo, hi, *shape):
        return lo + self._rand(*shape) * (hi - lo)

    # ------------------------------------------------------------------------------------------------ geometry
    def obj_pose(self):
        P = self.bq[:, self.b_obj[0]:self.b_obj[0] + K]
        return P[..., :3], P[..., 3:]

    def top_points(self):
        """upward-facing pick point and its normal for every object, world frame: (N,K,3), (N,K,3)"""
        p, q = self.obj_pose()
        R = quat_to_mat(q)  # (N,K,3,3), columns = local axes in the world
        s = self.size
        # box: the face whose normal is most vertical
        zrow = R[..., 2, :]  # world-z component of each local axis
        j = zrow.abs().argmax(-1)
        e = torch.nn.functional.one_hot(j, 3).float()
        sg = torch.sign((zrow * e).sum(-1, keepdim=True))
        n_box = (R @ (e * sg)[..., None]).squeeze(-1)
        pt_box = p + n_box * (s * e).sum(-1, keepdim=True)
        # round bodies: axis = local z. upright -> end face, else the ridge line (sphere: apex)
        ax = R[..., :, 2]
        up = ax[..., 2:3]
        n_end = ax * torch.sign(up + 1e-9)
        pt_end = p + n_end * (s[..., 1:2] + self.neck[..., 1:2])
        perp = self._ez - ax * up
        perp = perp / perp.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        pt_side = p + perp * s[..., 0:1]
        ez = self._ez.expand_as(p)
        pt_sph = p + ez * s[..., 0:1]
        upright = up.abs() > 0.7071
        capend = self.is_cap[..., None] & upright  # capsule standing on its end: spherical cap
        n_round = torch.where(self.is_sph[..., None] | capend, ez, torch.where(upright, n_end, perp))
        pt_round = torch.where(self.is_sph[..., None], pt_sph, torch.where(capend, pt_end + n_end * s[..., 0:1],
                                                                             torch.where(upright, pt_end, pt_side)))
        box = self.is_box[..., None]
        return torch.where(box, pt_box, pt_round), torch.where(box, n_box, n_round)

    def seal_eval(self, tip, axis):
        """Analytic rim seal (the repo's rim_seal.py idea, closed form per primitive) of the cup at `tip` (sphere centre)
        pointing along `axis`, against every object: gap of the lip to the surface, tilt cosine, geometry ok,
        contact point + normal in the object's frame. All (N,K,...)."""
        p, q = self.obj_pose()
        R = quat_to_mat(q)
        pl = (R.transpose(-1, -2) @ (tip[:, None] - p)[..., None]).squeeze(-1)  # tip in the object frame
        al = (R.transpose(-1, -2) @ axis[:, None, :, None].expand(-1, K, -1, -1)).squeeze(-1)  # cup axis (out of the cup)
        s = self.size
        big = torch.full_like(pl[..., 0], 9.0)
        # ---- box: face that looks at the cup
        j = al.abs().argmax(-1)
        e = torch.nn.functional.one_hot(j, 3).float()
        sg = -torch.sign((al * e).sum(-1))
        gap_b = sg * (pl * e).sum(-1) - (s * e).sum(-1)
        marg_b = ((s - pl.abs() - RIM_R) + e * 9.0).min(-1).values  # lip fully on the face
        cos_b = (al * e).sum(-1).abs()
        n_b = e * sg[..., None]
        a_b = pl * (1 - e) + n_b * (s * e).sum(-1, keepdim=True)
        # ---- cylinder end face (can: only inside the raised rim)
        r, hl = s[..., 0], s[..., 1]
        sgz = -torch.sign(al[..., 2])
        end = self.is_cyl & (al[..., 2].abs() > 0.7071)
        d_xy = pl[..., :2].norm(dim=-1)
        cap = (self.neck[..., 1] > 0) & (sgz > 0)  # bottle: only the top of the cap
        r_in = torch.where(self.has_rim & (sgz > 0), r * RIM_IN, torch.where(cap, self.neck[..., 0], r))
        h_e = hl + torch.where(cap, self.neck[..., 1], torch.zeros_like(hl))
        gap_e = sgz * pl[..., 2] - h_e
        marg_e = r_in - d_xy - RIM_R
        n_e = torch.stack([torch.zeros_like(sgz), torch.zeros_like(sgz), sgz], -1)
        a_e = torch.cat([pl[..., :2], (sgz * h_e)[..., None]], -1)
        # ---- curved surface: sphere, capsule, cylinder side
        c = torch.where(self.is_sph, torch.zeros_like(hl), torch.where(self.is_cap, pl[..., 2].clamp(-1, 1).clamp(-hl, hl), pl[..., 2]))
        v = pl - torch.stack([torch.zeros_like(c), torch.zeros_like(c), c], -1)
        rho = v.norm(dim=-1).clamp(min=1e-6)
        n_r = v / rho[..., None]
        gap_r = rho - r
        marg_r = torch.where(self.is_cyl, hl - pl[..., 2].abs() - RIM_R, big)
        dev_r = RIM_R**2 / (2 * r.clamp(min=1e-4))  # sagitta of the surface under the lip
        cos_r = -(al * n_r).sum(-1)
        a_r = n_r * r[..., None] + torch.stack([torch.zeros_like(c), torch.zeros_like(c), c], -1)
        flat = self.is_box | end
        gap = torch.where(self.is_box, gap_b, torch.where(end, gap_e, gap_r)) - TIP_R
        cosang = torch.where(self.is_box, cos_b, torch.where(end, al[..., 2].abs(), cos_r))
        marg = torch.where(self.is_box, marg_b, torch.where(end, marg_e, marg_r))
        dev = torch.where(flat, torch.zeros_like(dev_r), dev_r)
        nrm = torch.where(self.is_box[..., None], n_b, torch.where(end[..., None], n_e, n_r))
        anc = torch.where(self.is_box[..., None], a_b, torch.where(end[..., None], a_e, a_r))
        over = marg > -RIM_R  # tip centre is over the face (for the crush test)
        ok = (marg >= 0) & (dev <= MAX_DEV) & (cosang > SEAL_TILT_COS) & self.present & ~self.crushed
        return gap, ok, anc, nrm, over

    def pickable(self):
        """can this object seal at all in its current pose (size + rim), ignoring where the cup is"""
        s = self.size
        up = quat_to_mat(self.obj_pose()[1])[..., 2, 2].abs() > 0.7071
        box = (s.min(-1).values >= RIM_R)  # conservative: every face takes the lip
        r, hl = s[..., 0], s[..., 1]
        curved = RIM_R**2 / (2 * r.clamp(min=1e-4)) <= MAX_DEV
        cyl = torch.where(up, torch.where(self.has_rim, r * RIM_IN, r) >= RIM_R + 0.003, curved & (hl >= RIM_R))
        ok = torch.where(self.is_box, box, torch.where(self.is_cyl, cyl, curved))
        return ok & self.present & ~self.crushed

    def _measure(self):
        q = self.jq[:, :NJ]
        self.tcp, self.axis, self.fk_now = self.kin.tcp(q)  # rigid flange point = cup tip at full extension
        self.c_wall, self.c_static = self.kin.clearance(self.fk_now)
        self.x_pl, self.xd_pl = self.jq[:, NJ], self.jqd[:, NJ]  # plunger compression (sim-only, no sensor on the robot)
        self.tip = self.bq[:, self.b_tip, :3]
        self.lip = self.tip + self.axis * TIP_R  # point of the cup that touches
        self.obj_p, self.obj_q = self.obj_pose()
        self.tops, self.top_n = self.top_points()
        i = torch.where(self.ever, self.held, self.target)  # the object the episode is about
        g = lambda a: a[self.ar, i]
        self.o_p, self.o_top, self.o_n, self.o_size = g(self.obj_p), g(self.tops), g(self.top_n), g(self.size)
        self.o_v = self.bqd[self.ar, self.b_obj[i]]
        d = self.obj_p[..., :2] - self.bin_xy[:, None]
        # between the walls and well below their top (0.30 m). Until 2026-12-24 this asked for 30 mm to the wall: balls and capsules
        # that rolled against it counted as dropped (35 of 38 'drops')
        self.in_bin_all = (d.abs() < self.bin_half[:, None]).all(-1) & (self.obj_p[..., 2] < self.bin_z)
        self.in_bin = g(self.in_bin_all)

    # ------------------------------------------------------------------------------------------------ reset + DR
    def reset(self, mask):
        k = int(mask.sum())
        if k == 0:
            return
        dev = self.dev
        q0 = torch.tensor(B.Q_START, dtype=torch.float32, device=dev) + (self._rand(k, NJ) - 0.5) * np.radians(8.0)
        self._sample_dr(mask, k)
        q0 = self._start(mask, k, q0)
        size = self.size[mask]  # (k,K,3)
        # ---- which objects are on the table
        npres = torch.randint(self.n_present[0], self.n_present[1] + 1, (k,), device=dev, generator=self.g)
        rank = self._rand(k, K).argsort(1).argsort(1)
        present = rank < npres[:, None]
        lying = self.is_cap.expand(k, K) | (self.is_cyl & ~self.has_rim & ~self.flat & (self._rand(k, K) < 0.3))
        r, hl = size[..., 0], size[..., 1]
        box_r = size[..., :2].norm(dim=-1)
        brad = torch.where(self.is_box, box_r, torch.where(lying, hl + r, r))  # footprint radius
        zc = torch.where(self.is_box, size[..., 2], torch.where(self.is_sph | lying, r, hl))
        # ---- clutter layout: sequential best-of-24 placement (largest clearance to the objects already down)
        xy = torch.zeros(k, K, 2, device=dev)
        lo = torch.tensor([TABLE_X[0], TABLE_Y[0]], device=dev)
        hi = torch.tensor([TABLE_X[1], TABLE_Y[1]], device=dev)
        order = torch.randperm(K, device=dev, generator=self.g).tolist()
        placed = []
        for i in order:
            cand = lo + self._rand(k, 24, 2) * (hi - lo)
            if placed:
                pj = torch.tensor(placed, device=dev)
                dist = (cand[:, :, None] - xy[:, None, pj]).norm(dim=-1) - brad[:, None, pj] - brad[:, i, None, None]
                dist = torch.where(present[:, None, pj], dist, torch.full_like(dist, 9.0)).min(-1).values
                # prefer tight but non-overlapping spots: clutter, not a grid
                score = torch.where(dist > 0.004, -dist, dist - 9.0)
                best = self._spot(mask, cand, brad[:, i], score).argmax(1)
            else:
                best = self._spot(mask, cand, brad[:, i], torch.zeros(k, 24, device=dev)).argmax(1)
            xy[:, i] = cand[torch.arange(k, device=dev), best]
            placed.append(i)
        base = torch.zeros(k, K, device=dev)
        if self.diverse:
            present, base = self._arrange(mask, k, size, present, lying, xy, brad, zc, order)
        yaw = (self._rand(k, K) - 0.5) * 2 * np.pi
        qz = torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.cos(yaw / 2)], -1)
        qy90 = torch.tensor([0.0, 0.7071068, 0.0, 0.7071068], device=dev).expand(k, K, 4)
        quat = torch.where(lying[..., None], quat_mul(qz, qy90), qz)
        pos = torch.cat([xy, (zc + base)[..., None] + 0.001 + 0.001 * (base[..., None] > 0)], -1)
        park = torch.zeros(k, K, 3, device=dev)
        park[..., 0] = PARK[0] + 0.25 * torch.arange(K, device=dev)
        park[..., 1] = PARK[1]
        park[..., 2] = -0.12 + zc + 0.001
        pos = torch.where(present[..., None], pos, park)
        obj = torch.cat([pos, quat], -1)  # (k,K,7)
        self.jq[mask] = torch.cat([q0, torch.zeros(k, 1, device=dev), obj.reshape(k, -1)], 1)
        self.jqd[mask] = 0.0
        bq = self.bq[mask]
        bq[:, self.b_obj[0]:self.b_obj[0] + K] = obj
        self.bq[mask] = bq
        self.bqd[mask] = 0.0
        self.present[mask], self.lying[mask], self.crushed[mask] = present, lying, False
        for a in (self.q_tgt, self.q_cmd, self.q_drive, self.q_prev, self.q_tick_prev):
            a[mask] = q0
        for a in (self.v_drive, self.vbuf, self.suction, self.prev_a, self.blocked, self.a1, self.a2, self.on_time, self.x_max,
                  self.v_ref_prev, self.ep_vmax, self.ep_viol, self.ep_taumax):
            a[mask] = 0.0
        self.q_start[mask] = q0
        self.t_seal[mask] = 0
        self.t_rel[mask] = 0
        self.a1[mask, 6] = -1.0
        self.a2[mask, 6] = -1.0
        self.off_time[mask] = 9.0
        self.latched[mask], self.ever[mask], self.crush_evt[mask] = False, False, False
        self.t[mask] = 0
        # ---- target: the pickable object nearest to where the cup starts (a rule both cameras can see)
        tcp0, _, _ = self.kin.tcp(q0)
        pk = self.pickable()[mask]
        none = ~pk.any(1)
        d = (xy - tcp0[:, None, :2]).norm(dim=-1)
        d = torch.where(pk, d, torch.full_like(d, 9.0))
        if self.only_box: d[:, self.CR] = torch.where(pk[:, self.CR], d[:, self.CR] - 5.0, d[:, self.CR])  # tests: the empty box whenever it is on the table
        self.target[mask] = d.argmin(1)
        self.held[mask] = self.target[mask]
        self.no_target = getattr(self, "no_target", torch.zeros(self.n, dtype=torch.bool, device=dev))
        self.no_target[mask] = none
        if self.cams:
            self.resample_camera_jitter(mask)
        self._measure()
        self.tip_prev[mask] = self.tcp[mask]
        self.phi[mask] = self._potential()[mask]

    # hooks, see full_run.py
    def _start(self, mask, k, q0): return q0  # arm pose at the start
    def _spot(self, mask, cand, brad, score): return score  # score of the places an object may stand
    def _end(self, done, info): self.reset(done)

    def _sample_dr(self, mask, k):
        for name, (nom, lo, hi, _, _) in DR_TABLE.items():
            self.p[name][mask] = lo + self._rand(k) * (hi - lo) if self.dr else nom
        p, c = self.p, self.cfg
        if self.dr:
            self.p["prop_age"][mask] = (self._rand(k) < 0.5).float()
            self.enc_bias[mask] = (self._rand(k, NJ) * 2 - 1) * ENC_BIAS
            size = self.sz_lo + self._rand(k, K, 3) * (self.sz_hi - self.sz_lo)
            if self.diverse: size = self._sizes(size, k)
            mass = (self.mass_lo + self._rand(k, K) * (self.mass_hi - self.mass_lo)) * p["obj_mass_mult"][mask, None]
        else:
            self.enc_bias[mask] = 0.0
            size = self.sz_nom.repeat(k, 1, 1)
            mass = (0.5 * (self.mass_lo + self.mass_hi)).repeat(k, 1)
        self.size[mask], self.mass[mask] = size, mass
        # ---- place goal + perception offset
        if self.dr:
            side = torch.where(self._rand(k) < 0.5, -1.0, 1.0)
            bxy = torch.stack([self._u(*BIN_X, k), side * self._u(*BIN_ABS_Y, k)], 1)
            self.perc_bias[mask] = (self._rand(k, 3) * 2 - 1) * torch.tensor(PERC_BIAS, device=self.dev)
        else:
            bxy = torch.tensor(BIN_XY, dtype=torch.float32, device=self.dev).repeat(k, 1)
            self.perc_bias[mask] = 0.0
        self.bin_xy[mask] = bxy
        xf = self.m_xf[mask]
        xf[:, self.s_bin, :2] = self.bin_xf0 + (bxy - torch.tensor(BIN_XY, dtype=torch.float32, device=self.dev))[:, None]
        self.m_xf[mask] = xf
        d3 = torch.cat([self.bin_xy - torch.tensor(BIN_XY, dtype=torch.float32, device=self.dev), torch.zeros(self.n, 1, device=self.dev)], 1)
        self.kin.bin_c = (self.kin_bin0[None] + d3[:, None])[:, None]  # (N,1,4,3): per-world bin walls in the safety filter
        self.dead[mask] = (p["dead"][mask] / DT_PHYS).round().long()
        self.vmax[mask, 0] = c["vmax"] * p["vmax_mult"][mask]
        self.amax[mask, 0] = c["amax"] * p["amax_mult"][mask]
        self.sw_tick = ((p["infer"] - DT_DEC) / DT_CMD).round().clamp(0, TICKS).long()
        self.m_arm[mask, :NJ] = p["armature"][mask, None].expand(k, NJ)
        self.m_damp[mask, :NJ] = self.damp0 * p["damping_mult"][mask, None]
        self.m_fric[mask, :NJ] = self.fric0 * p["friction_mult"][mask, None]
        kpl = PLUNGER["k"] * p["plunger_k_mult"][mask]
        self.m_stiff[mask, NJ] = kpl
        self.m_rest[mask, NJ] = -PLUNGER["preload"] * p["plunger_pre_mult"][mask] / kpl
        # ---- objects: geometry, inertia, friction, colour
        r, hl = size[..., 0], size[..., 1]
        I_box = mass[..., None] / 3.0 * torch.stack([size[..., 1]**2 + size[..., 2]**2, size[..., 0]**2 + size[..., 2]**2,
                                                     size[..., 0]**2 + size[..., 1]**2], -1)
        L = 2 * hl + torch.where(self.is_cap, r, torch.zeros_like(r))  # capsule ~ cylinder of the same volume length
        Ixx = mass * (3 * r**2 + L**2) / 12.0
        I_cyl = torch.stack([Ixx, Ixx, 0.5 * mass * r**2], -1)
        I_sph = (0.4 * mass * r**2)[..., None].expand(-1, -1, 3)
        I = torch.where(self.is_box[..., None], I_box, torch.where(self.is_sph[..., None], I_sph, I_cyl))
        self.I_mean[mask] = I.mean(-1)
        sl = slice(int(self.b_obj[0]), int(self.b_obj[0]) + K)

        def put(dst, val):  # (N,nb,...) slice assignment through the world mask
            a = dst[mask]
            a[:, sl] = val
            dst[mask] = a

        put(self.m_mass, mass)
        put(self.m_imass, 1.0 / mass)
        put(self.m_inertia, torch.diag_embed(I))
        put(self.m_iinertia, torch.diag_embed(1.0 / I))
        sc = self.m_scale[mask]
        sc[:, self.s_obj] = size
        sc[:, self.s_rim] = torch.stack([r, r, hl], -1)[:, [i for i, s in enumerate(SLOTS) if s.get("rim")][0]]
        if self.neck_i:
            nr, nh = self._u(*NECK_R, k, len(self.neck_i)), self._u(*NECK_HL, k, len(self.neck_i))
            nk = self.neck[mask]; nk[:, self.neck_i] = torch.stack([nr, 2 * nh], -1); self.neck[mask] = nk
            sc[:, self.s_neck] = torch.stack([nr, nh, torch.zeros_like(nr)], -1)
            xf = self.m_xf[mask]; xf[:, self.s_neck, 2] = hl[:, self.neck_i] + nh; self.m_xf[mask] = xf
        self.m_scale[mask] = sc
        mu = self.m_mu[mask]
        mu[:, self.s_obj] = self.mu0 * p["obj_fric_mult"][mask, None]
        self.m_mu[mask] = mu
        ro = self.m_roll[mask]
        ro[:, self.s_obj] = torch.where(self.is_box, ro[:, self.s_obj], p["roll_fric"][mask, None].expand(k, K))
        self.m_roll[mask] = ro
        if self.dr:
            col = self.color0 * self._u(B.COLOR_MULT[0], B.COLOR_MULT[1], k, self.ns, 3)
            col[:, self.s_obj] = self._u(B.OBJ_COLOR[0], B.OBJ_COLOR[1], k, K, 3)
            col[:, self.s_table] = self.color0[self.s_table] * self._u(0.85, 1.0, k, 1, 1)  # table stays white: shade only
            col[:, self.s_bin] = self.color0[self.s_bin] * self._u(0.75, 1.2, k, 1, 1)  # bin stays cardboard: shade only
            ci = self.s_obj[self.cardboard]  # boxes stay brown cardboard: hue from the scene, shade free
            col[:, ci] = self.color0[ci] * self._u(0.75, 1.2, k, len(ci), 1)
            if self.diverse: col = self._paint(mask, k, col)
            self.m_color[mask] = col.clamp(0, 1)
        else:
            self.m_color[mask] = self.color0
        self._dirty = True

    def push_model(self):
        if self._dirty:
            F = newton.ModelFlags
            self.solver.notify_model_changed(F.JOINT_DOF_PROPERTIES | F.BODY_INERTIAL_PROPERTIES | F.SHAPE_PROPERTIES)
            self._dirty = False

    def _potential(self):
        d_reach = (self.lip - self.o_top).norm(dim=1)
        d_xy = (self.o_p[:, :2] - self.bin_xy).norm(dim=1)
        lift = (self.o_p[:, 2] / (Z_CARRY - 0.06)).clamp(0, 1)
        carry = 1.0 * lift + 2.0 * lift * (1 - (d_xy / 0.45).clamp(0, 1))
        return torch.where(self.ever, carry, -d_reach)

    # ------------------------------------------------------------------------------------------------ suction, crush
    def _seal_tick(self):
        """once per command tick (10 ms): new seals and crushing"""
        p = self.p
        tip = self.bq[:, self.b_tip, :3]
        axis = quat_rot(self.bq[:, self.b_tcp, 3:], self._ez.expand(self.n, 3))
        x = self.jq[:, NJ]
        gap, ok, anc, nrm, over = self.seal_eval(tip, axis)
        touching = (gap < SEAT_TOL) & self.present
        # ---- crush: the empty box caves in when the plunger force on its face exceeds what it takes
        kpl = PLUNGER["k"] * p["plunger_k_mult"]
        bottom = x > PLUNGER["travel"] - 3e-4
        force = PLUNGER["preload"] * p["plunger_pre_mult"] + kpl * x.clamp(min=0) + BOTTOM_F * bottom.float()
        cr = touching[:, self.CR] & over[:, self.CR] & ~self.crushed[:, self.CR] & (force > p["crush_f"]) & ~(self.latched & (self.held == self.CR) & (x < 5e-4))
        if bool(cr.any()):
            self.crushed[:, self.CR] |= cr
            self.crush_evt |= cr
            self.size[:, self.CR, 2] = torch.where(cr, self.size[:, self.CR, 2] * 0.55, self.size[:, self.CR, 2])
            self.m_scale[:, self.s_obj[self.CR]] = self.size[:, self.CR]
            self.latched &= ~(cr & (self.held == self.CR))
            self._dirty = True
        self._st["bottom_ticks"] += bottom.sum()
        # ---- seal: lip seated on a surface it can conform to, vacuum up, slow enough
        v_tip = self.bqd[:, self.b_tip, :3]
        seated = touching & ok & (x >= PLUNGER["seal_x"] * p["seat_mult"])[:, None] & ~self.crushed
        v_obj = self.bqd[:, self.b_obj[0]:self.b_obj[0] + K, :3]
        slow = (v_tip[:, None] - v_obj).norm(dim=-1) < (SEAL_VEL * p["seal_vel_mult"])[:, None]
        cand = seated & slow
        score = torch.where(cand, gap, torch.full_like(gap, 9.0))
        best = score.argmin(1)
        on = self.suction > 0.5
        seal = on & (self.on_time >= p["onset"]) & ~self.latched & cand.any(1)
        self.held = torch.where(seal, best, self.held)
        self.anchor_l = torch.where(seal[:, None], anc[self.ar, best], self.anchor_l)
        self.normal_l = torch.where(seal[:, None], nrm[self.ar, best], self.normal_l)
        self.latched |= seal
        return seal

    def _suction_wrench(self):
        """every physics step: force/torque-capped compliant attachment between the cup lip and the held object's contact
        point; the reaction goes into the plunger tip (and through the spring / end stop into the arm)"""
        p = self.p
        on = self.suction > 0.5
        self.on_time = torch.where(on, self.on_time + DT_PHYS, torch.zeros_like(self.on_time))
        self.off_time = torch.where(on, torch.zeros_like(self.off_time), self.off_time + DT_PHYS)
        hold = on | (self.off_time < p["release"])
        bi = self.b_obj[self.held]
        o = self.bq[self.ar, bi]
        op, oq = o[:, :3], o[:, 3:]
        anchor = op + quat_rot(oq, self.anchor_l)
        n_w = quat_rot(oq, self.normal_l)
        tip = self.bq[:, self.b_tip, :3]
        axis = quat_rot(self.bq[:, self.b_tcp, 3:], self._ez.expand(self.n, 3))
        lip = tip + axis * TIP_R
        v_lip = self.bqd[:, self.b_tip, :3]
        ov = self.bqd[self.ar, bi]
        v_anc = ov[:, :3] + torch.cross(ov[:, 3:], anchor - op, dim=-1)
        gap = lip - anchor
        self.latched = self.latched & hold & (gap.norm(dim=1) < BREAK_DIST)
        # gains capped by the held object's mass / inertia (critically damped, bandwidth <= SUC_W): the explicit spring-damper
        # is unstable at 2 ms for a 6 g box with the fixed gains (c dt / m = 3)
        m_o, I_o = self.mass[self.ar, self.held], self.I_mean[self.ar, self.held]
        ks = torch.minimum(SUC_K * p["suc_k_mult"], m_o * SUC_W**2)
        cs = 2.0 * torch.sqrt(ks * m_o)
        kw = torch.minimum(torch.full_like(I_o, SUC_KW), I_o * SUC_W**2)
        cw = 2.0 * torch.sqrt(kw * I_o)
        F = ks[:, None] * gap + cs[:, None] * (v_lip - v_anc)
        if SUC_IMPLICIT:  # the cup sits off the centre of mass: sideways it feels up to 5x less than the object's mass, and the gains
            # above (sized for the mass alone) then blow up at 2 ms: light standing bottles were flung off the cup. Implicit step instead
            R = quat_to_mat(oq)
            Ii = R @ self.m_iinertia[self.ar, bi] @ R.transpose(1, 2)
            r_ = anchor - op
            X = torch.zeros(self.n, 3, 3, device=self.dev)
            X[:, 0, 1], X[:, 0, 2], X[:, 1, 0], X[:, 1, 2], X[:, 2, 0], X[:, 2, 1] = -r_[:, 2], r_[:, 1], r_[:, 2], -r_[:, 0], -r_[:, 1], r_[:, 0]
            E3 = torch.eye(3, device=self.dev)
            W = E3 / m_o[:, None, None] - X @ Ii @ X
            g = DT_PHYS * (cs + DT_PHYS * ks)
            F = torch.linalg.solve(E3 + g[:, None, None] * W, (F + DT_PHYS * ks[:, None] * (v_lip - v_anc))[:, :, None]).squeeze(-1)
        F = F * torch.clamp((F_MAX * p["fmax_mult"])[:, None] / F.norm(dim=1, keepdim=True).clamp(min=1e-6), max=1.0)
        t_al = kw[:, None] * torch.cross(n_w, -axis, dim=-1) - cw[:, None] * ov[:, 3:]
        if SUC_IMPLICIT:
            t_al = torch.linalg.solve(E3 + (DT_PHYS * (cw + DT_PHYS * kw))[:, None, None] * Ii, t_al[:, :, None]).squeeze(-1)
        m = self.latched[:, None].float()
        self.bf[self.ar, bi] = torch.cat([F, torch.cross(anchor - op, F, dim=-1) + t_al], 1) * m
        self.bf[:, self.b_tip] = torch.cat([-F, torch.cross(lip - tip, -F, dim=-1) - t_al], 1) * m

    # ------------------------------------------------------------------------------------------------ step
    def _filter(self, q_step):
        """batched realsim.safety.SafetyFilter + command acceleration limit: speed, slew, joint limits, clearance"""
        M, WM, KS = B.MARGIN, B.WALL_MARGIN, B.K_STOP
        dq = q_step - self.q_cmd
        mx = dq.abs().max(1, keepdim=True).values
        dq = dq * torch.clamp(V_CMD * DT_CMD / mx.clamp(min=1e-9), max=1.0)
        dv = dq / DT_CMD - self.v_ref_prev  # slew: the drive's tracking law overshoots on velocity steps
        dv = dv * torch.clamp(A_CMD * DT_CMD / dv.abs().max(1, keepdim=True).values.clamp(min=1e-9), max=1.0)
        dq = (self.v_ref_prev + dv) * DT_CMD
        qn = torch.maximum(torch.minimum(self.q_cmd + dq, torch.maximum(self.kin.hi, self.q_cmd)), torch.minimum(self.kin.lo, self.q_cmd))
        dq = qn - self.q_cmd

        def clr(q):
            p, _, fk = self.kin.tcp(q)
            w, st = self.kin.clearance(fk)
            return torch.minimum(st, w - (WM - M)), p

        c0, p0 = clr(self.q_cmd)
        out, done = self.q_cmd.clone(), torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        for al in (1.0, 0.5, 0.25):
            c1, p1 = clr(self.q_cmd + al * dq)
            ok = ((c1 >= M + KS * (p1 - p0).norm(dim=1) / DT_CMD) | (c1 >= c0 + 1e-5)) & ~done
            out = torch.where(ok[:, None], self.q_cmd + al * dq, out)
            done |= ok
            if bool(done.all()):
                break
        moving = dq.abs().max(1).values > 1e-7
        self.blocked += (~done & moving).float()
        self.v_ref_prev = (out - self.q_cmd) / DT_CMD
        return out

    def step(self, action):
        a = action.clamp(-1, 1)
        self.push_model()
        was_ever = self.ever.clone()
        self.blocked.zero_()
        self.crush_evt.zero_()
        new_seal = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        da = self.amax * DT_PHYS
        ar = self.ar
        self.res_avg.zero_()
        self.grav_avg.zero_()
        kp, kd = self.kp * self.p["gain_scale"][:, None], self.kd * self.p["gain_scale"][:, None]
        for k in range(TICKS):
            act = torch.where((k >= self.sw_tick)[:, None], self.a1, self.a2)
            self.suction = (act[:, 6] > 0).float()
            q_step = self.q_cmd + act[:, :NJ] * (DQ_ACT / TICKS)
            q_new = self._filter(q_step)
            v_ref = (q_new - self.q_cmd) / DT_CMD
            self.q_cmd = q_new
            q_fb = self.jq[:, :NJ].clone()
            self.q_tick_prev = self.q_prev
            qd_fb = (q_fb - self.q_prev) / DT_CMD
            self.q_prev = q_fb
            # Pi stream law with the reference sampled at t + lead (realsim/twin.py); the ramp reference extrapolates linearly
            v_cmd = self.vff * v_ref - self.k0 * (q_fb - self.q_cmd - v_ref * self.lead) - self.k1 * (qd_fb - v_ref)
            self._st["vsat"] += (v_cmd.abs() >= 0.98 * self.vmax).any(1).sum()
            v_cmd = torch.maximum(torch.minimum(v_cmd, self.vmax), -self.vmax) * self.vgain
            v_cmd = torch.where((self.v_drive.abs() < 0.5 * self.brk) & (v_cmd.abs() < self.brk), torch.zeros_like(v_cmd), v_cmd)
            new_seal |= self._seal_tick()
            for _ in range(SUB):
                self.vbuf[:, self.ptr] = v_cmd
                v_eff = self.vbuf[ar, (self.ptr - self.dead) % self.L]
                self.ptr = (self.ptr + 1) % self.L
                self.v_drive = self.v_drive + torch.maximum(torch.minimum(v_eff - self.v_drive, da), -da)
                self.q_drive = self.q_drive + self.v_drive * DT_PHYS
                qj, qdj = self.jq[:, :NJ], self.jqd[:, :NJ]
                lead = self.q_drive - qj
                over = lead.abs() > self.ferror
                self.q_drive = torch.where(over, qj + lead.clamp(-self.ferror, self.ferror), self.q_drive)
                self.v_drive = torch.where(over & (torch.sign(self.v_drive) == torch.sign(lead)), torch.zeros_like(lead), self.v_drive)
                tau = kp * (self.q_drive - qj) - kd * (qdj - self.v_drive) + self.bias[:, :NJ]
                self._st["tausat"] += (tau.abs() > self.tau_max).any(1).sum()
                self._st["ferror"] += over.any(1).sum()
                self._st["max_tau"] = torch.maximum(self._st["max_tau"], tau.abs().max())
                self.ep_taumax = torch.maximum(self.ep_taumax, tau.abs().max(1).values)
                self.jf[:, :NJ] = tau.clamp(-self.tau_max, self.tau_max)
                self.res_avg += self.jf[:, :NJ] / (TICKS * SUB)
                self.grav_avg += self.bias[:, :NJ] / (TICKS * SUB)
                self.state.clear_forces()
                self._suction_wrench()
                self._phys_step()
            self._st["ticks"] += self.n
            qd_now = self.jqd[:, :NJ].abs().max(1).values
            self._st["max_qd"] = torch.maximum(self._st["max_qd"], qd_now.max())
            self.ep_vmax = torch.maximum(self.ep_vmax, qd_now)
            self.ep_viol += (qd_now > V_SAFE).float()
            self.x_max = torch.maximum(self.x_max, self.jq[:, NJ])
        self.ever |= new_seal
        self.t += 1
        first_seal = self.ever & ~was_ever
        self.t_seal = torch.where(first_seal, self.t, self.t_seal)
        self.q_seal = torch.where(first_seal[:, None], self.jq[:, :NJ], self.q_seal)
        rel_now = self.ever & ~self.latched & (self.t_rel == 0)
        self.t_rel = torch.where(rel_now, self.t, self.t_rel)
        self.q_rel = torch.where(rel_now[:, None], self.jq[:, :NJ], self.q_rel)
        self._measure()
        self._st["max_x"] = torch.maximum(self._st["max_x"], self.x_pl.max())
        self._st["min_wall"] = torch.minimum(self._st["min_wall"], self.c_wall.min())
        self._st["min_static"] = torch.minimum(self._st["min_static"], self.c_static.min())

        # ---- reward
        phi = self._potential()
        r = torch.where(self.ever == was_ever, 4.0 * (phi - self.phi), torch.zeros_like(phi))
        self.phi = phi
        r = r + 2.0 * (self.ever & ~was_ever).float()
        r = r - TIME_COST - 0.002 * (a[:, :NJ] - self.prev_a[:, :NJ]).pow(2).sum(1) - 0.02 * (self.blocked > 0).float()
        r = r - 0.1 * (self.jqd[:, :NJ].abs().max(1).values > 0.9 * V_SAFE).float()  # keep clear of the measured-speed limit
        r = r - 0.2 * (self.x_pl > PLUNGER["travel"] - 5e-4).float()  # riding the end stop: the arm is rigid against the object
        speed = self.o_v[:, :3].norm(dim=1)
        crushed = self.crush_evt.clone()
        success = self.ever & ~self.latched & self.in_bin & (speed < 0.2) & ~crushed
        dropped = self.ever & ~self.latched & ~self.in_bin & (self.o_p[:, 2] < 0.06) & (speed < 0.2)
        off = (self.o_p[:, 2] < -0.05) | (self.o_p[:, :2].abs().max(1).values > 1.0)
        r = r + 10.0 * success.float() - 3.0 * (dropped | off | crushed).float()
        timeout = self.t >= self.ep_len
        fail = dropped | off | crushed
        done = success | fail | timeout
        info = dict(success=success, sealed=self.ever.clone(), timeout=timeout & ~(success | fail), dropped=(dropped | off) & ~crushed,
                    crushed=crushed, type=self.gt[0][torch.where(self.ever, self.held, self.target)], slot=torch.where(self.ever, self.held, self.target),
                    x_max=self.x_max.clone(), t_seal=self.t_seal.clone(), t_rel=self.t_rel.clone(), t=self.t.clone(),
                    ep_vmax=self.ep_vmax.clone(), ep_viol=self.ep_viol.clone(), ep_taumax=self.ep_taumax.clone(),
                    q_start=self.q_start.clone(), q_seal=self.q_seal.clone(), q_rel=self.q_rel.clone())
        self.prev_a = a.clone()
        self.a2, self.a1 = self.a1, a.clone()
        self._end(done, info)
        return r, done, info

    # ------------------------------------------------------------------------------------------------ observations
    def _enc(self, q):
        return q + self.enc_bias + torch.randn(self.n, NJ, device=self.dev, generator=self.g) * self.p["enc_noise"][:, None]

    def obs_priv(self):
        """teacher: privileged simulator state"""
        q, qd = self.jq[:, :NJ], self.jqd[:, :NJ]
        dr = torch.stack([(self.p[k] - DR_TABLE[k][0]) / (0.5 * (DR_TABLE[k][2] - DR_TABLE[k][1])) for k in PRIV_DR], 1)
        i = torch.where(self.ever, self.held, self.target)
        g = lambda a: a[self.ar, i]
        kpl = PLUNGER["k"] * self.p["plunger_k_mult"]
        x_crush = ((self.p["crush_f"] - PLUNGER["preload"] * self.p["plunger_pre_mult"]) / kpl).clamp(0, PLUNGER["travel"])
        is_cr = g(self.can_crush.expand(self.n, K)).float()
        # object positions as perceived: common calibration offset + per-frame noise (the pick normal, the plunger and the
        # seal flags stay exact: they are teacher-only signals anyway)
        nz = lambda *sh: torch.randn(*sh, device=self.dev, generator=self.g) * self.p["perc_noise"].view(-1, *([1] * (len(sh) - 1)))
        e_t = self.perc_bias + nz(self.n, 3)
        o_top, o_p = self.o_top + e_t, self.o_p + e_t
        rel_all = (self.obj_p + self.perc_bias[:, None] + nz(self.n, K, 3) - self.lip[:, None]) * self.present[..., None]
        return torch.cat([
            q, qd, self.q_cmd - q,  # 18
            self.tcp, self.axis,  # 6
            (self.x_pl[:, None] * 100), (self.xd_pl[:, None] * 5).clamp(-3, 3),  # 2 plunger compression [cm], rate
            o_top - self.lip, self.o_n, o_p, self.o_v,  # 15 pick point, its normal, object pose + twist
            torch.cat([self.bin_xy - o_p[:, :2], (Z_CARRY - o_p[:, 2:3])], 1),  # 3
            self.bin_xy, self.bin_xy - self.tcp[:, :2],  # 4 place goal (commanded, exact)
            self.type_1h[i], self.o_size * 20, g(self.has_rim.expand(self.n, K)).float()[:, None], g(self.lying).float()[:, None],  # 9
            is_cr[:, None], (is_cr * x_crush * 100)[:, None], g(self.crushed).float()[:, None], g(self.mass)[:, None] * 5,  # 4
            self.latched[:, None].float(), self.ever[:, None].float(), self.suction[:, None],  # 3
            (self.on_time[:, None] / 0.4).clamp(max=1), (self.off_time[:, None] / 0.2).clamp(max=1),  # 2
            self.c_wall[:, None].clamp(max=0.3), self.c_static[:, None].clamp(max=0.3), self.in_bin[:, None].float(),  # 3
            self.a1, self.a2,  # 14
            (self.t[:, None] / EP_LEN).float(), (self.blocked[:, None] / TICKS),  # 2
            self.enc_bias * 100,  # 6
            dr,  # 19
            rel_all.flatten(1), self.present.float(),  # 32 the clutter
        ], 1)

    def obs_prop(self):
        """student proprioception + goal (28): encoder q (noise, bias, 0-1 tick old), qd estimate, command lead, suction
        command, previous action, commanded bin centre xy. NO plunger compression: the robot has no sensor on the plunger."""
        q_true = torch.where((self.p["prop_age"] > 0.5)[:, None], self.q_prev, self.jq[:, :NJ])
        q = self._enc(q_true)
        qd = (self.jq[:, :NJ] - self.q_prev) / DT_CMD
        return torch.cat([q, qd, self.q_cmd - q, self.suction[:, None], self.a1, self.goal_xy], 1)

    # ------------------------------------------------------------------------------------------------ cameras
    def _init_cameras(self, cameras):
        """Per camera: a small bound sensor that only supplies the per-world camera poses, and an unbound renderer that
        draws one light group (n / LIGHT_GROUPS worlds) per call, so every world is traced once per frame."""
        from newton._src.render.types import RenderConfig
        from newton.sensors import SensorCamera

        n = self.n
        G = min(LIGHT_GROUPS, n)
        self.light_group = torch.arange(n, device=self.dev) % G
        self.light = [None] * G
        self.group_idx = [torch.nonzero(self.light_group == gi).flatten() for gi in range(G)]
        for name, pat, fovy in (("wrist", "*wrist_d405", 58.0), ("zed", "*zed", ZED_FOVY)):
            if name not in cameras:
                continue
            W, H = cameras[name]
            pose = SensorCamera(self.model, cameras=pat, width=16, height=16)
            assert pose.view_count == n
            ren = SensorCamera(self.model, default_render_config=RenderConfig(enable_shadows=True))
            ren.create_default_light(enable_shadows=True)
            rays = SensorCamera.compute_camera_rays_pinhole(W, H, fov=float(np.radians(fovy)), device=self.model.device)
            grp = []
            for gi in range(G):
                k = len(self.group_idx[gi])
                X = torch.zeros(k, 7, device=self.dev)
                grp.append(dict(X=X, X_wp=wp.from_torch(X, dtype=wp.transformf), img=ren.allocate_image_color(k, W, H),
                                idx=ren.allocate_image_shape_index(k, W, H), wi=wp.from_torch(self.group_idx[gi].to(torch.int32).contiguous(), dtype=wp.int32)))
            self.cams[name] = dict(pose=pose, ren=ren, rays=rays, wh=(W, H), grp=grp)
        self.cam_jit = {k: torch.zeros(n, 6, device=self.dev) for k in self.cams}  # extrinsic error (pos, rotvec) in the camera frame
        self.resample_lights()

    def resample_lights(self):
        """one directional, shadow-casting light per light group (the renderer has one light per call, so the worlds are
        rendered in LIGHT_GROUPS passes): azimuth free, elevation / intensity / tint / ambient randomised"""
        for gi in range(len(self.light)):
            if self.dr:
                az, el = float(self._u(0, 2 * np.pi, 1)), np.radians(float(self._u(*LIGHT_DR["elev"], 1)))
                inten, amb = float(self._u(*LIGHT_DR["intensity"], 1)), float(self._u(*LIGHT_DR["ambient"], 1))
                tint = self._u(*LIGHT_DR["tint"], 3).tolist()
            else:
                az, el, inten, amb, tint = np.radians(135.0), np.radians(55.0), 1.0, 1.0, [1.0, 1.0, 1.0]
            d = (-np.cos(el) * np.cos(az), -np.cos(el) * np.sin(az), -np.sin(el))
            self.light[gi] = dict(dir=wp.vec3f(*d), color=tuple(inten * t for t in tint), amb=amb)

    def render(self, name, shape_index=False, state=None):
        """uint8 (N,H,W,3) of camera `name` ("wrist" | "zed"), shadows on. With shape_index also the (N,H,W) shape ids."""
        c = self.cams[name]
        ren, (W, H) = c["ren"], c["wh"]
        state = self.state if state is None else state
        X = wp.to_torch(c["pose"].compute_view_transforms(state)).view(self.n, 7).clone()
        if self.dr:  # calibration error of this camera, fixed in its own frame (so the wrist error rides with the wrist)
            jit = self.cam_jit[name]
            rv = jit[:, 3:]
            ang = rv.norm(dim=1, keepdim=True).clamp(min=1e-9)
            dq = torch.cat([rv / ang * torch.sin(ang / 2), torch.cos(ang / 2)], 1)
            X = torch.cat([X[:, :3] + quat_rot(X[:, 3:], jit[:, :3]), quat_mul(X[:, 3:], dq)], 1)
        self.model.bvh_refit_shapes(state)
        rgb = torch.empty(self.n, H, W, 3, dtype=torch.uint8, device=self.dev)
        ids = torch.empty(self.n, H, W, dtype=torch.int64, device=self.dev) if shape_index else None
        for gi, L in enumerate(self.light):
            g, sel = c["grp"][gi], self.group_idx[gi]
            g["X"].copy_(X[sel])
            ren.create_default_light(enable_shadows=True, direction=L["dir"], color=L["color"])
            ren.set_ambient_light((0.2 * L["amb"], 0.2 * L["amb"], 0.225 * L["amb"]), (0.05 * L["amb"], 0.05 * L["amb"], 0.06 * L["amb"]))
            ren.update(state, camera_transforms=g["X_wp"], camera_rays=c["rays"], color_image=g["img"],
                       shape_index_image=g["idx"] if shape_index else None, world_indices=g["wi"])
            a = wp.to_torch(g["img"]).view(len(sel), H, W).to(torch.int64)
            rgb[sel] = torch.stack([(a >> sh) & 0xFF for sh in (0, 8, 16)], -1).to(torch.uint8)
            if shape_index:
                ids[sel] = wp.to_torch(g["idx"]).view(len(sel), H, W).to(torch.int64)
        return (rgb, ids) if shape_index else rgb

    def target_visibility(self, name="zed"):
        """fraction of the target object's pixels that the arm leaves visible in camera `name`, per world:
        pixels now / pixels with the arm swung out of the way (same objects, same camera). nan when the target is
        out of the image either way."""
        if not hasattr(self, "_state2"):
            self._state2 = self.model.state()
        tgt = torch.where(self.ever, self.held, self.target)
        sid = (self.s_obj[tgt] + self.ar * self.ns)[:, None, None]
        _, idx = self.render(name, shape_index=True)
        now = (idx == sid).flatten(1).sum(1).float()
        jq2 = self.jq.clone()
        jq2[:, 0] = jq2[:, 0] + np.pi  # arm to the far side of the base, behind everything on the table
        newton.eval_fk(self.model, wp.from_torch(jq2.flatten()), self.model.joint_qd, self._state2)
        _, idx = self.render(name, shape_index=True, state=self._state2)
        free = (idx == sid).flatten(1).sum(1).float()
        return torch.where(free > 20, now / free.clamp(min=1), torch.full_like(free, float("nan"))), free

    def resample_camera_jitter(self, mask):
        k = int(mask.sum())
        for name, jit in self.cam_jit.items():
            dp, dr = CAM_JIT[name]
            jit[mask, :3] = self._u(-dp, dp, k, 3) if self.dr else 0.0
            jit[mask, 3:] = self._u(-dr, dr, k, 3) if self.dr else 0.0


# ---------------------------------------------------------------------------------------------------- scripted expert
def expert_action(env, naive=False, rim_offset=0.0, perceived=True, joint_carry=True):
    """Privileged scripted pick -> carry -> release (stateless), written for cycle time inside the command envelope.
    Acts on the PERCEIVED object position (same offset as the teacher's observation) and regulates the press on the plunger
    compression, which the simulator knows exactly: 3.5 mm on rigid objects, between seating and crushing on the empty box.
    naive: treat the empty box like a rigid one. rim_offset: aim this fraction of the radius off the can's axis.
    perceived=False: use exact positions (reference)."""
    n, dev = env.n, env.dev
    tcp, axis, top, nrm = env.tcp, env.axis, env.o_top, env.o_n
    held = env.latched
    p = env.p
    if perceived:
        top = top + env.perc_bias
    kpl = PLUNGER["k"] * p["plunger_k_mult"]
    x_crush = ((p["crush_f"] - PLUNGER["preload"] * p["plunger_pre_mult"]) / kpl).clamp(0.0, PLUNGER["travel"])
    is_cr = env.can_crush[0][env.target] & (not naive)
    if rim_offset:
        off = torch.zeros_like(top)
        off[:, 0] = rim_offset * env.o_size[:, 0]
        top = top + off * env.has_rim[0][env.target][:, None].float()
    x_seat = PLUNGER["seal_x"] * p["seat_mult"]
    x_goal = torch.where(is_cr, torch.minimum(0.5 * (x_seat + x_crush), x_seat + 0.002), torch.full_like(x_crush, 0.0035))
    down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
    nrm = torch.where(nrm[:, 2:3] > 0.85, nrm, -down)  # only near-vertical approaches
    touch = top + nrm * TIP_R
    e = touch - tcp
    e_n = (e * nrm).sum(1, keepdim=True)  # < 0: tcp is above the touch point along the normal
    e_lat = e - nrm * e_n
    exy = e_lat.norm(dim=1)
    pick = ~held & ~env.ever
    T_LAT, ACC = 0.25, 0.4  # s action latency + drive dead-time, m/s^2 the command acceleration limit gives at the tcp

    def v_stop(d):
        """fastest speed from which the tcp still stops within d: d = v T_LAT + v^2 / (2 ACC)"""
        return ACC * (-T_LAT + torch.sqrt(T_LAT**2 + 2.0 * d.clamp(min=0.0) / ACC))

    def to(err, vmax=0.6, k=3.0):
        d = err.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return err / d * torch.minimum(torch.minimum(k * d, v_stop(d)), torch.full_like(d, vmax))

    # -- pick: funnel onto the pick normal (height above the surface shrinks with the lateral error), then press
    h = (3.0 * (exy - 0.004)).clamp(0.0, 0.05)[:, None]
    centred = exy < 0.006
    contact = env.x_pl > 4e-4
    d_n = (-e_n[:, 0] - 0.008).clamp(min=0.0)  # distance still to go to the (perceived) surface
    v_slow = torch.where(is_cr, torch.full_like(exy, 0.006), torch.full_like(exy, 0.015))
    v_app = torch.maximum(torch.minimum(v_stop(d_n), torch.full_like(exy, 0.25)), v_slow)
    v_servo = (4.0 * (x_goal - env.x_pl - 0.15 * env.xd_pl)).clamp(-0.02, 0.02)  # predicted over the action latency
    v_press = torch.where(contact, v_servo, v_app)[:, None] * (-nrm)
    v_pick = torch.where(centred[:, None], 3.0 * e_lat + v_press, to(e_lat + nrm * (e_n + h)))
    # -- carry: short lift, then straight to above the bin; stay outside the bin wall until high enough; release at rest
    o_h = 2.0 * ((env.o_top - env.o_p) * nrm).sum(1).abs()  # how far the object hangs below the lip
    z_carry = (BIN_WALL_TOP + 0.025 + o_h + TIP_R).clamp(max=0.44)
    dxy = env.bin_xy - tcp[:, :2]
    dist = dxy.norm(dim=1)
    z_ok = tcp[:, 2] > z_carry - 0.015
    # lift only as far as the tallest OTHER object on the table needs (privileged), not the worst case
    others = env.present.clone()
    others[env.ar, env.held] = False
    others &= (env.tops[..., :2] - tcp[:, None, :2]).norm(dim=2) < 0.13  # only what the held object can reach in the next 0.3 s
    h_other = torch.where(others, env.tops[..., 2], torch.zeros_like(env.tops[..., 2])).max(1).values
    lifted = tcp[:, 2] > h_other + 0.02 + o_h + TIP_R
    near_wall = dist < BIN_HALF + 0.11
    go_xy = lifted & (z_ok | ~near_wall)
    # arc around the base (polar error), not the chord: the chord folds the arm and pushes the elbow into the back-wall margin
    r_t, r_b = tcp[:, :2].norm(dim=1).clamp(min=1e-3), env.bin_xy.norm(dim=1)
    rh = tcp[:, :2] / r_t[:, None]
    th = torch.stack([-rh[:, 1], rh[:, 0]], 1)
    dth = torch.atan2(env.bin_xy[:, 1], env.bin_xy[:, 0]) - torch.atan2(tcp[:, 1], tcp[:, 0])
    dth = torch.atan2(torch.sin(dth), torch.cos(dth))
    # stopped by the clearance margin while still low (a link next to the bin wall): climb straight up first
    go_lat = go_xy & ((env.blocked == 0) | z_ok)
    e_pol = torch.stack([r_b - r_t, r_t * dth, z_carry - tcp[:, 2]], 1) * torch.stack([go_lat, go_lat, torch.ones_like(go_xy)], 1).float()
    vp = to(e_pol, k=4.0)
    v_carry = torch.cat([rh * vp[:, 0:1] + th * vp[:, 1:2], vp[:, 2:3]], 1)
    J = env.kin.jacobian(env.fk_now)
    v_vec = (J[:, :3] @ env.jqd[:, :NJ, None]).squeeze(-1)
    v_tcp = v_vec.norm(dim=1)
    # open the valve early: the object leaves 0.25-0.35 s later (action latency + residual vacuum), so judge where the cup
    # will be then; it may still be drifting (<= 0.25 m/s: the object then lands within 6 cm of the release point)
    ahead = (env.bin_xy - (tcp[:, :2] + 0.3 * v_vec[:, :2])).norm(dim=1)
    z_rel = tcp[:, 2] + 0.3 * v_vec[:, 2] > z_carry - 0.02
    release = held & (ahead < 0.04) & (dist < 0.12) & z_rel & (v_tcp < 0.25)
    after = env.ever & ~held
    v = torch.where(held[:, None], v_carry, v_pick)
    v = torch.where(after[:, None], torch.zeros_like(v), v)
    suc = (pick | (held & ~release)).float()  # pump on from the start: the vacuum needs 0.2-0.4 s to build
    want = torch.where((pick & (exy < 0.10))[:, None], -nrm, down)
    w = 4.0 * torch.cross(axis, want, dim=-1)
    w = torch.where(after[:, None], torch.zeros_like(w), w)
    # 5-DoF task: no demand on the rotation about the cup axis, and the wrist roll (J6) stays where it is. Spinning J6 to hold
    # the tool yaw during the carry sent its soft drive loop into a 2.5 Hz oscillation in some DR worlds (68 deg/s measured).
    P = torch.eye(3, device=dev) - axis[:, :, None] * axis[:, None, :]
    J = torch.cat([J[:, :3], P @ J[:, 3:]], 1).clone()
    J[:, :, 5] = 0.0
    y = torch.cat([v, w], 1)
    JT = J.transpose(1, 2)
    dq = (JT @ torch.linalg.solve(J @ JT + 2e-3 * torch.eye(6, device=dev), y[:, :, None])).squeeze(-1) * DT_DEC
    lead = 0.3 * (env.q_cmd - env.jq[:, :NJ])
    lead[:, 5] = 0.0
    dq = dq - lead
    if joint_carry:
        # carry as ONE joint-space move to the pose above the bin (inverse kinematics from the current pose, 5-DoF, J6 untouched):
        # every joint runs its own share of the travel at once, which is what the joint-space time bound assumes. The Cartesian
        # arc above stays as the fallback: before the lift clears the clutter, next to the bin wall while still too low, when
        # the safety filter blocked the last decision, or when the IK did not converge.
        goal = torch.cat([env.bin_xy, z_carry[:, None]], 1)
        qg = env.q_cmd.clone()
        eye = 1e-3 * torch.eye(6, device=dev)
        for _ in range(16):
            pg, ag, fkg = env.kin.tcp(qg)
            Jg = env.kin.jacobian(fkg)
            Pg = torch.eye(3, device=dev) - ag[:, :, None] * ag[:, None, :]
            Jg = torch.cat([Jg[:, :3], Pg @ Jg[:, 3:]], 1).clone()
            Jg[:, :, 5] = 0.0
            yg = torch.cat([goal - pg, torch.cross(ag, down, dim=-1)], 1)
            JgT = Jg.transpose(1, 2)
            st = (JgT @ torch.linalg.solve(Jg @ JgT + eye, yg[:, :, None])).squeeze(-1)
            st = st * torch.clamp(0.25 / st.abs().max(1, keepdim=True).values.clamp(min=1e-9), max=1.0)
            qg = torch.maximum(torch.minimum(qg + st, env.kin.hi), env.kin.lo)
        pg, ag, _ = env.kin.tcp(qg)
        conv = ((goal - pg).norm(dim=1) < 0.004) & (ag[:, 2] < -0.995)
        ej = qg - env.q_cmd
        ej[:, 5] = 0.0
        # each joint at its OWN stop-aware top speed (not synchronised): the shoulder / elbow finish the 0.3 m climb over the
        # bin wall while the base is still turning, so the cup arrives at the bin already high enough
        dj = ej.abs().clamp(min=1e-9)
        vj = torch.minimum(torch.minimum(3.0 * dj, A_CMD * (-T_LAT + torch.sqrt(T_LAT**2 + 2.0 * dj / A_CMD))), torch.full_like(dj, V_CMD))
        use = held & ~release & go_xy & conv & (env.blocked == 0) & (z_ok | (dist > BIN_HALF + 0.17))
        env._jc_dbg = torch.stack([held, held & use, held & ~go_xy, held & go_xy & ~conv, held & go_xy & conv & (env.blocked > 0), held & release], 1).float()
        dq = torch.where(use[:, None], ej / dj * vj * DT_DEC, dq)
    dq = dq * torch.clamp(DQ_ACT / dq.abs().max(1, keepdim=True).values.clamp(min=1e-9), max=1.0)  # uniform scaling keeps the path
    a = torch.zeros(n, ACT, device=dev)
    a[:, :NJ] = dq / DQ_ACT
    a[:, 6] = suc * 2 - 1
    return a


def time_bound(q0, q1):
    """shortest joint-space move q0 -> q1 under V_CMD / A_CMD (trapezoid on the joint with the longest travel), rest to rest"""
    d = (q1 - q0).abs().max(1).values
    d_acc = V_CMD**2 / A_CMD
    return torch.where(d >= d_acc, d / V_CMD + V_CMD / A_CMD, 2.0 * torch.sqrt(d / A_CMD))


TYPE_NAMES = [s["name"] for s in SLOTS]


@torch.no_grad()
def evaluate(env, act_fn):
    """first episode of every world: outcome fractions (overall and per target object), phase times, constraint monitor"""
    n = env.n
    env.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    first = torch.zeros(n, dtype=torch.bool, device=env.dev)
    keys = ("success", "sealed", "timeout", "dropped", "crushed")
    out = {k: torch.zeros(n, dtype=torch.bool, device=env.dev) for k in keys}
    num = {k: torch.zeros(n, device=env.dev) for k in ("t_seal", "t_rel", "t", "ep_vmax", "ep_viol", "ep_taumax", "x_max", "tb_reach", "tb_carry")}
    slot = env.target.clone()
    for i in range(EP_LEN + 1):
        tgt = env.target.clone()
        r, done, info = env.step(act_fn(env))
        new = done & ~first
        for k in keys:
            out[k] |= info[k] & new
        for k in ("t_seal", "t_rel", "t", "ep_vmax", "ep_viol", "ep_taumax", "x_max"):
            num[k][new] = info[k][new].float()
        num["tb_reach"][new] = time_bound(info["q_start"], info["q_seal"])[new]
        num["tb_carry"][new] = time_bound(info["q_seal"], info["q_rel"])[new]
        slot[new] = tgt[new]
        first |= done
        if bool(first.all()):
            break
    ok = out["success"]
    res = {k: round(float(v.float().mean()), 4) for k, v in out.items()}
    res["n"] = n
    if ok.any():
        m = lambda x: round(float(x[ok].mean()), 2)
        res["time_s"] = dict(to_seal=m(num["t_seal"] * DT_DEC), carry=m((num["t_rel"] - num["t_seal"]) * DT_DEC),
                             settle_in_bin=m((num["t"] - num["t_rel"]) * DT_DEC), total=m(num["t"] * DT_DEC),
                             total_p90=round(float(torch.quantile(num["t"][ok], 0.9)) * DT_DEC, 2),
                             joint_bound_reach=m(num["tb_reach"]), joint_bound_carry=m(num["tb_carry"]))
    res["constraints"] = dict(
        episodes_over_44dps=round(float((num["ep_viol"] > 0).float().mean()), 4),
        max_joint_speed_dps=round(float(torch.rad2deg(num["ep_vmax"].max())), 1),
        p99_episode_peak_speed_dps=round(float(torch.rad2deg(torch.quantile(num["ep_vmax"], 0.99))), 1),
        max_torque_Nm=round(float(num["ep_taumax"].max()), 1),
        episodes_on_end_stop=round(float((num["x_max"] > PLUNGER["travel"] - 3e-4).float().mean()), 4))
    res["by_target"] = {TYPE_NAMES[i]: [int((slot == i).sum()), round(float(ok[slot == i].float().mean()), 3)]
                        for i in range(K) if bool((slot == i).any())}
    if bool((slot == env.CR).any()):
        res["empty_box_crushed"] = round(float(out["crushed"][slot == env.CR].float().mean()), 3)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, default=256)
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--expert", action="store_true")
    ap.add_argument("--camera", action="store_true")
    ap.add_argument("--nodr", action="store_true")
    ap.add_argument("--steps", type=int, default=0)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    env = ClutterEnv(a.nworld, dr=not a.nodr, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED) if a.camera else None)
    print("obs_priv", env.obs_priv().shape, "obs_prop", env.obs_prop().shape)
    if a.bench:
        env.step(torch.zeros(a.nworld, ACT, device=env.dev))
        steps = a.steps or 10
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(steps):
            env.step(torch.rand(a.nworld, ACT, device=env.dev) * 2 - 1)
            if a.camera:
                env.render("wrist")
                env.render("zed")
        torch.cuda.synchronize()
        dt = time.time() - t
        print(f"nworld {a.nworld} camera {a.camera}: {a.nworld * steps / dt:8.0f} decisions/s ({dt / steps * 1000:.0f} ms per decision)")
    if a.expert:
        res = evaluate(env, expert_action)
        print("expert:", res)
        st = env.stats
        print("limits:", {k: round(v, 4) for k, v in st.items()}, f"max joint speed {np.degrees(st['max_qd']):.1f} deg/s")
