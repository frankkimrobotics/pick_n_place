"""Contact stop around the student policy: creep onto the object, feel the contact in the joint torques, correct the policy's
target height, hand control back. No training. Uses only what the robot has: encoder angles, joint torque readings, the
commanded position and an imperfect gravity model. No plunger, vacuum or true-height signal is read by the controller.

  APPROACH  the policy drives, until the cup is within `xy_in` of the believed target and `h_in` above it
  CREEP     straight down at `v`; force = change of the torque residual against its own running baseline, projected on z
  HOLD      contact: stay at that height for `hold` decisions, valve on
  DONE      contact: cue height := measured height, policy drives again. No contact by `h_out` below the cue: policy drives, cue unchanged
"""
import math
import torch
from clutter_env import DQ_ACT, NJ
from batch_env import DT_DEC, EP_LEN
from clutter_scene import PLUNGER, TIP_R
from distill_clutter_student import TAU_NOISE

# inverse covariance of the torque change in free descents (contact-free, seed 5): steady joints count more than sticky ones.
# On the arm: the same from a few free descents.
W_FREE = [[17.34, 1.47, 3.38, -1.02, 8.01, -2.03], [1.47, 32.39, -3.36, 3.97, 2.81, 3.07], [3.38, -3.36, 14.1, 9.18, -1.31, 2.22], [-1.02, 3.97, 9.18, 32.46, -1.8, -2.86], [8.01, 2.81, -1.31, -1.8, 10.66, -0.06], [-2.03, 3.07, 2.22, -2.86, -0.06, 38.47]]

LAG, WIN, SKIP = 2, 4, 2  # baseline = mean of the WIN readings that are at least LAG old, taken from SKIP decisions after the creep began


class ContactStop:
    def __init__(self, env, sn, act, v=0.02, f_on=1.4, h_in=0.050, h_creep=0.030, h_out=-0.028, xy_in=0.015, model_err=0.10, hold=4, f_keep=1.0, clock=True, ease=0.0, press=0.0):
        self.e, self.sn, self.act = env, sn, act
        T = lambda x: torch.as_tensor(x, device=env.dev, dtype=torch.float32).expand(env.n).clone()  # every setting may differ per world
        self.v, self.f_on, self.h_in, self.h_creep, self.h_out, self.xy_in, self.model_err = T(v), T(f_on), h_in, T(h_creep), h_out, xy_in, model_err
        n, d = env.n, env.dev
        self.state = torch.zeros(n, dtype=torch.long, device=d)  # 0 approach, 1 creep, 2 contact found, 3 gave up
        self.k = torch.zeros(n, dtype=torch.long, device=d)
        self.hist = torch.zeros(n, LAG + WIN, NJ, device=d)
        self.gm = torch.ones(n, NJ, device=d)
        self.W = torch.tensor(W_FREE, device=d)
        self.f_keep, self.clock = f_keep, clock
        self.ease, self.press = ease, press  # m: go back up by this much once contact is felt (light boxes) / cue this much above the contact height afterwards
        self.base0, self.cue0, self.fsum = torch.zeros(n, NJ, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d)
        self.extra = torch.zeros(n, device=d)  # decisions spent creeping / holding: taken off the clock the policy sees
        self.retries = torch.zeros(n, device=d)
        self.hold, self.left, self.z_hold = hold, torch.zeros(n, dtype=torch.long, device=d), torch.zeros(n, device=d)
        self.prev = torch.zeros(n, dtype=torch.bool, device=d)
        self.z_err, self.x_at = torch.full((n,), math.nan, device=d), torch.full((n,), math.nan, device=d)  # logging only
        self.false_c = torch.zeros(n, dtype=torch.bool, device=d)

    def __call__(self, env=None):
        e, sn = self.e, self.sn
        obs = sn.low()  # refreshes the cue at the start of an episode
        first = e.t == 0
        self.state[first], self.k[first], self.left[first], self.extra[first], self.retries[first] = 0, 0, 0, 0, 0
        self.prev = self.prev & ~first
        self.gm = torch.where(first[:, None], 1 + (torch.rand_like(self.gm) * 2 - 1) * self.model_err, self.gm)
        q = obs[:, :NJ]
        tcp, axis, fk = e.kin.tcp(q)
        J = e.kin.jacobian(fk)
        # mean of the ~10 torque readings of the last decision (100 Hz feedback), each with the noise the student gets
        r = e.res_avg + torch.randn(e.n, NJ, device=e.dev) * TAU_NOISE * getattr(e, "tau_mult", 1.0) / math.sqrt(10) - e.grav_avg * self.gm
        d = sn.cue - tcp
        h, xy = tcp[:, 2] - sn.cue[:, 2] - TIP_R, d[:, :2].norm(dim=1)
        # ---- approach -> creep
        go = (self.state == 0) & (h < self.h_in) & (xy < self.xy_in) & (axis[:, 2] < -0.97)
        self.state[go], self.k[go] = 1, 0
        cr = self.state == 1
        # ---- force along z from the torque residual
        self.hist = torch.where(cr[:, None, None], torch.roll(self.hist, 1, 1), self.hist)
        self.hist[:, 0] = torch.where(cr[:, None], r, self.hist[:, 0])
        n_ok = (self.k - SKIP - LAG + 1).clamp(0, WIN)  # usable old readings
        w = (torch.arange(WIN, device=e.dev)[None] < n_ok[:, None]).float()
        base = (self.hist[:, LAG:] * w[..., None]).sum(1) / w.sum(1).clamp(min=1)[:, None]
        base = torch.where((self.left > 0)[:, None], self.base0, base)  # while holding: the last contact-free baseline
        Jz = J[:, 2]
        WJ = Jz @ self.W
        self.F = -((r - base) * WJ).sum(1) / (Jz * WJ).sum(1)
        over = cr & (n_ok >= 2) & (self.F > self.f_on)
        hit = over & self.prev  # two decisions in a row: a friction jump in one joint lasts one
        self.prev = over & ~hit
        x = ((self.F - PLUNGER["preload"]) / PLUNGER["k"]).clamp(0, 0.006)  # nominal spring: how far it is already pressed in
        z_new = tcp[:, 2] - TIP_R + x
        self.cue0 = torch.where(hit, sn.cue[:, 2], self.cue0)
        sn.cue[:, 2] = torch.where(hit, z_new + self.press, sn.cue[:, 2])
        self.z_err[hit] = (z_new - e.o_top[:, 2])[hit]
        self.x_at[hit] = e.x_pl[hit]
        self.false_c = torch.where(first, torch.zeros_like(self.false_c), self.false_c) | (hit & (e.x_pl < 1e-4))
        self.state[hit] = 2
        # ---- hold: a real contact keeps pushing back. If the force is gone, it was friction: creep on from here
        was = self.left > 0
        self.fsum = torch.where(was, self.fsum + self.F, self.fsum)
        self.left = (self.left - 1).clamp(min=0)
        lost = was & (self.left == 0) & (self.fsum / self.hold < self.f_keep)
        self.state[lost], self.k[lost] = 1, 0
        self.retries += lost
        sn.cue[:, 2] = torch.where(lost, self.cue0, sn.cue[:, 2])
        self.fsum[hit] = 0.0
        self.base0 = torch.where(hit[:, None], base, self.base0)
        self.left[hit] = self.hold
        self.z_hold = torch.where(hit, tcp[:, 2] + self.ease, self.z_hold)
        self.state[cr & ~hit & (h < self.h_out)] = 3
        cr = self.state == 1
        self.k[cr] += 1
        # ---- actions
        o = (sn.low() if bool((hit | lost).any()) else obs).clone()
        if self.clock:
            o[:, 31] = (o[:, 31] - self.extra / EP_LEN).clamp(min=0)  # low(): 28 proprioception, 3 cue, clock
        self.extra += ((self.state == 1) | (self.left > 0)).float()
        a = self.act(o)
        gap = (h - self.h_creep).clamp(min=0)
        vz = torch.maximum(0.4 * (-0.25 + torch.sqrt(0.0625 + 5.0 * gap)), self.v)  # slow down in time, then a constant creep
        holding = self.left > 0  # stay at the contact height while the vacuum takes hold; servo on the commanded pose, not past it
        z_cmd = e.kin.tcp(e.q_cmd)[0][:, 2]
        vz = torch.where(holding, (4.0 * (z_cmd - self.z_hold)).clamp(-0.03, 0.03), vz)
        vel = torch.cat([(3.0 * d[:, :2]).clamp(-0.05, 0.05), -vz[:, None]], 1)
        down = torch.tensor([0.0, 0.0, -1.0], device=e.dev).expand(e.n, 3)
        P = torch.eye(3, device=e.dev) - axis[:, :, None] * axis[:, None, :]
        Jt = torch.cat([J[:, :3], P @ J[:, 3:]], 1).clone()
        Jt[:, :, 5] = 0.0
        y = torch.cat([vel, 4.0 * torch.cross(axis, down, dim=-1)], 1)
        JT = Jt.transpose(1, 2)
        dq = (JT @ torch.linalg.solve(Jt @ JT + 2e-3 * torch.eye(6, device=e.dev), y[:, :, None])).squeeze(-1) * DT_DEC
        dq = dq * torch.clamp(DQ_ACT / dq.abs().max(1, keepdim=True).values.clamp(min=1e-9), max=1.0)
        c = torch.cat([dq / DQ_ACT, torch.ones(e.n, 1, device=e.dev)], 1)  # valve on while creeping
        return torch.where((cr | holding)[:, None], c, a)
