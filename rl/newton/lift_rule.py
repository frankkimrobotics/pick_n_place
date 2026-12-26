"""Keep the carried object clear of the bin wall. Applied to the final action (after a residual_q correction); nothing is trained.
The height of the object's top was felt at contact (sn.cue z, table = 0). An object cannot hang further below the lip than that, so the lip has to be at
  z_req = wall top + object top + MARGIN   (at most Z_CAP)   before the object reaches the wall.
Until then the sideways speed towards the bin is limited to what leaves enough time to climb; far away and high enough the policy is untouched."""
import torch
from batch_env import BIN_HALF, DT_DEC
from clutter_env import BIN_WALL_TOP, DQ_ACT, NJ
from clutter_scene import TIP_R
MARGIN, Z_CAP, V_UP, SIDE = 0.020, 0.46, 0.18, 0.055  # m, m, m/s, m from cup axis to the outer edge of the object. Z_CAP and SIDE ASSUMED


def lift(cs, a):
    e, sn = cs.e, cs.sn; q = e._enc(e.jq[:, :NJ]); tcp, axis, fk = e.kin.tcp(q); J = e.kin.jacobian(fk); z = tcp[:, 2] - TIP_R
    need = (e.bin_top + sn.cue[:, 2].clamp(min=0.0) + MARGIN).clamp(max=Z_CAP) - z
    d = tcp[:, :2] - e.bin_xy; ex = d.abs() - e.bin_half; out, ax = ex.max(1); gap = out - SIDE  # distance of the object's edge to the wall
    v = (J[:, :3] @ (a[:, :NJ] * DQ_ACT / DT_DEC)[..., None])[..., 0]; v_in = -(v[:, :2].gather(1, ax[:, None])[:, 0] * torch.sign(d.gather(1, ax[:, None])[:, 0]))  # speed towards the bin
    t_up = (need / V_UP).clamp(min=1e-3); allow = (gap / t_up).clamp(min=0.0)
    on = (cs.state >= 2) & (cs.state != 4) & (cs.left == 0) & (need > 0) & (out > 0) & (v_in > allow) & (a[:, 6] > 0)
    if not bool(on.any()): return a, on
    s = (allow / v_in.clamp(min=1e-3)).clamp(0, 1); w = torch.cat([v[:, :2] * s[:, None], torch.full_like(v[:, 2:], V_UP)], 1)
    return torch.where(on[:, None], cs.cart(w, axis, J, 1.0), a), on


class Smooth:
    """softens the joint commands while something is carried: the drive overshoots when the commanded speed jumps (30 deg/s command, peaks up to 46 deg/s measured).
    cap = largest command (1 = 30 deg/s), slew = largest change of a joint command per decision (100 ms),
    react = the cap only applies while a joint is measured above this speed (deg/s, 0 = always). Applied last, after residual and lift rule"""
    def __init__(self, cs, cap=1.0, slew=2.0, react=0.0): self.cs, self.cap, self.slew, self.react, self.prev = cs, cap, slew, react, torch.zeros(cs.e.n, NJ, device=cs.e.dev)

    def __call__(self, a):
        cs = self.cs; on = (cs.state == 2) & (cs.left == 0); prev = torch.where((cs.e.t == 0)[:, None], torch.zeros_like(self.prev), self.prev)
        fast = torch.rad2deg(cs.e.jqd[:, :NJ].abs().max(1, keepdim=True).values) >= self.react; cap = torch.where(fast, self.cap, 1.0)
        d = a[:, :NJ] * torch.clamp(cap / a[:, :NJ].abs().max(1, keepdim=True).values.clamp(min=1e-6), max=1.0) - prev
        s = prev + d * torch.clamp(self.slew / d.abs().max(1, keepdim=True).values.clamp(min=1e-6), max=1.0)  # all joints by the same factor
        out = a.clone(); out[:, :NJ] = torch.where(on[:, None], s, a[:, :NJ]); self.prev = out[:, :NJ].clamp(-1, 1).clone(); return out
