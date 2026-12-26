"""The whole run without a scripted home: pick -> box -> next object, from any arm pose, with the reference box.
Cell(Base) = any ClutterEnv class with
  box      centre, size and wall height per world. Reference box: centre (0.045, 0.38), inner half size about 0.095 x 0.150, rim 0.21. 40 % of the worlds are within 1-2 cm of it
  objects  y -0.28..0.28 m, never closer to it than 5 cm + a quarter of the wall height (10 cm at the real box): the wrist does not fit there
  torque   reading noise 1..NOISE_MAX times the old value, per world
  start    25 % the old start pose, 40 % over the box, 35 % anywhere above the table
  chain    after an object is in the box the same world goes on with the next one: the arm is not moved, no pose is reset
FullRun = recover.Recover + the two parts that were missing for that: the way from any pose to the object (`travel`), and carry='rule' = a carry computed from the
measured box; carry='net' = the old network, brought into the box by the rule when it stops short."""
import math, os
if os.environ.get("CLUTTER_IRREGULAR") == "1": import irregular_env  # noqa: E402
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  must come first
import numpy as np, torch
import batch_env as B, clutter_env as C
from clutter_env import NJ, TIP_R, ClutterEnv
from contact_stop import ContactStop
from recover import Recover
import residual_q as RQ

NOISE_MAX = 30.0  # times TAU_NOISE: the force estimate then has sd 4.8 N
REAL = dict(xy=(0.045, 0.38), half=(0.095, 0.150), top=0.21)


def base_env(): return irregular_env.IrregularEnv if os.environ.get("CLUTTER_IRREGULAR") == "1" else diverse_env.DiverseEnv if os.environ.get("CLUTTER_DIVERSE") == "1" else ClutterEnv


def Cell(Base=None):
    class FullCell(Base or base_env()):
        real_share, chain_p, max_chain, noise_max = 0.4, 0.85, 6, NOISE_MAX
        r_min = 0.26  # m from the base: closer objects cannot be reached with the cup pointing down (joint 3 at 148 deg); the runner has to refuse them
        starts = (0.25, 0.40)  # old start pose, over the box; the rest anywhere

        def __init__(self, nworld=256, **kw):
            C.TABLE_Y = (-0.28, 0.28); self._ready = False; d = torch.device(kw.get("device", "cuda:0"))
            self.box_meas, self.tau_mult, self.n_chain, self.start_kind = torch.zeros(nworld, 2, device=d), torch.ones(nworld, 1, device=d), torch.zeros(nworld, device=d), torch.zeros(nworld, dtype=torch.long, device=d); super().__init__(nworld, **kw)

        def _first(self):
            self.goal_xy = self.bin_xy.clone(); self.bin_z = 0.13; self.ep_len = 200; s = self.s_bin; self._z0, self._s0 = self.m_xf[0, s].clone(), self.m_scale[0, s].clone(); self._bc, self._bh = self.kin_bin0[None].repeat(self.n, 1, 1), self.kin.bin_h[None].repeat(self.n, 1, 1); self._ready = True; self._bank()

        @torch.no_grad()
        def _bank(self, m=24000):
            """arm poses with the cup pointing down, spread over the workspace"""
            g = torch.Generator(device=self.dev).manual_seed(3); u = lambda lo, hi: lo + torch.rand(m, device=self.dev, generator=g) * (hi - lo); th, r, z = u(-2.1, 2.1), u(0.20, 0.58), u(0.20, 0.48); P = torch.stack([r * th.cos(), r * th.sin(), z], 1)
            q = torch.tensor(B.Q_START, dtype=torch.float32, device=self.dev).repeat(m, 1); q[:, 0] += th; t0 = self.kin.tcp(q)[0]; q[:, 0] += th - torch.atan2(t0[:, 1], t0[:, 0]); q[:, 5] = u(-0.5, 0.5); dn = torch.tensor([0.0, 0.0, -1.0], device=self.dev).expand(m, 3); I = 1e-3 * torch.eye(6, device=self.dev)
            for _ in range(80):
                p, ax, fk = self.kin.tcp(q); J = self.kin.jacobian(fk); Pn = torch.eye(3, device=self.dev) - ax[:, :, None] * ax[:, None]; J = torch.cat([J[:, :3], Pn @ J[:, 3:]], 1); J[:, :, 5] = 0; e = torch.cat([P - p, torch.cross(ax, dn, dim=-1)], 1)
                dq = (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + I, e[..., None]))[..., 0]; q = torch.maximum(torch.minimum(q + dq.clamp(-.2, .2), self.kin.hi - .05), self.kin.lo + .05)
            p, ax, fk = self.kin.tcp(q); bc, bh = self.kin.bin_c, self.kin.bin_h; self.kin.bin_c, self.kin.bin_h = self.kin_bin0 + 50.0, self._bh[0]; w, s = self.kin.clearance(fk); self.kin.bin_c, self.kin.bin_h = bc, bh
            ok = ((p - P).norm(dim=1) < .003) & (ax[:, 2] < -.995) & (w > .06) & (s > .03) & (q[:, 2] > .2); self.bank_q, self.bank_p = q[ok], p[ok]

        def _sample_dr(self, mask, k):
            super()._sample_dr(mask, k)
            if not self._ready: self._first()
            u = self._u; rl = self._rand(k) < self.real_share; side = torch.where(self._rand(k) < 0.5, -1.0, 1.0); pick = lambda a, b: torch.where(rl, a, b)
            half = torch.stack([pick(u(.088, .102, k), u(.085, .145, k)), pick(u(.143, .157, k), u(.095, .160, k))], 1); top = pick(u(.20, .22, k), u(.16, .30, k)); cx = pick(u(.035, .060, k), u(.04, .16, k)); cy = side * torch.maximum(pick(u(.37, .39, k), u(.34, .42, k)), half[:, 1] + 0.19)  # walls clear of the base
            c = torch.stack([cx, cy], 1); self.bin_xy[mask], self.bin_half[mask], self.bin_top[mask] = c, half, top; self.box_meas[mask] = m = c + (self._rand(k, 2) - .5) * .01; self.goal_xy[mask] = torch.stack([m[:, 0].clamp(min=.08), m[:, 1]], 1)
            xf, sc = self.m_xf[mask], self.m_scale[mask]; s = self.s_bin; t = self._s0[1, 0]; Z, S = self._z0[None].repeat(k, 1, 1), self._s0[None].repeat(k, 1, 1)  # floor, xm, xp, ym, yp; half thickness t
            Z[:, :, :2] = c[:, None]; Z[:, 1, 0] -= half[:, 0] + t; Z[:, 2, 0] += half[:, 0] + t; Z[:, 3, 1] -= half[:, 1] + t; Z[:, 4, 1] += half[:, 1] + t; Z[:, 1:, 2] = top[:, None] / 2; S[:, 1:, 2] = top[:, None] / 2
            S[:, 0, 0], S[:, 0, 1] = half[:, 0] + t, half[:, 1] + t; S[:, 1:3, 1] = half[:, 1:] + 2 * t; S[:, 3:, 0] = half[:, :1] + 2 * t; xf[:, s], sc[:, s] = Z, S; self.m_xf[mask], self.m_scale[mask] = xf, sc
            self._bc[mask], self._bh[mask] = Z[:, 1:, :3], S[:, 1:]; self.kin.bin_c, self.kin.bin_h = self._bc[:, None], self._bh[:, None]; self.tau_mult[mask] = torch.exp(self._rand(k, 1) * math.log(self.noise_max)); self.n_chain[mask] = 0

        def _spot(self, mask, cand, brad, score):
            gap = ((cand - self.bin_xy[mask][:, None]).abs() - self.bin_half[mask][:, None] - brad[:, None, None]).max(-1).values; score = score - 20.0 * (cand.norm(dim=-1) < self.r_min); return score - 20.0 * (gap < .05 + .25 * self.bin_top[mask][:, None]) + 20.0 * gap.clamp(max=0.0)

        def _start(self, mask, k, q0):
            u = self._u; v = self._rand(k); c, half, top = self.bin_xy[mask], self.bin_half[mask], self.bin_top[mask]; a, b = self.starts; kind = torch.where(v < a, 0, torch.where(v < a + b, 1, 2))
            box = torch.cat([c + (self._rand(k, 2) - .5) * 1.4 * half, (top + u(.04, .20, k))[:, None]], 1); free = torch.stack([u(.20, .50, k), u(-.32, .32, k), u(.27, .45, k)], 1); want = torch.where((kind == 1)[:, None], box, free)
            j = torch.cat([torch.cdist(w, self.bank_p).argmin(1) for w in want.split(512)]); q = self.bank_q[j]; keep = self.kin.bin_c, self.kin.bin_h; self.kin.bin_c, self.kin.bin_h = self._bc[mask][:, None], self._bh[mask][:, None]; w, s = self.kin.clearance(self.kin.tcp(q)[2]); self.kin.bin_c, self.kin.bin_h = keep
            kind = torch.where((w > .06) & (s > .02), kind, 0); self.start_kind[mask] = kind; return torch.where((kind == 0)[:, None], q0, q)

        def left(self): return self.pickable() & ~self.in_bin_all  # objects still to be fetched

        def _end(self, done, info):
            L = self.left(); L[self.ar, self.held] &= ~info["success"]; go = done & info["success"] & L.any(1) & (self.n_chain < self.max_chain) & (torch.rand(self.n, device=self.dev, generator=self.g) < self.chain_p); info["chained"] = go; self.reset(done & ~go)
            if not bool(go.any()): return
            m = go; self.n_chain[m] += 1; self.start_kind[m] = 3; self.q_start[m] = self.jq[m, :NJ]
            for x in (self.t_seal, self.t_rel, self.t, self.ep_vmax, self.ep_viol, self.ep_taumax, self.x_max): x[m] = 0
            self.ever[m] = self.latched[m] = False; d = (self.obj_p[..., :2] - self.tcp[:, None, :2]).norm(dim=-1); tg = torch.where(L, d, torch.full_like(d, 9.0)).argmin(1); self.target[m] = tg[m]; self.held[m] = tg[m]; self.no_target[m] = False; self._measure(); self.phi[m] = self._potential()[m]

        def box_in(self, tcp): return torch.cat([self.box_meas - tcp[:, :2], self.bin_half, self.bin_top[:, None]], 1)  # what is measured about the box
    return FullCell


class FullRun(Recover):
    def __init__(self, env, sn, act, carry="rule", edge=0.035, fast=0.9, low_first=True, **kw):
        self.low_first = low_first; self.pi, self.carry_by, self.edge, self.fast = act, carry, edge, fast; n, d = env.n, env.dev; self.far, self.wait, self.short = torch.zeros(n, dtype=torch.bool, device=d), torch.zeros(n, device=d), torch.zeros(n, device=d); self.q0 = torch.tensor(B.Q_START, dtype=torch.float32, device=d); super().__init__(env, sn, self.drive, **kw)

    def outside(self, tcp): e = self.e; return ((tcp[:, :2] - e.box_meas).abs() > (e.bin_half - self.edge)).any(1)

    def cyl(self, tcp, axis, J, goal, vz, valve, k=3.0):
        """towards goal xy along an arc around the base, joint speeds capped"""
        r, th = tcp[:, :2].norm(dim=1), torch.atan2(tcp[:, 1], tcp[:, 0]); rg, tg = goal.norm(dim=1), torch.atan2(goal[:, 1], goal[:, 0]); w = r * (k * (tg - th)).clamp(-1.2, 1.2); vr = (k * (rg - r)).clamp(-.35, .35); u = tcp[:, :2] / r[:, None]; v = torch.stack([vr * u[:, 0] - w * u[:, 1], vr * u[:, 1] + w * u[:, 0], vz], 1); a = self.cart(v, axis, J, valve)
        return torch.cat([a[:, :NJ] * self.fast, a[:, NJ:]], 1)

    def drive(self, o):
        """stands where the policy network stood: called by ContactStop for everything but creep and hold"""
        e, sn = self.e, self.sn; a = self.pi(o); q = o[:, :NJ]; tcp, axis, fk = e.kin.tcp(q); J = e.kin.jacobian(fk); z = tcp[:, 2] - TIP_R; first = e.t == 0
        self.far = torch.where(first, (q[:, :5] - self.q0[:5]).abs().max(1).values > math.radians(9.0), self.far); self.wait[first] = 0; self.short[first] = 0
        gap = ((tcp[:, :2] - e.box_meas).abs() - e.bin_half).max(1).values  # < 0 over the box
        t = self.far & (self.state == 0)
        if bool(t.any()):
            d = (sn.cue - tcp)[:, :2].norm(dim=1); hov = sn.cue[:, 2] + 0.040; zt = torch.minimum(hov + 1.1 * (d - .02).clamp(min=0), torch.maximum(hov, torch.full_like(hov, .28))); zt = torch.where(gap < .09, torch.maximum(zt, e.bin_top + .045), zt)
            low = (gap < .05) & (z < e.bin_top + .02); g2 = sn.cue[:, :2]; rg = g2.norm(dim=1, keepdim=True); floor = (.27 + .5 * (z - sn.cue[:, 2] - .055)).clamp(.0, .33)[:, None]; g2 = g2 * torch.maximum(torch.ones_like(rg), floor / rg.clamp(min=.05)) if self.low_first else g2  # close to the base: come down first, then pull in. High up the elbow folds back into the wall
            if self.low_first: zt = torch.where((rg[:, 0] < .33) & (gap > .09) & ((torch.atan2(tcp[:, 1], tcp[:, 0]) - torch.atan2(g2[:, 1], g2[:, 0])).abs() < .25), hov, zt)
            b = self.cyl(tcp, axis, J, g2, (3.0 * (zt - z)).clamp(-.30, .30), 0.0); up = self.cart(torch.stack([z * 0, z * 0, z * 0 + .15], 1), axis, J, 0.0); a = torch.where(t[:, None], torch.where(low[:, None], up, b), a); self.extra += (t & (e.t > 12)).float(); self.idle[t] = torch.minimum(self.idle, (e.t - 40).clamp(min=0).float())[t]
        c = (self.state == 2) | (self.state == 3)
        if bool(c.any()):
            need = (e.bin_top + sn.cue[:, 2].clamp(min=0) + .020).clamp(max=.46); inside = ~self.outside(tcp); h = z - sn.cue[:, 2]; far_in = ((tcp[:, :2] - e.box_meas).abs() - (e.bin_half - self.edge)).max(1).values
            if self.carry_by == "rule":
                m = ((h - .03) / .08).clamp(0, 1); m = torch.where(gap < .16, torch.minimum(m, ((z - need + .06) / .05).clamp(0, 1)), m); g = self.cyl(tcp, axis, J, tcp[:, :2] + (e.box_meas - tcp[:, :2]), (4.0 * (need + .01 - z)).clamp(-.10, .30), 1.0); up = self.cart(torch.stack([z * 0, z * 0, z * 0 + .25], 1), axis, J, 1.0); b = g * m[:, None] + up * (1 - m[:, None]); b[:, 6] = 1.0
                vxy = (J[:, :2] @ e.jqd[:, :NJ, None])[..., 0].norm(dim=1); self.wait = torch.where(c & inside, self.wait + 1, torch.zeros_like(self.wait)); b[:, 6] = torch.where(inside & (z > need - .015) & ((far_in < -.020) & (vxy < .10) | (self.wait >= 6)), -1.0, b[:, 6]); a = torch.where(c[:, None], b, a)
            else:
                self.short = torch.where(c & (a[:, 6] <= 0) & ~inside & (gap < .10) | (self.short > 0) & c & ~inside, self.short + 1, torch.zeros_like(self.short)); s = self.short >= 2; g = self.cyl(tcp, axis, J, e.box_meas, (3.0 * (need - z)).clamp(min=0, max=.2), 1.0); a = torch.where(s[:, None], g, a)
        return a


def force_sd(mult): return torch.sqrt(.25 + (.16 * mult)**2)  # N, spread of the force estimate in a free creep (measured)
def contact_level(mult): return (2.5 * force_sd(mult)).clamp(1.4, 6.0)  # N, threshold that suits the noise of this arm (known from free descents)


def controller(env, carry="rule", **kw):
    sn = RQ.Senses(env); pi = RQ.LowNet(sn.low().shape[1]).to(env.dev); pi.load_state_dict(torch.load(RQ.HERE / "s5c_student_low.pt")); pi.eval(); S = RQ.Sight(env, sn); cs = FullRun(env, sn, lambda o: pi(o).clamp(-1, 1), carry=carry, held_fn=S.held, **{**dict(h_out=-.005, max_retry=8), **kw}); sn.cue_err_fn = RQ.cue_error(env, .030, .020)
    def base():  # a contact only counts near the expected height, and the last 12 mm are slower
        h = env.tcp[:, 2] - TIP_R - sn.cue[:, 2]; cs.f_on = torch.where(h < .018, contact_level(env.tau_mult[:, 0]), 1e6); cs.v = torch.where(h < .012, .012, .02); S(cs); return cs()
    return sn, cs, base
