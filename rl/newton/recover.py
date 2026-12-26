"""Recovery around contact_stop.py, no change to the policy. The cell has no vacuum sensor, so nothing here reads one.
  roll    turn J6 when the wrist gets close to the mast / bin: the policy never uses J6, and the safety filter then parks the arm for good
  check   after the lift: is the object on the cup? `held_fn` -> probability per world (camera, see hold_check.py; 'oracle' for tests)
  retry   back up above the target, look again, creep down once more. At most `max_retry` times. The pump stays ON: with it off, every
          wrong 'nothing there' dropped a held object (65 of 1024 picks); now it is only carried back down and picked again
States on top of ContactStop: 4 = going back"""
import math
import os
import torch
from batch_env import BIN_HALF, DT_DEC, EP_LEN
from clutter_env import DQ_ACT, NJ
from clutter_scene import TIP_R
from contact_stop import ContactStop


VALVE_RULE = os.environ.get("VALVE_RULE", "1") == "1"  # after contact the valve stays open until the cup is over the bin (0 = as up to 2026-12-24)


class Recover(ContactStop):
    def __init__(self, env, sn, act, held_fn=None, roll=True, max_retry=2, near=0.060, rate=8.0, h_lift=0.030, h_back=0.080, n_miss=3, **kw):
        super().__init__(env, sn, act, **kw)
        self.n_miss = n_miss  # answers "nothing there" in a row before it goes back
        self.held_fn, self.roll, self.max_retry, self.near, self.rate, self.h_lift, self.h_back = held_fn, roll, max_retry, near, math.radians(rate) * DT_DEC / DQ_ACT, h_lift, h_back
        z = lambda t=torch.float32: torch.zeros(env.n, dtype=t, device=env.dev)
        self.n_try, self.still, self.zmin, self.idle, self.miss, self.back, self.clk, self.dir, self.prk, self.flee, self.restart = z(), z(), z(), z(), z(), z(), z(), z(), z(), z(), z(torch.bool)
        self.why = torch.zeros(env.n, 4, device=env.dev)  # logging: blocked, no lift, nothing on the cup, never arrived

    def __call__(self, env=None):
        e, sn = self.e, self.sn
        first = e.t == 0
        for v in (self.n_try, self.still, self.idle, self.miss, self.back, self.clk, self.dir, self.prk, self.flee): v[first] = 0
        self.zmin[first] = 9.0; self.why[first] = 0; self.state[first] = 0; self.left[first] = 0
        if bool(first.any()): sn.low()  # draws the cue of the new episodes
        q = e._enc(e.jq[:, :NJ])
        tcp, axis, fk = e.kin.tcp(q)
        h, xy = tcp[:, 2] - sn.cue[:, 2] - TIP_R, (sn.cue - tcp)[:, :2].norm(dim=1)
        self.restart[:] = False
        if self.max_retry:
            s = self.state
            low = tcp[:, 2] < self.zmin - 0.002
            self.still = torch.where((s == 1) & ~low, self.still + 1, torch.zeros_like(self.still))
            self.zmin = torch.where(s == 1, torch.where(low, tcp[:, 2], self.zmin), torch.full_like(self.zmin, 9.0))  # stuck = less than 2 mm in 12 decisions (not 2 mm in EACH: the creep itself makes 2)
            stuck = (s == 1) & (self.still >= 12)
            s[stuck & (h < 0.015)] = 3  # it stands on something it did not feel: let the policy lift, then check
            after = ((s == 2) & (self.left == 0)) | (s == 3)
            self.idle = torch.where((after & (h < self.h_lift)) | (s == 0), self.idle + 1, torch.zeros_like(self.idle))
            nothing = torch.zeros_like(stuck)
            up = after & (h > self.h_lift)
            if self.held_fn is not None and bool(up.any()):
                p = self.held_fn(up, h)
                self.miss = torch.where(up & (p < 0.5), self.miss + 1, torch.zeros_like(self.miss))
                nothing = self.miss >= self.n_miss
            causes = torch.stack([stuck & (h >= 0.015), after & (self.idle >= 20), nothing, (s == 0) & (self.idle >= 45)], 1)
            go = causes.any(1) & (self.n_try < self.max_retry)
            self.why += (causes & go[:, None]).float()
            sn.cue[:, 2] = torch.where(go & (self.cue0 != 0) & (s == 2), self.cue0, sn.cue[:, 2])  # a false contact moved it
            s[go] = 4
            self.n_try[go] += 1; self.back[go] = 0; self.miss[go] = 0; self.idle[go] = 0
            self.extra = torch.where(go, e.t.float() - self.clk, self.extra)  # the policy's clock goes back to the start of the creep
            self.restart = go
            h = tcp[:, 2] - sn.cue[:, 2] - TIP_R
            down = (s == 4) & (h > self.h_back - 0.015) & (xy < 0.012) & (self.back >= 6)
            s[down] = 1; self.k[down] = 0; self.zmin[down] = 9.0
        a = super().__call__()
        self.clk = torch.where(self.state == 0, e.t.float() - self.extra, self.clk)
        b = self.state == 4
        if bool(b.any()):
            self.back[b] += 1; self.extra += b.float()
            d = sn.cue - tcp
            v = torch.cat([(3.0 * d[:, :2]), (3.0 * (self.h_back - h))[:, None]], 1)
            v[:, :2] *= (h > 0.02).float()[:, None]  # straight up first
            v = v * torch.clamp(0.20 / v.norm(dim=1, keepdim=True).clamp(min=1e-6), max=1.0)
            a = torch.where(b[:, None], self.cart(v, axis, e.kin.jacobian(fk), 1.0), a)
        if self.roll:
            c0 = e.kin.clearance(fk)[1]
            parked = (e.blocked >= 5) & (c0 < 0.016)  # known to the controller: the safety filter refused its last command
            self.prk = torch.where(parked, self.prk + 1, torch.zeros_like(self.prk))
            self.flee = torch.where(self.prk >= 10, torch.full_like(self.flee, 6.0), (self.flee - 1).clamp(min=0))  # parked for 1 s although turning was tried, also while carrying: 0.6 s back and up
            near = (((self.state < 2) | b) & (c0 < self.near)) | parked
            fl = self.flee > 0
            if bool((near | fl).any()):
                C = []
                for deg in (4, 12, 24, 36, -4, -12, -24, -36):
                    qq = q.clone(); qq[:, 5] = (qq[:, 5] + math.radians(deg)).clamp(e.kin.lo[5], e.kin.hi[5])
                    C.append(e.kin.clearance(e.kin.tcp(qq)[2])[1])
                C = torch.stack(C, 1)
                pos, neg = C[:, :4].max(1).values, C[:, 4:].max(1).values
                self.dir = torch.where(near & (self.dir == 0), torch.where(pos >= neg, 1.0, -1.0), self.dir)
                on = near & (torch.where(self.dir > 0, pos, neg) - c0 > 0.002)
                step_ok = torch.where(self.dir > 0, C[:, 0], C[:, 4]) > c0 + 2e-4  # turning gains from here on, not only later
                a = a.clone()
                a[:, 5] = torch.where(on, self.dir * self.rate, a[:, 5])
                only = on & step_ok & (c0 < 0.016)  # at the margin: only turn
                a[:, :NJ] = torch.where(only[:, None], torch.zeros_like(a[:, :NJ]).scatter_(1, torch.full((e.n, 1), 5, device=e.dev), (self.dir * self.rate)[:, None]), a[:, :NJ])
                away = (parked & ~(on & step_ok) & ((self.state < 2) | b)) | fl  # turning does not help here: step back from the mast and up
                if bool(away.any()):
                    u = tcp[:, :2] - e.kin.mast_xy; u = u / u.norm(dim=1, keepdim=True)
                    v = torch.cat([0.05 * u, torch.full((e.n, 1), 0.04, device=e.dev)], 1)
                    a = torch.where(away[:, None], self.cart(v, axis, e.kin.jacobian(fk), 1.0), a)
                    a[:, 5] = torch.where(away, self.dir * self.rate, a[:, 5])
        if VALVE_RULE:  # the policy sometimes closes the valve in mid-air while lifting a tall object
            away = (self.state >= 2) & self.outside(tcp)
            a = a.clone(); a[:, 6] = torch.where(away, torch.ones_like(a[:, 6]), a[:, 6])
        return a

    def outside(self, tcp): return ((tcp[:, :2] - self.e.bin_xy).abs() > self.e.bin_half).any(1)  # where the valve may not open

    def cart(self, vel, axis, J, valve):
        """cup velocity -> joint action, tool kept vertical, J6 free"""
        e = self.e
        down = torch.tensor([0.0, 0.0, -1.0], device=e.dev).expand(e.n, 3)
        P = torch.eye(3, device=e.dev) - axis[:, :, None] * axis[:, None, :]
        Jt = torch.cat([J[:, :3], P @ J[:, 3:]], 1).clone(); Jt[:, :, 5] = 0.0
        JT = Jt.transpose(1, 2)
        dq = (JT @ torch.linalg.solve(Jt @ JT + 2e-3 * torch.eye(6, device=e.dev), torch.cat([vel, 4.0 * torch.cross(axis, down, dim=-1)], 1)[:, :, None])).squeeze(-1) * DT_DEC
        dq = dq * torch.clamp(DQ_ACT / dq.abs().max(1, keepdim=True).values.clamp(min=1e-9), max=1.0)
        return torch.cat([dq / DQ_ACT, torch.full((e.n, 1), 2 * valve - 1, device=e.dev)], 1)
