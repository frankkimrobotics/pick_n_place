"""Wrist camera as the online controller of the pick: every decision (10 Hz) a network measures where the target's pick point
is relative to the cup, a filter fuses the measurements in the robot frame, and the policy / creep steers on the result.

  image      wrist RGB 640x480, area-averaged to 320x240, ONE decision (100 ms) old, used with the encoder reading of its own time
  network    image + a blob where the initial target cue projects + cue in the tool frame -> correction of the cue (xyz, tool frame)
             and its uncertainty. The cue only says WHICH object; the image says where it is. The cup is in every image, so a
             shifted camera mount shows up as a shifted cup.
  filter     per axis: gain = P / (P + R), P never below FLOOR^2 (the object can be pushed)
  hand-over  contact_stop.py: from the contact on the target is frozen

    wrist_servo.py collect+train:  $PY wrist_servo.py --train
"""
import argparse, json, math, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import os
if os.environ.get("CLUTTER_IRREGULAR") == "1": import irregular_env  # noqa: E402
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  varied scenes, adds object slots; must come first
from clutter_env import CAM_WRIST, NJ, ClutterEnv, quat_to_mat
from contact_stop import ContactStop
from distill_clutter_student import LowNet, Senses
import warp as wp

HERE = Path(__file__).resolve().parent
S = 100.0  # network units: 1 = 10 mm
FLOOR = 0.0015  # m
VAR_SCALE = 6.0  # the network's variance is too small on held-out frames (errors 2.4-3.2 x its sigma)


gn = nn.BatchNorm2d  # GroupNorm was 2.4x slower on the Spark


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), gn(c), nn.SiLU(), nn.Conv2d(c, c, 3, 1, 1, bias=False), gn(c))

    def forward(self, x): return F.silu(x + self.f(x))


class ServoNet(nn.Module):
    def __init__(self, n_low=7):
        super().__init__()
        d = lambda a, b, k=3: nn.Sequential(nn.Conv2d(a, b, k, 2, k // 2, bias=False), gn(b), nn.SiLU())
        self.cnn = nn.Sequential(d(4, 32, 5), d(32, 64), d(64, 128), Res(128), Res(128), Res(128))  # /8: 30x40
        self.kp = nn.Conv2d(128, 48, 1)
        self.deep = nn.Sequential(d(128, 160), Res(160), d(160, 192), Res(192))
        self.head = nn.Sequential(nn.Linear(48 * 2 + 192 + n_low, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 6))

    def forward(self, img, blob, low):  # (B,240,320,3) u8, (B,2) pixel in the 320x240 image, (B,7)
        B, H, W, _ = img.shape
        dev = img.device
        ys, xs = torch.arange(H, device=dev).float(), torch.arange(W, device=dev).float()
        g = torch.exp(-((xs[None] - blob[:, :1]) ** 2) / 200)[:, None, :] * torch.exp(-((ys[None] - blob[:, 1:]) ** 2) / 200)[:, :, None]
        x = torch.cat([img.permute(0, 3, 1, 2).float() / 255 - 0.5, g[:, None]], 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = self.cnn(x)
            k, dd = self.kp(f), self.deep(f).mean((2, 3))
        p = torch.softmax(k.float().flatten(2), -1).view(k.shape)
        h, w = p.shape[2:]
        kx, ky = (p.sum(2) * torch.linspace(-1, 1, w, device=dev)).sum(2), (p.sum(3) * torch.linspace(-1, 1, h, device=dev)).sum(2)
        o = self.head(torch.cat([kx, ky, dd.float(), low], 1))
        return o[:, :3], o[:, 3:].clamp(-6, 3)  # correction [10 mm], log variance


def photometric(img):
    """brightness / contrast / colour cast / noise per image. No shifts: they would break the geometry."""
    B, dev = len(img), img.device
    g = lambda lo, hi, c=1: torch.empty(B, 1, 1, c, device=dev).uniform_(lo, hi)
    x = img.float()
    m = x.mean((1, 2, 3), keepdim=True)
    return (((x - m) * g(0.75, 1.25) + m) * g(0.7, 1.3) * g(0.92, 1.08, 3) + torch.randn_like(x) * g(0, 5)).clamp(0, 255).to(torch.uint8)


class WristServo:
    """call once per decision BEFORE the controller; moves sn.cue. mode: net | teach (truth + noise in a part of the worlds) | off"""

    def __init__(self, env, sn, cs, net=None, mode="net", every=1):
        self.e, self.sn, self.cs, self.net, self.mode = env, sn, cs, net, mode
        n, d = env.n, env.dev
        self.img = torch.zeros(n, 240, 320, 3, dtype=torch.uint8, device=d)
        self.q, self.ok = torch.zeros(n, NJ, device=d), torch.zeros(n, dtype=torch.bool, device=d)
        self.cue0, self.P = torch.zeros(n, 3, device=d), torch.ones(n, 3, device=d)
        env.reset(torch.ones(n, dtype=torch.bool, device=d))  # so that no episode ends in the step below
        env.step(torch.zeros(n, 7, device=d))  # body poses (cameras included) are stale between a reset and the first step
        X = wp.to_torch(env.cams["wrist"]["pose"].compute_view_transforms(env.state)).view(n, 7)  # nominal mount, no jitter
        p, _, fk = env.kin.tcp(env.jq[:, :NJ])
        R = fk[0][:, 8]
        c = (R.transpose(1, 2) @ (X[:, :3] - p)[..., None])[..., 0]
        dev = (c - c.median(0).values).norm(dim=1); j = int(dev.argmin())  # a world whose episode ended in that very step has stale poses
        assert float((dev < 2e-3).float().mean()) > 0.95, dev.max()
        self.cam_p, self.cam_R = c[j].clone(), (R.transpose(1, 2) @ quat_to_mat(X[:, 3:]))[j].clone()
        self.focal = 120 / math.tan(math.radians(29.0))
        self.log = None
        self.skip = torch.zeros(n, dtype=torch.bool, device=d)  # tests: worlds that need no more images
        self.camera = True  # False: skip this image

    def geom(self, q):
        p, _, fk = self.e.kin.tcp(q)
        R = fk[0][:, 8]
        rel = (R.transpose(1, 2) @ (self.cue0 - p)[..., None])[..., 0]  # initial cue in the tool frame
        v = (rel - self.cam_p) @ self.cam_R
        z = (-v[:, 2]).clamp(min=0.02)
        px = torch.stack([160 + self.focal * v[:, 0] / z, 120 - self.focal * v[:, 1] / z], 1)
        return p, R, rel, px, torch.cat([rel * 10, p[:, 2:] * 5, R[:, 2]], 1)

    @torch.no_grad()
    def __call__(self):
        e, sn, cs = self.e, self.sn, self.cs
        first = e.t == 0
        if bool(first.any()):
            sn.low()  # draws the cue of the new episodes
            self.cue0 = torch.where(first[:, None], sn.cue, self.cue0)
            self.P[first] = 0.02**2
            self.ok &= ~first
            cs.state[first] = 0
        seek = (cs.state < 2) | (cs.state == 4)  # 4: recover.py is going back for another try
        again = getattr(cs, "restart", None)
        if again is not None and bool(again.any()):
            self.cue0 = torch.where(again[:, None], sn.cue, self.cue0)
            self.P[again] = 0.02**2
            self.ok &= ~again
        # ---- measurement from the previous image
        use = (self.ok | ((self.mode == "teach") & (e.t > 1))) & seek & (~e.ever | (cs.state == 4))
        if self.mode != "off" and bool(use.any()):
            i = torch.where(use)[0]
            if self.mode == "teach":  # stands in for a servo that works in most worlds
                m, var = e.o_top[i] + torch.randn(len(i), 3, device=e.dev) * 0.004, torch.full((len(i), 3), 0.006**2, device=e.dev)
                keep = i % 4 != 0
                i, m, var = i[keep], m[keep], var[keep]
            else:
                p, R, rel, px, low = self.geom(self.q)
                mu, lv = self.net(self.img[i], px[i], low[i])
                m = p[i] + (R[i] @ (rel[i] + mu / S)[..., None])[..., 0]
                var = (R[i] ** 2 @ (VAR_SCALE * lv.exp() / S**2)[..., None])[..., 0]
                if self.log is not None:
                    self.log.append(torch.cat([(e.lip[i, 2] - e.o_top[i, 2])[:, None], m - e.o_top[i], var.sqrt(), sn.cue[i] - e.o_top[i]], 1))
            P = self.P[i] + 0.0005**2
            K = P / (P + var)
            sn.cue[i] = sn.cue[i] + K * (m - sn.cue[i])
            self.P[i] = (P * (1 - K)).clamp(min=FLOOR**2)
        # ---- take the next image
        look = seek & (~e.ever | (cs.state == 4)) & ~first & self.camera & ~self.skip  # first: the rendered pose is still that of the last episode
        if self.mode != "off" and bool(look.any()):
            full = e.render("wrist")
            self.img = F.avg_pool2d(full.permute(0, 3, 1, 2).float(), 2).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
            self.q = e._enc(e.jq[:, :NJ])
        self.ok = look


def cue_error(env, r_max, z_max):
    def f():
        r, th = r_max * torch.rand(env.n, device=env.dev).sqrt(), torch.rand(env.n, device=env.dev) * 2 * math.pi
        return torch.stack([r * th.cos(), r * th.sin(), (torch.rand(env.n, device=env.dev) * 2 - 1) * z_max], 1)
    return f


def make(env, net=None, mode="net", stop=ContactStop, **kw):
    sn = Senses(env)
    pi = LowNet(sn.low().shape[1]).to(env.dev)
    pi.load_state_dict(torch.load(HERE / "s5c_student_low.pt")); pi.eval()
    cs = stop(env, sn, lambda o: pi(o).clamp(-1, 1), **kw)
    ws = WristServo(env, sn, cs, net, mode)
    def act(_=None):
        ws()
        return cs()
    return sn, cs, ws, act


def collect(env, frames, net=None):
    sn, cs, ws, act = make(env, net, "net" if net else "teach")
    sn.cue_err_fn = cue_error(env, 0.030, 0.020)
    if hasattr(env, "cue_fn"): sn.cue_err_fn = env.cue_fn(sn.cue_err_fn)  # irregular objects: the cue points at the visible centre
    D, n = [], 0
    env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev))
    env.t[:] = 0
    k = 0
    while n < frames:
        rec = net is not None or k % 2 == 0
        ws.camera = rec
        a = act()
        if rec and k > 2:
            i = torch.where(ws.ok & (torch.rand(env.n, device=env.dev) < 0.9))[0]  # the image just taken, with its pose
            if len(i):
                p, R, rel, px, low = ws.geom(ws.q)
                p_t, _, fk_t = env.kin.tcp(env.jq[:, :NJ])
                true = (fk_t[0][:, 8].transpose(1, 2) @ (env.o_top - p_t)[..., None])[..., 0]
                D.append([ws.img[i].clone(), px[i], low[i], ((true - rel) * S)[i], (env.lip[:, 2] - env.o_top[:, 2])[i]])
                n += len(i)
        env.step(a)
        k += 1
        if k % 12 == 0: env.resample_lights()
        gone = env.ever | (cs.state == 3)
        if bool(gone.any()): env.reset(gone)
    return [torch.cat([d[j] for d in D]) for j in range(5)]


def train(net, D, steps, lr, bs=256):
    n = len(D[0]); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    net.train(); t = time.time()
    for s in range(steps):
        i = torch.randint(n, (bs,), device=D[0].device)
        mu, lv = net(photometric(D[0][i]), D[1][i], D[2][i])
        err = mu - D[3][i]
        loss = F.smooth_l1_loss(mu, D[3][i], beta=0.2) + 0.1 * (0.5 * (lv + err.detach() ** 2 / lv.exp())).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if s % 500 == 0: print(json.dumps(dict(step=s, loss=round(loss.item(), 3), err_mm=[round(10 * x, 2) for x in err.detach().abs().mean(0).tolist()], s=round(time.time() - t))), flush=True)
    net.eval()


@torch.no_grad()
def test(net, D):
    out = []
    for i in range(0, len(D[0]), 512): out.append(torch.cat(net(D[0][i:i + 512], D[1][i:i + 512], D[2][i:i + 512]), 1))
    o = torch.cat(out); e = (o[:, :3] - D[3]) * 10; xy = e[:, :2].norm(dim=1); c = D[3][:, :2].norm(dim=1) * 10; h = D[4] * 1e3
    z = (e / 10 / (o[:, 3:] / 2).exp())
    for lo, hi in ((150, 400), (100, 150), (60, 100), (30, 60), (10, 30), (-20, 10)):
        m = (h >= lo) & (h < hi)
        if int(m.sum()) > 20: print(json.dumps(dict(height_mm=[lo, hi], n=int(m.sum()), cue_xy_err_mm=round(float(c[m].median()), 1), net_xy_med=round(float(xy[m].median()), 2), net_xy_p95=round(float(xy[m].quantile(.95)), 2), net_z_med=round(float(e[m, 2].abs().median()), 2), z_score=round(float(z[m].pow(2).mean().sqrt()), 2))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true"); ap.add_argument("--frames", type=int, default=80000); ap.add_argument("--steps", type=int, default=7000)
    ap.add_argument("--frames2", type=int, default=30000); ap.add_argument("--steps2", type=int, default=3500); ap.add_argument("--out", default="wrist_servo.pt"); ap.add_argument("--init", default="")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.5)
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    t0 = time.time(); say = lambda s: print(f"[{time.time() - t0:.0f} s] {s}", flush=True)
    if os.environ.get("CLUTTER_DIVERSE") == "1": ClutterEnv = diverse_env.DiverseEnv
    if os.environ.get("CLUTTER_IRREGULAR") == "1": ClutterEnv = irregular_env.IrregularEnv
    env = ClutterEnv(256, seed=31, cameras=dict(wrist=CAM_WRIST))
    held = collect(env, min(6000, a.frames)); say("held-out frames")
    D = collect(env, a.frames); say(f"round 1: {len(D[0])} frames, {torch.cuda.max_memory_allocated() / 2**30:.0f} GB")
    net = ServoNet().to(env.dev).to(memory_format=torch.channels_last)
    if a.init: net.load_state_dict(torch.load(HERE / a.init)); test(net, held); say("start weights on the held-out frames, above")
    train(net, D, a.steps, 1e-3); test(net, held); torch.save(net.state_dict(), HERE / a.out); say("round 1 trained")
    if a.frames2:
        D2 = collect(env, a.frames2, net); say("round 2 frames (network in the loop)"); test(net, D2)
        for j in range(5): D[j] = torch.cat([D[j], D2[j]]); D2[j] = None
        train(net, D, a.steps2, 5e-4); test(net, held); torch.save(net.state_dict(), HERE / a.out); say("round 2 trained")
