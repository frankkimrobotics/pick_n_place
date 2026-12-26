"""Is the object on the cup? Small network on TWO wrist images (320x240), one at the start of the lift and one at least 35 mm higher: what
is held stays where it is in the picture, what is left behind moves away. The cell has no vacuum sensor.
Training pictures: the normal controller, pump kept off in half of the worlds (it feels the contact, lifts and leaves empty-handed).
    $PY hold_check.py [frames] [steps]      -> hold_check.pt"""
import json, sys, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import os
if os.environ.get("CLUTTER_IRREGULAR") == "1": import irregular_env  # noqa: E402
if os.environ.get("CLUTTER_DIVERSE") == "1": import diverse_env  # noqa: E402  varied scenes, adds object slots; must come first
from clutter_env import CAM_WRIST, TYPE_NAMES, ClutterEnv
from distill_clutter_student import LowNet, Senses
from recover import Recover
from wrist_servo import HERE, Res, photometric


RISE, RISE_MAX = float(os.environ.get("HOLD_RISE", "0.035")), 0.18  # m above the first picture


class HoldNet(nn.Module):
    def __init__(self):
        super().__init__()
        d = lambda a, b, k=3: nn.Sequential(nn.Conv2d(a, b, k, 2, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU())
        self.f = nn.Sequential(d(6, 24, 5), d(24, 48), d(48, 96), Res(96), d(96, 128), Res(128), d(128, 128), nn.Flatten(), nn.Dropout(0.2), nn.Linear(128 * 8 * 10, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, img):
        # img (B,240,320,6): first and present picture
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.f((img.permute(0, 3, 1, 2).float() / 255 - 0.5).contiguous(memory_format=torch.channels_last)).float()[:, 0]


def look(env):
    return F.avg_pool2d(env.render("wrist").permute(0, 3, 1, 2).float(), 2).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()


class Held:
    """held_fn for Recover: answers from the picture of the PREVIOUS decision (100 ms old), only between RISE and RISE_MAX. 1 = no answer"""
    def __init__(self, env, net):
        self.e, self.net, self.pub = env, net, []; n, d = env.n, env.dev
        self.a, self.b = [torch.zeros(n, 240, 320, 3, dtype=torch.uint8, device=d) for _ in range(2)]
        self.has, self.ok, self.h0, self.last = torch.zeros(n, dtype=torch.bool, device=d), torch.zeros(n, dtype=torch.bool, device=d), torch.zeros(n, device=d), torch.full((n,), -9, device=d)

    @torch.no_grad()
    def __call__(self, up, h):
        e = self.e; p = torch.ones(e.n, device=e.dev)
        go_on = up & (e.t == self.last + 1)  # the same lift as at the last decision
        self.has &= go_on; self.ok &= go_on
        i = torch.where(self.ok)[0]; self.said = self.ok.clone()  # worlds with an answer in this decision
        if len(i): p[i] = torch.sigmoid(self.net(torch.cat([self.a[i], self.b[i]], -1))); self.pub.append(torch.stack([p[i], e.latched[i].float(), e.ever[i].float()], 1))
        new = up & ~self.has; self.ok = up & self.has & (h - self.h0 > RISE) & (h - self.h0 < RISE_MAX)
        if bool((new | self.ok).any()):
            im = look(e); self.a[new] = im[new]; self.b[self.ok] = im[self.ok]
        self.h0 = torch.where(new, h, self.h0); self.has |= new; self.last = torch.where(up, e.t, self.last)
        return p


def collect(env, frames, per=6):
    sn = Senses(env); pi = LowNet(sn.low().shape[1]).to(env.dev); pi.load_state_dict(torch.load(HERE / "s5c_student_low.pt")); pi.eval()
    cs = Recover(env, sn, lambda o: pi(o).clamp(-1, 1), max_retry=0)
    env.reset(torch.ones(env.n, dtype=torch.bool, device=env.dev)); env.evaluating = True
    off = torch.rand(env.n, device=env.dev) < 0.5; cnt = torch.zeros(env.n, device=env.dev); D, n, k = [], 0, 0
    A, has, h0 = torch.zeros(env.n, 240, 320, 3, dtype=torch.uint8, device=env.dev), torch.zeros(env.n, dtype=torch.bool, device=env.dev), torch.zeros(env.n, device=env.dev)
    err = lambda: torch.cat([torch.randn(env.n, 2, device=env.dev) * 0.003, torch.randn(env.n, 1, device=env.dev) * 0.004], 1); sn.cue_err_fn = err
    from clutter_scene import TIP_R
    while n < frames:
        m = (cs.state < 2) & ~env.ever & (env.t == 1); sn.cue[m] = (env.o_top + err())[m]
        a = cs().clone(); a[off, 6] = -1.0
        h = env.lip[:, 2] - sn.cue[:, 2]; up = (cs.state >= 2) & (cs.left == 0) & (h > 0.028) & (env.t > 0); has &= up
        new = up & ~has; take = up & has & (h - h0 > RISE) & (h - h0 < RISE_MAX)
        if bool((new | take).any()):
            im = look(env); A[new] = im[new]; h0 = torch.where(new, h, h0); has |= new; i = torch.where(take)[0]; im = torch.cat([A, im], -1); D.append([im[i].clone(), env.latched[i].float(), env.target[i], env.mass[i, env.target[i]]]); n += len(i); cnt[i] += 1
        env.step(a); k += 1
        if k % 10 == 0: env.resample_lights()
        gone = (cnt >= per) | (env.t > 80) | (has & (h - h0 > RISE_MAX))
        if bool(gone.any()): off[gone] = torch.rand(int(gone.sum()), device=env.dev) < 0.5; cnt[gone] = 0; has[gone] = False; env.reset(gone)
        cnt[env.t == 0] = 0
    return [torch.cat([d[j] for d in D]) for j in range(4)]


def twin(im):  # same colour change for both pictures, separate noise is included
    b = len(im); x = photometric(im.permute(0, 3, 1, 2).reshape(b, 2, 3, 240, 320).permute(0, 1, 3, 4, 2).reshape(b, 480, 320, 3))
    return torch.cat([x[:, :240], x[:, 240:]], -1)


@torch.no_grad()
def test(net, D):
    p = torch.cat([torch.sigmoid(net(D[0][i:i + 512])) for i in range(0, len(D[0]), 512)]); y = D[1] > .5
    r = dict(n=len(p), held=round(float(y.float().mean()), 3), held_called_empty=round(float((p[y] < .5).float().mean()), 4), empty_called_held=round(float((p[~y] >= .5).float().mean()), 4))
    r["by_type"] = {TYPE_NAMES[t]: [round(float((p[y & (D[2] == t)] < .5).float().mean()), 3), round(float((p[~y & (D[2] == t)] >= .5).float().mean()), 3)] for t in range(len(TYPE_NAMES))}
    return r


if __name__ == "__main__":
    n, steps = int(sys.argv[1]) if len(sys.argv) > 1 else 24000, int(sys.argv[2]) if len(sys.argv) > 2 else 1500
    torch.cuda.set_per_process_memory_fraction(0.4); torch.backends.cudnn.benchmark = True; torch.manual_seed(1); t0 = time.time()
    if os.environ.get("CLUTTER_DIVERSE") == "1": ClutterEnv = diverse_env.DiverseEnv
    if os.environ.get("CLUTTER_IRREGULAR") == "1": ClutterEnv = irregular_env.IrregularEnv
    env = ClutterEnv(256, seed=61, cameras=dict(wrist=CAM_WRIST)); held = collect(env, 3000); print("held-out", round(time.time() - t0), flush=True)
    env.g.manual_seed(777); D = collect(env, n); print("frames", len(D[0]), "holding", float(D[1].mean()), round(time.time() - t0), "s", flush=True)
    for f in os.environ.get("HOLD_OLD", "").split():  # earlier networks on the same held-out pictures
        o = HoldNet().to(env.dev).to(memory_format=torch.channels_last); o.load_state_dict(torch.load(HERE / f)); o.eval(); print(f, json.dumps(test(o, held)), flush=True)
    net = HoldNet().to(env.dev).to(memory_format=torch.channels_last); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3, fused=True); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps)
    for s in range(steps):
        i = torch.randint(len(D[0]), (256,), device=env.dev); l = F.binary_cross_entropy_with_logits(net(twin(D[0][i])), D[1][i] * 0.98 + 0.01)
        opt.zero_grad(); l.backward(); opt.step(); sch.step()
        if s % 250 == 0: print(s, round(l.item(), 4), round(time.time() - t0), flush=True)
    net.eval(); print(json.dumps(test(net, held)), flush=True); torch.save(net.state_dict(), HERE / os.environ.get("HOLD_OUT", "hold_check.pt"))
    from PIL import Image
    import numpy as np
    idx = torch.cat([torch.where(held[1] > .5)[0][::150][:4], torch.where(held[1] < .5)[0][::150][:4]]); im = held[0][idx][..., 3:].cpu().numpy()
    if os.environ.get("HOLD_PNG"): Image.fromarray(np.concatenate([np.concatenate(im[:4], 1), np.concatenate(im[4:], 1)], 0)).save(os.environ["HOLD_PNG"])
