"""Distil the privileged clutter teacher into a student that sees only what the robot has.

Student input per 100 ms decision
  low 41      encoder q (noise, bias, age), qd estimate, command lead, suction command, previous action, commanded bin xy (28);
              cue (3): perceived position of the target's pick point at the START of the episode (calibration offset +
              noise), held constant: "which object", as a detector on the first ZED frame would give it. ASSUMED interface;
              time in the episode (1); the robot's own forward kinematics of the encoder reading: tcp, cup axis, cue - tcp,
              bin - tcp (11)
  wrist RGB   rendered 640x480 (shadows, light / colour / extrinsic DR), area-averaged x4 to 160x120 for the network
  ZED RGB     rendered 640x360, area-averaged x4 to 160x90, ONE decision (100 ms) old
No plunger compression, no seal flag, no object state, no clearances, no DR parameters. No recurrent memory (the previous
action is an input).

Two stages, both DAgger (labels = teacher action from privileged state, data aggregated):
  --stage low     image-free policy on the 41 low-dimensional inputs, 2048 worlds without cameras (cheap: 300k samples
                  per rollout). Reaches about 80 % on its own.
  --stage image   action = low policy + correction from the two image encoders (zero at the start), 256 worlds with
                  cameras; everything is trained.
What did not work (logs kept): one GRU student trained from scratch on 3 s snippets (sealed half, placed < 1 %) and on
whole episodes (sealed nothing): 500 gradient steps per round on 8-24 correlated sequences never fitted the teacher.

    $PY distill_clutter_student.py --stage low && $PY distill_clutter_student.py --stage image
Out: clutter_student_low.pt, clutter_student.pt, clutter_student_log.jsonl, clutter_student_inputs.png
"""

import argparse
import json
import time
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from clutter_env import CAM_WRIST, CAM_ZED, EP_LEN, ClutterEnv, evaluate
from policies import Norm, Teacher, mlp

HERE = Path(__file__).parent
TAU_NOISE = 0.2  # N m, sigma of the joint torque reading (ASSUMED)
CROP = (200, 240)  # x0, y0 of the 320x240 wrist crop
DOWN = 4  # network input = camera image area-averaged by this factor


class Encoder(nn.Module):
    """conv stack (/16) -> spatial-softmax keypoints + global average features"""

    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Conv2d(64, 96, 3, 2, 1), nn.ELU(), nn.Conv2d(96, 96, 3, 2, 1), nn.ELU(), nn.Conv2d(96, 64, 3, 1, 1))
        self.out = nn.Sequential(nn.Linear(64 * 3, 192), nn.ELU())

    def forward(self, img_u8):  # (B,H,W,3) uint8
        x = self.cnn(img_u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5)
        b, c, h, w = x.shape
        p = torch.softmax(x.view(b, c, -1), -1).view(b, c, h, w)
        ys, xs = torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device)
        return self.out(torch.cat([(p.sum(3) * ys).sum(2), (p.sum(2) * xs).sum(2), F.elu(x).mean((2, 3))], 1))


class LowNet(nn.Module):
    def __init__(self, n_low):
        super().__init__()
        self.norm = Norm(n_low)
        self.pi = mlp(n_low, (512, 512, 256), 7)

    def forward(self, low):
        return self.pi(self.norm(low))


def widen(sd, prefix, n_in, std=0.1):
    """state dict of a Norm + mlp whose first layer takes n_in inputs: the added inputs start with zero weight, so the
    network computes exactly what it did before. prefix: name of the mlp ("pi", "v")"""
    sd = dict(sd)
    w = sd[f"{prefix}.0.weight"]
    k = n_in - w.shape[1]
    assert k >= 0
    sd[f"{prefix}.0.weight"] = torch.cat([w, torch.zeros(len(w), k, device=w.device)], 1)
    if len(sd["norm.mean"]) < n_in:
        k = n_in - len(sd["norm.mean"])
        sd["norm.mean"] = torch.cat([sd["norm.mean"], torch.zeros(k, device=w.device)])
        sd["norm.std"] = torch.cat([sd["norm.std"], torch.full((k,), std, device=w.device)])
    return sd


class ClutterStudent(nn.Module):
    """low policy + image correction (last layer starts at zero, so it starts as the low policy)"""

    def __init__(self, n_low):
        super().__init__()
        self.low = LowNet(n_low)
        self.wrist, self.zed = Encoder(), Encoder()
        self.ctx = nn.Sequential(nn.Linear(n_low, 128), nn.ELU())
        self.res = mlp(192 * 2 + 128, (256, 128), 7)
        nn.init.zeros_(self.res[-1].weight)
        nn.init.zeros_(self.res[-1].bias)

    def forward(self, wrist, zed, low):
        return self.low(low) + self.res(torch.cat([self.wrist(wrist), self.zed(zed), self.ctx(self.low.norm(low))], 1))


class Senses:
    """what the student gets from the env: low-dimensional inputs, and (with cameras) the image pipeline"""

    def __init__(self, env, second="zed", tau_hist=0):
        self.env, self.second = env, second
        self.tau_hist = tau_hist  # number of earlier joint-torque readings appended to the inputs (contact is a change over time)
        self.cue_err_max = torch.zeros(3, device=env.dev)  # extra error of the cue only, uniform +- per axis; the teacher does not get it
        self.cue_err = torch.zeros(env.n, 3, device=env.dev)
        self.cue_err_fn = None  # tests: fixed error instead of a random one
        self.hist, self.last_t = torch.zeros(env.n, tau_hist + 1, 6, device=env.dev), torch.full((env.n,), -1, device=env.dev)
        self.cue = torch.zeros(env.n, 3, device=env.dev)
        self.zed_prev = None

    def low(self):
        e = self.env
        first = e.t == 0
        if bool(first.any()):
            noise = torch.randn(e.n, 3, device=e.dev) * e.p["perc_noise"][:, None]
            err = (torch.rand(e.n, 3, device=e.dev) * 2 - 1) * self.cue_err_max if self.cue_err_fn is None else self.cue_err_fn()
            self.cue_err = torch.where(first[:, None], err, self.cue_err)
            self.cue = torch.where(first[:, None], e.o_top + e.perc_bias + noise + self.cue_err, self.cue)
        prop = e.obs_prop()
        tcp, axis, _ = e.kin.tcp(prop[:, :6])  # forward kinematics of the ENCODER reading
        # joint torque feedback, as the real drives stream it (the repo confirms contact on the J2 / J3 torque rise,
        # contact_detector.py). Reading noise TAU_NOISE is ASSUMED.
        tau = e.jf[:, :6] + torch.randn(e.n, 6, device=e.dev) * TAU_NOISE * getattr(e, "tau_mult", 1.0)
        out = [prop, self.cue, (e.t[:, None] / EP_LEN).float(), tcp, axis, self.cue - tcp, e.goal_xy - tcp[:, :2], tau / 10.0]
        if self.tau_hist:  # newest first; a second call within the same decision replaces the newest entry, it does not shift
            moved = (e.t != self.last_t)[:, None, None]
            self.hist = torch.where(moved, torch.roll(self.hist, 1, 1), self.hist)
            self.hist[:, 0] = tau
            self.hist = torch.where(first[:, None, None], tau[:, None], self.hist)
            self.last_t = e.t.clone()
            out.append((self.hist[:, 1:] - tau[:, None]).flatten(1) / 10.0)
        return torch.cat(out, 1)

    def images(self):
        e = self.env
        first = e.t == 0
        down = lambda im: F.avg_pool2d(im.permute(0, 3, 1, 2).float(), DOWN).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        full = e.render("wrist")
        if self.second == "crop":  # lower-centre 320x240 of the wrist image (around the cup) at half resolution: 2x finer
            x0, y0 = CROP
            return down(full), F.avg_pool2d(full[:, y0:y0 + 240, x0:x0 + 320].permute(0, 3, 1, 2).float(), 2).round().to(torch.uint8).permute(0, 2, 3, 1).contiguous()
        wrist, zed_now = down(full), down(e.render("zed"))
        zed = zed_now if self.zed_prev is None else torch.where(first[:, None, None, None], zed_now, self.zed_prev)
        self.zed_prev = zed_now
        return wrist, zed


def augment(img):
    """per-image brightness / contrast, per-pixel noise, +-2 px shift (= +-8 px at camera resolution). (B,H,W,3) u8"""
    B, H, W, _ = img.shape
    x = img.float()
    g = lambda lo, hi: torch.empty(B, 1, 1, 1, device=img.device).uniform_(lo, hi)
    m = x.mean((1, 2, 3), keepdim=True)
    x = ((x - m) * g(0.8, 1.2) + m) * g(0.75, 1.25) + torch.randn_like(x) * g(0.0, 4.0)
    x = F.pad(x.clamp(0, 255).permute(0, 3, 1, 2), (2, 2, 2, 2), mode="replicate")
    dx, dy = np.random.randint(0, 5, 2)
    return x[:, :, dy:dy + H, dx:dx + W].permute(0, 2, 3, 1).to(torch.uint8)


def hard_scene(e):
    """the slices failure_analysis.py found: cue too high, target close to the base, cylinder"""
    t = e.target
    return (e.perc_bias[:, 2] > 0.0015) | (e.obj_p[e.ar, t, :2].norm(dim=1) < 0.39) | e.is_cyl.expand(e.n, -1)[e.ar, t]


class WeightedReset:
    """while .k > 0, every reset re-draws the worlds that did not land in a hard scene, k times (k = 2: hard scenes come
    up about 2-3 times as often). k = 0 is the plain distribution (used for every evaluation)."""

    def __init__(self, env):
        self.env, self.orig, self.k = env, env.reset, 0
        env.reset = self

    def __call__(self, mask):
        self.orig(mask)
        for _ in range(self.k):
            m = mask & ~hard_scene(self.env)
            if bool(m.any()):
                self.orig(m)


def loss_fn(out, lab):
    return F.smooth_l1_loss(out[:, :6], lab[:, :6], beta=0.1) + 0.3 * F.mse_loss(out[:, 6], lab[:, 6])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("low", "image"), required=True)
    ap.add_argument("--nworld", type=int, default=0, help="default 2048 (low) / 256 (image)")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--updates", type=int, default=0, help="gradient steps per round; default 4000 (low) / 1500 (image)")
    ap.add_argument("--teacher", default="clutter_teacher_v2_cartesian_carry.pt")
    ap.add_argument("--mem", type=float, default=0.45)
    ap.add_argument("--tag", default="clutter_student")
    ap.add_argument("--second", choices=("crop", "zed"), default="crop", help="second image: sharper wrist crop, or the ZED "
                    "(first version; the image-swap test showed the ZED was ignored)")
    ap.add_argument("--noise", type=float, default=0.0, help="std of joint-action noise on the EXECUTED action while collecting "
                    "(labels stay clean): needed before RL, a student distilled without it fails under exploration noise")
    ap.add_argument("--init", default="", help="low stage: continue from this checkpoint (rounds then start student-driven)")
    ap.add_argument("--hard", type=int, default=2, help="re-draws toward the hard scenes while collecting (0 = off)")
    a = ap.parse_args()
    img = a.stage == "image"
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.manual_seed(0)
    np.random.seed(0)
    n = a.nworld or (256 if img else 2048)
    env = ClutterEnv(n, seed=11, cameras=(dict(wrist=CAM_WRIST, zed=CAM_ZED) if a.second == "zed" else dict(wrist=CAM_WRIST)) if img else None)
    dev = env.dev
    teacher = Teacher(obs_dim=env.obs_priv().shape[1], hidden=(512, 256, 128)).to(dev)
    teacher.load_state_dict(torch.load(HERE / a.teacher))
    teacher.eval()
    sens = Senses(env, a.second)
    wreset = WeightedReset(env)
    n_low = sens.low().shape[1]
    student = (ClutterStudent(n_low) if img else LowNet(n_low)).to(dev)
    if img:
        student.low.load_state_dict(torch.load(HERE / f"{a.tag}_low.pt"))
    logf = open(HERE / f"{a.tag}_log.jsonl", "a" if img else "w")
    T0 = time.time()

    def log(d):
        d["t"] = round(time.time() - T0, 1)
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    def rollout(beta, record):
        """first episode of every world (clutter_env.evaluate); the student drives a (1 - beta) share of the worlds"""
        use_t = torch.rand(env.n, device=dev) < beta
        sens.zed_prev = None
        rec = []
        if img:
            env.resample_lights()

        def act(e):
            low = sens.low()
            lab = teacher.mean(e.obs_priv())
            lab[:, 6] = torch.sign(lab[:, 6])
            if img:
                wrist, zed = sens.images()
                a_s = student(wrist, zed, low)
                if record:
                    rec.append((low.cpu(), lab.cpu(), wrist.cpu(), zed.cpu()))
            else:
                a_s = student(low)
                if record:
                    rec.append((low, lab))
            out = torch.where(use_t[:, None], lab, a_s.clamp(-1, 1))
            if record and a.noise:
                out = out.clone()
                out[:, :6] += a.noise * torch.randn_like(out[:, :6])
            return out

        res = evaluate(env, act)
        return res, ([torch.cat(x) for x in zip(*rec)] if record else None)

    log(dict(stage="setup", student=a.stage, nworld=n, teacher=a.teacher, n_low=n_low, params=sum(p.numel() for p in student.parameters()),
             **(dict(wrist=CAM_WRIST, zed=CAM_ZED, net_input_downsample=DOWN) if img else {})))
    if a.init and not img:
        student.load_state_dict(torch.load(HERE / a.init))
    betas = [0.3, 0.0] if (img or a.init) else [1.0, 0.5, 0.2, 0.0]  # teacher's share of the worlds per round (last value repeats)
    n_up = a.updates or (2000 if img else 4000)
    bs = 256 if img else 4096
    DATA = []  # per round: low, label (, wrist, zed) as flat sample tensors; images on the CPU
    for it in range(a.iters):
        beta = betas[min(it, len(betas) - 1)]
        t = time.time()
        wreset.k = a.hard
        with torch.no_grad():
            res, d = rollout(beta, True)
        wreset.k = 0
        DATA.append(d)
        res.pop("by_target", None)
        log(dict(stage=f"{a.stage}_collect", iter=it, teacher_share=beta, hard_weighted=a.hard, collect_s=round(time.time() - t, 1), **res))
        if it == 0 and not img and not a.init:
            student.norm.fit(d[0])
        if it == 0 and img:
            k = [x * env.n for x in (0, 10, 20, 35)]
            imageio.imwrite(HERE / f"{a.tag}_inputs.png", np.concatenate([np.concatenate(
                [np.concatenate([d[2][s + w].numpy(), np.pad(d[3][s + w].numpy(), ((0, 120 - d[3].shape[1]), (0, 0), (0, 0)))], 1) for w in range(4)], 1) for s in k], 0))
        if img:
            opt = torch.optim.AdamW([dict(params=student.low.parameters(), lr=1e-4),
                                     dict(params=[p for k_, p in student.named_parameters() if not k_.startswith("low.")], lr=5e-4)], weight_decay=1e-5)
        else:
            opt = torch.optim.AdamW(student.parameters(), lr=3e-4 if a.init else 1e-3)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: 0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * u / n_up)))
        sizes = np.array([len(x[0]) for x in DATA], dtype=np.float64)
        t, tot = time.time(), 0.0
        student.train()
        for u in range(n_up):
            parts = []
            for j in np.random.choice(len(DATA), 4, p=sizes / sizes.sum()):
                i = torch.randint(0, len(DATA[j][0]), (bs // 4,))
                parts.append([x[i.to(x.device)].to(dev) for x in DATA[j]])
            b = [torch.cat(x) for x in zip(*parts)]
            out = student(augment(b[2]), augment(b[3]), b[0]) if img else student(b[0])
            loss = loss_fn(out, b[1])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            sch.step()
            tot += float(loss.detach()) if u >= n_up - 200 else 0.0
        student.eval()
        torch.save(student.state_dict(), HERE / (f"{a.tag}.pt" if img else f"{a.tag}_low.pt"))
        log(dict(stage=f"{a.stage}_train", iter=it, samples=int(sizes.sum()), loss_last200=round(tot / 200, 5), train_s=round(time.time() - t, 1)))
    with torch.no_grad():
        for name, dr in (("dr", True), ("nominal", False)):
            env.set_dr(dr)
            env.reset_stats()
            res, _ = rollout(0.0, False)
            log(dict(stage=f"{a.stage}_student_eval_{name}", **res))
            st = env.stats
            log(dict(stage=f"{a.stage}_student_limits_{name}", max_joint_speed_deg_s=round(float(np.degrees(st["max_qd"])), 1),
                     max_torque_Nm=round(st["max_tau"], 1), min_wall_mm=round(st["min_wall"] * 1000, 1),
                     min_static_mm=round(st["min_static"] * 1000, 1), max_plunger_mm=round(st["max_x"] * 1000, 1)))
            if img:
                low_only = lambda e: student.low(sens.low()).clamp(-1, 1)
                r2 = evaluate(env, low_only)
                r2.pop("by_target", None)
                log(dict(stage=f"image_student_without_correction_{name}", **r2))
            res, _ = rollout(1.0, False)
            res.pop("by_target", None)
            log(dict(stage=f"teacher_eval_{name}", **res))
