"""NOT RUN YET (design only: the student RGB resolution is still open).

DAgger distillation: privileged PPO teacher -> student on the ZED image + proprioception.

Iteration 0 collects under the teacher (behaviour-cloning seed); later iterations run the student in a growing share
of the worlds, so the data contains the student's own mistakes. Every sample is labelled with the teacher's action
computed from the privileged state. The dataset is aggregated across iterations.

    $PY distill_student.py --nworld 512 --iters 5
"""

import argparse
import json
import time
from pathlib import Path

import imageio
import numpy as np
import torch
import torch.nn.functional as F

from batch_env import EP_LEN, MyCobotBatchEnv
from mycobot_common import student_cam_wh
from policies import Student, Teacher, evaluate

HERE = Path(__file__).parent
BETA = [1.0, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0]  # share of worlds driven by the teacher per iteration


def augment(img):
    """random +-3 px shift (camera pose jitter stand-in)"""
    b, h, w, _ = img.shape
    pad = F.pad(img.permute(0, 3, 1, 2), (3, 3, 3, 3), mode="replicate")
    dx, dy = np.random.randint(0, 7, 2)
    return pad[:, :, dy:dy + h, dx:dx + w].permute(0, 2, 3, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nworld", type=int, default=512)
    ap.add_argument("--iters", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--teacher", default=str(HERE / "teacher.pt"))
    ap.add_argument("--mem", type=float, default=0.35)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(a.mem)
    torch.manual_seed(0)
    np.random.seed(0)
    env = MyCobotBatchEnv(a.nworld, seed=7, camera=student_cam_wh())  # resolution: mycobot_common.STUDENT_CAM (provisional)
    dev = env.dev
    teacher = Teacher().to(dev)
    teacher.load_state_dict(torch.load(a.teacher))
    teacher.eval()
    student = Student().to(dev)
    logf = open(HERE / "student_log.jsonl", "w")
    T0 = time.time()

    def log(d):
        d["t"] = round(time.time() - T0, 1)
        print(json.dumps(d), flush=True)
        logf.write(json.dumps(d) + "\n")
        logf.flush()

    def t_act(e):
        return teacher.mean(e.obs_priv())

    def s_act(e):
        return student(e.student_image(), e.obs_prop())

    with torch.no_grad():
        log(dict(stage="teacher_eval", **evaluate(env, t_act)))
    IMG, PROP, LAB = [], [], []
    for it in range(a.iters):
        beta = BETA[min(it, len(BETA) - 1)]
        env.reset(torch.ones(env.n, dtype=torch.bool, device=dev))
        use_teacher = torch.rand(env.n, device=dev) < beta
        t = time.time()
        with torch.no_grad():
            for k in range(EP_LEN):
                img, prop = env.student_image(), env.obs_prop()
                lab = t_act(env)
                lab[:, 6] = torch.sign(lab[:, 6])  # crisp suction label
                IMG.append(img.clone())
                PROP.append(prop.clone())
                LAB.append(lab.clone())
                act = lab if beta >= 1.0 else torch.where(use_teacher[:, None], lab, student(img, prop))
                env.step(act)
        collect_s = time.time() - t
        if it == 0:
            imageio.imwrite(HERE / "student_input_samples.png",
                            np.concatenate([np.concatenate(list(IMG[k][:6].cpu().numpy()), 1) for k in (0, 30, 60, 90)], 0))
            student.norm.fit(torch.cat(PROP))
        X, P, Y = torch.cat(IMG), torch.cat(PROP), torch.cat(LAB)
        opt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4)
        nb = len(X) // 1024 + 1
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * nb, eta_min=5e-5)
        t = time.time()
        for ep in range(a.epochs):
            perm = torch.randperm(len(X), device=dev)
            tot = 0.0
            for idx in perm.split(1024):
                out = student(augment(X[idx]), P[idx])
                loss = F.mse_loss(out, Y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += float(loss.detach()) * len(idx)
        train_s = time.time() - t
        torch.save(student.state_dict(), HERE / "student.pt")
        with torch.no_grad():
            ev = evaluate(env, s_act)
        log(dict(stage="dagger", iter=it, beta=beta, samples=len(X), loss=tot / len(X), collect_s=round(collect_s, 1),
                 train_s=round(train_s, 1), **ev))
    log(dict(stage="limits", **env.stats))
