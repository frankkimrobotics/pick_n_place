"""Videos of the batched env: (1) a 4x4 grid of worlds at three teacher checkpoints, (2) the tiled per-world ZED views.

    $PY render_training_video.py            # batched_rl_training.mp4
    $PY render_training_video.py --zed      # batched_zed_views.mp4
"""

import argparse
from pathlib import Path

import imageio
import numpy as np
import pyglet

pyglet.options["headless"] = True

import torch  # noqa: E402
import warp as wp  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import newton  # noqa: E402
from batch_env import EP_LEN, MyCobotBatchEnv  # noqa: E402
from policies import Teacher  # noqa: E402

HERE = Path(__file__).parent
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 26)


def label(frame, text):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 44], fill=(20, 22, 28))
    d.text((14, 7), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


@torch.no_grad()
def rollout(env, act_fn, frame_fn, steps):
    n = env.n
    env.g.manual_seed(123)  # same object placements for every checkpoint
    env.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    first = torch.zeros(n, dtype=torch.bool, device=env.dev)
    succ = torch.zeros(n, dtype=torch.bool, device=env.dev)
    frames = []
    for i in range(steps):
        r, done, info = env.step(act_fn(env))
        succ |= info["success"] & done & ~first
        first |= done
        frames.append(frame_fn(i))
    return frames, int(succ.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--zed", action="store_true")
    ap.add_argument("--nworld", type=int, default=16)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.25)
    n = a.nworld
    side = int(round(n**0.5))

    if not a.zed:
        env = MyCobotBatchEnv(n, seed=3)
        viewer = newton.viewer.ViewerGL(width=1280, height=720, headless=True)
        viewer.set_model(env.model)
        viewer.show_collision = True
        viewer.show_static = True
        viewer.set_world_offsets((1.7, 1.5, 0.0))
        viewer.set_camera(wp.vec3(4.2, -4.3, 3.7), pitch=-37.0, yaw=138.0)

        def frame(i):
            viewer.begin_frame(i * 0.1)
            viewer.log_state(env.state)
            viewer.end_frame()
            return viewer.get_frame().numpy()

        torch.manual_seed(0)
        segs = [("1/4 untrained (random init)", "teacher_init.pt"), ("2/4 cloned from the scripted expert", "teacher_bc.pt"),
                ("3/4 PPO iteration 20", "teacher_iter020.pt"), ("4/4 PPO iteration 60 (final)", "teacher.pt")]
        writer = imageio.get_writer(str(HERE / "batched_rl_training.mp4"), fps=20, codec="libx264", quality=8, macro_block_size=1)
        for name, ck in segs:
            net = Teacher().to(env.dev)
            net.load_state_dict(torch.load(HERE / ck))
            frames, ok = rollout(env, lambda e: net.mean(e.obs_priv()), frame, EP_LEN)
            print(f"{name}: {ok}/{n} first episodes placed in the bin", flush=True)
            for f in frames:
                writer.append_data(label(f, f"{name}   |   {ok}/{n} worlds placed the box in the bin   |   2x speed"))
        writer.close()
    else:
        from mycobot_common import student_cam_wh

        W, H = student_cam_wh()
        env = MyCobotBatchEnv(n, seed=3, camera=(W, H))
        net = Teacher().to(env.dev)
        net.load_state_dict(torch.load(HERE / "teacher.pt"))
        last = {}
        up = max(1, 320 // W)

        def act(e):  # the teacher drives; the tiles are the images a student would receive (delay + vision DR applied)
            last["img"] = e.student_image()
            return net.mean(e.obs_priv())

        def frame(i):
            img = last["img"].cpu().numpy()
            rows = [np.concatenate(list(img[r * side:(r + 1) * side]), 1) for r in range(side)]
            big = np.concatenate(rows, 0).repeat(up, 0).repeat(up, 1)
            return np.pad(big, ((44, 0), (0, 0), (0, 0)))

        frames, ok = rollout(env, act, frame, EP_LEN)
        print(f"zed clip: teacher acting, {ok}/{n} first episodes placed in the bin")
        writer = imageio.get_writer(str(HERE / "batched_zed_views.mp4"), fps=20, codec="libx264", quality=8, macro_block_size=1)
        for f in frames:
            writer.append_data(label(f, f"ZED view per world, {W}x{H} (provisional), vision DR on | teacher acting | {ok}/{n} placed | 2x"))
        writer.close()
