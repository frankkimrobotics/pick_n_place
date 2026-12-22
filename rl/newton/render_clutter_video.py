"""Videos of the cluttered env.

    $PY render_clutter_video.py           # clutter_rl_training.mp4: 4x4 worlds at 4 teacher checkpoints
    $PY render_clutter_video.py --cams    # clutter_cameras.mp4: wrist 640x480 + ZED per world, shadows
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
from clutter_env import CAM_WRIST, CAM_ZED, EP_LEN, TYPE_NAMES, ClutterEnv  # noqa: E402
from policies import Teacher  # noqa: E402

HERE = Path(__file__).parent
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
HID = (512, 256, 128)


def label(frame, text):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 40], fill=(20, 22, 28))
    d.text((12, 7), text, fill=(255, 255, 255), font=FONT)
    return np.asarray(im)


def load(env, ck):
    net = Teacher(obs_dim=env.obs_priv().shape[1], hidden=HID).to(env.dev)
    net.load_state_dict(torch.load(HERE / ck))
    return net


@torch.no_grad()
def rollout(env, act_fn, frame_fn, steps):
    n = env.n
    env.g.manual_seed(123)
    env.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    first = torch.zeros(n, dtype=torch.bool, device=env.dev)
    succ = torch.zeros(n, dtype=torch.bool, device=env.dev)
    crush = torch.zeros(n, dtype=torch.bool, device=env.dev)
    frames = []
    for i in range(steps):
        frames.append(frame_fn(i, first, succ))
        r, done, info = env.step(act_fn(env))
        succ |= info["success"] & done & ~first
        crush |= info["crushed"] & done & ~first
        first |= done
    return frames, int(succ.sum()), int(crush.sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cams", action="store_true")
    ap.add_argument("--nworld", type=int, default=16)
    ap.add_argument("--picks", action="store_true", help="one clip of batched picks with --ckpt")
    ap.add_argument("--ckpt", default="clutter_teacher.pt")
    ap.add_argument("--who", default="teacher")
    ap.add_argument("--student", action="store_true", help="with --cams: the distilled student (clutter_student.pt) acts from its cameras")
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.3)
    torch.manual_seed(0)

    if not a.cams:
        n = a.nworld
        env = ClutterEnv(n, seed=3)
        viewer = newton.viewer.ViewerGL(width=1280, height=720, headless=True)
        viewer.set_model(env.model)
        viewer.show_collision = True
        viewer.show_static = True
        viewer.set_world_offsets((1.7, 1.5, 0.0))
        viewer.set_camera(wp.vec3(4.2, -4.3, 3.7), pitch=-37.0, yaw=138.0)

        def frame(i, first, succ):
            viewer.begin_frame(i * 0.1)
            viewer.log_state(env.state)
            viewer.end_frame()
            return viewer.get_frame().numpy()

        segs = [(f"Batched picks, {a.who}", a.ckpt)] if a.picks else [("1/4 untrained", "clutter_teacher_init.pt"), ("2/4 cloned from the scripted expert", "clutter_teacher_bc.pt"),
                ("3/4 PPO iteration 20", "clutter_teacher_iter020.pt"), ("4/4 PPO iteration 60 (final)", "clutter_teacher.pt")]
        writer = imageio.get_writer(str(HERE / ("clutter_batched_picks.mp4" if a.picks else "clutter_rl_training.mp4")), fps=20, codec="libx264", quality=8, macro_block_size=1)
        for name, ck in segs:
            net = load(env, ck)
            frames, ok, cr = rollout(env, lambda e: net.mean(e.obs_priv()), frame, EP_LEN)
            print(f"{name}: {ok}/{n} placed, {cr} crushed", flush=True)
            for f in frames:
                writer.append_data(label(f, f"{name}  |  {ok}/{n} worlds placed their object in the bin  |  clutter, DR on  |  2x"))
        writer.close()
    else:
        n = 4
        env = ClutterEnv(n, seed=11, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED))
        env.resample_camera_jitter(torch.ones(n, dtype=torch.bool, device=env.dev))
        net = load(env, a.ckpt)
        zw = int(CAM_ZED[0] * 480 / CAM_ZED[1])

        def frame(i, first, succ):
            w, z = env.render("wrist").cpu().numpy(), env.render("zed").cpu().numpy()
            vis, _ = env.target_visibility("zed")
            tiles = []
            for k in range(n):
                zi = np.asarray(Image.fromarray(z[k]).resize((zw, 480), Image.BILINEAR))
                pair = np.concatenate([w[k], zi], 1)
                im = Image.fromarray(pair)
                d = ImageDraw.Draw(im)
                tname = TYPE_NAMES[int(torch.where(env.ever, env.held, env.target)[k])]
                state = "placed" if bool(succ[k]) else ("done" if bool(first[k]) else ("holding" if bool(env.latched[k]) else "reaching"))
                v = float(vis[k])
                d.rectangle([0, 0, pair.shape[1], 24], fill=(20, 22, 28))
                d.text((8, 3), f"wrist 640x480   target: {tname}   {state}   plunger {float(env.x_pl[k]) * 1000:4.1f} mm", fill=(255, 255, 255), font=SMALL)
                d.text((CAM_WRIST[0] + 8, 3), f"ZED   target visible past the arm: {'n/a' if v != v else f'{100 * v:3.0f} %'}", fill=(255, 255, 255), font=SMALL)
                tiles.append(np.asarray(im)[::2, ::2])
            return np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)

        act, who, out = (lambda e: net.mean(e.obs_priv())), "teacher", "clutter_cameras.mp4"
        if a.student:
            from distill_clutter_student import ClutterStudent, Senses

            sens = Senses(env)
            stu = ClutterStudent(sens.low().shape[1]).to(env.dev)
            stu.load_state_dict(torch.load(HERE / "clutter_student.pt"))
            stu.eval()

            def act(e):
                low = sens.low()
                return stu(*sens.images(), low).clamp(-1, 1)

            who, out = "student", "clutter_student_cameras.mp4"
        frames, ok, cr = rollout(env, act, frame, EP_LEN)
        print(f"camera clip: {who} acting, {ok}/{n} placed, {cr} crushed")
        writer = imageio.get_writer(str(HERE / out), fps=20, codec="libx264", quality=8, macro_block_size=1)
        for f in frames:
            f = np.pad(f, ((40, f.shape[0] % 2), (0, f.shape[1] % 2), (0, 0)))
            writer.append_data(label(f, ("Student acting from these two cameras + joint readings" if a.student else "What a student would see: wrist camera + ZED, shadows and light randomised | teacher acting") + " | 2x"))
        writer.close()
