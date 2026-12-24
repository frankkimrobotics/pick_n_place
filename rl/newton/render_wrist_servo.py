"""Video of the wrist camera steering the arm: ZED view above, wrist view below. Red cross = the starting estimate (30 mm off
sideways), green circle = the live estimate from the wrist images. Worlds are picked by object type, not by outcome."""
import math, sys
import imageio, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from clutter_env import CAM_WRIST, CAM_ZED, EP_LEN, TYPE_NAMES, ClutterEnv
import wrist_servo as W
torch.cuda.set_per_process_memory_fraction(0.3)
N = 64; torch.manual_seed(5)
env = ClutterEnv(N, seed=55, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED)); dev = env.dev
net = W.ServoNet().to(dev).to(memory_format=torch.channels_last); net.load_state_dict(torch.load(W.HERE / "wrist_servo_div.pt")); net.eval()
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 22)
with torch.no_grad():
    sn, cs, ws, act = W.make(env, net)
    th, z = torch.rand(N, device=dev) * 6.2832, (torch.rand(N, device=dev) * 2 - 1) * 0.02
    err = torch.stack([0.03 * th.cos(), 0.03 * th.sin(), z], 1); sn.cue_err_fn = lambda: err
    env.g.manual_seed(5); env.reset(torch.ones(N, dtype=torch.bool, device=dev))
    ty = env.target.tolist(); want = [ty.index(k) for k in (0, 3, 5, 2, 4, 6) if k in ty]
    print("worlds", want, [TYPE_NAMES[ty[i]] for i in want])
    frames, done_at, res = [[] for _ in want], {}, {}
    for t in range(EP_LEN):
        a = act()
        if t > 0:
            wr, zd = env.render("wrist"), env.render("zed")
            p, _, fk = env.kin.tcp(env.jq[:, :6]); R = fk[0][:, 8]
            def px(P):
                v = ((R.transpose(1, 2) @ (P - p)[..., None])[..., 0] - ws.cam_p) @ ws.cam_R
                q = (-v[:, 2]).clamp(min=0.02); f = 2 * ws.focal
                return torch.stack([320 + f * v[:, 0] / q, 240 - f * v[:, 1] / q], 1).tolist()
            c0, c1 = px(ws.cue0), px(sn.cue)
            for c, w in enumerate(want):
                if w in done_at: continue
                im = Image.fromarray(np.vstack([zd[w].cpu().numpy(), wr[w].cpu().numpy()])); d = ImageDraw.Draw(im); o = 360
                st = "carrying" if bool(env.ever[w]) else ("creeping down" if int(cs.state[w]) == 1 else ("contact" if int(cs.state[w]) == 2 else "camera steering"))
                if not bool(env.ever[w]):
                    x, y = c0[w]; y += o
                    if y > o: d.line((x - 14, y - 14, x + 14, y + 14), fill=(230, 30, 30), width=5); d.line((x - 14, y + 14, x + 14, y - 14), fill=(230, 30, 30), width=5)
                    x, y = c1[w]; y += o
                    if y > o + 16: d.ellipse((x - 16, y - 16, x + 16, y + 16), outline=(20, 220, 60), width=5)
                    e = 1e3 * float((sn.cue[w] - env.o_top[w])[:2].norm()); st += f"   error {e:.0f} mm"
                for (tx, yy) in ((f"{TYPE_NAMES[ty[w]]}   {t / 10:.1f} s", 8), (st, o + 8)):
                    d.rectangle((0, yy - 6, d.textlength(tx, font=font) + 20, yy + 28), fill=(0, 0, 0)); d.text((10, yy), tx, font=font, fill=(255, 255, 255))
                frames[c].append(np.asarray(im))
        _, done, info = env.step(a)
        for w in want:
            if bool(done[w]) and w not in done_at: done_at[w], res[w] = t, bool(info["success"][w])
        ws.skip |= done
        if all(w in done_at for w in want): break
print("placed", {TYPE_NAMES[ty[w]]: res.get(w) for w in want})
wtr = imageio.get_writer(str(W.HERE / "wrist_servo.mp4"), fps=10, codec="libx264", quality=None, macro_block_size=1, output_params=["-crf", "23", "-movflags", "+faststart"])
for s in range(0, len(want), 3):
    g = frames[s:s + 3]
    for t in range(max(map(len, g)) + 8): wtr.append_data(np.hstack([f[min(t, len(f) - 1)] for f in g]))
    k = [int(len(g[0]) * q) for q in (0.04, 0.25)]
    imageio.imwrite(f"{sys.argv[1]}/servo_sheet{s}.png", np.vstack([np.hstack([f[min(t, len(f) - 1)] for f in g]) for t in k])[::2, ::2])
wtr.close()
