"""Example picks and failures of the current controller in varied scenes: ZED view above, wrist view below.
Clips are chosen BY OUTCOME (first world of each object type / each kind of failure), so their mix says nothing about the success rate.
usage: CLUTTER_DIVERSE=1 BOTTLE_SHARE=0.3 $PY render_picks.py OUTDIR [N] [SEED]   (RQ=rq0: Q-learning correction, LIFT=1: lift rule, CLUTTER_IRREGULAR=1 ODD_SHARE=0.4: irregular objects, TEN=1: ten different objects in pairs) -> picks_ok.mp4, picks_failed.mp4, contact sheets"""
import os
IRR = os.environ.get("CLUTTER_IRREGULAR") == "1"
if IRR: import irregular_env, irregular_geom
import diverse_env  # noqa: F401  must come first
import io, sys, time
from concurrent.futures import ThreadPoolExecutor
import imageio, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
from clutter_env import CAM_WRIST, CAM_ZED, EP_LEN, TYPE_NAMES
import wrist_servo as W
from hold_check import Held, HoldNet
from recover import Recover
torch.cuda.set_per_process_memory_fraction(0.35); torch.backends.cudnn.benchmark = True
out, N, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 256, int(sys.argv[3]) if len(sys.argv) > 3 else 7121
env = (irregular_env.IrregularEnv if IRR else diverse_env.DiverseEnv)(N, seed=seed, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED)); dev = env.dev
memo, draw, move = {}, env.render, env.step  # one picture per camera and decision, shared by servo, holding check and video
def render(name): memo[name] = memo[name] if name in memo else draw(name); return memo[name]
def step(a): memo.clear(); return move(a)
env.render, env.step = render, step
load = lambda net, f: (net.to(dev).to(memory_format=torch.channels_last), net.load_state_dict(torch.load(W.HERE / f)), net.eval())[0]
net, hn = load(W.ServoNet(), "wrist_servo_v4.pt"), load(HoldNet(), "hold_check_v3.pt")
if os.environ.get("RQ"):
    import residual_q as RQ
    k = torch.load(W.HERE / f"{os.environ['RQ']}.pt", weights_only=False); actor = RQ.Actor(k["n_in"], k["args"]["bound"]).to(dev); actor.load_state_dict(k["sd"]); actor.eval()
if os.environ.get("LIFT") == "1": import lift_rule
T0 = time.time()
NAME = dict(box_a="box", box_b="small box", empty_box="empty cardboard box", can="can with rim", cyl="cylinder", ball="ball", capsule="capsule", block="block", book="book", tile="tile", carton="carton", tall_box="tall box", puck="puck", bottle="bottle", ball_small="small ball", pill="pill")
F1, F2 = (ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", s) for s in (20, 17))
jpg = lambda a: (lambda b: (Image.fromarray(a).save(b, "JPEG", quality=88), b.getvalue())[1])(io.BytesIO())
with torch.no_grad():
    env.g.manual_seed(seed); torch.manual_seed(seed)
    sn, cs, ws, act = W.make(env, net, "net", Recover, held_fn=Held(env, hn)); sn.cue_err_fn = env.cue_fn(W.cue_error(env, .030, .020)) if IRR else W.cue_error(env, .030, .020)
    env.reset(torch.ones(N, dtype=torch.bool, device=dev)); env.resample_lights(); env.evaluating = True
    tgt, lying = env.target.clone(), env.lying[env.ar, env.target].clone(); kind = env.odd("kind").tolist() if IRR else None; first = torch.zeros(N, dtype=torch.bool, device=dev); I, M, res = [[] for _ in range(N)], [[] for _ in range(N)], {}
    with ThreadPoolExecutor(8) as ex:
        for t in range(EP_LEN + 1):
            a = act()
            if os.environ.get("RQ"): a = RQ.apply(a, actor(RQ.actor_obs(sn, cs, a)) * RQ.gate(cs)[:, None], actor)
            if os.environ.get("LIFT") == "1": a, _ = lift_rule.lift(cs, a)
            if t > 0:
                wr, zd = env.render("wrist"), env.render("zed"); p, _, fk = env.kin.tcp(env.jq[:, :6]); R = fk[0][:, 8]
                def px(P): v = ((R.transpose(1, 2) @ (P - p)[..., None])[..., 0] - ws.cam_p) @ ws.cam_R; q = -v[:, 2]; f = 2 * ws.focal; return torch.stack([320 + f * v[:, 0] / q.clamp(min=.02), 240 - f * v[:, 1] / q.clamp(min=.02), q], 1).cpu().numpy()
                c0, c1 = px(env.o_top), px(sn.cue); run = torch.where(~first)[0].tolist(); wr, zd = wr.cpu().numpy(), zd.cpu().numpy(); L, S, EV = env.latched.tolist(), cs.state.tolist(), env.ever.tolist()
                J = list(ex.map(lambda w: (jpg(zd[w]), jpg(wr[w])), run))
                for w, j in zip(run, J): I[w].append(j); M[w].append((t, c0[w], c1[w], L[w], S[w], EV[w]))
            _, done, info = env.step(a); new = done & ~first
            for w in torch.where(new)[0].tolist(): res[w] = {k: float(info[k][w]) for k in ("success", "sealed", "crushed", "dropped", "timeout", "slot")}
            if t % 10 == 0: print('decision', t, 'finished', int(first.sum()), f'{time.time() - T0:.0f} s', flush=True)
            first |= done; ws.skip = first.clone()
            if bool(first.all()): break
tgt, lying = tgt.tolist(), lying.tolist()
def outcome(w):
    r = res[w]
    if r["success"] > .5: return "placed in the box" if int(r["slot"]) == tgt[w] else "WRONG OBJECT PLACED"
    if r["crushed"] > .5: return "BOX CRUSHED"
    if r["sealed"] < .5: return "NEVER GRIPPED"
    return "LOST DURING THE CARRY" if r["timeout"] < .5 else "GRIPPED, RAN OUT OF TIME"
O = {w: outcome(w) for w in range(N)}; ODD = dict(mug="mug", L="L-shape", T="T-shape", step="step shape", ring="ring", handle="box with handle", lump="box with hidden weight")
nm = lambda w: ODD.get(irregular_geom.KINDS[kind[w]], irregular_geom.KINDS[kind[w]]) if TYPE_NAMES[tgt[w]] == "odd" else NAME[TYPE_NAMES[tgt[w]]] + (" (lying)" if lying[w] else " (standing)" if TYPE_NAMES[tgt[w]] == "bottle" else "")
ok = [w for w in range(N) if O[w][0].islower()]; bad = [w for w in range(N) if w not in ok]; print("placed", len(ok), "of", N)
for w in bad: print("failed", w, nm(w), O[w], f"{len(I[w]) / 10:.1f} s")
def pick(ws_, key, n): seen, r = set(), []; [(seen.add(key(w)), r.append(w)) for w in ws_ if key(w) not in seen]; return r[:n]
def tile(w, i):
    k = min(i, len(I[w]) - 1); z, r = (Image.open(io.BytesIO(b)).convert("RGB") for b in I[w][k]); t, c0, c1, L, s, ev = M[w][k]; d = ImageDraw.Draw(r)
    if not ev:
        x, y, q = c0
        if q > .02: d.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(255, 255, 0), outline=(0, 0, 0), width=2)
        x, y, q = c1
        if q > .02: d.ellipse((x - 20, y - 20, x + 20, y + 20), outline=(20, 220, 60), width=6)
    st = "holding, going back down to retry" if L and s == 4 else "holding" if L else "going back up to retry" if s == 4 else "let go" if ev else ("camera steering", "creeping down", "contact", "gave up creeping")[min(s, 3)]
    im = Image.new("RGB", (480, 630)); im.paste(z.resize((480, 270)), (0, 0)); im.paste(r.resize((480, 360)), (0, 270)); d = ImageDraw.Draw(im); end = i >= len(I[w]) - 1
    for tx, y, f in ((f"{nm(w)}   {t / 10:.1f} s", 0, F1), (st, 270, F2)): d.rectangle((0, y, d.textlength(tx, font=f) + 16, y + 28), fill=(0, 0, 0)); d.text((8, y + 3), tx, font=f, fill=(255, 255, 255))
    if end: col = (20, 140, 50) if w in ok else (190, 30, 30); d.rectangle((0, 595, 480, 630), fill=col); d.text((10, 601), O[w], font=F1, fill=(255, 255, 255)); d.rectangle((0, 0, 479, 629), outline=col, width=5)
    return np.asarray(im)
def video(name, sel, c=3):
    wtr = imageio.get_writer(f"{out}/{name}.mp4", fps=10, codec="libx264", quality=None, macro_block_size=1, output_params=["-crf", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]); sheet = []
    for s in range(0, len(sel) // c * c, c):
        g = sel[s:s + c]; n = max(len(I[w]) for w in g) + 15
        for i in range(n): wtr.append_data(np.hstack([tile(w, i) for w in g]))
        sheet.append(np.hstack([np.hstack([tile(w, int(len(I[w]) * q)) for q in (.25, .55, 1.0)]) for w in g])[::2, ::2])
    wtr.close(); imageio.imwrite(f"{out}/{name}.png", np.vstack(sheet)); print(name, [(w, nm(w), O[w]) for w in sel])
if os.environ.get("TEN") == "1":
    first_of = {}; [first_of.setdefault(nm(w), w) for w in ok]; print("available", sorted(first_of))
    want = ["bottle (standing)", "can with rim", "empty cardboard box", "ball", "capsule", "carton", "tall box", "cylinder", "cylinder (lying)", "book"]; odd = [n for n in ODD.values() if n in first_of]
    a = [n for n in want if n in first_of]; sel = (a[:10 - min(4, len(odd))] + odd[:4]); video("picks_ten", [first_of[n] for n in sel], 2); sys.exit()
order = ["bottle", "can", "empty_box", "ball", "book", "capsule", "tall_box", "cyl", "tile", "carton", "pill", "box_a", "block", "ball_small", "box_b", "puck"]
s = pick(sorted(ok, key=lambda w: order.index(TYPE_NAMES[tgt[w]])), lambda w: tgt[w], 9); video("picks_ok", s)
f = pick(bad, lambda w: (O[w], tgt[w]), 9); f = (f + [w for w in bad if w not in f])[:9 if len(bad) >= 9 else len(bad) // 3 * 3]; video("picks_failed", f)
