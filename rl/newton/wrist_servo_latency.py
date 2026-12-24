"""Compute time of one 10 Hz decision for ONE robot: JPEG decode, upload, resize, network, filter, contact stop, policy. The simulated
camera is replaced by a stored frame, so rendering and physics are not counted. usage: wrist_servo_latency.py [DECISIONS]"""
import io, json, sys, time
import numpy as np, torch
from PIL import Image
from clutter_env import CAM_WRIST, ClutterEnv
import wrist_servo as W
torch.cuda.set_per_process_memory_fraction(0.2)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
env = ClutterEnv(1, seed=3, cameras=dict(wrist=CAM_WRIST)); env.evaluating = True
net = W.ServoNet().cuda().to(memory_format=torch.channels_last); net.load_state_dict(torch.load(W.HERE / "wrist_servo_div.pt")); net.eval()
sn, cs, ws, act = W.make(env, net, "net")
frame = env.render("wrist")[0].cpu().numpy(); buf = io.BytesIO(); Image.fromarray(frame).save(buf, "JPEG", quality=90); jpg = buf.getvalue(); dec = []
def camera(_):
    t = time.perf_counter(); f = np.array(Image.open(io.BytesIO(jpg))); dec.append(time.perf_counter() - t)
    return torch.from_numpy(f).cuda()[None]
env.render = camera
T, used = [], []
with torch.no_grad():
    for k in range(N):
        seen = bool((ws.ok & (cs.state < 2) & ~env.ever).any()); torch.cuda.synchronize(); t = time.perf_counter()
        a = act().cpu(); T.append(time.perf_counter() - t); used.append(seen)
        env.step(a.cuda())
        g = env.ever | (cs.state == 3)
        if bool(g.any()): env.reset(g)
    T, used = 1e3 * np.array(T), np.array(used); ok = np.arange(N) >= 50; q = lambda x: dict(n=len(x), median=round(float(np.median(x)), 1), p99=round(float(np.percentile(x, 99)), 1), max=round(float(x.max()), 1))
    print(json.dumps(dict(shape=frame.shape, first_call_ms=round(T[0], 1), with_image_ms=q(T[ok & used]), without_image_ms=q(T[ok & ~used]), over_100ms=int((T[ok] > 100).sum()), jpeg_decode_ms=q(1e3 * np.array(dec[20:])))))
    x = (torch.zeros(1, 240, 320, 3, dtype=torch.uint8), torch.tensor([[160., 120.]]), torch.zeros(1, 7))
    for dev in ("cuda", "cpu"):
        m = net.to(dev); y = [i.to(dev) for i in x]; r = []
        for _ in range(150):
            t = time.perf_counter(); m(*y)[0].cpu(); r.append(1e3 * (time.perf_counter() - t))
        print(json.dumps(dict(network_only=dev, threads=torch.get_num_threads(), **q(np.array(r[30:])))), flush=True)
    print(json.dumps(dict(params_M=round(sum(p.numel() for p in net.parameters()) / 1e6, 2), gpu_GB=round(torch.cuda.max_memory_allocated() / 2**30, 2))))
