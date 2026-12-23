"""Placed rate vs a hidden sideways offset between where the policy believes the target is and where it really is."""
import json, math, sys
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE))
from clutter_env import EP_LEN, TIP_R, ClutterEnv
from distill_clutter_student import LowNet, Senses
from policies import Teacher
torch.cuda.set_per_process_memory_fraction(0.3)
N = 2048
env = ClutterEnv(N, seed=77); dev = env.dev; sens = Senses(env)
names = ["box_a", "box_b", "empty_box", "can", "cyl", "ball", "capsule", "block"]
orig = env._sample_dr
AXIS = sys.argv[1]  # xy | z
LEVELS = torch.tensor([0.0, 0.005, 0.010, 0.015, 0.020, 0.030] if AXIS == 'xy' else [-0.020, -0.010, -0.005, 0.0, 0.005, 0.010, 0.020], device=dev)
LV = LEVELS[torch.arange(N, device=dev) % len(LEVELS)]  # one offset per world: all levels in one batch
def patched(mask, k):  # everything else stays randomised as in training, incl. the +-3 mm height error
    orig(mask, k)
    if AXIS == 'z':  # sideways error as in training, fixed height error (+ = believed too high)
        env.perc_bias[mask, 2] = LV[mask]
        return
    th = env._rand(k) * 2 * math.pi
    env.perc_bias[mask, 0], env.perc_bias[mask, 1] = LV[mask] * th.cos(), LV[mask] * th.sin()
env._sample_dr = patched
t = Teacher(obs_dim=env.obs_priv().shape[1], hidden=(512, 256, 128)).to(dev)
t.load_state_dict(torch.load(HERE / "clutter_teacher_v2_cartesian_carry.pt")); t.eval()
pol = {"teacher": lambda e: t.mean(e.obs_priv())}
pol = {}  # the teacher was measured before
for spec in sys.argv[2:]:  # tag:torque history[:contact stop creep speed m/s:force threshold N]
    tag, th, *cs = spec.split(":")
    sn = Senses(env, tau_hist=int(th))
    net = LowNet(sn.low().shape[1]).to(dev); net.load_state_dict(torch.load(HERE / f"{tag}_low.pt")); net.eval()
    if cs:
        from contact_stop import ContactStop
        tag = f"{tag}+stop{"_".join(cs)}"
        pol[tag] = ContactStop(env, sn, lambda o, net=net: net(o).clamp(-1, 1), v=float(cs[0]), f_on=float(cs[1]), hold=int(cs[2]) if len(cs) > 2 else 5)
    else:
        pol[tag] = lambda e, net=net, sn=sn: net(sn.low()).clamp(-1, 1)
out = []
with torch.no_grad():
    for name, act in pol.items():
        env.g.manual_seed(77); torch.manual_seed(0)
        env.reset(torch.ones(N, dtype=torch.bool, device=dev))
        tgt = env.target.clone()
        tip = env.o_top + env.perc_bias * torch.tensor([1., 1., 0.], device=dev) + torch.tensor([0., 0., TIP_R], device=dev)
        geo = env.seal_eval(tip, torch.tensor([0., 0., -1.], device=dev).expand(N, 3))[1][env.ar, tgt]
        first = torch.zeros(N, dtype=torch.bool, device=dev)
        o = {k: torch.zeros(N, device=dev) for k in ("success", "sealed", "timeout", "dropped", "crushed", "slot", "x_max", "t")}
        L = {k: torch.full((N,), math.nan, device=dev) for k in ("state", "z_err", "x_at", "false_c")}
        for i in range(EP_LEN + 1):
            a_ = act(env)
            if hasattr(act, "state"):  # the monitor values of the first episode, before the reset inside step()
                for k in L: L[k] = torch.where(first, L[k], getattr(act, k).float())
            _, done, info = env.step(a_)
            new = done & ~first
            for k in o: o[k][new] = info[k][new].float()
            first |= done
            if bool(first.all()): break
        right = (o["slot"] == tgt) & (o["success"] > 0.5)
        for off in LEVELS.tolist():
            w = (LV - off).abs() < 1e-6
            m = lambda x, c=w: round(float(x[c].float().mean()), 3) if c.any() else None
            d = dict(policy=name, off_mm=round(off * 1000), n=int(w.sum()), placed_target=m(right), placed_any=m(o["success"]), sealed=m(o["sealed"]),
                     timeout=m(o["timeout"]), crushed=m(o["crushed"]), sealable_at_offset=m(geo), placed_if_sealable=m(right, w & geo), placed_if_not=m(right, w & ~geo),
                     end_stop=m(o["x_max"] > 0.0097), t_ok=m(o["t"] * 0.1, w & right), crushed_box=m(o["crushed"], w & (tgt == 2)),
                     stop=dict(contact=m(L["state"] == 2), gave_up=m(L["state"] == 3), never=m(L["state"] < 2), false_contact=m(L["false_c"] > 0.5),
                               z_err_mm=[round(1e3 * float(x), 1) for x in torch.nanquantile(L["z_err"][w], torch.tensor([0.05, 0.5, 0.95], device=dev))],
                               x_at_mm=[round(1e3 * float(x), 1) for x in torch.nanquantile(L["x_at"][w], torch.tensor([0.5, 0.95], device=dev))]) if hasattr(act, "state") else None,
                     by={names[k]: m(right, w & (tgt == k)) for k in range(8)})
            out.append(d); print(json.dumps(d), flush=True)
json.dump(out, open(HERE / f"offset_test_{pol and "_".join(pol)}_{AXIS}.json", "w"), indent=1)
