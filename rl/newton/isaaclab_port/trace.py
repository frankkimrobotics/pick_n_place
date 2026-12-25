"""One rollout with the scripted expert, everything saved, for compare_traces.py. usage: trace.py lab|native N device decisions seed out.npz"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, warp as wp
which, n, dev, steps, seed, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
from lab_env import LabClutterEnv
from clutter_env import ClutterEnv, expert_action
if "cuda" in dev: torch.cuda.set_per_process_memory_fraction(0.4)
env = (LabClutterEnv if which == "lab" else ClutterEnv)(n, device=dev, seed=seed); env.push_model(); d = {}
o = env.solver.mjw_model.opt
for k in ("timestep", "tolerance", "ls_tolerance", "ccd_tolerance", "impratio_invsqrt", "gravity", "o_solref", "iterations", "ls_iterations", "integrator", "cone", "solver", "disableflags", "enableflags", "ccd_iterations"):
    v = getattr(o, k, None)
    if v is not None: d["opt/" + k] = np.asarray(v.numpy() if hasattr(v, "numpy") else v, dtype=float)
nb, ns = env.nb, env.ns; d["bodies"] = np.array([l.split("/")[-1] for l in env.model.body_label[:nb]]); d["shapes"] = np.array([l.split("/")[-1] for l in env.model.shape_label[:ns]])
for k in ("body_mass", "body_inertia", "body_com", "shape_scale", "shape_transform", "shape_material_mu", "shape_material_mu_rolling", "shape_material_mu_torsional", "shape_material_ke", "shape_material_kd", "shape_margin", "shape_gap", "joint_armature", "joint_friction", "joint_damping", "joint_stiffness", "joint_rest_q", "joint_limit_lower", "joint_limit_upper"):
    a = getattr(env.model, k, None)
    if a is not None: a = a.numpy(); d["m/" + k] = a.reshape(n, a.shape[0] // n, -1)
jq, jqd, bq, lat, suc, act = [env.jq.cpu().numpy().copy()], [], [], [], [], []
t0 = time.time(); res = dict(success=0, done=0)
for i in range(steps):
    a = expert_action(env); act.append(a.cpu().numpy()); _, done, info = env.step(a); jq.append(env.jq.cpu().numpy().copy()); lat.append(env.latched.cpu().numpy().copy()); suc.append(info["success"].cpu().numpy().copy())
    res["success"] += int(info["success"].sum()); res["done"] += int(done.sum())
d.update(jq=np.array(jq), lat=np.array(lat), suc=np.array(suc), act=np.array(act), seconds=time.time() - t0); np.savez_compressed(out, **d); print(which, res, "seconds", round(time.time() - t0, 1))
