"""Same scene, two routes: Newton's MJCF reader (what we train on) and MJCF -> USD -> Newton (what Isaac Lab does). Compares every physical parameter. CPU only."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import numpy as np, newton, mujoco
from batch_env import make_cfg
from clutter_scene import clutter_xml
usd = sys.argv[1]
def new():
    b = newton.ModelBuilder(); newton.solvers.SolverMuJoCo.register_custom_attributes(b); return b
a = new(); a.add_mjcf(clutter_xml(make_cfg("real")), enable_self_collisions=True, collapse_fixed_joints=False)
u = new(); from newton.usd import SchemaResolverMjc, SchemaResolverNewton
u.add_usd(usd, schema_resolvers=[SchemaResolverMjc(), SchemaResolverNewton()], enable_self_collisions=True, collapse_fixed_joints=False)
s = lambda L: [x.split("/")[-1] for x in L]
print("bodies", len(a.body_label), len(u.body_label), "same order", s(a.body_label) == s(u.body_label)); print("shapes", len(a.shape_label), len(u.shape_label)); print("joints", len(a.joint_label), len(u.joint_label), "same order", s(a.joint_label) == s(u.joint_label))
sa = newton.solvers.SolverMuJoCo(a.finalize("cpu"), use_mujoco_cpu=True); su = newton.solvers.SolverMuJoCo(u.finalize("cpu"), use_mujoco_cpu=True); A, U = sa.mj_model, su.mj_model
print("nq/nv/ngeom/nbody", (A.nq, A.nv, A.ngeom, A.nbody), (U.nq, U.nv, U.ngeom, U.nbody))
def gmap(sol, b):  # collision geoms by name: MuJoCo geom -> Newton shape
    m = sol.mjc_geom_to_newton_shape.numpy(); m = m[0] if m.ndim == 2 else m; return {s(b.shape_label)[i]: g for g, i in enumerate(m) if i >= 0}
ga, gu = gmap(sa, a), gmap(su, u); ba, bu = ({n.split("/")[-1]: i for i, n in enumerate(mujoco.mj_id2name(M, mujoco.mjtObj.mjOBJ_BODY, k) or "" for k in range(M.nbody))} for M in (A, U))
rn = lambda d: {n.removeprefix("Geometry_"): i for n, i in d.items()}
la, lu = s(a.body_label), s(u.body_label); print("collision geoms same set", set(ga) == set(gu), len(ga)); go = [(ga[n], gu[n]) for n in ga if n in gu]; bo = [(1 + la.index(n), 1 + lu.index(n)) for n in la]
for f in ("dof_armature", "dof_damping", "dof_frictionloss", "jnt_stiffness", "qpos_spring", "jnt_range", "jnt_limited", "jnt_solref", "body_mass", "body_inertia", "body_ipos", "body_pos", "body_quat", "geom_type", "geom_pos", "geom_size", "geom_friction", "geom_solref", "geom_solimp", "geom_condim", "geom_priority", "geom_margin", "geom_gap", "geom_contype", "geom_conaffinity"):
    x, y = getattr(A, f), getattr(U, f)
    if f.startswith("geom_"): x, y = x[[p for p, _ in go]], y[[q for _, q in go]]
    if f.startswith("body_"): x, y = x[[p for p, _ in bo]], y[[q for _, q in bo]]
    if f == "body_quat": y = y * np.sign((x * y).sum(1, keepdims=True))
    if x.shape != y.shape: print(f"{f:18s} SHAPE {x.shape} {y.shape}"); continue
    d = np.abs(x.astype(float) - y); print(f"{f:18s} max diff {d.max():.3g}" + ("" if d.max() < 1e-5 else f"   <-- rows {np.unique(np.where(d > 1e-5)[0])[:14]} e.g. {x[np.where(d > 1e-5)[0][0]]} vs {y[np.where(d > 1e-5)[0][0]]}"))
for f in ("timestep", "cone", "integrator", "solver", "iterations", "ls_iterations", "tolerance", "impratio", "gravity", "disableflags", "enableflags"): print(f, getattr(A.opt, f), getattr(U.opt, f))
