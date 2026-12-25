"""The clutter environment with Isaac Lab 3.1 owning the scene, the Newton model and the physics steps.
Controller, safety filter, suction, scoring and randomisation are the shared code in clutter_env.py. Run inside ~/IsaacLab31/env63.sh.
The scene comes from make_usd.py. LAB_GAP: contact gap written to every shape; 0.1 m = what Newton's MJCF reader sets (the USD route gives 0)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.environ.get("PORT_SRC") or os.path.dirname(HERE)); sys.path.insert(1, os.path.dirname(HERE))
import warp as wp
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from clutter_env import DT_PHYS, ClutterEnv
USD = os.path.join(HERE, "usd", "clutter", "mycobot_sim.usda"); GAP = float(os.environ.get("LAB_GAP", "0.1"))


@configclass
class CellSceneCfg(InteractiveSceneCfg):
    cell = AssetBaseCfg(prim_path="{ENV_REGEX_NS}/Cell", spawn=sim_utils.UsdFileCfg(usd_path=USD))


class LabClutterEnv(ClutterEnv):
    def _build(self, xml, nworld, device, njmax, nconmax):
        solver = MJWarpSolverCfg(njmax=njmax, nconmax=nconmax, integrator="implicitfast", cone="pyramidal", iterations=100, ls_iterations=50, tolerance=1e-8, impratio=1.0, enable_multiccd=True)
        self.sim = SimulationContext(SimulationCfg(dt=DT_PHYS, device=str(device), physics=NewtonCfg(solver_cfg=solver, num_substeps=1, load_visual_shapes=True, use_cuda_graph="cuda" in str(device))))
        self.scene = InteractiveScene(CellSceneCfg(num_envs=nworld, env_spacing=0.0)); self.sim.register_interactive_scene(self.scene); self.sim.reset()
        self.back = b = self.sim.backend_manager.backend; self.model, self.solver, self.state, self.control = b.model, b.solver, b.state_0, b.control
        self.model.shape_gap.fill_(GAP); self._dirty = True

    def _capture(self): pass

    def _phys_step(self): self.sim.step(render=False)
