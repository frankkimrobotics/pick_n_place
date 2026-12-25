"""Standard RSL-RL PPO on the ported environment (privileged observations, from scratch). Shows that training runs in Isaac Lab; it is not the recipe of the real policy,
which starts from the scripted expert. usage: train_rsl.py N device iterations log_dir"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from tensordict import TensorDict
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from lab_env import LabClutterEnv
from clutter_env import ACT, EP_LEN


class PickVecEnv(VecEnv):
    def __init__(self, n, device, seed=0):
        self.e = LabClutterEnv(n, device=device, seed=seed); self.num_envs, self.num_actions, self.device, self.max_episode_length, self.cfg = n, ACT, self.e.dev, EP_LEN, {}
        self.episode_length_buf = torch.zeros(n, dtype=torch.long, device=self.e.dev); self.e.push_model()

    def get_observations(self): return TensorDict({"policy": self.e.obs_priv()}, batch_size=[self.num_envs])

    def step(self, a):
        r, done, info = self.e.step(a); self.episode_length_buf = self.e.t.clone(); d = done.float().sum().clamp(min=1)
        return self.get_observations(), r, done.long(), dict(time_outs=info["timeout"], log={"picks/sealed": (info["sealed"] & done).float().sum() / d, "picks/placed": info["success"].float().sum() / d})


@configclass
class Cfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24; max_iterations = 100; save_interval = 1000; experiment_name = "mycobot_pick"; obs_groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True, distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.4))
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.002, num_learning_epochs=5, num_mini_batches=4, learning_rate=5e-4, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0)


if __name__ == "__main__":
    n, dev, it, log = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
    if "cuda" in dev: torch.cuda.set_per_process_memory_fraction(0.4)
    env = PickVecEnv(n, dev); c = Cfg().to_dict(); c["num_steps_per_env"] = int(os.environ.get("STEPS", 24)); r = OnPolicyRunner(env, c, log_dir=log, device=str(env.device)); t = time.time(); r.learn(it, init_at_random_ep_len=False); print("TRAINED", it, "iterations in", round(time.time() - t, 1), "s"); r.save(os.path.join(log, "last.pt"))
