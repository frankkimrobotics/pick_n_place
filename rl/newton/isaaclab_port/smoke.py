import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
from lab_env import LabClutterEnv
from clutter_env import ClutterEnv, expert_action
import numpy as np
n, dev, steps, which = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]
env = (LabClutterEnv if which == "lab" else ClutterEnv)(n, device=dev, seed=3); print("built", which, env.nb, env.ns, env.jq.shape)
m, s = env.model, env.solver.mjw_model
t = time.time(); z = []
for i in range(steps): _, done, info = env.step(expert_action(env)); z.append(env.jq[0, :7].cpu().numpy().copy())
print("seconds", round(time.time() - t, 1))
