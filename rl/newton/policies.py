"""Networks + evaluation shared by the teacher (privileged PPO) and the student (ZED image + proprioception)."""

import torch
import torch.nn as nn

from batch_env import ACT, EP_LEN, OBS_PRIV, OBS_PROP


class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def fit(self, x):
        self.mean.copy_(x.mean(0))
        self.std.copy_(x.std(0).clamp(min=1e-3))

    def forward(self, x):
        return ((x - self.mean) / self.std).clamp(-8, 8)


def mlp(i, hidden, o):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ELU()]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, o))


class Teacher(nn.Module):
    """actor-critic on the 63-D privileged state; [256,128,64] ELU as in the repo's paper setup"""

    def __init__(self, log_std=-1.6, obs_dim=OBS_PRIV, hidden=(256, 128, 64)):
        super().__init__()
        self.norm = Norm(obs_dim)
        self.pi, self.v = mlp(obs_dim, hidden, ACT), mlp(obs_dim, hidden, 1)
        self.log_std = nn.Parameter(torch.full((ACT,), log_std))

    def mean(self, obs):
        return self.pi(self.norm(obs))

    def value(self, obs):
        return self.v(self.norm(obs)).squeeze(-1)

    def dist(self, obs):
        return torch.distributions.Normal(self.mean(obs), self.log_std.exp())


class Student(nn.Module):
    """ZED RGB (any resolution: conv stack + spatial softmax) + 26-D proprioception -> action.
    No object state, no seal state, no clearances, no DR parameters. Design only, not trained yet."""

    def __init__(self):
        super().__init__()
        self.norm = Norm(OBS_PROP)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.ELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(), nn.Conv2d(64, 64, 3, 1, 1), nn.ELU())  # /8 in each direction
        self.fc_img = nn.Sequential(nn.Linear(128, 128), nn.ELU())  # after spatial softmax (64 kp x 2)
        self.fc_prop = nn.Sequential(nn.Linear(OBS_PROP, 128), nn.ELU())
        self.head = mlp(256, (256, 128), ACT)

    def forward(self, img_u8, prop):
        x = self.cnn(img_u8.permute(0, 3, 1, 2).float() / 255.0 - 0.5)
        b, c, h, w = x.shape
        p = torch.softmax(x.view(b, c, -1), -1).view(b, c, h, w)  # spatial softmax keypoints
        ys = torch.linspace(-1, 1, h, device=x.device)
        xs = torch.linspace(-1, 1, w, device=x.device)
        kp = torch.cat([(p.sum(3) * ys).sum(2), (p.sum(2) * xs).sum(2)], 1)
        return self.head(torch.cat([self.fc_img(kp), self.fc_prop(self.norm(prop))], 1))


@torch.no_grad()
def evaluate(env, act_fn, log=None):
    """First episode of every world (unbiased by episode length): success / sealed / timeout / dropped fractions."""
    n = env.n
    env.reset(torch.ones(n, dtype=torch.bool, device=env.dev))
    first = torch.zeros(n, dtype=torch.bool, device=env.dev)
    out = {k: torch.zeros(n, dtype=torch.bool, device=env.dev) for k in ("success", "sealed", "timeout", "dropped")}
    length = torch.zeros(n, device=env.dev)
    for i in range(EP_LEN + 1):
        r, done, info = env.step(act_fn(env))
        new = done & ~first
        for k in out:
            out[k] |= info[k] & new
        length[new] = i + 1
        first |= done
        if bool(first.all()):
            break
    res = {k: float(v.float().mean()) for k, v in out.items()}
    res["mean_len_s"] = float(length[out["success"]].mean()) * 0.1 if out["success"].any() else float("nan")
    res["n"] = n
    return res
