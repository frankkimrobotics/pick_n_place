"""Can a critic that sees only what the REAL robot has (the student's inputs) warn before a failure?
Collect episodes with the student, train P(placed | inputs so far), measure AUC per time and per phase on held-out worlds."""
import json, sys
from pathlib import Path
import torch, torch.nn.functional as F
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from clutter_env import EP_LEN, ClutterEnv
from distill_clutter_student import LowNet, Senses
from policies import Norm, mlp
torch.cuda.set_per_process_memory_fraction(0.35); torch.manual_seed(0)
tag, TH = sys.argv[1], int(sys.argv[2])
N = 3072; env = ClutterEnv(N, seed=99); dev = env.dev; sens = Senses(env, tau_hist=TH)
net = LowNet(sens.low().shape[1]).to(dev); net.load_state_dict(torch.load(HERE / f"{tag}_low.pt")); net.eval()
sens.cue_err_max = torch.tensor([0.01, 0.01, 0.02], device=dev)
X, M, EVER = [], [], []
with torch.no_grad():
    env.reset(torch.ones(N, dtype=torch.bool, device=dev)); first = torch.zeros(N, dtype=torch.bool, device=dev); y = torch.zeros(N, device=dev); T = torch.zeros(N, device=dev)
    for i in range(EP_LEN + 1):
        x = sens.low(); X.append(x); M.append(~first); EVER.append(env.ever.clone())
        _, done, info = env.step(net(x).clamp(-1, 1)); new = done & ~first
        y[new] = info["success"][new].float(); T[new] = i + 1; first |= done
        if first.all(): break
X, M, EVER = torch.stack(X), torch.stack(M), torch.stack(EVER)
tr = torch.arange(N, device=dev) < int(0.75 * N); Y = y.expand(len(X), N)
xt, yt = X[M & tr], Y[M & tr]
nm = Norm(x.shape[1]).to(dev); nm.fit(xt); q = mlp(x.shape[1], (256, 128), 1).to(dev); opt = torch.optim.AdamW(q.parameters(), 1e-3, weight_decay=1e-2)
for u in range(1500):
    i = torch.randint(0, len(xt), (4096,), device=dev)
    l = F.binary_cross_entropy_with_logits(q(nm(xt[i])).squeeze(-1), yt[i]); opt.zero_grad(); l.backward(); opt.step()
def auc(s, t):
    if t.min() == t.max(): return None
    r = s.argsort().argsort().float() + 1; p = t > 0.5
    return round(float((r[p].sum() - p.sum() * (p.sum() + 1) / 2) / (p.sum() * (~p).sum())), 3)
with torch.no_grad(): P = torch.sigmoid(q(nm(X.flatten(0, 1))).squeeze(-1)).view(len(X), N)
te = ~tr; print(json.dumps(dict(tag=tag, placed=round(float(y.mean()), 3), test_failures=int((y[te] < .5).sum()))))
for k in (0, 10, 20, 25, 30, 40, 60):
    if k < len(X):
        m = M[k] & te; print(f"t={k/10:.1f}s  running {int(m.sum())}  failing {int((y[m]<.5).sum())}  AUC {auc(P[k][m], y[m])}")
# alarm: first decision with P < thr; thr set on the training worlds so that 5 % of the good episodes raise one
low = torch.where(M, P, torch.ones_like(P)); thr = low.min(0).values[tr & (y > .5)].quantile(0.05)
al = low < thr; when = torch.where(al.any(0), al.float().argmax(0), torch.full((N,), 999, device=dev)); bad = te & (y < .5); good = te & (y > .5)
hit = bad & al.any(0); lead = (T - when)[hit] / 10
print(json.dumps(dict(alarm_threshold=round(float(thr), 3), failures_caught=round(float(hit.sum() / bad.sum()), 3), false_alarms=round(float((good & al.any(0)).sum() / good.sum()), 3), alarm_time_s_median=round(float(when[hit].float().median()) / 10, 1), lead_time_s_median=round(float(lead.median()), 1))))
