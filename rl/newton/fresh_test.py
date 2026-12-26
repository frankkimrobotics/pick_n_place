"""Networks on the same new scenes, no camera: fresh_test.py SEED[,SEED] net:onef0.pt,q:fq2.pt [decisions]"""
import sys, json, torch, full_run as FR, one_full as OF, full_q as FQ
torch.cuda.set_per_process_memory_fraction(.5); env = FR.Cell()(2048, seed=950); dev = env.dev
def load(w):
    kind, f = w.split(":"); k = torch.load(OF.HERE / f, weights_only=False); corr = None
    if kind == "q": q, k = k, torch.load(OF.HERE / k["base"], weights_only=False); ac = FQ.Actor(q["n_in"]).to(dev); ac.load_state_dict(q["sd"]); ac.eval(); corr = lambda x, mu, lg, h: FQ.correct(x, mu, lg, ac(FQ.obs(x, mu, lg, h)), q["bound"], **q.get("kw", {}))
    OF.use_net(k); net = OF.OnePolicy(k["n_in"]).to(dev); net.load_state_dict(k["sd"]); return OF.net_drive(env, net.eval(), corr)
for s in map(int, sys.argv[1].split(",")):
    for w in sys.argv[2].split(","): print("FRESH", s, w, json.dumps(OF.evaluate(env, load(w), s, int(sys.argv[3]) if len(sys.argv) > 3 else 300)), flush=True)
