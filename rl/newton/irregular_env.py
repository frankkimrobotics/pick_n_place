"""DiverseEnv + one irregular object per world (mug, L, T, step, ring, box with a handle, box with a heavy lump). IMPORT THIS BEFORE clutter_env.
  shape      from a library (irregular_geom.sample), drawn per episode, in a pose in which it stays put; body frame = that resting pose, origin = centre of mass
  pick point the best place to seal (seal_map), NOT the centre. If there is none (upright mug) the object is only clutter
  seal       looked up in the object's height map: flat under the whole lip, nothing higher beside the cup
  peel       optional, OFF: with PEEL_DEG=30 the cup lets go of any object tilted by more than that for PEEL_T. Off because the present carry drags many objects over the
             bin wall (tilt 45-60 deg in the worst tenth, all kinds of objects), and the real cup's limit is not measured
  cue        points at the centre of what is seen from above (what a detector gives), not at the place to seal
usage: irregular_env.py check | irregular_env.py preview.png [seed]"""
import math, os, sys
os.environ["CLUTTER_IRREGULAR"] = "1"
import numpy as np, torch
import diverse_env as DV
from diverse_env import CE, K, DiverseEnv
from clutter_env import DT_PHYS, RIM_R, SEAL_TILT_COS, TIP_R, ClutterEnv, quat_rot, quat_to_mat
from clutter_scene import SLOTS, STAVES
import irregular_geom as G
assert K == 17, "import irregular_env before clutter_env / clutter_scene"
PEEL_DEG, PEEL_T = float(os.environ.get("PEEL_DEG", 0)), 0.05
NG = 3 + STAVES  # box, box, cylinder, staves
TINY = 1e-4


def _quat(R):
    from scipy.spatial.transform import Rotation
    return torch.tensor(Rotation.from_matrix(R.cpu().numpy()).as_quat(), dtype=torch.float32)  # xyzw


def geoms(kind, c, s, R):
    """parts in the body frame `R` (body -> resting pose) -> per object NG shapes: scale (n,NG,3), transform (n,NG,7)"""
    n, dev = len(kind), kind.device; sc = torch.full((n, NG, 3), TINY, device=dev); xf = torch.zeros(n, NG, 7, device=dev); xf[..., 6] = 1
    q0 = _quat(R).to(dev); p = (R[:, None] @ c[..., None])[..., 0]; nb = torch.zeros(n, dtype=torch.long, device=dev); a = torch.arange(n, device=dev); solid = p[:, 0].clone()
    for j in range(kind.shape[1]):
        i = torch.where(kind[:, j] == G.BOX)[0]; assert int(nb[i].max() if len(i) else 0) < 2; sc[i, nb[i]] = s[i, j]; xf[i, nb[i]] = torch.cat([p[i, j], q0[i]], 1); nb[i] += 1
        i = torch.where(kind[:, j] == G.CYL)[0]; sc[i, 2] = torch.stack([s[i, j, 0], s[i, j, 2], torch.zeros_like(s[i, j, 0])], 1); xf[i, 2] = torch.cat([p[i, j], q0[i]], 1)
        i = torch.where(kind[:, j] == G.TUBE)[0]
        if len(i):
            r, ri, h = s[i, j].unbind(1)
            for v in range(STAVES):
                f = 2 * math.pi * v / STAVES; Z = torch.tensor([[math.cos(f), -math.sin(f), 0], [math.sin(f), math.cos(f), 0], [0, 0, 1.0]], device=dev); Rv = R[i] @ Z; m = 0.5 * (r + ri)
                sc[i, 3 + v] = torch.stack([0.5 * (r - ri), r * math.tan(math.pi / STAVES), h], 1); xf[i, 3 + v] = torch.cat([p[i, j] + Rv[:, :, 0] * m[:, None], _quat(Rv).to(dev)], 1)
            solid[i] = xf[i, 3, :3]
    un = sc.amax(-1) <= TINY; xf[..., :3] = torch.where(un[..., None], solid[:, None], xf[..., :3]); return sc, xf  # unused shapes: a speck inside a solid part


def library(per_kind, seed, dev):
    g = torch.Generator(device=dev).manual_seed(int(seed) + 4242); R6 = G.rotations(dev); L = {}
    add = lambda **k: [L.setdefault(q, []).append(v) for q, v in k.items()]
    for ki, nm in enumerate(G.KINDS):
        kind, c, s, m = G.sample(nm, per_kind, g, dev); M, _, I = G.mass_props(kind, c, s, m)
        for a in range(6):
            R = R6[a:a + 1].expand(per_kind, 3, 3); st, z0 = G.stable(kind, c, s, R); i = torch.where(st)[0]
            for i in i.split(128):
                H = G.height_map(kind[i], c[i], s[i], R[i]); r = G.seal_map(H); X = torch.arange(G.G, device=dev).add(.5) * G.CELL - G.HALF; f = torch.isfinite(H); fx, fy = f.any(2), f.any(1)
                lo = lambda b: torch.where(b, X, torch.full_like(X, 9.)).amin(1); hi = lambda b: torch.where(b, X, torch.full_like(X, -9.)).amax(1); sc, xf = geoms(kind[i], c[i], s[i], R[i])
                add(H=H.clamp(min=-1), can=r["map"], ok=r["ok"] & (r["pt"][:, 2] + z0[i] >= .020), pt=r["pt"], com=r["com_mm"], cen=torch.stack([lo(fx) + hi(fx), lo(fy) + hi(fy)], 1) / 2, z0=z0[i], ext=torch.stack([torch.maximum(hi(fx), -lo(fx)), torch.maximum(hi(fy), -lo(fy))], 1),
                    M=M[i], I=R[i] @ I[i] @ R[i].transpose(1, 2), sc=sc, xf=xf, kind=torch.full((len(i),), ki, device=dev), parts=torch.cat([kind[i][..., None].float(), c[i], s[i]], -1), R=R[i])
    return {k: torch.cat(v) for k, v in L.items()}


class IrregularEnv(DiverseEnv):
    odd_share = float(os.environ.get("ODD_SHARE", 0))  # in this share of the worlds the irregular object is the target whenever it can be

    def __init__(self, nworld=256, seed=0, **kw):
        kw.setdefault("njmax", 1500); kw.setdefault("nconmax", 520); dev = torch.device(kw.get("device", "cuda:0")); self.i_part = K - 1; self._msk = None
        self.lib = library(300, seed, dev); self.pool = {(k, o): torch.where((self.lib["kind"] == k) & (self.lib["ok"] == o))[0] for k in range(len(G.KINDS)) for o in (True, False)}
        self.lib_i = torch.zeros(nworld, dtype=torch.long, device=dev); self.no_bear = torch.zeros(1, K, dtype=torch.bool, device=dev); self.no_bear[0, -1] = True; self.tilt_t = torch.zeros(nworld, device=dev); self.peeled = torch.zeros(nworld, dtype=torch.bool, device=dev)
        super().__init__(nworld, seed=seed, **kw)

    def _init_parts(self):
        n = [lab.split("/")[-1] for lab in self.model.shape_label[:self.ns]]; self.s_part = torch.tensor([n.index(g) for g in ["g_odd_b1", "g_odd_c"] + [f"g_odd_s{j}" for j in range(STAVES)]], device=self.dev); self.s_all = torch.cat([self.s_obj[-1:], self.s_part])

    def odd(self, key): return self.lib[key][self.lib_i]

    # ---- hooks
    def _sizes(self, size, k):
        size = super()._sizes(size, k); kind = torch.randint(len(G.KINDS), (k,), device=self.dev, generator=self.g); want = self._rand(k) < 0.85; u = self._rand(k); idx = torch.zeros(k, dtype=torch.long, device=self.dev)
        for (kk, o), pool in self.pool.items():
            m = (kind == kk) & (want == o)
            if not len(pool): pool = self.pool[(kk, not o)]
            idx[m] = pool[(u[m] * len(pool)).long().clamp(max=len(pool) - 1)]
        self._new = idx; size[:, -1] = torch.cat([self.lib["ext"][idx], self.lib["z0"][idx][:, None]], 1); return size  # half extents around the centre of mass, height of it above the table

    def _sample_dr(self, mask, k):
        assert self.dr; super()._sample_dr(mask, k)
        if self.s_part is None: self._init_parts()
        self.lib_i[mask] = i = self._new; L = self.lib; mult = self.p["obj_mass_mult"][mask]; M, I = L["M"][i] * mult, L["I"][i] * mult[:, None, None]; w = torch.where(mask)[0]; b = int(self.b_obj[-1]); w2 = w[:, None]
        self.mass[w, -1] = M; self.m_mass[w, b] = M; self.m_imass[w, b] = 1 / M; self.m_inertia[w, b] = I; self.m_iinertia[w, b] = torch.linalg.inv(I); self.I_mean[w, -1] = I.diagonal(dim1=1, dim2=2).mean(1)
        self.m_scale[w2, self.s_all[None]] = L["sc"][i]; self.m_xf[w2, self.s_all[None]] = L["xf"][i]; self.m_mu[w2, self.s_part[None]] = self.m_mu[w, self.s_obj[-1]][:, None]; self.m_color[w2, self.s_part[None]] = self.m_color[w, self.s_obj[-1]][:, None]
        for q in ("pat", "amt", "scale", "off"): t = self.look[q]; t[w2, self.s_part[None]] = t[w, self.s_obj[-1]][:, None]
        self.tilt_t[mask] = 0; self.peeled[mask] = False

    def _arrange(self, mask, k, size, present, *a):
        w = torch.where(mask)[0]; force = (w < int(self.odd_share * self.n)) | (self.only_slot == K - 1); present = present.clone(); present[:, -1] |= force  # it has to be there to be the target
        self._msk = mask; r = super()._arrange(mask, k, size, present, *a); self._msk = None; return r

    def thin(self, size, lying):
        t = super().thin(size, lying).clone(); i = self.lib_i if self._msk is None else self.lib_i[self._msk]; t[:, -1] = ~self.lib["ok"][i]; return t

    def pickable(self):
        share, only = self.bottle_share, self.only_slot; p = ClutterEnv.pickable(self) & ~self.covered & ~self.thin(self.size, self.lying); p[:, -1] &= quat_to_mat(self.obj_pose()[1][:, -1])[:, 2, 2] > 0.97
        q = torch.zeros_like(p)
        if only is not None: q[:, only] = p[:, only]
        else: a, b = int(self.odd_share * self.n), int(share * self.n); q[:a, -1] = p[:a, -1]; q[a:a + b, self.neck_i[0]] = p[a:a + b, self.neck_i[0]]
        return torch.where(q.any(1, keepdim=True), q, p)

    def top_points(self):
        t, n = super().top_points(); p, q = self.obj_pose(); t, n = t.clone(), n.clone(); t[:, -1] = p[:, -1] + quat_rot(q[:, -1], self.odd("pt")); n[:, -1] = quat_rot(q[:, -1], self._ez.expand(self.n, 3)); return t, n

    def seal_eval(self, tip, axis):
        gap, ok, anc, nrm, over = super().seal_eval(tip, axis); p, q = self.obj_pose(); R = quat_to_mat(q[:, -1]).transpose(1, 2); v = (R @ (tip - p[:, -1])[..., None])[..., 0]; al = (R @ axis[..., None])[..., 0]
        j = ((v[:, :2] + G.HALF) / G.CELL).floor().long(); out = ((j < 0) | (j >= G.G)).any(1); j = j.clamp(0, G.G - 1); h = self.lib["H"][self.lib_i, j[:, 0], j[:, 1]]; can = self.lib["can"][self.lib_i, j[:, 0], j[:, 1]] & ~out; g = v[:, 2] - h - TIP_R
        gap[:, -1] = torch.where(out | (h < -.9) | (al[:, 2] > -0.7) | (g < -0.012), torch.full_like(g, 9.0), g); ok[:, -1] = can & (al[:, 2] < -SEAL_TILT_COS) & self.present[:, -1]; over[:, -1] = ~out
        anc[:, -1] = torch.cat([v[:, :2], h[:, None]], 1); nrm[:, -1] = self._ez; return gap, ok, anc, nrm, over

    def _suction_wrench(self):
        if PEEL_DEG > 0:
            n = quat_rot(self.bq[self.ar, self.b_obj[self.held], 3:], self.normal_l); ax = quat_rot(self.bq[:, self.b_tcp, 3:], self._ez.expand(self.n, 3)); bad = self.latched & (-(n * ax).sum(1) < math.cos(math.radians(PEEL_DEG)))
            self.tilt_t = torch.where(bad, self.tilt_t + DT_PHYS, torch.zeros_like(self.tilt_t)); off = self.tilt_t > PEEL_T; self.peeled |= off; self.latched &= ~off
        super()._suction_wrench()

    def cue_offset(self):
        """from the pick point to the centre of the object as seen from above: what a detector would point at. 0 for the regular objects"""
        d = torch.zeros(self.n, 3, device=self.dev); d[:, :2] = self.odd("cen") - self.odd("pt")[:, :2]; return quat_rot(self.obj_pose()[1][:, -1], d) * (self.target == K - 1)[:, None] * torch.tensor([1., 1., 0.], device=self.dev)

    def cue_fn(self, f): return lambda: f() + self.cue_offset()


def check_geometry(L, n=60, seed=0):
    """independent: the shapes the simulator gets, in plain MuJoCo, rays from above, against the height map the seal uses"""
    import mujoco
    r = np.random.default_rng(seed); idx = r.choice(len(L["kind"]), n, replace=False); err, edge = [], 0; tot = 0
    for i in idx:
        sc, xf = L["sc"][i].cpu().numpy(), L["xf"][i].cpu().numpy(); x = "".join(f'<geom type="{"cylinder" if j == 2 else "box"}" size="{s[0]} {s[1]} {max(s[2], 1e-5)}" pos="{t[0]} {t[1]} {t[2]}" quat="{t[6]} {t[3]} {t[4]} {t[5]}"/>' for j, (s, t) in enumerate(zip(sc, xf)) if s.max() > 2 * TINY)
        m = mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{x}</worldbody></mujoco>"); d = mujoco.MjData(m); mujoco.mj_forward(m, d); H = L["H"][i].cpu().numpy(); can = L["can"][i].cpu().numpy(); cells = np.argwhere(can); cells = cells[r.choice(len(cells), min(40, len(cells)), replace=False)] if len(cells) else []; o = np.zeros(1, np.int32)
        for a, b in cells:
            p = np.array([(a + .5) * G.CELL - G.HALF, (b + .5) * G.CELL - G.HALF, .5]); t = mujoco.mj_ray(m, d, p, np.array([0, 0, -1.]), None, 1, -1, o); tot += 1; err.append(.5 - t - H[a, b] if t >= 0 else 9)
    e = np.abs(np.array(err)) * 1e3; print(f"height map against ray casts at {tot} sealable places of {n} objects: median {np.median(e):.3f} mm, 99 % {np.quantile(e, .99):.2f}, max {e.max():.2f}"); return e


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.3)
    if sys.argv[1] == "check":
        env = IrregularEnv(256, seed=5); L = env.lib; print("library", len(L["kind"]), "poses; sealable", {nm: f"{float(L['ok'][L['kind'] == i].float().mean()):.0%}" for i, nm in enumerate(G.KINDS)}); e = check_geometry(L); assert np.quantile(e, .99) < 2.0
        p0, q0 = [v.clone() for v in env.obj_pose()]
        for _ in range(8): env.step(torch.zeros(256, 7, device=env.dev))
        p, q = env.obj_pose(); on = env.present[:, -1] & ~env.stacked[:, -1]; up = quat_to_mat(q[:, -1])[:, 2, 2].clamp(-1, 1).acos().rad2deg(); mv = 1e3 * (p - p0).norm(dim=-1)
        for i, nm in enumerate(G.KINDS): m = on & (env.odd("kind") == i); print(f"{nm:11s} n {int(m.sum()):3d}  after 0.8 s: moved median {float(mv[m, -1].median()):.2f} max {float(mv[m, -1].max()):.1f} mm, tilt max {float(up[m].max()):.1f} deg, height off {float((1e3 * (p[m, -1, 2] - p0[m, -1, 2])).median()):.2f} mm")
        o = env.present.clone(); o[:, -1] = False; print(f"other objects moved > 5 mm: {int((mv[o] > 5).sum())} of {int(o.sum())}"); print("target irregular", int((env.target == K - 1).sum()), "of 256; no target", int(env.no_target.sum()))
    else:
        from PIL import Image
        env = IrregularEnv(24, seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0, cameras=dict(wrist=CE.CAM_WRIST)); env.only_slot = K - 1; env.reset(torch.ones(24, dtype=torch.bool, device=env.dev)); env.resample_lights()
        for _ in range(2): env.step(torch.zeros(24, 7, device=env.dev))
        print([G.KINDS[int(i)] for i in env.odd("kind")], (env.target == K - 1).tolist()); a = env.render("wrist").cpu().numpy(); rows = [np.hstack([np.asarray(Image.fromarray(a[r * 6 + q]).resize((320, 240))) for q in range(6)]) for r in range(4)]; Image.fromarray(np.vstack(rows)).save(sys.argv[1])
