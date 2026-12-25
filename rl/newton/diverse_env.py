"""ClutterEnv with much more varied scenes. IMPORT THIS BEFORE clutter_env (it adds object slots). The plain ClutterEnv and its numbers stay as they were.
  number    1-12 objects (3-6), only as many as fit without overlap
  type      16 slots: the 8 old ones + book, tile, carton, tall box, puck, bottle, small ball, pill
  pose      boxes on any side, cylinders / bottles standing or lying, things lower than 20 mm only as clutter, up to 2 objects standing on another box (the lower one is then not a target)
  light     direction 20-88 deg, strength x0.35-1.9, ambient, tint, 8 lights at a time; per world: spot, exposure, white balance, vignette, sensor noise
  texture   procedural (wood, noise, stripes, checks, dots, print, speckle) on objects, table and bin, fixed to the object. Table: half of the worlds white, half any colour
Textures are painted on the rendered image from depth + shape id, so they cost no geometry. NOT varied: robot, camera type, tilted / leaning objects, glossy or transparent surfaces.
usage: diverse_env.py preview.png [seed]   contact sheet"""
import math, os, sys
os.environ["CLUTTER_DIVERSE"] = "1"
import numpy as np, torch, warp as wp
import clutter_env as CE
from clutter_env import ClutterEnv, quat_mul, quat_rot, quat_to_mat
from clutter_scene import SLOTS, K
assert K in (16, 17), "import diverse_env before clutter_env / clutter_scene"
CE.LIGHT_DR.update(elev=(20.0, 88.0), intensity=(0.35, 1.9), ambient=(0.3, 2.2), tint=(0.8, 1.2)); CE.LIGHT_GROUPS = 8
D, NPAT = 64, 56  # texels per edge of a repeating texture cube; patterns


def bank(dev, seed=5):
    """(NPAT, D, D, D) in 0..1, periodic"""
    g = np.random.default_rng(seed); c = np.stack(np.meshgrid(*[np.arange(D) / D] * 3, indexing="ij")); out = []; tau = 2 * np.pi
    def noise(f, oct_=3):
        v = 0
        for o in range(oct_):
            n = min(D, f * 2**o); a = torch.tensor(g.random((n, n, n)), dtype=torch.float32)[None, None]; a = torch.nn.functional.pad(a, (0, 1) * 3, mode="circular"); v = v + torch.nn.functional.interpolate(a, size=(D + 1,) * 3, mode="trilinear", align_corners=True)[0, 0, :D, :D, :D].numpy() / 2**o
        return (v - v.min()) / (v.max() - v.min())
    for i in range(NPAT):
        k = i % 8; ax = g.permutation(3); f = int(g.choice([2, 3, 4, 6]))
        if k == 0: v = noise(4)
        elif k == 1: v = 0.5 + 0.5 * np.sin(tau * (f * c[ax[0]] + 0.6 * noise(3)))  # wood
        elif k == 2: v = (np.sin(tau * f * c[ax[0]]) > g.uniform(-.6, .6)).astype(float)  # stripes
        elif k == 3: v = ((c * f * 2).astype(int).sum(0) % 2).astype(float)  # checks
        elif k == 4: v = (((c * f % 1 - .5)**2).sum(0) < .09).astype(float)  # dots
        elif k == 5:  # print: blocks and lines, the same through the depth of one axis
            p = np.zeros((D, D))
            for _ in range(14): a, b, h, w = g.integers(0, D, 2).tolist() + [int(g.integers(1, 9)), int(g.integers(4, 30))]; p[a:a + h, b:b + w] = g.uniform(.5, 1)
            v = np.moveaxis(np.repeat(p[None], D, 0), 0, ax[0])
        elif k == 6: v = (noise(32, 1) > .8).astype(float)  # speckle
        else: v = np.clip(1.6 * noise(3) * (0.5 + 0.5 * np.sin(tau * f * (c[ax[0]] + c[ax[1]]))), 0, 1)
        out.append(v)
    return torch.tensor(np.stack(out), dtype=torch.float32, device=dev)


class DiverseEnv(ClutterEnv):
    diverse = True
    n_present = (1, 12)
    no_bear, s_part, i_part = False, None, None  # irregular_env.py: slot nothing is stacked on, its extra shapes, its slot number
    only_slot = None  # tests: this object is the target whenever it can be
    bottle_share = float(os.environ.get('BOTTLE_SHARE', 0))  # training only: in this share of the worlds the bottle is the target whenever it can be

    def __init__(self, nworld=256, **kw):
        kw.setdefault("njmax", 900); kw.setdefault("nconmax", 320); dev = torch.device(kw.get("device", "cuda:0")); n = nworld
        z = lambda *s: torch.zeros(*s, device=dev)
        self.covered, self.stacked = z(n, K).bool(), z(n, K).bool(); self.look = None; self.texbank = bank(dev)
        super().__init__(nworld, **kw)

    # ---- hooks called by ClutterEnv
    def _sizes(self, size, k):
        """boxes on any side"""
        perm = self._rand(k, K, 3).argsort(-1); return torch.where((self.is_box & (self._rand(k, K) < 0.5))[..., None], size.gather(-1, perm), size)

    def _arrange(self, mask, k, size, present, lying, xy, brad, zc, order):
        """drop what does not fit, stack a few. -> present, height of the support under each object"""
        ok = torch.zeros_like(present); up, cov = torch.zeros_like(present), torch.zeros_like(present); base = torch.zeros(k, K, device=self.dev)
        for i in order:
            d = (xy - xy[:, i:i + 1]).norm(dim=-1) - brad - brad[:, i:i + 1]; ok[:, i] = present[:, i] & ((d > 0.002) | ~ok).all(1)
        half = size[..., :2].min(-1).values; can_bear = self.is_box.expand(k, K) & ~self.can_crush & ~torch.as_tensor(self.no_bear, device=self.dev) & (half > 0.02)
        for _ in range(2):
            want = self._rand(k) < 0.45; lo = torch.where(ok & can_bear & ~up & ~cov, self._rand(k, K), torch.full((k, K), -1.0, device=self.dev)); vl, l = lo.max(1); ar = torch.arange(k, device=self.dev)
            fits = (brad < 1.1 * half[ar, l][:, None]) & ~lying & ~self.is_sph & (self.neck[mask][..., 1] == 0) & ~cov & ~up & (zc + size[ar, l, 2][:, None] < 0.10); fits[ar, l] = False  # top of the pile below 0.20 m
            hi = torch.where(fits, self._rand(k, K), torch.full((k, K), -1.0, device=self.dev)); vu, u = hi.max(1); go = want & (vl > 0) & (vu > 0); a, l, u = ar[go], l[go], u[go]
            xy[a, u] = xy[a, l] + (self._rand(len(a), 2) - 0.5) * 0.3 * half[a, l][:, None]; ok[a, u] = True; up[a, u] = True; cov[a, l] = True; base[a, u] = 2 * size[a, l, 2]
        # at least one object the cup can take (same rules as pickable()); else a scene with box_b alone
        r, hl = size[..., 0], size[..., 1]; curved = (r >= CE.RIM_R**2 / (2 * CE.MAX_DEV)); can = torch.where(self.is_box, size.min(-1).values >= CE.RIM_R, torch.where(self.is_cyl, torch.where(lying, curved & (hl >= CE.RIM_R), torch.where(self.has_rim, r * CE.RIM_IN, r) >= CE.RIM_R + 0.003), curved))
        bad = ~(ok & can & ~cov & ~self.thin(size, lying)).any(1); ok[bad] = False; ok[bad, 1] = True; up[bad] = False; cov[bad] = False; base[bad] = 0
        self.covered[mask], self.stacked[mask] = cov, up
        return ok, base

    def thin(self, size, lying):
        """lower than 20 mm, books and tiles on their narrow edge: clutter only, never the target (user, 2026-12-24)"""
        edge = torch.zeros(1, K, dtype=torch.bool, device=self.dev); edge[0, [i for i, s in enumerate(SLOTS) if s["name"] in ("book", "tile")]] = True
        return (edge & (size[..., 2] > size[..., :2].min(-1).values)) | (2 * torch.where(self.is_box, size[..., 2], torch.where(self.is_sph | lying, size[..., 0], size[..., 1])) < 0.020)

    def pickable(self):
        p = super().pickable() & ~self.covered & ~self.thin(self.size, self.lying)
        if self.only_slot is None and not self.bottle_share: return p
        q = torch.zeros_like(p); i = self.neck_i[0] if self.only_slot is None else self.only_slot; q[:, i] = p[:, i]
        if self.only_slot is None: q[int(self.bottle_share * self.n):] = False
        return torch.where(q.any(1, keepdim=True), q, p)

    def _paint(self, mask, k, col):
        """colours + everything render() needs"""
        n, dev, u = self.n, self.dev, self._u
        if self.look is None:
            z = lambda *s: torch.zeros(*s, device=dev); self.look = dict(pat=z(n, self.ns).long(), amt=z(n, self.ns, 3), scale=torch.ones(n, self.ns, device=dev), off=z(n, self.ns, 3), spot=z(n, 4), exp=torch.ones(n, 3, device=dev), vig=z(n), noise=z(n), gam=torch.ones(n, device=dev))
        L = self.look; free = u(0.03, 1.0, k, K, 3); grey = u(0.03, 1.0, k, K, 1).expand(-1, -1, 3); c_ = torch.where(self._rand(k, K, 1) < 0.3, grey, free); keep = torch.zeros(1, K, 1, dtype=torch.bool, device=dev); keep[0, self.cardboard] = True
        col[:, self.s_obj] = torch.where(keep & (self._rand(k, K, 1) < 0.6), col[:, self.s_obj], c_)
        tint = torch.where(self._rand(k, 1, 1) < 0.5, u(0.80, 1.0, k, 1, 1).expand(-1, -1, 3), u(0.12, 0.95, k, 1, 1) * u(0.65, 1.0, k, 1, 3)); col[:, self.s_table] = tint
        col[:, self.s_neck] = torch.where(self._rand(k, 1, 1) < 0.5, u(0.7, 1.0, k, 1, 1).expand(-1, -1, 3), u(0.05, 1.0, k, 1, 3))  # caps: half of them white
        tex = torch.zeros(self.ns, dtype=torch.bool, device=dev); tex[self.s_obj] = tex[self.s_table] = tex[self.s_bin] = True; tex[self.s_rim] = False
        L["pat"][mask] = torch.randint(0, NPAT, (k, self.ns), device=dev, generator=self.g); amt = u(-0.75, 0.9, k, self.ns, 1) * u(0.6, 1.0, k, self.ns, 3) * (self._rand(k, self.ns, 1) < 0.75) * tex[None, :, None]
        b0 = self.s_bin[0]; amt[:, self.s_bin] = 0.5 * amt[:, b0:b0 + 1]; pat = L["pat"][mask]; pat[:, self.s_bin] = pat[:, b0:b0 + 1].clone(); L["pat"][mask] = pat; L["amt"][mask] = amt
        sc = u(0.03, 0.12, k, self.ns); sc[:, self.s_table] = u(0.10, 0.6, k, 1); sc[:, self.s_bin] = u(0.1, 0.4, k, 1); L["scale"][mask] = sc; L["off"][mask] = self._rand(k, self.ns, 3)
        L["spot"][mask] = torch.stack([u(0.1, 0.6, k), u(-0.4, 0.4, k), u(0.12, 0.5, k), u(0.0, 0.7, k) * (self._rand(k) < 0.5)], 1); L["exp"][mask] = u(0.65, 1.45, k, 1) * u(0.88, 1.12, k, 3); L["vig"][mask] = u(0.0, 0.4, k); L["noise"][mask] = u(0.0, 8.0, k); L["gam"][mask] = u(0.8, 1.25, k)
        return col

    def render(self, name, shape_index=False, state=None, plain=False):
        c = self.cams[name]; ren, (W, H) = c["ren"], c["wh"]; state = self.state if state is None else state; X = wp.to_torch(c["pose"].compute_view_transforms(state)).view(self.n, 7).clone(); bq = wp.to_torch(state.body_q).view(self.n, self.nb, 7)
        if self.dr:
            jit = self.cam_jit[name]; rv = jit[:, 3:]; ang = rv.norm(dim=1, keepdim=True).clamp(min=1e-9); X = torch.cat([X[:, :3] + quat_rot(X[:, 3:], jit[:, :3]), quat_mul(X[:, 3:], torch.cat([rv / ang * torch.sin(ang / 2), torch.cos(ang / 2)], 1))], 1)
        self.model.bvh_refit_shapes(state); rgb = torch.empty(self.n, H, W, 3, dtype=torch.uint8, device=self.dev); ids = torch.empty(self.n, H, W, dtype=torch.int64, device=self.dev) if shape_index else None
        ray = wp.to_torch(c["rays"]).reshape(-1, H, W, 2, 3)[0, :, :, 1]; yy, xx = torch.meshgrid(torch.linspace(-1, 1, H, device=self.dev), torch.linspace(-1, 1, W, device=self.dev), indexing="ij"); r2 = (xx**2 + yy**2)[None, ..., None] / 2; L = self.look
        # pose of the frame each texture is fixed to: objects ride with their body, table and bin with the world
        pos, rot = torch.zeros(self.n, self.ns, 3, device=self.dev), torch.eye(3, device=self.dev).repeat(self.n, self.ns, 1, 1); o = bq[:, self.b_obj]; pos[:, self.s_obj], rot[:, self.s_obj] = o[..., :3], quat_to_mat(o[..., 3:]); pos[:, self.s_bin, :2] = self.bin_xy[:, None]
        if self.s_part is not None: pos[:, self.s_part], rot[:, self.s_part] = pos[:, self.s_obj[self.i_part]][:, None], rot[:, self.s_obj[self.i_part]][:, None]
        for gi, li in enumerate(self.light):
            g, sel = c["grp"][gi], self.group_idx[gi]; m = len(sel); g["X"].copy_(X[sel])
            if "dep" not in g: g["dep"] = ren.allocate_image_depth(m, W, H)
            ren.create_default_light(enable_shadows=True, direction=li["dir"], color=li["color"]); ren.set_ambient_light((0.2 * li["amb"], 0.2 * li["amb"], 0.225 * li["amb"]), (0.05 * li["amb"], 0.05 * li["amb"], 0.06 * li["amb"]))
            ren.update(state, camera_transforms=g["X_wp"], camera_rays=c["rays"], color_image=g["img"], shape_index_image=g["idx"], depth_image=g["dep"], world_indices=g["wi"])
            a = wp.to_torch(g["img"]).view(m, H, W).to(torch.int64); im = torch.stack([(a >> s) & 0xFF for s in (0, 8, 16)], -1).float(); idx = wp.to_torch(g["idx"]).view(m, H, W).to(torch.int64)
            if shape_index: ids[sel] = idx
            if not plain:
                s = idx - sel[:, None, None] * self.ns; hit = (s >= 0) & (s < self.ns); s = torch.where(hit, s, torch.zeros_like(s)); w = sel[:, None, None].expand_as(s); dep = wp.to_torch(g["dep"]).view(m, H, W)
                P = X[sel, None, None, :3] + ((quat_to_mat(X[sel, 3:])[:, None, None] @ ray[None, ..., None])[..., 0]) * dep[..., None]; q = (rot[w, s].transpose(-1, -2) @ (P - pos[w, s])[..., None])[..., 0]
                j = ((q / L["scale"][w, s][..., None] + L["off"][w, s]) % 1.0 * D).long().clamp(0, D - 1); t = self.texbank[L["pat"][w, s], j[..., 0], j[..., 1], j[..., 2]][..., None]; amt = L["amt"][w, s]
                im = im * torch.where(hit[..., None], (1 - amt.clamp(min=0) * t) * (1 + (-amt).clamp(min=0) * t), torch.ones_like(im)); sp = L["spot"][sel][:, None, None]; d2 = ((P[..., :2] - sp[..., :2])**2).sum(-1); im = im * (1 - sp[..., 3] * (1 - torch.exp(-d2 / (2 * sp[..., 2]**2))))[..., None]
                im = im * L["exp"][sel][:, None, None] * (1 - L["vig"][sel][:, None, None, None] * r2); im = 255 * (im / 255).clamp(1e-4, 1)**L["gam"][sel][:, None, None, None] + torch.randn(m, H, W, 1, device=self.dev) * L["noise"][sel][:, None, None, None]
            rgb[sel] = im.clamp(0, 255).to(torch.uint8)
        return (rgb, ids) if shape_index else rgb


if __name__ == "__main__":
    from PIL import Image
    torch.cuda.set_per_process_memory_fraction(0.3); env = DiverseEnv(24, seed=int(sys.argv[2]) if len(sys.argv) > 2 else 0, cameras=dict(wrist=CE.CAM_WRIST, zed=CE.CAM_ZED)); env.reset(torch.ones(24, dtype=torch.bool, device=env.dev)); env.resample_lights(); p0 = env.obj_pose()[0].clone()
    for _ in range(5): env.step(torch.zeros(24, 7, device=env.dev))
    mv = (env.obj_pose()[0] - p0).norm(dim=-1)[env.present]; print("objects per scene", env.present.sum(1).tolist(), "stacked", env.stacked.sum(1).tolist(), "no target", int(env.no_target.sum()), "moved after 0.5 s: >5 mm", int((mv > .005).sum()), ">50 mm", int((mv > .05).sum()), "of", len(mv))
    import time
    for nm in ("wrist", "zed"): torch.cuda.synchronize(); t = time.time(); im = env.render(nm); torch.cuda.synchronize(); t1 = time.time(); env.render(nm, plain=True); torch.cuda.synchronize(); print(nm, tuple(im.shape), f"{t1 - t:.3f} s, without paint {time.time() - t1:.3f} s"); a = im.cpu().numpy(); rows = [np.hstack([np.asarray(Image.fromarray(a[r * 6 + q]).resize((320, 240))) for q in range(6)]) for r in range(4)]; Image.fromarray(np.vstack(rows)).save(sys.argv[1].replace(".png", f"_{nm}.png"))
