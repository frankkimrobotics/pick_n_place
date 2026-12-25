"""Irregular objects built from parts (boxes, solid cylinders, tubes) and the best place on them for the suction cup. Geometry only, no
simulation: runs on the CPU, checked by `python irregular_geom.py`.
  parts      B objects x P parts: kind, centre, size [m], mass [kg]. BOX: half extents. CYL: (radius, -, half length). TUBE: (radius, inner radius,
             half length). Axis = local z. kind NONE = unused part
  body       origin = centre of mass (clutter_env treats the body origin as such), full inertia tensor
  seal_map   the object seen from straight above on a grid: where can the 15 mm lip seal, and which place is best:
             flat enough under the whole lip, room for placement error, nothing higher beside the cup, close to the centre of mass"""
import math
import torch, torch.nn.functional as F
NONE, BOX, CYL, TUBE = -1, 0, 1, 2
RIM_R, MAX_DEV = 0.0075, 0.002  # as in clutter_scene.py
G, HALF = 96, 0.096             # grid: 96 x 96 cells of 2 mm
CELL = 2 * HALF / G
ROOM = 0.008      # m wanted between the lip and the end of the sealable area: 95 % of the seals are within 8.2 mm of the aimed point
CUP_R, CUP_H = 0.012, 0.004     # nothing within CUP_R of the axis may stand more than CUP_H above the lip. ASSUMED cup holder width
WIDE_R, WIDE_H = 0.040, 0.030   # the wrist above the cup is wide: nothing within WIDE_R may stand more than WIDE_H above the lip (no reaching into a mug). ASSUMED
W_COM = 0.35      # 1 mm further from the centre of mass costs as much as 0.35 mm less room. ASSUMED
KINDS = ("L", "T", "step", "mug", "ring", "lopsided", "handle_box")


def mass_props(kind, c, s, m):
    """-> total mass, centre of mass, inertia tensor about it"""
    M = m.sum(1); com = (m[..., None] * c).sum(1) / M[:, None]; x, y, z = s.unbind(-1); o = torch.zeros_like(x)
    box = torch.stack([y**2 + z**2, x**2 + z**2, x**2 + y**2], -1) / 3
    r2 = x**2 + torch.where(kind == TUBE, y**2, o); cyl = torch.stack([r2 / 4 + z**2 / 3, r2 / 4 + z**2 / 3, r2 / 2], -1)
    d = c - com[:, None]; own = torch.diag_embed(torch.where((kind == BOX)[..., None], box, cyl))
    off = (d**2).sum(-1)[..., None, None] * torch.eye(3, device=c.device) - d[..., :, None] * d[..., None, :]
    return M, com, (m[..., None, None] * (own + off)).sum(1)


def rotations(dev="cpu"):
    """6 ways to put an object down: each body axis up or down. (6,3,3) body -> world"""
    e = torch.eye(3, device=dev); out = []
    for a in range(3):
        for sg in (1.0, -1.0):
            z = e[a] * sg; x = e[(a + 1) % 3]; out.append(torch.stack([x, torch.linalg.cross(z, x), z]))  # rows: world axes in the body frame
    return torch.stack(out)


def height_map(kind, c, s, R, below=False):
    """top surface over the grid (world frame of the resting pose, origin = body origin), -inf where nothing is. below: underside, +inf"""
    B, P = kind.shape; g = (torch.arange(G, device=c.device) + 0.5) * CELL - HALF; X, Y = torch.meshgrid(g, g, indexing="ij")
    p = (R[:, None] @ c[..., None])[..., 0]; ax = R[:, :, 2]; up = (ax[:, 2].abs() > 0.5)[:, None]  # the local z axis in the world
    dx, dy = X[None, None] - p[..., 0, None, None], Y[None, None] - p[..., 1, None, None]
    h = (R.abs()[:, None] @ s[..., None])[..., 0]  # box half extents in the world
    q = lambda v: v[..., None, None]
    hit_b = (dx.abs() <= q(h[..., 0])) & (dy.abs() <= q(h[..., 1])); z_b = q(h[..., 2]).expand_as(dx)
    rho = (dx**2 + dy**2).sqrt(); inner = torch.where(kind == TUBE, s[..., 1], torch.zeros_like(s[..., 1]))
    hit_e = (rho <= q(s[..., 0])) & (rho >= q(inner)); z_e = q(s[..., 2]).expand_as(dx)
    a2 = ax[:, None, :, None, None]; along = dx * a2[:, :, 0] + dy * a2[:, :, 1]; across = -dx * a2[:, :, 1] + dy * a2[:, :, 0]
    hit_s = (along.abs() <= q(s[..., 2])) & (across.abs() <= q(s[..., 0])); z_s = (q(s[..., 0]) ** 2 - across**2).clamp(min=0).sqrt()
    box, u = q(kind == BOX), q(up.expand(B, P)); hit = torch.where(box, hit_b, torch.where(u, hit_e, hit_s)) & q(kind != NONE); z = torch.where(box, z_b, torch.where(u, z_e, z_s))
    pz = q(p[..., 2])
    if below: return torch.where(hit, pz - z, torch.full_like(z, math.inf)).amin(1)
    return torch.where(hit, pz + z, torch.full_like(z, -math.inf)).amax(1)


def _disk(r, dev): n = int(r / CELL); a = torch.arange(-n, n + 1, device=dev) * CELL; return ((a[:, None] ** 2 + a[None] ** 2) <= r**2 + 1e-9).flatten(), n
def _max(x, r):
    """largest value within r of each cell"""
    k, n = _disk(r, x.device); i = torch.where(k)[0]; w = 2 * n + 1; y = F.pad(x[:, None], (n,) * 4, value=-1e3); out = torch.full_like(x, -1e3)
    for j in i.tolist(): a, b = j // w, j % w; out = torch.maximum(out, y[:, 0, a:a + G, b:b + G])
    return out


def seal_map(H, com_xy=None):
    """H from height_map -> dict(ok: any place to seal; pt: best point (x, y, z); room: m around it; map: bool grid; com_mm: distance to the centre of mass)"""
    B = len(H); dev = H.device; g = (torch.arange(G, device=dev) + 0.5) * CELL - HALF; X, Y = torch.meshgrid(g, g, indexing="ij"); com_xy = torch.zeros(B, 2, device=dev) if com_xy is None else com_xy
    T = H.clamp(min=-1.0); hi, lo = _max(T, RIM_R + CELL), -_max(-T, RIM_R + CELL)  # one cell more than the lip: the grid may miss an edge by that much
    wide = F.max_pool2d(T[:, None], 2 * int(WIDE_R / CELL) + 1, 1, int(WIDE_R / CELL))[:, 0]  # empty cells = -1 m: any of them under the lip fails the flatness test
    can = (hi - lo <= MAX_DEV) & (lo > -0.9) & (_max(T, CUP_R) - hi <= CUP_H) & (wide - hi <= WIDE_H)
    room = torch.zeros_like(T); left = can.clone()
    for k in range(1, int(ROOM / CELL) + 2): left = can & (_max((~can).float(), k * CELL) < 0.5); room = torch.where(left, torch.full_like(room, k * CELL), room)
    d = ((X[None] - com_xy[:, 0, None, None]) ** 2 + (Y[None] - com_xy[:, 1, None, None]) ** 2).sqrt()
    score = torch.where(can, room.clamp(max=ROOM) - W_COM * d, torch.full_like(d, -9.0)).flatten(1); best = score.max(1).values
    w = (score >= best[:, None] - 2e-4).float() * can.flatten(1); j = score.argmax(1)  # ties (symmetric or large areas): the one nearest to the mean of the ties
    m = torch.stack([(w * X.flatten()).sum(1), (w * Y.flatten()).sum(1)], 1) / w.sum(1).clamp(min=1)[:, None]
    dd = (X.flatten()[None] - m[:, :1]) ** 2 + (Y.flatten()[None] - m[:, 1:]) ** 2; j = torch.where(best > -5, torch.where(w > 0, dd, torch.full_like(dd, 9.0)).argmin(1), j); a = torch.arange(B, device=dev)
    return dict(ok=can.flatten(1).any(1), pt=torch.stack([X.flatten()[j], Y.flatten()[j], T.flatten(1)[a, j]], 1), room=room.flatten(1)[a, j], map=can, com_mm=1e3 * d.flatten(1)[a, j])


def stable(kind, c, s, R, tol=0.003):
    """does it stay put on the table in this pose: centre of mass at least `tol` inside the supporting area. -> bool, height of the origin above the table"""
    U = height_map(kind, c, s, R, below=True); z0 = U.flatten(1).amin(1); on = (U - z0[:, None, None] < 0.0008).flatten(1)
    g = (torch.arange(G, device=c.device) + 0.5) * CELL - HALF; X, Y = torch.meshgrid(g, g, indexing="ij"); XY = torch.stack([X.flatten(), Y.flatten()], 1)
    th = torch.arange(32, device=c.device) * 2 * math.pi / 32; reach = XY @ torch.stack([th.cos(), th.sin()]); far = torch.where(on[..., None], reach[None], torch.full_like(reach[None], -9.0)).amax(1)
    return (far > tol).all(1), -z0


def sample(name, n, g=None, dev="cpu"):
    """n random objects of one family. -> kind (n,P), centre, size, mass; origin already at the centre of mass. P = 4. Sizes ASSUMED (household scale)"""
    u = lambda lo, hi: lo + torch.rand(n, device=dev, generator=g) * (hi - lo); z = lambda: torch.zeros(n, device=dev); P = []
    add = lambda k, c, s, w: P.append((torch.full((n,), k, device=dev), torch.stack(c, 1), torch.stack(s, 1), w))
    vol = lambda a, b, c: 8 * a * b * c
    t = u(.012, .022)  # half thickness
    if name in ("L", "T"):
        a, b, w = u(.035, .060), u(.025, .045), u(.012, .020); add(BOX, (z(), z(), z()), (a, w, t), vol(a, w, t)); x = a - w if name == "L" else z(); add(BOX, (x, w + b, z()), (w, b, t), vol(w, b, t))
    elif name == "step":
        a, b, h = u(.025, .045), u(.020, .035), u(.010, .025); add(BOX, (z(), z(), z()), (a, b, t), vol(a, b, t)); f = u(.3, .6); add(BOX, (a * (f - 1), z(), t + h), (a * f, b, h), vol(a * f, b, h))
    elif name in ("mug", "ring"):
        r = u(.030, .042); wall = u(.003, .005) if name == "mug" else u(.008, .014); h = u(.035, .050) if name == "mug" else u(.010, .020); add(TUBE, (z(), z(), z()), (r, r - wall, h), math.pi * (r**2 - (r - wall) ** 2) * 2 * h)
        if name == "mug":
            b, q, k = u(.002, .003), u(.010, .016), u(.004, .006); add(CYL, (z(), z(), -h + b), (r - wall, z(), b), math.pi * (r - wall) ** 2 * 2 * b); add(BOX, (r + q, z(), z()), (z() + .004, k, .6 * h), vol(z() + .004, k, .6 * h))
            add(BOX, (r + q / 2, z(), .5 * h), (q / 2, k, z() + .004), 2 * vol(q / 2, k, z() + .004))  # upper arm of the handle, counted twice for the lower one
    elif name == "lopsided":  # a plain box with a heavy lump inside
        a, b = u(.030, .055), u(.025, .040); add(BOX, (z(), z(), z()), (a, b, t), vol(a, b, t)); q = 0.3 * t; add(BOX, (a * u(.4, .8), b * u(-.5, .5), z()), (q, q, q), vol(a, b, t) * u(.5, 2.0))
    elif name == "handle_box":
        a, b = u(.030, .050), u(.025, .040); add(BOX, (z(), z(), z()), (a, b, t), vol(a, b, t)); k, q = u(.004, .007), u(.008, .014); add(BOX, (z(), z(), t + q), (.6 * a, k, q), vol(.6 * a, k, q))
    while len(P) < 4: P.append((torch.full((n,), NONE, device=dev), torch.zeros(n, 3, device=dev), torch.zeros(n, 3, device=dev), z()))
    kind, c, s, w = (torch.stack(v, 1) for v in zip(*P)); m = w / w.sum(1, keepdim=True) * u(.04, .35)[:, None]; com = mass_props(kind, c, s, m)[1]
    return kind, c - com[:, None], s, m


if __name__ == "__main__":
    import sys
    R6 = rotations(); T = lambda v: torch.tensor(v, dtype=torch.float32)
    assert torch.allclose(torch.linalg.det(R6), torch.ones(6)) and torch.allclose(R6 @ R6.transpose(1, 2), torch.eye(3).expand(6, 3, 3))
    one = lambda *p: (torch.tensor([[q[0] for q in p]]), T([[q[1] for q in p]]), T([[q[2] for q in p]]), T([[q[3] for q in p]]))
    # 1 plain box: the centre; inertia as the closed form
    k, c, s, m = one((BOX, (0, 0, 0), (.04, .03, .02), .2)); r = seal_map(height_map(k, c, s, R6[4:5])); assert r["pt"][0, :2].norm() < .002 and abs(r["pt"][0, 2] - .02) < 1e-6, r["pt"]
    I = mass_props(k, c, s, m)[2][0]; assert torch.allclose(I.diagonal(), .2 / 3 * T([.03**2 + .02**2, .04**2 + .02**2, .04**2 + .03**2]))
    # 2 the same box cut in two halves: same mass, centre and inertia (parallel axes)
    k2, c2, s2, m2 = one((BOX, (.02, 0, 0), (.02, .03, .02), .1), (BOX, (-.02, 0, 0), (.02, .03, .02), .1)); assert torch.allclose(mass_props(k2, c2, s2, m2)[2][0], I, atol=1e-9)
    # 3 too narrow for the lip, and a standing tube with a thin wall: no place at all
    k, c, s, m = one((BOX, (0, 0, 0), (.04, .006, .02), .1)); assert not seal_map(height_map(k, c, s, R6[4:5]))["ok"][0]
    k, c, s, m = one((TUBE, (0, 0, 0), (.04, .036, .04), .1)); assert not seal_map(height_map(k, c, s, R6[4:5]))["ok"][0]; assert seal_map(height_map(k, c, s, R6[:1]))["ok"][0]  # lying: on its side, yes
    k, c, s, m = one((TUBE, (0, 0, 0), (.04, .036, .04), .1), (CYL, (0, 0, -.038), (.036, 0, .002), .05)); assert not seal_map(height_map(k, c, s, R6[4:5]))["ok"][0] and seal_map(height_map(k, c, s, R6[5:6]))["ok"][0]  # mug: not into it, but upside down on its bottom
    # 4 lying cylinder: on the ridge
    p = seal_map(height_map(k, c, s, R6[:1]))["pt"][0]; assert abs(p[2] - .04) < 5e-4 and p[:2].norm() < .003, p
    # 5 heavy lump on one side: the point moves towards it
    k, c, s, m = one((BOX, (0, 0, 0), (.05, .03, .015), .1), (BOX, (.03, 0, 0), (.005, .005, .005), .2)); com = mass_props(k, c, s, m)[1]; p = seal_map(height_map(k, c - com[:, None], s, R6[4:5]))["pt"][0]; assert p[:2].norm() < .003, p
    # 6 every returned point really is sealable: checked with a finer, independent sampling of the surface
    g = torch.Generator().manual_seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0); a = torch.arange(16) * math.pi / 8; ring = torch.cat([torch.stack([f * RIM_R * a.cos(), f * RIM_R * a.sin()], 1) for f in (0, .5, .97)])
    def z_at(k, c, s, R, xy):  # highest point of the object under xy, part by part
        z = -9.0
        for q in range(4):
            if k[q] == NONE: continue
            p = R @ c[q]; d = xy - p[:2]; h = R.abs() @ s[q]; ax = R[:, 2]
            if k[q] == BOX: t = float(p[2] + h[2]) if abs(d[0]) <= h[0] and abs(d[1]) <= h[1] else -9
            elif abs(ax[2]) > .5: t = float(p[2] + s[q][2]) if (s[q][1] if k[q] == TUBE else 0) <= d.norm() <= s[q][0] else -9
            else: al = float(d @ ax[:2]); ac = float((d @ d) - al**2); t = float(p[2]) + math.sqrt(max(float(s[q][0]) ** 2 - ac, 0)) if abs(al) <= s[q][2] and ac <= float(s[q][0]) ** 2 else -9
            z = max(z, t)
        return z
    print(f"{'family':11s} poses that stay put | sealable | centre of mass itself sealable | best point from it, mm (median, max) | room mm (median)")
    for nm in KINDS:
        n = 200; k, c, s, m = sample(nm, n, g); M, com, I = mass_props(k, c, s, m); assert com.norm(dim=1).max() < 1e-6 and (torch.linalg.eigvalsh(I) > 0).all()
        st = torch.zeros(6); se = torch.zeros(6); D, Q, bad, tot, atc = [], [], 0, 0, 0
        for i in range(6):
            R = R6[i:i + 1].expand(n, 3, 3); ok, z0 = stable(k, c, s, R); r = seal_map(height_map(k, c, s, R)); st[i] = ok.sum(); u = ok & r["ok"]; se[i] = u.sum(); D.append(r["com_mm"][u]); Q.append(1e3 * r["room"][u]); atc += int((u & r["map"][:, G // 2, G // 2]).sum())
            for b in torch.where(u)[0][:8].tolist(): h = T([z_at(k[b], c[b], s[b], R6[i], r["pt"][b, :2] + o) for o in ring]); tot += 1; bad += int(h.max() - h.min() > MAX_DEV + 1.5e-3)
        D, Q = torch.cat(D), torch.cat(Q); print(f"{nm:11s} {int(st.sum()):5d} of {6 * n} | {int(se.sum()):5d} | {atc / max(int(se.sum()), 1):5.0%} | {D.median():5.1f} {D.max():5.1f} | {Q.median():4.1f} | re-checked {tot}, wrong {bad}"); assert bad == 0
    print("all checks passed")
