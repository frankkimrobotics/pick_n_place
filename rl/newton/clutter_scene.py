"""Cluttered twin scene: 8 object slots (boxes, an EMPTY crushable box, a can with a raised rim, cylinder, ball,
capsule, block), the cup on a sprung plunger (10 mm stroke), wrist camera + ZED.

Every world has the same 8 bodies (builder.replicate needs one template); per world the env picks which are on the
table, their sizes, masses and colours. Absent objects are parked on the floor far outside both camera views.

Sources: plunger = pick_n_place realsim/plunger.py + sim_robot_mjcf.py (stroke 10 mm from the user; spring ASSUMED);
cup lip radius 7.5 mm and 2 mm conformance = rim_seal.py; wrist camera pose = the scene's calibrated `wrist_d405`.
"""

import re
from pathlib import Path

import numpy as np

from mycobot_common import full_scene_xml

HERE = Path(__file__).parent
ASSETS = HERE / "assets"

# ---- plunger (cup on a spring) -------------------------------------------------------------------------------
PLUNGER = dict(
    travel=0.010,     # m   user: 1 cm stroke
    k=300.0,          # N/m ASSUMED (realsim/plunger.py)
    preload=2.0,      # N at full extension, ASSUMED -> 2 N .. 5 N over the stroke
    damping=8.0,      # N s/m (sim_robot_mjcf.py)
    mass=0.012,       # kg moving tip (realsim/plunger.py)
    seal_x=0.001,     # m compression for the lip to be seated, ASSUMED (realsim/plunger.py)
    contact_tc=0.004,  # s solref of the cup contact and the end stop (realsim/plunger.py)
)
TIP_R = 0.008   # cup_tip collision sphere
RIM_R = 0.0075  # cup lip radius (rim_seal.py, measured)
MAX_DEV = 0.002  # surface deviation under the lip the cup can conform to (rim_seal.py)

# ---- object slots: name, kind, geom type, nominal size, (lo, hi) size ranges, mass range [kg], sealable-by-design
# size = box half extents (x, y, z) | cylinder/capsule (radius, half length) | sphere (radius)
BOX, CYL, SPH, CAP = 0, 1, 2, 3
SLOTS = [
    dict(name="box_a", geom=BOX, lo=(0.018, 0.018, 0.012), hi=(0.035, 0.035, 0.030), mass=(0.03, 0.15), rgba="0.70 0.55 0.38 1", cardboard=True),
    dict(name="box_b", geom=BOX, lo=(0.015, 0.025, 0.020), hi=(0.025, 0.045, 0.045), mass=(0.03, 0.20), rgba="0.66 0.50 0.33 1", cardboard=True),
    dict(name="empty_box", geom=BOX, lo=(0.030, 0.030, 0.020), hi=(0.050, 0.050, 0.040), mass=(0.008, 0.025), rgba="0.72 0.58 0.40 1", cardboard=True,
         crush=(3.0, 8.0)),  # N on the top face before it caves in, ASSUMED
    dict(name="can", geom=CYL, lo=(0.026, 0.030), hi=(0.040, 0.055), mass=(0.05, 0.40), rgba="0.75 0.12 0.12 1", rim=True),
    dict(name="cyl", geom=CYL, lo=(0.018, 0.015), hi=(0.032, 0.040), mass=(0.03, 0.20), rgba="0.25 0.40 0.80 1"),
    dict(name="ball", geom=SPH, lo=(0.016,), hi=(0.035,), mass=(0.02, 0.15), rgba="0.95 0.75 0.15 1"),
    dict(name="capsule", geom=CAP, lo=(0.015, 0.020), hi=(0.024, 0.040), mass=(0.03, 0.12), rgba="0.60 0.30 0.70 1"),
    dict(name="block", geom=BOX, lo=(0.012, 0.012, 0.012), hi=(0.022, 0.022, 0.022), mass=(0.02, 0.08), rgba="0.20 0.70 0.75 1"),
]
import os
if os.environ.get("CLUTTER_DIVERSE") == "1":  # diverse_env.py: 8 more object types
    SLOTS += [
        dict(name="book", geom=BOX, lo=(0.035, 0.050, 0.008), hi=(0.055, 0.075, 0.014), mass=(0.08, 0.35), rgba="0.30 0.45 0.60 1"),
        dict(name="tile", geom=BOX, lo=(0.018, 0.018, 0.006), hi=(0.035, 0.035, 0.010), mass=(0.02, 0.10), rgba="0.60 0.30 0.30 1"),
        dict(name="carton", geom=BOX, lo=(0.030, 0.035, 0.020), hi=(0.045, 0.055, 0.035), mass=(0.05, 0.30), rgba="0.68 0.53 0.36 1", cardboard=True),
        dict(name="tall_box", geom=BOX, lo=(0.018, 0.018, 0.035), hi=(0.030, 0.030, 0.055), mass=(0.03, 0.20), rgba="0.80 0.80 0.80 1"),
        dict(name="puck", flat=True, geom=CYL, lo=(0.018, 0.007), hi=(0.040, 0.014), mass=(0.02, 0.15), rgba="0.25 0.65 0.35 1"),
        dict(name="bottle", neck=True, geom=CYL, lo=(0.024, 0.045), hi=(0.035, 0.060), mass=(0.05, 0.30), rgba="0.30 0.60 0.80 1"),
        dict(name="ball_small", geom=SPH, lo=(0.012,), hi=(0.024,), mass=(0.01, 0.06), rgba="0.85 0.40 0.20 1"),
        dict(name="pill", geom=CAP, lo=(0.012, 0.015), hi=(0.020, 0.045), mass=(0.02, 0.10), rgba="0.90 0.60 0.70 1"),
    ]
if os.environ.get("CLUTTER_IRREGULAR") == "1":  # irregular_env.py: one slot built from parts (mugs, L-shapes, ...); shape per world from irregular_geom.py
    SLOTS += [dict(name="odd", odd=True, geom=BOX, lo=(0.030, 0.030, 0.012), hi=(0.050, 0.050, 0.020), mass=(0.04, 0.35), rgba="0.55 0.55 0.60 1")]
STAVES = 12  # a tube = this many flat boxes in a ring (a mesh would be filled in by its convex hull)
NECK_R, NECK_HL = (0.0125, 0.019), (0.012, 0.022)  # m, bottle cap radius and half length of neck + cap. ASSUMED: common caps are 28 and 38 mm wide
K = len(SLOTS)
# can rim: a raised ring on the lid. The mesh is unit-sized and rides the cylinder's per-world scale (r, r, half length):
RIM_IN = 0.80   # inner radius / can radius
RIM_H = 0.07    # rim height / can half length  (0.045 m half length -> 3.2 mm)
TABLE_RGBA = "0.93 0.93 0.92 1"      # white table (user)
CARDBOARD_RGBA = "0.62 0.47 0.31 1"  # brown cardboard: the place bin and the box-shaped objects (user)
ROLL_FRIC = 0.001  # m, nominal rolling friction of the round objects; per-world DR 0.0002-0.002 in the env. ASSUMED
PARK = np.array([40.0, 40.0])  # absent objects wait here on the ground plane, 0.25 m apart, out of every view


def _ring_stl(path, n=48):
    """unit ring: radius RIM_IN..1, z 1..1+RIM_H (binary STL)"""
    import struct

    a = np.linspace(0, 2 * np.pi, n + 1)
    c, s = np.cos(a), np.sin(a)
    tri = []

    def quad(p0, p1, p2, p3):
        tri.extend([(p0, p1, p2), (p0, p2, p3)])

    z0, z1 = 1.0, 1.0 + RIM_H
    for i in range(n):
        o0, o1 = (c[i], s[i]), (c[i + 1], s[i + 1])
        i0, i1 = (RIM_IN * c[i], RIM_IN * s[i]), (RIM_IN * c[i + 1], RIM_IN * s[i + 1])
        quad((*o0, z0), (*o1, z0), (*o1, z1), (*o0, z1))  # outer wall
        quad((*i1, z0), (*i0, z0), (*i0, z1), (*i1, z1))  # inner wall
        quad((*i0, z1), (*o0, z1), (*o1, z1), (*i1, z1))  # top
        quad((*o0, z0), (*i0, z0), (*i1, z0), (*o1, z0))  # bottom
    with open(path, "wb") as f:
        f.write(b"\0" * 80 + struct.pack("<I", len(tri)))
        for t in tri:
            v = np.array(t, np.float32)
            nrm = np.cross(v[1] - v[0], v[2] - v[0])
            nrm = nrm / max(np.linalg.norm(nrm), 1e-12)
            f.write(struct.pack("<12fH", *nrm, *v.reshape(-1), 0))


def nominal_size(s):
    return tuple(0.5 * (a + b) for a, b in zip(s["lo"], s["hi"]))


def clutter_xml(cfg):
    ASSETS.mkdir(exist_ok=True)
    ring = ASSETS / "can_rim_unit.stl"
    if not ring.exists():
        _ring_stl(ring)
    xml = full_scene_xml(cfg)
    # -- the single box of the base scene and its weld go
    xml, n = re.subn(r'<body name="object0".*?</body>', "", xml, flags=re.S)
    assert n == 1
    xml = re.sub(r"<equality>.*?</equality>", "", xml, flags=re.S)
    # -- cup tip -> sprung plunger (axis 0 0 -1 in the tcp frame = compression positive)
    p = PLUNGER
    tip = (f'<body name="plunger_tip" pos="0 0 0">'
           f'<joint name="cup_plunger" type="slide" axis="0 0 -1" range="0 {p["travel"]}" limited="true" stiffness="{p["k"]}" '
           f'springref="{-p["preload"] / p["k"]}" damping="{p["damping"]}" solreflimit="{p["contact_tc"]} 1"/>'
           f'<inertial pos="0 0 0" mass="{p["mass"]}" diaginertia="2e-7 2e-7 2e-7"/>'
           f'<geom name="cup_tip" type="sphere" size="{TIP_R}" rgba="0.25 0.25 0.28 1" solref="{p["contact_tc"]} 1" priority="5"/>'
           f'</body>')
    xml, n = re.subn(r'<geom name="cup_tip"[^>]*/>', tip, xml)
    assert n == 1
    # -- appearance (user): white table, brown cardboard bin
    xml, n1 = re.subn(r'<material name="table" rgba="[^"]*"/>', f'<material name="table" rgba="{TABLE_RGBA}"/>', xml)
    xml, n2 = re.subn(r'<material name="box" rgba="[^"]*"/>', f'<material name="box" rgba="{CARDBOARD_RGBA}"/>', xml)
    assert n1 == 1 and n2 == 1
    # -- table slab down to the ground plane: an object dropped into the bin cannot be pushed out through the bottom
    xml, n = re.subn(r'(<geom name="table" type="box" pos="[-\d.]+ [-\d.]+) [-\d.]+(" size="[-\d.]+ [-\d.]+) [-\d.]+"', r'\1 -0.06\2 0.06"', xml)
    assert n == 1
    xml = xml.replace("</asset>", f'<mesh name="can_rim" file="{ring}"/>\n  </asset>')
    bodies = []
    for i, s in enumerate(SLOTS):
        sz = nominal_size(s)
        gt = {BOX: "box", CYL: "cylinder", SPH: "sphere", CAP: "capsule"}[s["geom"]]
        m = 0.5 * (s["mass"][0] + s["mass"][1])
        extra = ""
        # round bodies get rolling + spin resistance (condim 6), otherwise a touch of the cup sends them across the table
        roll = f' condim="6" friction="1 0.005 {ROLL_FRIC}"' if s["geom"] != BOX else ""
        if s.get("rim"):
            extra = (f'<geom name="g_{s["name"]}_rim" type="mesh" mesh="can_rim" rgba="0.82 0.82 0.85 1" contype="0" conaffinity="0" '
                     f'mass="0"/>')
        if s.get("neck"):  # neck + cap in one, sized per world in clutter_env
            extra = f'<geom name="g_{s["name"]}_neck" type="cylinder" size="0.015 0.016" pos="0 0 {sz[1] + 0.016}" rgba="0.9 0.9 0.9 1" mass="0"{roll}/>'
        if s.get("odd"):  # second box, cylinder, staves; sized and placed per world
            extra = '<geom name="g_odd_b1" type="box" size="0.001 0.001 0.001" mass="0"/><geom name="g_odd_c" type="cylinder" size="0.001 0.001" mass="0"/>'
            extra += "".join(f'<geom name="g_odd_s{j}" type="box" size="0.001 0.001 0.001" mass="0"/>' for j in range(STAVES))
        bodies.append(
            f'<body name="{s["name"]}" pos="{PARK[0] + 0.25 * i} {PARK[1]} 0.1"><freejoint name="{s["name"]}_free"/>'
            f'<geom name="g_{s["name"]}" type="{gt}" size="{" ".join(f"{v:.4f}" for v in sz)}" rgba="{s["rgba"]}" mass="{m:.4f}"{roll}/>'
            f'{extra}</body>')
    xml = xml.replace("</worldbody>", "\n".join(bodies) + "\n</worldbody>")
    return xml
