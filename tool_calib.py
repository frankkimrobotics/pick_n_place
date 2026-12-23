#!/usr/bin/env python3
"""tool_calib :: the ONE place for the suction-tool lengths (values in tool_calib.json, metres).

  planner_tcp_len   flange -> `tcp` in the URDF that cuRobo loads. Must equal the URDF tcp_joint.
  handeye_tcp_len   the tcp length that belongs to config.T_TCP_CAM. calib_handeye.py --apply sets it to
                    planner_tcp_len together with the matrix, so a fresh calibration has a zero camera shift.
  touch_depth       at just-touch the FK tcp is this far BELOW the surface AS THE CAMERA MEASURES IT, i.e. the
                    physical tip is ABOVE the FK tcp. It contains the camera's height error: it is not a cup length,
                    and it has to be measured again after every camera calibration.
  sim_tip_len       flange -> `tcp` body in the MuJoCo twin (its 8 mm contact ball reaches 8 mm further).
  lip_len_extended  flange -> cup lip with the plunger spring fully extended. Not measured yet (null).

  python3 tool_calib.py        # print the values and compare with the URDF; exit code 1 on a mismatch
"""
import json
import os
import sys
import xml.etree.ElementTree as ET

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tool_calib.json")


def load():
    return json.load(open(PATH))


def update(**kw):
    d = load()
    unknown = set(kw) - set(d)
    if unknown:
        raise KeyError(f"unknown tool_calib entries: {sorted(unknown)}")
    d.update(kw)
    tmp = PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(d, f, indent=2)
        f.write("\n")
    os.replace(tmp, PATH)


def urdf_tcp_len(path):
    for j in ET.parse(path).getroot().findall("joint"):
        if j.get("name") == "tcp_joint":
            return -float(j.find("origin").get("xyz").split()[2])
    raise ValueError(f"no tcp_joint in {path}")


_D = load()
PLANNER_TCP_LEN = _D["planner_tcp_len"]
HANDEYE_TCP_LEN = _D["handeye_tcp_len"]
TOUCH_DEPTH = _D["touch_depth"]
SIM_TIP_LEN = _D["sim_tip_len"]
LIP_LEN_EXTENDED = _D["lip_len_extended"]

if __name__ == "__main__":
    for k, v in _D.items():
        print(f"{k:18s} {'not measured' if v is None else f'{v * 1000:.1f} mm'}")
    if len(sys.argv) > 1:
        urdf = sys.argv[1]
    else:
        import config
        urdf = config.URDF_PATH
    n = urdf_tcp_len(urdf)
    ok = abs(n - PLANNER_TCP_LEN) < 5e-4
    print(f"URDF tcp_joint     {n * 1000:.1f} mm  {'OK' if ok else 'MISMATCH: fix the URDF or tool_calib.json'}")
    sys.exit(0 if ok else 1)
