"""Clutter scene (MJCF, clutter_scene.py) -> USD with mujoco-usd-converter, the library behind Isaac Lab's importer. usage: python make_usd.py [out dir]"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
from batch_env import make_cfg
from clutter_scene import clutter_xml
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "usd"); os.makedirs(out, exist_ok=True)
xml = os.path.join(out, "clutter.xml"); open(xml, "w").write(clutter_xml(make_cfg("real")))
# Isaac Lab's MjcfConverter needs the Isaac Sim app in this install; this is the library it calls
import mujoco_usd_converter
a = mujoco_usd_converter.Converter().convert(xml, os.path.join(out, "clutter"))
print("USD", a.path)
