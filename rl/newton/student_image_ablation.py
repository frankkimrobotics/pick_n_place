"""Does the image student use its cameras? Same worlds and seeds, with each camera's images swapped between worlds.

    $PY student_image_ablation.py
Out: clutter_student_ablation.jsonl
"""

import json
from pathlib import Path

import torch

from clutter_env import CAM_WRIST, CAM_ZED, ClutterEnv, evaluate
from distill_clutter_student import ClutterStudent, Senses

HERE = Path(__file__).parent

if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.4)
    env = ClutterEnv(256, seed=21, cameras=dict(wrist=CAM_WRIST, zed=CAM_ZED))
    sens = Senses(env)
    st = ClutterStudent(sens.low().shape[1]).to(env.dev)
    st.load_state_dict(torch.load(HERE / "clutter_student.pt"))
    st.eval()
    out = open(HERE / "clutter_student_ablation.jsonl", "w")
    for name, sw, sz in (("both cameras", 0, 0), ("wrist swapped", 1, 0), ("zed swapped", 0, 1), ("both swapped", 1, 1)):
        torch.manual_seed(0)
        env.g.manual_seed(123)
        sens.zed_prev = None
        env.resample_lights()

        def act(e):
            low = sens.low()
            w, z = sens.images()
            return st(w.roll(1, 0) if sw else w, z.roll(1, 0) if sz else z, low).clamp(-1, 1)

        with torch.no_grad():
            res = evaluate(env, act)
        res.pop("constraints")
        line = json.dumps(dict(images=name, **res))
        print(line, flush=True)
        out.write(line + "\n")
