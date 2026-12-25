# Isaac Lab 3.1 port of the clutter environment (simulation only)

Isaac Lab owns the scene, the Newton model and the physics steps; controller, safety filter, suction, scoring and randomisation are the shared code in `clutter_env.py`.

    source ~/IsaacLab31/env63.sh                         # activates the local Isaac Lab 3.1 environment (Newton 1.9.0)
    python make_usd.py                                   # MJCF -> USD (usd/)
    CUDA_VISIBLE_DEVICES="" python compare_models.py usd/clutter/mycobot_sim.usda
    python trace.py native|lab N cuda:0 40 SEED out.npz; python compare_traces.py native.npz lab.npz
    python pick_test.py native|lab 1024 cuda:0 SEED out.npz expert,student
    python train_rsl.py 1024 cuda:0 100 LOGDIR           # standard RSL-RL PPO

The hooks `_build` / `_capture` / `_phys_step` are in `clutter_env.py`.

- Importer: `mujoco-usd-converter`; Isaac Lab's own `MjcfConverter` wants the full Isaac Sim app in this install.
- All masses, inertias, joints, frictions and contact settings survive the import. Only the contact gap differs (0 instead of 0.1 m); `lab_env.py` sets it back (`LAB_GAP`).
- Cameras are not converted: the wrist camera is still missing, so only policies without images run here.

GPU comparison, 2026-12-25, seed 801, 1,024 picks each (no camera, 3 mm aiming error for the student):

| | native | Isaac Lab | native again |
|---|---|---|---|
| expert placed | 0.9727 | 0.9727 | 0.9727 |
| student placed | 0.9785 | 0.9795 | 0.9795 |
| student decisions/s | 4042 | 4036 | 4030 |

RSL-RL PPO from scratch, 1,024 worlds, 100 iterations, 576 s: sealed 0 -> 0.67, placed 0. It shows that training runs, not a usable policy.
