# MyCobot Pro 630 twin in Newton 1.9: ZED + mast, batched RL teacher, student design

Scene and limits come from `frankkimrobotics/pick_n_place` (cloned at `~/src/frankkimrobotics/pick_n_place`, not modified).
Python: `$PY` = the python of a Newton 1.9 environment (Newton 1.9.0, warp 1.20.1, mujoco-warp 4.1.0, torch 2.14.1+cu130), `LD_PRELOAD` unset.

## Best model (2026-12-26): one network for the whole run

Any start pose -> object -> box -> next object. **Simulation only: this network has not run on the real arm.**

| Part | File |
|---|---|
| policy: one GRU network, 69 inputs -> 6 joint commands, valve, phase (0.7 M weights) | `onef3.pt`, `one_full.py` |
| wrist camera steering, 10 Hz | `wrist_servo_v4.pt`, `wrist_servo.py` |
| "is the object on the cup?" check | `hold_check_v3.pt`, `hold_check.py` |
| scenes for whole runs, and the rule-based teacher | `full_run.py` (with `recover.py`, `contact_stop.py`) |
| test with rendered pictures / without | `cam_run_test.py` / `fresh_test.py` |
| Q-learning over the whole run: tried, not better, not used | `full_q.py` |

![Architecture](policy_architecture.png)

Same new scenes for both networks, varied scenes, start poses and boxes:

| Test | Network before (`onef0`, not in the repository) | `onef3` |
|---|---|---|
| with the camera networks on rendered pictures, 557 / 571 picks | 93.0 % placed, 36 timeouts, 2 crushed | **95.4 %**, 19 timeouts, 3 crushed |
| without pictures (camera errors simulated), about 4,200 picks each | 96.3 %, 146 timeouts, 8 crushed | 97.0 %, 122 timeouts, 6 crushed |
| time until placed, with cameras | 11.0 s | 11.0 s |

    CLUTTER_DIVERSE=1 $PY cam_run_test.py 96 31401 net:onef3.pt   # 96 arms, rendered pictures
    CLUTTER_DIVERSE=1 $PY fresh_test.py 88501 net:onef3.pt        # no pictures

Rules that stay outside the network: the safety filter (speed, acceleration, joint limits, walls, mast). Objects closer than 0.26 m to the base are not
in the scenes; whoever runs this has to refuse them, because joint 3 reaches its limit there. These figures cannot be compared with the table below: the
task there is one pick from a fixed start pose with a different box.

## Earlier model (2026-12-25): one pick from a fixed start pose, with rules around the network

Suction-cup pick & place, wrist RGB only. All results in this README are from simulation.

| Part | File |
|---|---|
| policy (student s5c, no image input) | `s5c_student_low.pt` |
| wrist camera steering, 10 Hz | `wrist_servo_v4.pt`, `wrist_servo.py` |
| "is the object on the cup?" check | `hold_check_v3.pt`, `hold_check.py` |
| contact stop from joint torques, recovery | `contact_stop.py`, `recover.py` |
| Q-learning correction of the carry | `rq0.pt`, `residual_q.py` |
| lift rule: over the bin wall, not through it | `lift_rule.py` |

| Test (first episodes, everything randomised, up to 30 mm sideways / 20 mm height error), 512 each | Placed |
|---|---|
| original scenes | 98.8 % |
| varied scenes | 96.7 % |
| varied scenes, bottles as targets where possible | 96.9 % |
| irregular objects as targets where possible | 85.2 % |

    CLUTTER_DIVERSE=1 LIFT_RULE=1 $PY phase_gain.py 256 7501,7502 rq0   # varied scenes; `none` instead of rq0 = without the correction
    LIFT_RULE=1 $PY phase_gain.py 256 7521,7522 rq0                     # original scenes

Known limits: a few picks go above 44 deg/s: 5 of 1,536 with correction and lift rule (up to 46.0 deg/s), 1 of 1,536 without them; up to 47 deg/s was seen earlier with bottles. The real arm needs its own speed limit; the vacuum force in the simulation (20 N) is above what a 15 mm lip can hold (~18 N).
Real wrist camera: the networks expect the 58 deg vertical view of the D405 at 848x480, centre 640x480 cut out. Its own 640x480 mode sees about 63 deg (value of the fixed D405).

The sections below are the history of the work, oldest first; the student exists since section 8. Result files (`*.npz`) and the box / soft-object scripts named in section 13 are not in the repository.

## Files

| File | What |
|---|---|
| `mycobot_common.py` | scene: twin scene + enlarged table + back wall + ZED camera + mast; `STUDENT_CAM` (provisional resolution / FOV / crop) |
| `zed_scene.py` | renders the ZED view with the batched camera sensor and an overview |
| `batch_env.py` | batched env, twin limits, DR, scripted privileged expert, throughput bench |
| `policies.py` | teacher / student networks, unbiased first-episode evaluation |
| `train_teacher.py` | expert cloning (DAgger on the expert) then PPO on privileged state |
| `distill_student.py` | DAgger teacher -> student. **Not run.** |
| `render_training_video.py` | 4x4-world training-progress video, tiled ZED-view clip |
| `batch_env_v1_limited_dr.py`, `*_v1_limited_dr.*` | first run, before the extended DR (kept for comparison) |

## 1. ZED camera and mast

| Quantity | Value | Source |
|---|---|---|
| Camera position (base frame) | (0.6014, -0.0870, 0.6772) m | `dataset_gen_zed.py`, `policy/rollout_sim_zed.py` (`ZED_CAM`) |
| Orientation | xyaxes 0.0723 0.9968 0.0349 / -0.9062 0.0510 0.4197 | same |
| Vertical FOV | 69.1 deg (HD720 left, fx = fy = 523 px) | same, repo `README.md` |
| Mast | vertical pillar, radius 1 cm, ground (z = -0.12) to the camera | `realsim/mast.py` |
| Mast in renders | hidden from camera renders, collider only | `realsim/mast.py` (alpha 0, policy trained without it) |
| Housing | 175 x 30 x 33 mm box, 25 mm behind the pinhole, visual only | ASSUMED (ZED 2i size) |
| Back wall | x = -0.20 m | user |
| Table | slab x -0.20..0.95, y +-0.60, top z = 0 | this session (enlarged) |

Checked: the sensor's camera position and view direction equal the values above (printed by `zed_scene.py`).
The mast is in the batched safety filter's static world (`Kin.clearance`).

## 2. Batched environment (`batch_env.py`)

- `builder.replicate()` of one model, N worlds, `SolverMuJoCo`, one physics step captured as a CUDA graph.
- Timing as in the repo: physics 2 ms, drive/command tick 10 ms, decision 100 ms (50 physics steps). Episode 150 decisions.
- Task: suction-pick the box from the table (spawn x 0.24..0.52, y +-0.16, random yaw) and release it in the bin at (0.10, 0.40).
  Success = sealed once, released, box inside the bin footprint, below 8 cm, speed < 0.2 m/s.
- Action (7): joint deltas, +-2.5 deg per decision (25 deg/s), and a suction logit (> 0 = on).

Twin limits, all batched torch on the GPU (no per-step readback):

| Limit | Value | Where |
|---|---|---|
| Drive velocity clip | 50 deg/s x DR | `step`: `v_cmd` clamp |
| Drive acceleration | 1200 deg/s^2 x DR | `v_drive` ramp |
| Dead-time | 40 ms (DR 30-65 ms), per world | ring buffer |
| Following-error clamp | 1.5 deg | `q_drive` clamp |
| Torque clip | +-100 N m (PD + gravity compensation) | `joint_f` clamp |
| Joint limits | MJCF ranges minus 2 deg | `_filter` |
| Joint speed (filter) | 30 deg/s | `_filter` |
| Back wall | 50 mm clearance to x = -0.20 | `_filter` + `Kin.clearance` (mesh-vertex proxies) |
| Table / bin / mast | 10 mm clearance (+ 0.06 s x tip speed) | same |

Suction: force-capped compliant attachment of the box top to the cup tip (repo constants: seal distance 12 mm, tilt 25 deg,
relative speed 0.08 m/s, 20 N cap; spring/damper gains ASSUMED), with vacuum onset and release delays. The reaction on the
arm is not applied (0.05 kg object).

Reward: 4 x potential difference (before the first seal: -distance tip to box top; after: lift then travel to the bin),
+2 once at the first seal, +10 success, -3 drop outside the bin, -0.01 per step, small action-change and filter-block costs.

### Privileged teacher observation (92)

True joint q, qd, command lead (18); cup tip position and axis (6); object position, up axis, linear and angular velocity (12);
tip-to-box-top vector and box-to-bin vector (6); seal latched / ever sealed / suction command (3); vacuum on and off timers (2);
exact clearances to the wall and to table/bin/mast, in-bin flag (3); the two actions still in the latency pipeline (14);
time (1); safety-filter block fraction (1); encoder bias per joint (6); 20 DR parameters (drive, joint physics, object size /
mass / friction, suction, inference latency, encoder noise).

### Student observation (design, not trained)

ZED image at `STUDENT_CAM` resolution (provisional 96x54), `image_age` decisions old, plus 26-D proprioception: encoder q
(noise, bias, 0-1 tick old), qd estimate, command lead, suction command, previous action. No object state, no seal state,
no clearances, no DR parameters. Network: conv stack + spatial softmax (resolution-agnostic) + MLP. Planned training:
DAgger, teacher share of worlds 1.0 / 0.5 / 0.25 / 0, labels always the teacher's action from privileged state.

## 3. Domain randomisation

Per world, resampled at every reset (`env.dr = True`); `env.set_dr(False)` gives the nominal column.
"Verified" = spread printed across 4096 worlds at the start of the run (`dr_spread` line of `teacher_log.jsonl`), and for
model fields also read back from the solver's own arrays.

| Parameter | Nominal | Range | Source | Applied to | Verified |
|---|---|---|---|---|---|
| Start joint pose | hover over table | +-4 deg per joint | this env | both | by construction |
| Object xy, yaw | - | x 0.24..0.52, y +-0.16, +-90 deg | `rl/env_warp.py` TABLE_X/Y | both | by construction |
| Drive dead-time | 40 ms | 30..65 ms | `realsim/config.py` DR | both | yes |
| Drive velocity clip | 50 deg/s | x 0.9..1.1 | `realsim/config.py` DR | both | yes |
| Drive accel limit | 1200 deg/s^2 | x 0.75..1.15 | `realsim/config.py` DR | both | yes |
| PD gain scale | 1 | 0.8..1.2 | `rl/env_warp.py` gain_scale | both | yes |
| Joint armature | 0.191 | 0.15..0.23 | `realsim/config.py` DR | both | yes, solver `dof_armature` |
| Joint damping | fitted | x 0.8..1.2 | ASSUMED | both | yes, solver `dof_damping` |
| Joint Coulomb friction | fitted | x 0.7..1.3 | ASSUMED | both | yes, solver `dof_frictionloss` |
| Object half size x, y | 25 mm | 15..35 mm | `dataset_gen_dr.py` box | both | yes, solver `geom_size`; rest height follows |
| Object half size z | 20 mm | 12..30 mm | `dataset_gen_dr.py` box | both | yes |
| Object mass | 50 g | x 0.6..1.6 | `realsim/scene_dr.py` | both | yes, solver `body_mass` |
| Object friction | model | x 0.7..1.3 | `realsim/scene_dr.py` | both | yes, solver `geom_friction` |
| Seal distance | 12 mm | x 0.8..1.2 | `rl/env_warp.py` | both | yes |
| Seal speed gate | 0.08 m/s | x 0.8..1.2 | `rl/env_warp.py` | both | yes |
| Suction stiffness | 600 N/m | x 0.8..1.2 | ASSUMED | both | yes |
| Suction force cap | 20 N | x 0.8..1.2 | ASSUMED | both | yes |
| Vacuum onset | 0.30 s | 0.21..0.39 s | value `realsim/config.py`, range ASSUMED | both | yes |
| Vacuum release | 0.15 s | 0.105..0.195 s | value `realsim/config.py`, range ASSUMED | both | yes |
| Inference / action latency | 150 ms | 110..200 ms | `realsim/config.py` DR `infer_mean` | both | yes (switch tick 1..10) |
| Encoder noise sigma | 0 | 0..0.04 deg | ASSUMED | both (teacher also gets true q) | yes |
| Encoder bias | 0 | +-0.1 deg per joint | ASSUMED | both (teacher is told the bias) | yes |
| Proprioception age | 0 | 0 or 1 tick (10 ms) | ASSUMED | student | yes |
| ZED latency | 90 ms | 60..130 ms | `realsim/config.py` DR | student | yes, as image age 1 or 2 decisions |
| ZED position | calibrated | +-15 mm per axis | `dataset_gen_dr.py` | student | yes, real per-world extrinsics |
| ZED rotation | calibrated | +-2 deg per axis | `dataset_gen_dr.py` | student | yes, real per-world extrinsics |
| FOV | 69.1 deg | zoom x 0.97..1.03 | ASSUMED | student | yes; image-space stand-in only |
| Shape colours | model | x 0.88..1.12 per channel | `realsim/scene_dr.py` | student | yes, seen in `dr_student_views.png` |
| Object colour | red | 0.10..0.97 per channel | `dataset_gen_dr.py` | student | yes, seen in `dr_student_views.png` |
| Brightness | 1 | x 0.7..1.3 | `realsim/scene_dr.py` light range | student | yes; image-space stand-in (one light per sensor) |
| Contrast | 1 | x 0.8..1.2 | ASSUMED | student | yes |
| Pixel noise sigma | 0 | 0..4 (0-255) | ASSUMED (repo `cam_noise` default 0) | student | yes |
| Image shift | 0 | +-3 px | ASSUMED | student (training augmentation) | not run |

Limits of the DR:
- ZED latency is quantised to the 100 ms render period: camera latency + 30 ms host processing above one period gives a
  2-decision-old image with matching probability, otherwise 1.
- Per-world FOV would need one ray table per world in `SensorCamera`; a zoom of the rendered image stands in for it.
- Per-world lights are not available in the sensor; brightness and contrast are image-space.
- Object size, mass, friction and joint properties ARE changed per world after `replicate()`: the model arrays are edited
  and pushed with `solver.notify_model_changed`, which updates in place, so the captured physics graph stays valid.
- Object shape is always a box (no cylinders), one object, no distractors.

## 4. Training and results

Teacher = MLP [256,128,64] ELU actor and critic. Stage 1 clones the scripted privileged expert (3 DAgger rounds, 1.84 M
samples), following the repo's finding that the suction press is not found by exploration. Stage 2 is PPO (4096 worlds,
rollout 32, 4 epochs, 8 minibatches, gamma 0.99, lambda 0.95, clip 0.2, lr 1e-4, 4 critic-only warm-up iterations),
60 iterations = 7.86 M decisions, about 14 minutes wall-clock in total.

Success = first episode of each of 4096 worlds, deterministic policy.

| Policy | Trained with | Eval on DR | Eval on nominal |
|---|---|---|---|
| Scripted expert | - | 72.9 % / 71.3 % (two runs) | 78.7 % |
| Teacher after cloning | extended DR | 73.5 % | not measured |
| **Teacher after PPO** | **extended DR** | **95.2 %** | **96.9 %** |
| Teacher after PPO, first run | limited DR (pose, dead-time, vmax, amax only; no latency, no onset delay) | 97.5 % on its own env | - |

The first-run number is on an easier environment (no inference latency, no vacuum delays, fixed object) and is not
comparable to the extended-DR rows. Mean time to a successful place: 7.1 s (expert 9.7 s).
Failures of the final teacher on DR: 3.6 % timeouts, 1.8 % drops outside the bin (overlapping categories excluded from success).

Limits observed while the final teacher ran (4096 worlds, one episode each):

| | DR | Nominal |
|---|---|---|
| Torque clip hits | 0 | 0 |
| Peak torque | 33.7 N m | 32.3 N m |
| Closest to the back wall | 56.6 mm (keeps 50) | 82.0 mm |
| Closest to table / bin / mast | 7.4 mm (filter margin 10) | 9.8 mm |
| Peak measured joint speed | 70.9 deg/s | 58.3 deg/s |
| Ticks at the drive velocity clip | 1.2 % | 0.6 % |

Open points:
- Measured joint speed peaks above the 50 deg/s drive clip. The clip is on the drive's commanded velocity and holds; the joint
  itself overshoots through the PD loop. The cause of the size of the overshoot was not investigated.
- Clearance to table/bin dips below the 10 mm filter margin (7.4 mm) for the same reason: the filter limits the command, the
  joint overshoots it. No penetration was seen.

Throughput on the DGX Spark (decisions/s; x50 for physics steps/s):

| Worlds | No camera | With ZED render 96x54 |
|---|---|---|
| 256 | 3 870 | 3 270 |
| 1024 | 11 500 | - |
| 4096 | 20 200 | - |
| 8192 | 22 200 | - |

PPO end to end at 4096 worlds: 14 700 decisions/s. Capturing the physics step as a CUDA graph was the main gain
(10.5 ms -> 0.45 ms per step at 1024 worlds).

## 5. Run

```bash
cd ~/src/frankkimrobotics/newton_mycobot; unset LD_PRELOAD; PY=$PY
$PY zed_scene.py                                  # zed_view.png, zed_views_batched.png, zed_overview.png
$PY batch_env.py --nworld 4096 --bench            # throughput
$PY batch_env.py --nworld 256 --expert            # scripted expert
$PY train_teacher.py --nworld 4096 --iters 60     # teacher_init/bc/iterNNN/teacher.pt, teacher_log.jsonl
$PY render_training_video.py                      # batched_rl_training.mp4
$PY render_training_video.py --zed                # batched_zed_views.mp4
$PY distill_student.py --nworld 512 --iters 5     # NOT RUN: set mycobot_common.STUDENT_CAM first
```

## 6. Cluttered scene, plunger cup, wrist camera (`clutter_scene.py`, `clutter_env.py`)

A second env on the same twin drive, safety filter, timing and drive / latency DR as section 2. What is new:

### Objects
Eight slots per world, 3-6 of them on the table (the rest wait on the ground plane 40 m away). Sizes, masses, friction
and colours are resampled per world at every reset; the layout is a best-of-24 placement that prefers tight,
non-overlapping spots.

| slot | shape | size range | mass | note |
|---|---|---|---|---|
| `box_a`, `box_b` | box | half extents 15-45 mm | 30-200 g | brown cardboard |
| `empty_box` | box | half extents 20-50 mm | 8-25 g | brown cardboard, **crushable** |
| `can` | cylinder + raised rim | r 26-40 mm, half length 30-55 mm | 50-400 g | cup must sit **inside the rim** |
| `cyl` | cylinder | r 18-32 mm | 30-200 g | lying on its side in 30 % of the worlds |
| `ball` | sphere | r 16-35 mm | 20-150 g | |
| `capsule` | capsule | r 15-24 mm | 30-120 g | always lying |
| `block` | box | half extents 12-22 mm | 20-80 g | free colour |

Round objects have a rolling resistance of 0.2-2 mm per world (ASSUMED; with none at all a touch of the cup sends them
across the table). The cup has to press to seal and the press does move them: the lower the value, the more.
The episode's target is the pickable object nearest to where the cup starts, a rule both cameras can see.
Table white, bin and boxes brown cardboard (user); under DR the table and the cardboard only change shade.

### Cup on a plunger
`cup_plunger` slide joint, **10 mm stroke** (user), spring 300 N/m with 2 N preload -> 2-5 N over the stroke, then a
hard end stop (spring values ASSUMED, from the repo's `realsim/plunger.py`, which used 15 mm). The real robot has no
sensor on the plunger, so compression is teacher-only.

### Seal model
Closed-form version of the repo's `rim_seal.py` (7.5 mm lip, 2 mm conformance), evaluated per object every 10 ms:
- flat face (box, cylinder end): the whole lip must be on the face;
- can: the whole lip must be inside the rim (inner radius 0.8 r); on the rim it leaks;
- curved (ball, capsule, cylinder side): sagitta under the lip r_lip^2 / 2r <= 2 mm, i.e. radius >= 14 mm;
- plus: lip touching, plunger compressed >= 1 mm (x0.7-1.5 DR), tilt < 25 deg, relative speed < 0.08 m/s, vacuum built up.

The held object hangs from the plunger tip through a force-capped spring-damper (20 N), with the reaction applied to
the tip. Its gains are capped by the object's mass (bandwidth 120 rad/s): with fixed gains a 6 g box was flung away.

### Crushing
The empty box caves in when the plunger force on its top face (preload + k x, + 50 N on the end stop) exceeds a
per-world limit of 3-8 N (ASSUMED). It then loses 45 % of its height, cannot be sealed, and the episode fails (-3).

Failure-mode checks (512 worlds, scripted expert):

| | empty box placed | empty box crushed | can placed |
|---|---|---|---|
| careful expert | 98.6 % | 1.4 % | 98.8 % |
| presses the empty box like a rigid one | 87.0 % | 13.0 % | |
| aims 0.85 r off the can axis (on the rim) | | | 0 % |
| aims 0.45 r off the can axis (inside the rim) | | | 96.4 % |

### Cameras and light
- wrist: the scene's calibrated `wrist_d405` pose on the tcp link, **640 x 480** RGB (user), vertical FOV 58 deg (repo);
- ZED: as in section 1, rendered at 640 x 360 (PROVISIONAL), extrinsics jittered +-15 mm / +-2 deg per world;
- one directional, **shadow-casting** light per light group (4 groups of worlds; the renderer has one light per call):
  azimuth free, elevation 35-80 deg (ASSUMED), intensity x0.7-1.3, ambient x0.7-1.4, tint +-8 %.
  Lights are per group, not per world, and are resampled only when `resample_lights()` is called.
- `target_visibility("zed")`: fraction of the target's pixels the arm leaves visible (render with the arm swung away).

ZED occlusion by the arm, cloned teacher, 256 worlds, one episode: mean visible fraction 0.79 while reaching, 0.66 in
the last second before the seal; less than half visible in 21 % of those last-second frames, less than a tenth in 2 %.

Speed: 7,400 decisions/s at 4096 worlds without cameras; about 700 images/s at 256 worlds with both cameras at full
resolution and shadows.

### Teacher observation (143)
Section 2's state plus: plunger compression and rate, pick point and its normal on the target, target type, size,
rim / lying / crushable flags, crush compression, mass, the relative position of every object on the table.
Student proprioception is unchanged (26) and has no plunger signal.

### Place goal
The bin centre is drawn per episode from x 0.00-0.20 m, |y| 0.36-0.42 m, on either side of the table (nominal
0.10, +0.40 without DR). The bin geometry and the safety filter's bin obstacle move with it. The commanded bin centre
is an input of the teacher (absolute + relative to the tcp) and of the student (`obs_prop`, now 28).

### Perception error
Object positions reach the policy with a per-episode offset common to all objects (uniform +-5 mm in x, y and +-3 mm
in z: camera <-> robot calibration and the robot's absolute accuracy) plus per-frame noise per object (sigma 0-2 mm:
pixel resolution). The images get the matching error as camera extrinsics: ZED +-15 mm / +-2 deg (repo), wrist
+-3 mm / +-1 deg in the camera frame. All magnitudes except the ZED's are ASSUMED. The scripted expert that labels
the cloning data acts on exact positions; the teacher only sees the perceived ones.

### Speed envelope and constraint monitor
| limit | value | source |
|---|---|---|
| joint command speed (safety filter, full-scale action) | 30 deg/s | repo `--safe_vlim` |
| joint command acceleration (safety filter) | 150 deg/s^2 | chosen from the ramp test below |
| measured joint speed | <= 44 deg/s | `docs/report-hardware-limits.md`, "safe peak speed, all joints" |
| torque | 100 N m clip | `realsim/config.py` |
| back wall / table, bin, mast | 50 mm / 10 mm | as section 2 |
| plunger | not on the end stop | this env |

`evaluate()` reports per run: share of episodes with any tick above 44 deg/s, peak and 99th-percentile speed, peak
torque, share of episodes that hit the plunger end stop. The reward has a time cost (0.03 per decision) and a penalty
above 40 deg/s measured.

Ramp test on the twin drive (J2, nominal parameters): the 40-65 ms dead-time with K0 = 10 makes the joint surge past
the command after a velocity step.

| command | measured peak |
|---|---|
| 25 deg/s, no acceleration limit (section 2's setting) | 55-69 deg/s on J2, J3, J4, J6 in full episodes |
| 36 deg/s at 600 deg/s^2 (the envelope cuRoboV2-Fast plans were checked against) | 55 deg/s |
| 32 deg/s at 200 deg/s^2 | 41.5 deg/s |
| 36 deg/s at 120 deg/s^2 | 42.4 deg/s |

The Pi's reference lead (sample the spline at t + 45 ms) is not applied: with this env's ramp reference a linear
extrapolation by the lead made both the surge and the reversal after a stop worse.
The wrist roll (J6) has the softest drive loop; asking it to hold the tool yaw during the carry set off a 2.5 Hz
oscillation (68 deg/s) in some DR worlds, so the expert leaves J6 alone and solves a 5-DoF task.
Section 2's single-box teacher was trained without the acceleration limit, so its 70.9 deg/s peak is this effect.

### Scripted expert (cycle time)
Acts on the perceived positions. Funnel onto the pick normal, approach at the fastest speed from which it can still
stop given 0.25 s of latency + dead-time, press under plunger-compression feedback (3.5 mm rigid; between seating and
crushing on the empty box), pump on from the start, short lift, arc around the base to above the bin, release at rest.

### Not modelled
Deformation is a threshold event, not a soft body. The rim is visual + analytic (no rim collision geometry). Objects
start separated by >= 4 mm, never stacked. The arm links do not collide with objects (only the cup tip does), as in
the repo's scenes. The can's lid is flat (no pull tab). No student has been trained.

## 7. Cluttered env: training and results

```bash
$PY train_clutter_teacher.py --nworld 4096 --iters 40   # 5 noisy cloning rounds, then PPO: 37 min
$PY clutter_env.py --nworld 1024 --expert               # scripted expert + constraint monitor
$PY render_clutter_video.py --picks                     # clutter_batched_picks.mp4
$PY render_clutter_video.py --cams                      # clutter_cameras.mp4 (wrist + ZED)
```

4096 worlds, first episode, deterministic policy (`clutter_teacher_log.jsonl`):

| | placed (DR) | placed (nominal) | time per pick (DR) | episodes over 44 deg/s (DR) | peak speed (DR) | end stop hit (DR) | empty box crushed (DR) |
|---|---|---|---|---|---|---|---|
| scripted expert | 95.4 % | 98.5 % | 7.52 s | 0.7 % | 46.7 deg/s | 0.2 % | 0 % |
| teacher, cloned (5 rounds) | 93.3 % | | 7.56 s | | | | 0 % |
| teacher, after PPO | 96.1 % | 98.7 % | 6.94 s | 0.2 % | 46.0 deg/s | 2.7 % | 0.2 % |

Nominal, teacher after PPO: no episode above 44 deg/s (peak 40.2), end stop in 0.02 %. Peak torque 30 N m everywhere.
Per object, teacher under DR: boxes 98-99 %, empty box 98.7 %, can 98.7 %, capsule 96.1 %, cylinder 94.7 %, ball 87.8 %.
Closest approach under DR: back wall 58.8 mm, table / bin / mast 5.2 mm (inside the 10 mm margin, no contact).

Time per pick (teacher, DR): 2.05 s to the seal, 4.58 s carry, 0.31 s until the object rests in the bin.
The shortest rest-to-rest joint move between the same configurations under 30 deg/s / 150 deg/s^2 is 1.49 s for the
reach and 2.65 s for the carry (`time_bound()`; no obstacles, no press).

Reference, not measured here: the repo README records cuRoboV2-Fast (v0.9.0, TimeOpt, 34 deg/s peak, peak
acceleration 555 deg/s^2) at 1.29 s hover / 2.51 s carry / 2.07 s home over 12 trials on the cell, and v0.8 at
2.0 / 3.5 / 3.0 s. Those are planned trajectory durations between that benchmark's poses; they exclude the press,
the vacuum build-up and the release, and cuRobo v0.9 is not installed on this machine.

What it took to get PPO to work here:
- exploration std 0.04 instead of 0.2: at 0.2 the noisy policy seals in 7 % of episodes and PPO collapsed to 0 %;
- noise (std 0.08) on the executed action while collecting cloning data: without it the clone leaned on its own
  previous actions and failed under any exploration noise (0.3 % during PPO);
- the expert labels from the perceived positions: labelling from exact positions the teacher cannot see dropped the
  clone to 10-27 %.
Earlier logs: `clutter_teacher_log_run1_ppo_collapsed.jsonl`, `clutter_teacher_log_run4_no_noise_injection.jsonl`.

### Retrain with the joint-space carry (2026-12-22, `clutter_teacher.pt`; previous: `clutter_teacher_v2_cartesian_carry.pt`)
Expert changes: lift only past objects within 13 cm, carry as a joint-space move to the inverse-kinematics pose above
the bin with each joint at its own top speed (the 0.3 m climb over the bin wall finishes while the base still turns),
climb-first recovery when the clearance margin stops the arm, valve opened 0.3 s ahead of arrival.

| 4096 worlds | placed DR | placed nominal | time DR | time nominal | carry DR | over 44 deg/s DR | end stop DR | empty box crushed DR |
|---|---|---|---|---|---|---|---|---|
| expert | 94.2 % | 98.1 % | 6.55 s | 6.22 s | 3.80 s | 0.6 % | 0 % | 0 % |
| teacher, cloned | 91.6 % | | 6.52 s | | 3.75 s | | | 0.2 % |
| teacher, after PPO | 93.7 % | 98.6 % | 6.64 s | 6.09 s | 4.26 s | 0.3 % | 4.4 % | 1.5 % |
| previous teacher (Cartesian carry) | 96.1 % | 98.7 % | 6.94 s | 6.91 s | 4.58 s | 0.2 % | 2.7 % | 0.2 % |

Under DR the new teacher is 0.3 s faster but places 2.4 points fewer (timeouts 3.6 %: carry stalls at the 10 mm
clearance margin next to the bin, and picks the margin makes unreachable). PPO lengthened the carry under DR
(3.75 -> 4.26 s) while shortening the reach (2.46 -> 2.08 s). Peak speed under DR 47-49 deg/s, nominal 40.7 deg/s.
Joint-space bound for the carry: 2.6 s.

## 8. Student for the cluttered scene (distilled 2026-12-22)

```bash
$PY distill_clutter_student.py --stage low      # image-free policy, 2048 worlds, 12 min
$PY distill_clutter_student.py --stage image --iters 10   # + cameras, 256 worlds, 58 min
$PY student_image_ablation.py                   # are the cameras used?
$PY render_clutter_video.py --cams --student    # clutter_student_cameras.mp4
```

Teacher: `clutter_teacher_v2_cartesian_carry.pt`. Student input per 100 ms decision:

| input | content |
|---|---|
| low (43) | encoder q, qd estimate, command lead, suction command, previous action, commanded bin xy (`obs_prop`, 28); target cue (3); time in the episode (1); forward kinematics of the encoder reading: tcp, cup axis, cue - tcp, bin - tcp (11) |
| wrist RGB | rendered 640x480, area-averaged x4 to 160x120 |
| ZED RGB | rendered 640x360, area-averaged x4 to 160x90, one decision (100 ms) old |

Target cue = perceived position of the target's pick point at the start of the episode (calibration offset up to
+-5 / 5 / 3 mm + noise), held constant. It tells the student which object to pick. ASSUMED interface (a detector on the first
ZED frame); nothing in the repo defines it.
Not given: plunger compression, seal state, object state, clearances, DR parameters. No recurrent memory.
Network: MLP (512, 512, 256) on the low inputs + a correction from two conv encoders (spatial softmax + mean features),
whose last layer starts at zero. DAgger in both stages, labels = teacher action from privileged state.

First episode, deterministic, with domain randomisation (DR) and nominal:

| | worlds | placed DR | placed nominal | time DR | over 44 deg/s DR | end stop DR | cylinder DR |
|---|---|---|---|---|---|---|---|
| teacher | 256 | 96.5 % | 98.8 % | 7.06 s | | | |
| student, image-free stage | 2048 | 80.5 % | 92.1 % | 6.96 s | 0.2 % | 6.1 % | 56.6 % |
| student with cameras | 256 | 82.0 % | 96.1 % | 7.06 s | 0.4 % | 6.6 % | 57.1 % |

256 worlds give about +-2.4 points on the DR figure, so the cameras' gain under DR (1.5 points) is not established;
the nominal gain (4 points) is about 2.5 standard errors. Failures under DR are mostly never sealing (13 %) and timeouts.
Image-free stage under DR: one run reached -1.5 mm static clearance (contact with table / bin / mast) and 56 N m.
Student with cameras under DR: peak 44.1 deg/s, 26 N m, closest static approach 6.4 mm, back wall 75.9 mm.

Cameras used? Same 256 worlds, each camera's images swapped between worlds (`clutter_student_ablation.jsonl`):

| images | placed DR |
|---|---|
| both correct | 80.1 % |
| wrist swapped | 56.6 % |
| ZED swapped | 80.1 % |
| both swapped | 58.2 % |

The student uses the wrist camera and ignores the ZED.

Did not work (logs `clutter_student_log_run1_3s_snippets.jsonl`, `..._run2_whole_episode_gru.jsonl`): a GRU student
trained from scratch on images + 31 low inputs, 500-600 gradient steps per round on 8-24 sequences. Sealed half and
placed under 1 % (3 s snippets), sealed nothing (whole episodes).

Open: 14-16 points below the teacher under DR; lying cylinders; the ZED is unused; no recurrent memory, so the student
cannot time the press (end stop in 6.6 % of episodes); 160x120 network input; target cue interface is assumed.

## 9. Where the policies fail (2026-12-22)

```bash
$PY failure_analysis.py --policy teacher|low|image    # failure_<policy>.json (+ .npz per-episode table, not committed)
```

Each episode's randomised parameters and scene descriptors are stored next to its outcome; the placed rate is then
compared across quintiles (or categories) of every factor, ranked by z = (worst bin vs the rest) in standard errors.
One factor at a time: interactions only where sliced by hand.

| policy | episodes | placed | worst slices (placed there vs elsewhere) |
|---|---|---|---|
| teacher | 8192 | 95.9 % | target 0.48-0.52 m out in x: 90 % vs 97 %; ball 89 %; lightest fifth (5-35 g) 92 %; lying 92 % |
| student, image-free | 8192 | 79.1 % | cylinder 55 % (lying 38 %, standing 62 %); perceived height 1.8-3 mm too high 63 % vs 83 %; target nearer than 0.38 m 67 % |
| student with cameras | 1024 | 79.9 % | perceived height 1.7-3 mm too high 67 % vs 83 %; cylinder 64 %; nearer than 0.39 m 72 % |

Image-free student, combined: height offset above +1.8 mm and target nearer than 0.38 m: 40 % (324 episodes);
offset below +1.8 mm and target at 0.38-0.48 m: 88 % (4026 episodes).
Joint speed above 44 deg/s (0.3-0.4 % of episodes, all three policies): concentrated in the longest drive dead-time
fifth (58-65 ms): 0.9-2 % there, under 0.1 % elsewhere.
Both students also do worse in the shortest inference-latency fifth (110-128 ms: 71-73 % vs 81-82 %); not explained.

## 10. Cascade run 1 (2026-12-22): stages 3-5, gates not met

Schedule: 1 teacher cloned -> 2 teacher PPO -> 3 student without images (DAgger) -> 4 student with cameras -> 5 PPO on the
student (privileged critic, fading imitation term) -> 6 speed. Each stage starts from the previous one and has a gate.

```bash
$PY distill_clutter_student.py --stage low --tag s3_student                      # stage 3: + torque feedback, hard scenes x2-3
$PY distill_clutter_student.py --stage image --tag s3_student --iters 12         # stage 4: wrist + sharper wrist crop, no ZED
$PY distill_clutter_student.py --stage low --tag s3b_student --init s3_student_low.pt --noise 0.08   # 3b: noise-injected rounds
$PY finetune_student_rl.py --init s3b_student_low.pt --tag s5_student            # stage 5 (image-free student)
```

Changes: joint torque feedback as a student input (the real drives stream it and the repo confirms contact on the J2/J3
torque rise, `contact_detector.py`; reading noise 0.2 N m ASSUMED); collection re-draws toward the scenes of section 9;
second image = lower-centre 320x240 of the wrist image at half resolution; ZED dropped from the policy.

| stage | policy | worlds | placed DR | placed nominal | gate | |
|---|---|---|---|---|---|---|
| 2 | teacher | 2048 | 96.0 % | 98.8 % | 96 % | met |
| 3 | student, no images (first version, section 8) | 2048 | 80.5 % | 92.1 % | | |
| 3 | student, no images, + torque + weighting | 2048 | 84.1 % | 96.4 % | 90 % | missed |
| 4 | + wrist camera and crop | 256 | 84.0 % | 94.9 % | 93 % | missed |
| 3b | stage 3 after noise-injected rounds | 4096 | 79.3 % | 95.0 % | | |
| 5 | 3b after PPO (80 iterations, 10.5 M steps) | 4096 | 45.3 % | 98.0 % | teacher - 2 | missed |

Stage 3 slices (8192 episodes): cue 1.8-3 mm too high 78 % (was 63 %); close targets no longer stand out; cylinder 62 %
(lying 49 %, standing 68 %). Stage 4 cylinders: 56 % (27 episodes).
Stage 5 without the noise-injected rounds: 0 % success under exploration std 0.04 (the student had never seen its own noise).
Stage 5 after them: nominal 95.0 -> 98.0 %, sealing under DR 88 -> 94 %, but under DR 48 % of episodes time out after the
seal, with joint speed up to 76 deg/s, contact with table / bin / mast (-1.6 mm) and the end stop in 27 % of episodes.
`s5_student_low.pt` is not adopted. Not diagnosed further; the speed peak points to a closed loop that is unstable for part
of the randomised drive parameters.

### Stage 5 rerun (2026-12-22): 92.5 % under DR

Diagnosis of the first stage 5 run (failure analysis + trace, 1024 worlds): it was not the drive parameters. The policy sealed,
then hovered ~0.4 m from the bin until the time-out; bin on the far side of the target 23 % placed vs 62 % near side. Training
success was already 34 % at iteration 10, while its starting policy (3b) places 75 % under the same action noise, so the
damage happened in the first PPO updates. Suspected (not separated): critic warm-up of only 4 iterations after copying the
teacher's critic, and a plain-MSE imitation term dominated by outliers.

Changes in `finetune_student_rl.py`: `--vf_warm 20` (critic + imitation only), imitation term = the distillation loss
(smooth-L1 on joints), `--bc_floor 0.5` (imitation weight never reaches 0), the checkpoint with the best training success is kept.

```bash
$PY finetune_student_rl.py --init s3b_student_low.pt --tag s5b_student --iters 100
```

| | placed DR | placed nominal | sealed DR | time-outs DR | cylinder DR | total time DR | end stop DR | empty box crushed DR | peak joint speed DR | min static clearance DR |
|---|---|---|---|---|---|---|---|---|---|---|
| 3b (start) | 79.3 % | 95.0 % | 88.2 % | 15.6 % | 58 % | 6.93 s | 8.0 % | 6.9 % | 47.4 deg/s | 1.0 mm |
| 5b (`s5b_student_low.pt`) | 92.5 % | 98.0 % | 95.9 % | 4.3 % | 82 % | 6.62 s | 20.5 % | 13.7 % | 45.4 deg/s | 2.6 mm |

4096 worlds each. Gate (teacher - 2 = 94 %, no constraint worse): missed by 1.5 points, and the plunger end stop and the
crushed empty boxes got worse (the policy presses harder to seal). Best student so far.

### Target offset and height-error training (2026-12-23)

Continuation of 5b for 100 iterations (`s5c_student_low.pt`): 93.1 % placed under DR, 98.5 % nominal, 0.9 points under the gate.

A hidden offset between the target cue and the object (`student_offset_test.py z|xy tag:torque_history`; ~290-440 episodes per
value, all other DR on; z > 0 = target believed too high, the cup stops short). `s6h` was trained with cue height errors up to
+-20 mm, +-5 mm sideways and three earlier torque readings as inputs; the teacher keeps the true height.

| offset | s5c, height | s6h, height | s5c, sideways | s6h, sideways |
|---|---|---|---|---|
| -20 mm | 83 % | 84 % | | |
| -10 mm | 85 % | 84 % | | |
| 0 | 95 % | 87 % | 94 % | 82 % |
| 5 mm | 89 % | 79 % | 90 % | 81 % |
| 10 mm | 39 % | 86 % | 85 % | 77 % |
| 15 mm | | | 63 % | 53 % |
| 20 mm | 0.2 % | 53 % | 43 % | 36 % |

`s6h` is NOT adopted: it learned to press to the plunger end stop (71 % of episodes under DR, was 18 %) and crushes 80 % of the empty
boxes (was 10 %). The next run adds `--press_pen`.

`s6i` (100 more iterations from `s6h` with `--press_pen 0.5`) is NOT adopted either: the press penalty fixed the crushing (end stop
9 % under DR, crushed 1.3 %) but removed the height robustness. 88.5 % placed under DR, 97.9 % nominal; with cue errors 61 % under DR
(`s6h` 80 %). Height -20/-10/-5/0/+5/+10/+20 mm: 86/84/86/93/81/34/0 %; sideways 0/5/10/15/20/30 mm: 92/86/80/61/39/17 %. Pressing deep
and pressing gently pull against each other when the policy only has the wrong height and noisy torques; `s5c` stays the student, and a
contact stop in the executor is the next thing to try.

Collapse at the start of PPO: every world starts in the reach phase, so the first batches contain no carry and the policy
forgets it. 256 worlds, 12 iterations: 48 % placed under DR without a burn-in, 88 % with `--burn 150`. Likely also the cause of the first
stage 5 collapse.

Failure monitor (`student_monitor_test.py`): a network on the student's own inputs only, predicting "will be placed"; 768 held-out
episodes, 193 failures, cue errors +-20 mm height and +-10 mm sideways. AUC 0.55 at the start, 0.82 at 2.5 s, 0.88 at 3 s. At a
threshold set for 5 % false alarms on the training episodes: 62 % of failures caught, 9 % false alarms, median lead 9 s before the
episode ended (most failures end in a time-out, so the lead is long by construction).

## 11. Contact stop (2026-12-23)

`contact_stop.py` wraps the unchanged student `s5c`; nothing is trained. The policy drives until the cup is 50 mm above the believed
target, then the arm creeps straight down at 20 mm/s until the joint torques show contact, holds for 0.4 s, writes the measured height into
the target cue and hands back to the policy. The policy's clock is paused meanwhile. It reads encoders, joint torques, the commanded pose
and a gravity model with +-10 % error per joint; no plunger, vacuum or true-height signal.

- Force: change of (torque - gravity) against a contact-free baseline, projected on z, joints weighted by their contact-free noise.
  1.4 N in two consecutive decisions = contact. Below 1.0 N on average during the hold = it was friction, creep on.
- Fixed height error, the scenes used for tuning (seed 77, about 290 per level):

| believed height error | s5c | s5c + contact stop |
|---|---|---|
| -20 mm | 86 % | 87 % |
| -10 mm | 84 % | 93 % |
| -5 mm | 85 % | 94 % |
| 0 | 95 % | 95 % |
| +5 mm | 89 % | 93 % |
| +10 mm | 38 % | 94 % |
| +20 mm | 0 % | 93 % |

- Scenes not used for tuning, 2048 each (`contact_stop_eval.py`, `contact_stop_eval.jsonl`):

| | placed | crushed | end stop | mean time |
|---|---|---|---|---|
| DR, s5c | 92.5 % | 2.1 % | 19.8 % | 6.6 s |
| DR, with stop | 94.2 % | 0.4 % | 1.6 % | 7.9 s |
| nominal, s5c | 98.0 % | 0 | 1.2 % | 6.7 s |
| nominal, with stop | 97.1 % | 0 | 0.05 % | 8.0 s |
| DR, height error uniform +-20 mm, s5c | 65.8 % | 4.8 % | 40.3 % | 6.7 s |
| same, with stop | 93.3 % | 1.6 % | 9.2 % | 7.9 s |
| same, torque noise x 2.5 | 92.6 % | 1.7 % | 10.2 % | 7.9 s |
| same, gravity model error +-25 % | 93.0 % | 1.7 % | 9.4 % | 7.9 s |

Joint speed above 44 deg/s: 0.1 % of episodes with the stop, 0.15 % without (DR rows); clearance to table / bin / mast stayed positive with the stop.

Costs and limits: 1.3 s per pick. A target believed 20 mm too low still crushes 71 % of the empty boxes, because contact comes before the
creep has a baseline. Sideways error is not addressed. The torque noise (0.2 N m per reading, 10 independent readings per decision) and
the joint friction model decide whether 1.4 N is detectable; both must be measured on the arm in free descents before use there.

## 12. Wrist camera as the online controller (2026-12-23)

`wrist_servo.py`: every 100 ms decision a network measures the target's pick point relative to the cup from the wrist image (rendered
640x480, averaged to 320x240, one decision old, paired with the encoder reading of its own time). A per-axis filter fuses the measurements
in the robot frame and moves the target cue that student `s5c` and the creep of `contact_stop.py` steer on. From contact on the target is
frozen. The initial cue only says WHICH object. The policy itself is unchanged.

```bash
$PY wrist_servo.py --train                         # wrist_servo.pt
$PY wrist_servo_eval.py 512 901 stop,servo         # closed loop, with and without the camera
$PY render_wrist_servo.py /tmp                     # wrist_servo.mp4
```

Training: 80,033 frames, 7000 steps, supervised on the true pick point; cue errors up to 30 mm sideways and +-20 mm in height, light, colour,
camera mount +-3 mm / +-1 deg. `wrist_servo.pt` is round 1 only; the second round (network in the loop) crashed on a camera-mount check, since
fixed, and was not rerun. The network's variance is too small on held-out frames, so it is multiplied by 6 (`VAR_SCALE`).

Closed loop, DR, height error uniform +-20 mm, seeds 901 and 902, 256 scenes per row, target object placed:

| sideways error | contact stop only | + wrist camera |
|---|---|---|
| 0 | 93 % | 96.5 % |
| 10 mm | 80 % | 92 % |
| 20 mm | 35 % | 94 % |
| 30 mm | 15 % | 95 % |
| all (1024), any object placed | 55.7 % | 94.3 % |

Remaining sideways error at the press: median 1.5-2.2 mm, 94 % of picks under 5 mm. No time cost (7.8-7.9 s per pick).

Limits: with the images of another scene it places 21 %: there is no check that an image makes sense. Trained on primitive shapes in
rendered images only, never on a real image. The ZED cue must be within about 30 mm; larger errors are untested.

## 13. Score fix, recovery, first soft objects (2026-12-24)

**Score.** `in_bin` asked for 30 mm to the bin wall: 35 of 38 "dropped" objects were lying in the bin, against its wall. Now: between the walls and
below 0.10 m. All numbers in the sections above use the old rule and are up to ~2.5 points too low for balls and capsules (it also cost -3 in
training). New baselines, `baselines.py 2048 941`: expert 96.0 %, teacher 97.7 %, `s5c` 94.7 %, `s5c` + contact stop 96.0 %.

**Why picks got stuck.** In 25 of 25 picks parked before the grip, link 6 was at the 10 mm safety margin to the camera MAST. The policy never turns
J6; 15-30 deg would clear it.

**Recovery** (`recover.py`, around the unchanged policy): turn J6 away from the mast / bin; after the lift compare two wrist pictures (`hold_check.py`:
is it on the cup?); if not, go back and try again, at most twice. No vacuum sensor is assumed (the cell has none). `stack_failures.py 256
951,952,953,954 recover,servo`, same 1024 scenes, sideways error up to 30 mm, height +-20 mm:

| | placed | never sealed | crushed | time |
|---|---|---|---|---|
| wrist camera + contact stop | 96.9 % | 19 | 7 | 7.84 s |
| + recovery | **98.1 %** | 4 | 7 | 7.85 s |

19 picks repaired, 6 broken (sign test p = 0.015). Speed above 44 deg/s in 0.1 % of episodes (0 without), clearance to table / bin / mast 8.1 mm at
worst (5.5 without). First version was WORSE (92.0 %): single pictures called 3 % of held objects empty and the pump went off for the retry, which
dropped them. Now the pump stays on. Two-picture check, held-out frames: held called empty 0.3 %, empty called held 0.5 %. Rendered images only.

**Soft objects** (`soft_pick.py`, SolverVBD, scripted motion, one world): foam block 11.5 g / 30 kPa, ball 54 g / 100 kPa, filled pouch 120 g / 6 kPa. The
sealed patch moves with the cup; it lets go when pull + tipping open the lip (N < 2 M / r) or it slides. Traps: a vacuum force on free nodes blows
up; 20 iterations are far from converged (pull 1.58 N for a 0.11 N block): use 150 and a coarse mesh, and check the pull against the weight.
Speed: ~2.4 x real time for ALL worlds together (315 nodes, 32-256 worlds) against several hundred x for the rigid scene (estimate from run times): test only, no training on it.

### Empty cardboard box = the soft object that matters (user, 2026-12-24)

`box_shell.py`: static thin-shell model (own code; matches plate theory within 1-2 %, 4 against 2.5 mm cells ~5 % apart in force). `box_sweep.py 64`: random boxes
(sizes of `empty_box`, board 0.3-0.6 mm, 2-4 GPa, taped or tuck lid; ASSUMED). Dent at 2 N: median 1.2 mm. Creasing (surface strain 0.4 %, ASSUMED limit):
median 5.4 N, weakest tenth 3.1 N; 3.7 N when pressed < 15 mm from a wall, 7.6 N when > 25 mm away. `crush_f` (4-10 N) is still the guess and too kind to weak boxes.
`box_video.py` -> `box_pick.mp4`. The drawn cup ends 11.5 mm above the simulated lip: one of the two lengths is wrong, measure flange to lip.

`box_eval.py 256 961 <variant>`, empty box as target in 139 worlds, one seed (the wrist picture check and retries on):

| variant | placed | crushed (guessed limit) | no contact felt / never sealed | median force | would crease (box_sweep limits) |
|---|---|---|---|---|---|
| as is (20 mm/s) | 89.9 % | 2.2 % | never sealed 4.3 % | 3.9 N | 22 % |
| back up 3 mm on contact (`ease`) | 86.3 % | 5.8 % | 4.3 % | 3.9 N | 25 % |
| back up 5 mm | 84.2 % | 5.8 % | 4.3 % | 4.0 N | 27 % |
| creep 15 mm/s | 76.3 % | 6.5 % | 12.2 % | 3.5 N | 23 % |
| creep 10 mm/s | 70.5 % | 7.2 % | 15.8 % | 3.7 N | 25 % |

None helps; defaults unchanged (`ease=0`, `v=0.02`). The arm sinks ~5.5 mm before a stop takes effect, and at lower speed the contact is not felt (the test
looks for a CHANGE of torque against its own recent baseline).

**2 mm board (user, 2026-12-24).** `box_sweep_2mm.py 48`: corrugated board as a sandwich (two 0.15-0.25 mm liners, ASSUMED; no flute crushing, no core shear).
Creasing from 10.6 N (weakest of 48), median 18 N among the 41 that got there; dent 0.1 mm at 2 N, 0.24 mm at 5 N. A normal press (2.6-6 N) is harmless; only the
plunger on its end stop (55 N assumed) is not. `crush_f` is now 10-28 N (was 4-10 N, guessed); crush numbers above this line use the old limit. A softer spring is not needed.

**Flange to cup lip, not measured:** drawing 111.5 mm; camera touch test ~116 mm (135 - 19, contains camera error); torque floor test 135 mm (assumes table at z = 0);
simulation 123 mm. Estimate 115 mm; drawing and camera test agree, the floor test does not. All are within the +-20 mm height error the contact stop was tested with.

Re-scored with the 2 mm limit, `box_eval.py 256 961,962 base`: 274 empty boxes, 94.5 % placed, 0 crushed, 3.3 % never sealed, 8.6 s.

**Recovery fix (2026-12-24).** The "stuck" test asked for > 2 mm of descent in EVERY decision, exactly the creep speed: false stops 7-20 mm above the box in 27 of 274
picks. Now: < 2 mm in 12 decisions. Also: back off when parked for 1 s while carrying, J6 turn 8 deg/s (12). Boxes 94.5 -> 96.0 / 96.7 % (two runs of the same code), never
sealed 9 -> 0; mixed 1024 scenes 98.1 -> 98.3 % (8 repaired, 6 broken: no significant change). The creep-speed rows in the table above were measured WITH that bug; repeated: 20 mm/s 92.8 %, 15 mm/s 91.4 %,
10 mm/s 84.2 % (139 boxes). Tried and undone: J6 turn from 100 mm (60) + scripted lift 0.6 s after contact: mixed 98.3 -> 94.2 % (3 repaired, 45 broken), mostly time-outs after the seal.

## 14. Varied scenes (`diverse_env.py`, user 2026-12-24)

`CLUTTER_DIVERSE=1` (stack_failures.py, wrist_servo.py, hold_check.py) or `import diverse_env` first. 1-12 objects, 16 types, boxes on any side, stacks, procedural textures on
objects / table / bin, 8 lights, spot, exposure, noise. The plain ClutterEnv is unchanged. Preview `diverse_scenes.png`. Not varied: leaning objects, gloss, transparency.
Things lower than 20 mm are clutter only, never the target (user: not picked in reality).

**Contact fault found here:** with SolverMuJoCo's default of one contact point per pair, cylinders sank into the table (pucks 10 mm, lying bottles 6, lying cylinders 3,
cans 2). `clutter_env.py` now sets `enable_multiccd=True`: < 0.1 mm, not slower. Every cylinder number and all training data before this section contain the fault.

**Retrained networks** `wrist_servo_div.pt`, `hold_check_div.pt` (trained on varied scenes, still with the sinking cylinders) were the default until the v3 networks (end of this file); the older ones: `WRIST_NET=wrist_servo.pt HOLD_NET=hold_check.pt`.
Placed, same scenes for both, simulation only:

| scenes | contact | old nets | new nets | repaired / broken |
|---|---|---|---|---|
| varied, 512 (seeds 971, 972) | one point | 76.0 % | 86.7 % | 68 / 13 |
| varied, 512 | fixed | 82.2 % | **93.9 %** | 72 / 12 |
| original, 1024 (951-954) | one point | 98.3 % | 98.3 % | 6 / 6 |
| original, 1024 | fixed | 98.8 % | **98.8 %** | 5 / 5 |

Fixed contact, varied, old -> new: dark tables 62 -> 92 %, light 88 -> 94 %, stacked target 81 -> 92 %, sideways error of the worst tenth 37 -> 7 mm, empty cup called "held" 31 -> 7 %.
Files `stack_failures_recover_{div,plain}_{old,new}_mc.npz`. Open: books and tiles, mainly on their narrow edge or stacked (9 of 20 placed; flat books 9 of 11), 1 of 1024 original picks above the 44 deg/s limit (45.4; old nets: 1, 44.4).

**Bottles and edges (user 2026-12-24).** Books / tiles on their narrow edge are clutter only. Bottles now have a neck + cap (cap 25-38 mm, 118-160 mm tall, ASSUMED); standing, the cup seals on
the cap only. Networks NOT retrained for it: standing 110 of 152 (72 %), lying 51 of 57 (89 %), other targets 94.7 % (303) (`ONLY=bottle`, seeds 981, 982, `stack_failures_recover_bottle.npz`; one pick
at 47.3 deg/s). Of the 42 standing failures 12 never sealed and 30 sealed first (17 dropped). Real reference = YCB 006 mustard bottle: 96 x 58 x 191 mm, 603 g nominal, cap top ~19 mm wide: ~2 mm sideways room
for the 15 mm lip, not reliable; lying on the broad side it seals over +-16 x 120 mm. F_MAX = 20 N is above the physical limit of a 15 mm lip (~18 N at full vacuum): lower it before heavy objects.

### v3 networks (2026-12-24)

`wrist_servo_v3.pt` and `hold_check_v3.pt` were retrained on the corrected scenes (cylinders no longer sink, bottles with a neck and cap, a bottle as target in extra worlds: `BOTTLE_SHARE`). They were the default until v4 (next sections); the previous pair: `WRIST_NET=wrist_servo_div.pt HOLD_NET=hold_check_div.pt`. Same scenes for both pairs, simulation only:

| Test | previous | v3 | repaired / broken |
|---|---|---|---|
| bottles as targets where possible, 512 | 87.5 % | **90.2 %** | 24 / 10 |
| of these, standing bottles, 152 | 72 % | **78 %** | |
| varied, 512 | 93.6 % | **96.9 %** | 25 / 8 |
| original, 1024 | 98.8 % | **99.0 %** | 6 / 4 (no real difference) |

Crushed objects: 1 -> 3 on the varied scenes, unchanged on the other two (1 and 4). Above 44 deg/s: 1 pick each on bottles and original, none on varied.

### Two fixes: suction force and valve (2026-12-24)

- **Simulation fault** (`clutter_env.py`): the suction spring was sized for the object's mass only. Standing bottles under 0.1 kg became unstable and were flung off the cup. The force is now
  solved implicitly with the mass felt at the cup (`SUC_IMPLICIT=0` = old).
- **Controller fault** (`recover.py`): the policy sometimes closed the valve in mid-air. After contact the valve now stays open until the cup is over the bin (`VALVE_RULE=0` = old).

Same scenes with and without both fixes, simulation only, v3 networks:

| Test | before | after | repaired / broken |
|---|---|---|---|
| bottles as targets where possible, 512 (seeds 7101, 7102) | 91.6 % | **94.1 %** | 15 / 2 |
| of these, standing bottles, 132 | 104 | **116** | |
| original, 1024 (seeds 7221-7224) | 98.0 % | 98.1 % | 2 / 1 (no real difference) |

Standing-bottle results above this section were measured with the simulation fault and are too low. These seeds differ from those in the tables above, so compare only within a table.

### v4 wrist network: irregular objects (2026-12-25)

`irregular_env.py` adds seven families: L, T and step shapes, mugs, rings, boxes with a handle, boxes with a heavy lump (sizes ASSUMED). `wrist_servo_v4.pt` aims at the best place to seal instead of the
centre of the top face. Same scenes, without correction and lift rule, simulation only:

| Test | v3 | v4 | repaired / broken |
|---|---|---|---|
| irregular targets, 471 | 74.7 % | **83.0 %** | 48 / 9 |
| varied, 512 | 95.5 % | 94.7 % | 8 / 12 |
| bottles, 512 | 94.3 % | 93.8 % | 4 / 7 |
| original, 512 | 98.1 % | 98.5 % | 8 / 4 |

With perfect aim the irregular targets reach 94.5 %. v4 is the DEFAULT now (`WRIST_NET=wrist_servo_v3.pt` = previous).

### Q-learning correction and lift rule (2026-12-25)

- `rq0.pt` (`residual_q.py`): bounded correction (at most 20 % of full command) of the joint commands from contact to release, trained with Q-learning, with the frozen controller and wrist network v3.
- `lift_rule.py` (`LIFT_RULE=1`): raises the object above the bin wall before it crosses, from the height felt at contact. Nothing is trained. `Z_CAP` and `SIDE` are ASSUMED.

Same fresh scenes for all columns, wrist network v4, simulation only (`lift_rule_results.json`):

| | controller | + correction | + correction + lift rule |
|---|---|---|---|
| original, 512 | 98.8 % | 98.8 % | 98.8 % |
| varied, 512 | 94.9 % | 96.7 % | 96.7 % |
| bottles, 512 | 94.5 % | 97.1 % | 96.9 % |
| all 1,536 | 96.1 % | 97.5 % | **97.5 %** |
| irregular targets, 512 | 84.0 % | not tested | 85.2 % |
| below the wall top at the wall (upright objects) | 76-85 % | 36-49 % | **3-10 %** |
| tilted more than 30 deg in the carry (upright objects) | 36-57 % | 17-23 % | **1-2 %** |
| carry time | 4.8-4.9 s | 4.1 s | 4.4-4.6 s |

Correction + lift rule against the controller: 27 picks repaired, 6 broken (p = 0.0003). The lift rule itself does not change success (6 / 7) and costs 0.3-0.5 s.
Targets: a carry of 3.8 s is NOT met. Original scenes 98.8 % is just met here, but was missed in the first test of the correction (98.4 %, 1,024 picks, without lift rule).
Crushed boxes in the original scenes 1 / 3 / 4: too few to tell.

### Isaac Lab 3.1 (2026-12-25)

`isaaclab_port/` runs the original scene in Isaac Lab 3.1 with the Newton solver: same results and speed as here (see its README). No wrist camera, varied or irregular scenes there yet.

### Videos of picks

    CLUTTER_DIVERSE=1 CLUTTER_IRREGULAR=1 ODD_SHARE=0.35 BOTTLE_SHARE=0.1 RQ=rq0 LIFT=1 TEN=1 $PY render_picks.py OUTDIR 128 7611   # ten successful picks of ten different objects
