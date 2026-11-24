# place_small: how the two key runs were set up

Two runs are kept here as exact copies of `src/ptr/training/outputs/<run>/` (the originals are still there).
Robot for both: `tzkm0004`, right arm, magnetic gripper, seed 42, no vision (state = F/T + twist + pose only).

| | `place_small_20260910v4` | `place_small_jumpstart_20260924v9` |
|---|---|---|
| Your result note | Fixed initial configuration, 100% success in training. Robustness tests: see "Expected results" below. | Random initial configurations, high success rate in training. Evaluation: about 9/10, see "Expected results" below. |
| Training method | Plain SAC/RLPD (`mmt_online_rl.py`) | Jump-Start RL (`mmt_online_rl_jumpstart.py`): a hand-written guide policy takes over single steps with a probability that decays to 0. **Not residual RL.** |
| Action mode | **3D** `[vx, vy, wz]`, z is fixed | **4D** `[vx, vy, vz, wz]`, z is learned |
| Initial configuration | **Fixed** (target bias OFF) | **Randomized** (target bias ON, ranges below) |
| Last checkpoint in folder | `checkpoint_41807` | `checkpoint_69696`, plus `best_checkpoint` |

## Expected results (evaluation, told by Yan on 2026-11-11, not computed from the logs)

The `v4` numbers below were measured **with the mobile base moved** between training and evaluation (not at the training base position). `v4` was **not tested at the training base**; the same result there is Yan's expectation only. The `v9` numbers cover both cases, see its row.

| Model | Test (added to the initial configuration) | Success |
|---|---|---|
| `place_small_20260910v4` (trained with a fixed start) | random x 0.01 m and y 0.02 m | **10/10** |
| `place_small_20260910v4` | random yaw 10 deg | **5/10** |
| `place_small_jumpstart_20260924v9` (trained with random start) | the same random initial configuration as in training (x +-0.01 m, y +-0.02 m, yaw +-8 deg), with and without a mobile base change | **about 9/10** in both cases |

- The `v9` row is the exception to the moved-base rule: it was tested both with and without a mobile base change, and the results were similar. Only "about 9/10" was given, not exact counts per condition.
- Each test is 10 trials, so 10/10 is a small sample and 5/10 has a wide error range.
- **`v4` was not tested at the training base.** Yan did not run these experiments there. Yan expects the results at the training base to be the same as after the base move (position 10/10, yaw 5/10). This is an expectation, not a measurement.
- Reading of "0.01 and 0.02 in x and y": x 0.01 m and y 0.02 m. This is my interpretation, the same numbers as the `v9` training range. Please confirm. Whether the range is +- (uniform) is also assumed.
- `v4/note.md` (your original note in the run folder, not changed) says the base move was a separate test with 3/3 success, and that position noise was tested at 0.01, 0.02 m. The statement above, that all results are under a moved base, is the later one and is used here.
- Not recorded: how far the base was moved. Robot `tzkm0004` logs with matching names exist: 2026-09-10 21:29 `place_20260910v4_eval_deterministic_no_init`, 21:46 `place_20260910v4_random_pos_initial0.01_0.0...`, 21:55 `place_20260910v4_random_orn_in_chassis_frame...`, 2026-09-12 15:37 `Place_20260908v4_InitOrnDisturb10Degree` (these are log names only, I did not open the data). The gains in those logs are the default gains above.

Source commits (the configs changed after these runs, so reproduce from these, not from today's files):

- ptr: `59339b8` (v4, 2026-09-10) and `9146fcf` (v9, 2026-09-24). Both are the last commit before the run; **uncommitted local edits at run time are not recorded.**
- mmt_zebase, branch `yan`: `5d6d7a4b` (v4) and `169b6d20` (v9, 2026-09-12).

Verified = read from the run's own files or from git at those commits. Inferred = my reading. Not recorded = nothing in the files tells us.

## 1. Compliant (admittance) gains: verified from git and from the robot's log snapshots

Hybrid Cartesian controller, diagonal values, same for both runs:

| Parameter | Translation (x, y, z) | Rotation (rx, ry, rz) |
|---|---|---|
| wrench gain | 0.05 | 2 |
| pose gain | 16 | 16 |
| velocity gain | 16 | 16 |

- Files (identical at both commits): `mmt/zebase/config/common/zzk_api_server.json`, `mmt/zebase/config/tzkm/common/teleop.json`.
- `mmt/zebase/config/tzkm/common/ptr_behavior_action.json` (single-arm insertion block) has the same values except **rotation wrench gain = 1**. Not confirmed which block the RL actor used; assume 2 unless checked on the robot.
- This set is the "default" gains (`wrench2pose16`, cell in `src/ptr/exps/robustness/compliant_gains/reward_model/place_middle_cam/set_gains.py`). The demo-collection gains were different (rotation wrench 4, rotation pose/velocity 4/8).
- **Confirmed on the robot (read-only, 2026-11-11):** every log on `tzkm0004` is stored with a snapshot of the config files used at recording time. Its `zzk_api_server.json` shows wrench 0.05 / 2, pose 16, velocity 16 in all logs from 2026-09-08 to 2026-09-24. That includes the `v4` evaluation logs (2026-09-10 21:29 `place_20260910v4_eval_deterministic_no_init`, 21:46, 21:55) and the 2026-09-24 11:01 log, taken after the `v9` run started.
- Limit: a snapshot is the config at the start of that logging session, not a measurement of the controller. The RL training sessions themselves were not logged on the robot.

## 2. Reset setup (`config/place_config.py`, same for both runs unless noted)

| Setting | Value |
|---|---|
| reset mode | `auto` |
| phase 1 | `human`, lift 0.08 m at 0.0625 m/s, max 10 s |
| wait after an episode reset | 9 s (30 s when calibrating) |
| calibrate every episode | False |
| control rate / episode length | 5 Hz / `max_traj_length` 100 steps (20 s) |
| reset task module | `ptr_onlinerl_reset_behavior_action.json` exists only from mmt_zebase `169b6d20` (2026-09-12). **v4 had no separate reset gains; v9 did** (pose 16, velocity 16, wrench 0.05 / 1 for insertion) |
| success reward | StatefulGRU `data/place/runs/stateful_gru_wrench_enc_20260910_112245/model_final.pt`, dense, threshold 0.8, 5 steps, grace 1 s |

## 3. Initial configuration

- **v4:** `random_target_bias_reset = False`, both ranges 0. The run folder has no `onlinerl_initial_config_*.csv`, which fits a fixed start.
- **v9:** `random_target_bias_reset = True`.
  - Chassis-frame position bias, uniform per axis: x +-0.010 m, y +-0.020 m, z 0.
  - Tip-local orientation bias: yaw +-8 deg, roll and pitch 0.
  - Logged over 263 episodes (`onlinerl_initial_config_actor_place_*.csv`): jig-frame x -21.1 to 21.9 mm, y 0.0 to 26.5 mm (mean 15.7), yaw -10.5 to 4.3 deg (mean -3.5).
  - Inferred: the jig frame is rotated about -90 deg from the chassis, so jig x is chassis y (+-20 mm) and jig y is chassis x (+-10 mm) around a nominal offset of about 16 mm. Not checked against the code.

## 4. Action space

- Speed limits come from `config/robot_config.py`: raw 0.125 m/s and 0.2 rad/s, times `TELEOP_MAX_VELOCITY_FRACTION = 0.2`.
  - `MAX_SPEED = 0.025 m/s` per axis, `MAX_ANGULAR_SPEED = 0.04 rad/s`.
  - The policy output in [-1, 1] is multiplied by these scales.
- **3D (v4):** policy `[vx, vy, wz]`. z is fixed at `fixed_downward_speed = -0.01 m/s`.
- **4D (v9):** policy `[vx, vy, vz, wz]`. The fresh actor's z output is biased with `z_bias_init = -0.4236` (about -0.01 m/s at the start, a soft push to go down).
- Roll and pitch are not learned in 3D or 4D. The env holds the tilt with `orientation_hold_gain = 2.0 1/s`, limited to `max_orientation_hold_rate = 0.04 rad/s`.
- Safety limits: |F| 30 N, |T| 15 N·m (also the display ranges).

## 5. State space

- State = 5 ticks of `[twist (6), wrench (40 x 6 = 240)]` (1230 values) + the current pose (unwindowed).
  - Pose block size: 4 in 3D (state size 1234), 5 in 4D (state size 1235).
- Position safety box: +-0.05 m around the target (`STATE_RANGE`). Orientation range: +-0.15 pi (`ORIENTATION_RANGE`).
- **TCN state encoder: frozen in both runs** (`encoder_frozen: true`), warm-started from `data/place/runs/contact_state_tcn_20260831_170901`.

## 6. Training hyperparameters (identical in both run metadata)

critic ensemble 10, subsample 2; discount 0.97; batch 256; `cta_ratio` 20; steps per update 50; training starts at 3000 steps; random steps 1500; temperature init 1.0; target entropy default (null).

## 7. v9 only: the jump-start guide

- Guide = `bang_bang_attractor_action` with `PlaceResidualConfig`: xy 0.005 m/s, z 0.01 m/s, yaw 0.016 rad/s. Direction is `-sign` of the offset to the jig origin, at constant speed.
- Probability of the guide acting at actor step `n`: `p(n) = max(0, p0 * (1 - n / decay_steps))` (cumulative steps, not per episode).
- Script defaults: `--jsrl_p0 0.9`, `--jsrl_decay_steps 5000`. **The values used in the run were not saved in the metadata**, so these are assumed.
- Stops early at success rate 0.95 over a 30-episode window with patience 30 (`target_success_rate`, `best_checkpoint_window`, `stop_patience_episodes` in the metadata).
- The metadata says `"residual": true`. That flag is written for any env wrapper (`mmt_online_rl.py:1292`), so it does not mean residual RL.
- The final policy does not need the guide. Evaluate it with `mmt_online_rl_eval.py`.

## 8. What was not recorded

- The exact command lines (extra flags after `--`).
- Local uncommitted edits at run time.
- The robot's real gains and the reset-controller state during v4.
- The success rates over time: use the `*_actor_combined.png` and `*_learner_combined.png` plots and the CSVs in each run folder.
