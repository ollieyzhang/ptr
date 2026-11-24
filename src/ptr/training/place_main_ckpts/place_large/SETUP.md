# place_large: setup of `place_large_jumpstart_20261010v2.1`

Exact copy of `src/ptr/training/outputs/place_large_jumpstart_20261010v2.1/` (original still there).
Same pipeline as `place_small_jumpstart_20260924v9` (Jump-Start RL, 4D action, frozen TCN encoder, no vision), for the large object with a **fixed initial configuration**.
Shared parts are in `../place_small/SETUP.md` (sections 1, 4, 5, 6, 7). This file lists what is specific to this run.
Robot: `tzkm0004`, right arm, seed 42. Last checkpoint in the folder: `checkpoint_102125`, plus `best_checkpoint`.

**This folder holds two training sessions.** `v2` (2026-10-09; sessions `174307` with 1 logged episode and `174827` with 97) and `v2.1` (2026-10-10; session `152551`, 245 episodes). The `v2.1` session has `random_steps = 0`, so it resumed from the `v2` state (inferred from the metadata, not checked in the logs). Plots for both are in the folder.

Source commits: ptr `742a410` (2026-10-09 16:00, last commit before the `v2` run) and mmt_zebase `709c3804` (2026-10-07). No later commit changed the gain files before 2026-10-20. **Uncommitted local edits at run time are not recorded.**

## 1. Compliant gains: same as place_small (Yan, git, and the robot's log snapshots)

Wrench 0.05 (translation) / 2 (rotation), pose 16, velocity 16 (`zzk_api_server.json`, `tzkm/common/teleop.json`); reset gains pose 16, velocity 16, wrench 0.05 / 1.
- Git: no gain-file change between 2026-09-16 and 2026-10-20.
- Robot (read-only, 2026-11-11): the config snapshots of the `tzkm0004` logs from 2026-10-09 17:55 to 18:47 and from 2026-10-10 13:37 to 18:04 all show these default values. The 10-10 logs include the evaluations `last_checkpoint_without_mobile_base_moved`, `best_checkpoint_without_mobile_based_moved`, `latest_model_with_mobile_based_moved1` and `..._moved2`.
- Limit: a snapshot is the config at the start of that logging session. The training sessions themselves were not logged on the robot.

## 2. Initial configuration: fixed (matches Yan's description)

- Committed config at `742a410`: `random_target_bias_reset = False`. The ranges in the file, xyz (0.01, 0.02, 0.0) m and yaw 8 deg, are not used.
- Logged spread (`v2.1` session, 245 episodes): jig x 31.4 to 48.5 mm (sd 1.6), y -3.9 to 6.5 mm (sd 2.8), yaw -0.8 to 1.8 deg (sd 0.4). This is the repeatability of the reset, not injected noise.
- The first `v2` session (97 episodes) was wider: jig x 20.9 to 46.3 mm (sd 4.7), y 1.9 to 28.3 mm (sd 4.1). The cause is not known.

## 3. Reset setup

| Setting | Value |
|---|---|
| approach / final base frame | `large_insertion_approach` / `large_insertion_init` |
| object, posture | `large_metal_object`, `ptr_top_down_right_only` |
| demonstration | `demonstration-right_arm-large_metal_object-20261007T205949.json` |
| jig target (chassis frame, x y z rx ry rz) | 0.586726, -0.179587, 0.927300, 3.138293, -0.104905, -1.508184 |
| reset | `auto`, human phase 1 (lift 0.08 m at 0.0625 m/s, max 10 s), **wait 12 s (45 s with calibration)**, calibrate every episode False |
| control rate / episode length | 5 Hz / 100 steps (same env code as place_small, not re-checked for this commit) |

## 4. Action and state space (differences only)

- Action: 4D `[vx, vy, vz, wz]`, speed limits 0.025 m/s and 0.04 rad/s, z bias -0.4236.
- State: 5 ticks of twist and 40 x 6 wrench, plus the pose block (assumed 1235 as place_small 4D; not re-checked).
- State safety box: symmetric +-0.05 m on x, y and z (commit `742a410` widened it from an earlier box). Orientation range: the default 0.15 pi, not confirmed in the config.
- TCN encoder: **frozen**, warm start `data/place_large/runs/contact_state_tcn_20261009_150701` (window 5, trained on `data/place_large/episodes/2026-10-07/dataset`). The committed config agrees with the run metadata.
- Hyperparameters and early stop: same as place_small. The `v2.1` session used 0 random steps.
- Guide: `bang_bang_attractor_action`, xy 0.005, z 0.01 m/s, yaw 0.016 rad/s. Jump-start `p0` and decay were not saved (script defaults 0.9 and 5000).

## 5. Reward model

Dense, threshold 0.8 for 5 steps, grace 1 s, |F| display 30 N, **|T| display 6 N·m** (place_small and place_middle use 15).
GRU: `data/place_large/runs/stateful_gru_wrench_enc_20261007_224023/model_final.pt` (committed config; the directory exists).

## 6. Expected results (told by Yan on 2026-11-11, not computed from the logs)

| Stage | Result |
|---|---|
| Evaluation, with the training mobile base | **around 6/10** |
| Evaluation, after a mobile base change | **0/10** |
| Policy training success rate | not provided yet |

- Both evaluations use the fixed start of section 2. No random-start test was reported.
- Each evaluation is 10 trials (assumed from "x/10"), so these are small samples. "Around 6/10" is not an exact count.
- The result after the base change is a complete failure (0/10), which is a clear robustness gap for this model.
- Robot `tzkm0004` logs with matching names exist from 2026-10-10: 17:35 `last_checkpoint_without_mobile_base_moved`, 17:42 `best_checkpoint_without_mobile_based_moved`, 17:50 `latest_model_with_mobile_based_moved1`, 18:04 `latest_reward_model_mobile_based_moved2`. These are log names only. I did not open the data, and I did not check which log belongs to which count.
- The `without` logs suggest that both the last and the best checkpoint were tried at the training base. Which one the "around 6/10" belongs to is not recorded.
- Not recorded: the exact counts, how far the base was moved, and the training success rate.

## 7. Not recorded

Exact command lines, the jump-start `p0` / decay values, local uncommitted edits, and the robot's real gains.
