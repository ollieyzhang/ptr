# place_middle: setup of `place_middle_jumpstart_20261016v6.1`

Exact copy of `src/ptr/training/outputs/place_middle_jumpstart_20261016v6.1/` (original still there).
Same pipeline as `place_small_jumpstart_20260924v9` (Jump-Start RL, 4D action, frozen TCN encoder, no vision), but for the middle object and with a **fixed bias** for the initial configuration (told by Yan, supported by the logs).
Shared parts are in `../place_small/SETUP.md` (sections 4, 5, 6, 7). **The gains are not shared** (section 1). This file lists what is specific to this run.
Robot: `tzkm0004`, right arm, seed 42. Last checkpoint in the folder: `checkpoint_65125`, plus `best_checkpoint`. Two actor sessions (`193657`, `193811`), 184 episodes with logged initial configurations.

Source commits: ptr `28ba6d8` (2026-10-13, last commit before the run on 2026-10-16) and mmt_zebase `19f21261` (2026-10-12). **Uncommitted local edits at run time are not recorded, and there are signs of them (sections 2, 3 and 5).**

## 1. Compliant gains: DIFFERENT from place_small and place_large (confirmed from a robot log snapshot)

| Parameter | Translation (x, y, z) | Rotation (rx, ry, rz) | place_small / place_large |
|---|---|---|---|
| wrench gain | 0.05 | **4** | 2 |
| pose gain | 16 | **4** | 16 |
| velocity gain | 16 | **8** | 16 |

- **Evidence:** the `tzkm0004` log `2026-10-16-17-39-42` (`place_middle_reward_demo_wrong_prediction`) has these values in its `zzk_api_server.json` snapshot. In the log at 15:01 on the same day (`place_middle_reward_model_demo2`) and in all earlier logs from 10-13 to 10-16, the gains are still the default (rotation 2 / 16 / 16). So the change happened on 2026-10-16 between 15:01 and 17:39, about two hours before the training sessions (started 19:36 and 19:38).
- **Same values are committed later:** mmt_zebase `4dc4c56a` (2026-10-20, "Retune rotational admittance gains") has exactly these numbers in `zzk_api_server.json`. At the commit used for this run (`19f21261`) the file still had the default values, so for this run the committed config is **not** the config that ran.
- **Correction (2026-11-11):** an earlier version of this note said `teleop.json` still had the default gains. That was wrong. The config files in the robot's 17:39 snapshot are byte-identical to mmt_zebase commit `4dc4c56a` (32 of 33 tracked files; `build.json` is generated), including `zzk_api_server.json`, `teleop.json` and `site.json`. The `teleop.json` blocks were the same in the 15:01 snapshot, so teleop had the new gains earlier than `zzk_api_server.json`. `ptr_behavior_action.json` and the reset file are unchanged (rotation wrench 1 in the insertion block).
- **Leads, not verified:** the middle config committed later in ptr `0cf5e52` (2026-10-28) has a fixed bias x -37 mm, z +20 mm (all ranges 0), a 150-step horizon, reward GRU `..._20261016_193013` and the TCN above. These look like the edits that were uncommitted on 10-16, but I did not confirm every field (for example the success threshold is 0.85 there).
- **Limit:** no robot log exists between 17:39 and the run, and the training sessions themselves were not logged. A further change in those two hours cannot be excluded. A snapshot shows the config at the start of that logging session.
- These are the "demo" gains (collection gains). They were restored for place_large_cam on 2026-11-02 (tag `ptr-place_large_cam-demo-gains`).

## 2. Initial configuration: a fixed bias (Yan: "possible"), with no random draw

- **What the logs show** (`onlinerl_initial_config_actor_place_middle_20261016_193811.csv`, 184 episodes, jig frame). The starts are tightly clustered, not spread:

  | | median | IQR (middle 50%) | for comparison: place_small `v9` (random) IQR |
  |---|---|---|---|
  | jig x | -22.4 mm | 1.5 mm | 16.1 mm |
  | jig y | 6.8 mm | 1.7 mm | 7.2 mm |
  | jig yaw | -1.9 deg | 0.1 deg | 4.5 deg |

  The place_large run (zero bias) has IQR 2.4 mm, 5.3 mm and 0.4 deg. So the middle starts are as fixed as the large ones, or tighter, and the yaw is not randomized. A few early episodes are outliers (jig x down to -33 mm and up to 38 mm; the spread is larger in the first third of the run, then settles).
- **Committed config at `28ba6d8`:** `random_target_bias_reset = True` with xyz range (0.01, 0.02, 0.02) m, centre (-0.005, 0, 0) m and yaw +-8 deg ("turn on start-pose randomization, and add an x-offset"). That would give a wide spread, so it was **not** what ran.
- **What the code can express:** `_sample_target_bias()` returns no bias when `random_target_bias_reset` is False or all ranges are 0. The centre is used only inside the random draw. So a fixed non-zero bias cannot be set by this config alone. The run must have used a local change (code or config) or a different mechanism, for example the jig / demonstration recapture on 2026-10-12. **How the fixed bias was set is not recorded.**
- **The bias value is not recorded either.** The medians above are positions in the jig frame, and they include the nominal offset of this object's jig. For example the large run, with zero bias, sits at jig x +45 mm. So do not read the medians as the bias.
- To reproduce: use the same demonstration file and jig, and confirm the bias value with the robot-side setting or Yan's notes.

## 3. Reset setup

| Setting | Value |
|---|---|
| approach / final base frame | `middle_insertion_approach` / `middle_insertion_init` |
| object, posture | `middle_metal_object`, `ptr_top_down_right_only` |
| demonstration | `demonstration-right_arm-middle_metal_object-20261012T121407.json` |
| jig target (chassis frame, x y z rx ry rz) | 0.625820, -0.307666, 0.984996, -3.137105, -0.016995, -1.596600 |
| reset | `auto`, human phase 1 (lift 0.08 m at 0.0625 m/s, max 10 s), wait 9 s (30 s with calibration), calibrate every episode False |
| control rate / episode length | 5 Hz / **150 steps (30 s)**: every failed episode in the actor CSV ends at exactly 150 steps. The committed env at `28ba6d8` says 100, so this is another local change that was not committed |

## 4. Action and state space (differences only)

- Action: 4D `[vx, vy, vz, wz]`, speed limits 0.025 m/s and 0.04 rad/s, z bias -0.4236, tilt hold as in place_small.
- State: 5 ticks of twist and 40 x 6 wrench, plus the pose block. Assumed the same size as place_small 4D (1235); not re-checked for this commit.
- State safety box: +-0.05 m cube (`position_lo/hi` -0.05/0.05 on all axes), orientation +-0.15 pi.
- TCN encoder: **frozen**, warm start `data/place_middle/runs/tcn_final_posediff2/w5/contact_state_tcn_20261016_193205` (window 5, pose-difference twist). This is from the run metadata. The committed config does not point to it, since the TCN was trained on 2026-10-16, after the commit.
- Hyperparameters and early stop: same as place_small (critic ensemble 10 / 2, discount 0.97, batch 256, `cta_ratio` 20, 1500 random steps, stop at 0.95 over 30 episodes with patience 30).
- Guide: `bang_bang_attractor_action`, xy 0.005, z 0.01 m/s, yaw 0.016 rad/s. Jump-start `p0` and decay steps were not saved (script defaults 0.9 and 5000).

## 5. Reward model

Dense, threshold 0.8 for 5 steps, grace 1 s, |F| display 30 N, |T| display 15 N·m.
The committed config points to `data/place_middle/runs/stateful_gru_wrench_enc_20261013_142526/model_final.pt`. Newer GRU runs exist from 2026-10-16 (`..._20261016_153527`, `..._20261016_193013`). **Which one this run used is not recorded.**

## 6. Expected results (told by Yan on 2026-11-11, not computed from the logs)

| Stage | Result |
|---|---|
| Policy training | converged to **around 80%** success rate |
| Evaluation, with the training mobile base | **7/10** |
| Evaluation, after a mobile base reset | **3/10** |

- "After mobile base reset" is read as: the mobile base was moved and re-positioned before evaluation, so the start differs from the training base position. Please confirm.
- Each evaluation is 10 trials, so 7/10 and 3/10 are small samples with wide error ranges. The drop from 7/10 to 3/10 is large, but the sample is small.
- Both evaluations use the fixed bias of section 2. The evaluation was not tested with random starts.
- The training number is a rough value from Yan, not computed here. The actor CSVs in the run folder can be used to check it.
- Not recorded: the evaluation dates, which checkpoint was evaluated (`best_checkpoint` or the last one), and the gains used in the evaluation.

## 7. Not recorded

Exact command lines, the jump-start `p0` / decay values, the reward GRU actually used, the real initial-configuration setting, and the exact config at the time of the run.
