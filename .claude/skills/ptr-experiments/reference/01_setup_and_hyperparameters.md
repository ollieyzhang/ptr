# 01. Set-up and hyper-parameters

## Task and robots
- Insert three metal objects (small, medium, large) into jig holes. Large and medium have two holes, A and B.
  Millimetre accuracy needed `[Yan]`. Hole clearance (mm) and object masses: not recorded.
- Dual-arm mobile manipulator, mmt_zebase stack. The **right arm** does the task, magnetic gripper. `[repo]`
- **tzkm0004**: RL policy training, no wrist cameras. **tzkmc0003**: same plus cameras (head, left wrist, right wrist);
  the left arm is parked as the camera mount. All vision reward-model work used tzkmc0003. The `_cam` tasks train on
  tzkmc0003 only; place_small can train on either robot.

| Signal | Rate / size |
|---|---|
| Policy / control step | 5 Hz. Episode 100 steps (20 s); place_middle run used 150 steps (30 s) |
| Wrist F/T | 200 Hz, 40 samples per tick, window 40 x 6 |
| Policy state | 5 ticks of [twist (6) + wrench (40 x 6)] = 1230 values, plus the current pose block (4 values in 3D action mode, 5 in 4D) |
| Camera rate | not recorded |

## Action space
- 3D `[vx, vy, wz]` (place_small v4; z fixed at -0.01 m/s) or 4D `[vx, vy, vz, wz]` (v9 and later; fresh actor z bias -0.4236, about -0.01 m/s).
- Speed limits: raw 0.125 m/s and 0.2 rad/s times `TELEOP_MAX_VELOCITY_FRACTION = 0.2` gives **0.025 m/s** and **0.04 rad/s**.
- Roll and pitch are held by the environment: `orientation_hold_gain = 2.0 1/s`, limit 0.04 rad/s.
- Safety display limits: |F| 30 N, |T| 15 N m (place_large run: |T| 6 N m).

## Safety layers
1. **State range:** the policy must stay in a box of +-0.05 m around the target (x, y, z) and +-0.15 pi in orientation.
2. **Force limit:** |F| over 30 N (|T| 15 N m) stops the policy; a teleoperator takes over and resets. The exact
   threshold used in the three runs is not confirmed.

## Controller (admittance on position/velocity servos, never torque)
`a_desired = a_ref + K_wrench (F_meas - F_target) - K_pose (x - x_ref) - K_vel (v - v_ref)`, diagonal per axis, right arm.

| Set | Used for | wrench (trans / rot) | pose (trans / rot) | velocity (trans / rot) |
|---|---|---|---|---|
| default ("wrench2pose16") | place_small v4/v9, place_large v2.1 | 0.05 / 2 | 16 / 16 | 16 / 16 |
| demo gains | place_middle v6.1 (from 2026-10-16), reward-model data | 0.05 / 4 | 16 / 4 | 16 / 8 |

- Single-arm insertion block `ptr_behavior_action.json` has rotation wrench 1; which block the RL actor used is not confirmed.
- Reset gains (v9 and later): pose 16, velocity 16, wrench 0.05 / 1.
- v4 had no separate reset gains; the reset task file exists from mmt_zebase `169b6d20` (2026-09-12).
- The gains are part of the experiment. Check out the mmt_zebase tag that matches the ptr tag.

## Online RL algorithm (all tasks)
SAC with RLPD: every batch is half online, half demonstration. Learner on the GPU PC, actor on the robot PC.

| Parameter | Value |
|---|---|
| Critic ensemble / subsample | 10 / 2 |
| Discount | 0.97 |
| Batch | 256 (128 online + 128 demo) |
| Critic updates per learner step (`cta_ratio`) | 20 |
| Learning rates | 3e-4 for actor, critic, temperature (Adam) |
| Soft target update tau | 0.005 |
| Temperature | init 1.0, target entropy default (-dim(A)/2), entropy backup off |
| Weights sent to actor | every 50 learner steps |
| Replay buffer | 200,000 online transitions + demo buffer |
| Random warm-up / training starts | 1,500 random steps / after 3,000 transitions |
| Best checkpoint | rolling success over 30 episodes, target 0.95, stop after 30 episodes without a new best |
| Seed | 42 |
| Reward | success classifier (sparse in the learner; the env shows a dense curve), episode ends at success |
| Success rule | P >= 0.8 for 5 steps (1 s) on the RL runs; grace 1 s after reset |

## Jump-Start RL (v9, place_middle, place_large)
- Guide = `bang_bang_attractor_action`: xy 0.005 m/s, z 0.01 m/s, yaw 0.016 rad/s, direction is -sign of the offset to the jig origin. Not residual RL.
- Probability the guide acts at actor step n: `p(n) = max(0, p0 (1 - n / decay_steps))`, cumulative steps.
- Script defaults `p0 = 0.9`, `decay_steps = 5000`. **The values used were not saved**, so these are assumed.
- The metadata flag `"residual": true` is written for any wrapper and does not mean residual RL.

## Policy input
Pose + F/T + twist through a **frozen TCN contact encoder** (no vision) for the three base runs. Camera tasks add
options: F/T only; contact encoder frozen; contact encoder refined online (0.1 x critic lr); joint F/T + vision
encoder (replaces the TCN and the vision head; `policy_vision_run_dir` not needed).

## Contact-state TCN encoder
| | Window 5 (middle, large, cam tasks) | Window 20 (place_small, 2026-12-01) |
|---|---|---|
| Window | 5 ticks (1 s) | 20 ticks (4 s) |
| Blocks | 1 causal TemporalBlock, 32 ch, dilation 1 | 3 blocks, 32 ch, dilations 1, 2, 4 |
| Receptive field | 5 ticks | 29 ticks |
| Embedding | Linear 32 -> 30 | Linear 32 -> 120 |
| Training | AdamW lr 2e-3, wd 4e-4, cosine to 1e-6; 80 epochs, batch 128 windows, patience 15 | same |
| Parameters | 15,183 | 44,633 |
| Online update | frozen (middle, large, cam stage 1) or 0.1 x critic lr | 0.1 x critic lr |

The released place_small encoder (`data/contact_encoder/place_small`) is the **v9 setup**: 5 ticks, embed 30, frozen
(`contact_state_tcn_20260831_170901`).

## Reset
- Visual SLAM map, PRM planner moves the base to a named approach frame, then to the insertion start frame
  (e.g. `large_insertion_approach` then `large_insertion_init`). The exact wording "visual SLAM + PRM" is not confirmed.
- Arm goes to posture `ptr_top_down_right_only`. A demonstrated jig target defines the goal.
- Reset mode `auto`; phase 1 `human`: lift 0.08 m at 0.0625 m/s (max 10 s), then wait 9 s (middle, small), 12 s (large); 30 s or 45 s when calibrating. Calibrate every episode: False.
- Reset-task frames and demonstration files per run: see `02_online_rl_runs.md`.
- Sources of difficulty: unstable magnetic grasp; base execution error (mm not measured); object pose estimate about 2.5 cm and 5 deg yaw `[Yan]`, far above the clearance.
- Measured spread of the reset itself, large object, fixed start, 245 episodes: jig x sd 1.6 mm, y sd 2.8 mm, yaw sd 0.4 deg.

## Design claim "compliance makes the grasp behave like a fixed grasp" `[Yan]`
Supported by videos (not in the release, file names not recorded), not by a measured metric. The policy still receives F/T.
The indirect evidence is that a policy with pose + F/T + twist and a 5-tick window learned the task.
