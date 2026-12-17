# Prerequisites: Tasks

All three tasks do the same thing: the robot already **holds** a metal part in the magnetic gripper and the policy moves it
from a start pose just above a jig to the seated (inserted) pose. The policy outputs a 4D action
`[vx, vy, vz, wz]` (tip velocity in the chassis frame; roll and pitch are held by the environment), at 5 Hz. The state is a
learned contact summary (a window of 5 ticks of twist and wrench, encoded by a small TCN) plus the gripper-tip pose in the
jig frame. A human can intervene with the SpaceMouse at any time.

| | place_small | place_middle_cam | place_large_cam |
|---|---|---|---|
| Config | `config/place_small_config.py` | `config/place_middle_cam_config.py` | `config/place_large_cam_config.py` |
| Env class | `PlaceSmallEnv` | `PlaceMiddleCamEnv` | `PlaceLargeCamEnv` |
| Held object (map annotation) | `small_metal_object` | `middle_metal_object` | `large_metal_object` |
| Camera in the reward and the policy | no | yes (fused F/T + vision, frozen) | yes (fused F/T + vision, frozen, two holes A and B) |
| Robot it was trained on | tzkm0004 | tzkmc0003 (and tzkm0004 with its tag) | tzkmc0003 (and tzkm0004 with its tag) |
| Episode length | 100 steps (20 s) | 200 steps (40 s) | 250 steps (50 s) |
| Reset posture | `ptr_top_down_right_only` | `ptr_top_down_cam_mid` | `ptr_top_down_cam_lar` |
| Per-episode reset | back off, then move to the demonstration pose plus a random bias | 2 stages: back off 8 cm, move to the demonstration pose plus bias | 4 stages: back off 15 cm, planned move to the posture, hover demonstration, descend |
| Gains check at start-up | none | `check_zebase_gains` | `check_zebase_gains` |
| Training script of the recorded run | `mmt_online_rl_jumpstart.py` (v9) | `mmt_online_rl.py` | `mmt_online_rl.py` |

Values are read from the configs on ptr `main`. The config **at your tag** is the authority.

## What to check out for each result

| Task | ptr tag | mmt_zebase tag (robot gains) | Tag message / remark |
|---|---|---|---|
| place_small | `place_small-v9` | `ptr-place_small-v9` (tzkm0004: `ptr-place_small-gains-tzkm0004`) | Jump-Start RL, 4D, random initial configuration, no vision, tzkm0004, seed 42 |
| place_middle_cam | `place_middle_cam_ftvisionfrozen_posenorm` | `ptr-place_middle_cam-gains` (tzkm0004: `ptr-place_middle-gains-tzkm0004`) | joint F/T + vision encoder, pose normalization, 200-step episodes |
| place_large_cam | `place_large_cam_posenorm` | `ptr-place_large_cam-gains` (tzkm0004: `ptr-place_large-gains-tzkm0004`) | bigger hole-B crop box, `large_box2` classifier, `joint_tcn_w5_20261124_box2` encoder |

`git show <ptr tag>` prints the exact setup text. The `place_small-v9` message also lists the model files with their sha256
and the gains (wrench 0.05 xyz / 2 rotation, pose 16, velocity 16). Its "ptr commit 9146fcf" and "mmt_zebase commit 169b6d20"
refer to the history before it was squashed; the squashed equivalents are the tags themselves.

## Jump-Start RL, in one paragraph

`mmt_online_rl_jumpstart.py` trains the same SAC/RLPD agent from scratch, but a hand-written guide policy
(`bang_bang_attractor_action`) takes over single steps with a probability that falls linearly from `--jsrl_p0` (0.9) to 0 over
`--jsrl_decay_steps` (5000) actor steps. Guide steps are logged as interventions (`route = demo`). After the decay the
checkpoint is a standalone policy, evaluated with the plain eval script. It is **not** residual RL.

## Safety limits built into the environments

Same pattern in all three:

- a state box of +-5 cm around the start pose (and about +-27 deg) in which the tip must stay, per step,
- a force/torque latch (`MAX_FORCE_N` = 30 N in all three; `MAX_TORQUE_NM` = 15 Nm in place_small and 6 Nm in the camera tasks),
- speed limits tied to the SpaceMouse teleop limits (`TELEOP_VELOCITY_FRACTION` 0.2 of the teleop maximum),
- an F/T tare gate at start-up and a manual confirmation of the teleop window settings.
