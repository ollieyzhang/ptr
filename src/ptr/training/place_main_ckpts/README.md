# place_main_ckpts

Key checkpoints and training results for the three place tasks, kept apart from the many experiment runs in `../outputs/`.
Each subfolder holds exact copies of run folders (originals stay in `../outputs/`) and a setup note so the result can be reproduced.

| Folder | Status | Contents |
|---|---|---|
| `place_small/` | filled | `place_small_20260910v4` (fixed start, 3D) and `place_small_jumpstart_20260924v9` (random start, 4D, jump-start), with expected results. Notes: `place_small/SETUP.md` |
| `place_middle/` | filled | `place_middle_jumpstart_20261016v6.1` (jump-start, 4D, fixed bias per Yan). Notes: `place_middle/SETUP.md`, with expected results (about 80% in training, 7/10 evaluated, 3/10 after a base reset) |
| `place_large/` | filled | `place_large_jumpstart_20261010v2.1` (jump-start, 4D, fixed start; also holds the `v2` session). Notes: `place_large/SETUP.md`, with expected results (around 6/10 at the training base, 0/10 after a base change) |
| `place_middle_cam/`, `place_large_cam/` | empty, waiting for camera-policy runs | candidates in `../outputs/`: `place_large_cam_ft_policy_20261027v1.1`, `place_large_cam_ftFineTune_policy_20261027v1`, `place_large_cam_ftFineTuneVision_policy_20261027v1` and `20261029v2`; none yet for middle |

For every run added here, record in its `SETUP.md`: the compliant gains, the reset setup, the initial configuration (fixed, or the random range), the action space (speed limits and mode), the state space and encoder (frozen or not), and the commit hashes of ptr and mmt_zebase.
Say which values were read from files and which are assumed.

## Evaluation results (told by Yan on 2026-11-11, 10 trials each, not computed from the logs)

| Task / run | Method, start | Training success (last 30 episodes) | Evaluation at the training base | Evaluation after the base moved |
|---|---|---|---|---|
| place_small `v4` | plain SAC, 3D, fixed start | 97% | **not tested** (Yan expects the same as after the move) | position noise 10/10, yaw noise 5/10 |
| place_middle `v6.1` | jump-start, 4D, fixed bias | 80% | 7/10 | 3/10 |
| place_large `v2` + `v2.1` | jump-start, 4D, fixed start | 33% | around 6/10 | 0/10 |
| place_small `v9` (for comparison) | jump-start, 4D, random start | 80% | about 9/10 | about 9/10 |

Details, caveats and conditions are in each task's `SETUP.md`.

## Training results from the actor CSVs (computed 2026-11-11)

`terminated` = sustained success, `truncated` = time limit (so a failure). An "intervention" step is a step with `route = demo`: a human teleop step (`v4`) or a jump-start guide step (the other runs).

| Run | Episodes / steps | Success: first / middle / last third | Last 30 / last 50 episodes | Best rolling-30 | First episode with rolling-30 >= 0.8 | Intervention steps: first / middle / last third | Episode length (steps): success / failure |
|---|---|---|---|---|---|---|---|
| place_small `v4` (fixed, 3D, plain SAC) | 192 / 13.1k | 0.31 / 0.45 / 0.97 | 0.97 / 0.98 | 1.00 | 145 | 11% / 0% / 0% | 45 / 100 |
| place_small `v9` (random start, 4D, jump-start) | 263 / 20.4k | 0.25 / 0.49 / 0.80 | 0.80 / 0.78 | 0.83 | 188 | 29% / 0% / 0% | 56 / 100 |
| place_middle `v6.1` (fixed bias, 4D, jump-start) | 165 / 19.4k | 0.27 / 0.45 / 0.71 | 0.80 / 0.72 | 0.87 | 160 | 43% / 11% / 0% | 83 / **150** |
| place_large `v2` + `v2.1` (fixed, 4D, jump-start) | 340 / 31.0k | 0.19 / 0.40 / 0.38 | 0.33 / 0.42 | 0.57 | never | 24% / 0% / 0% | 73 / 100 |

These are training episodes (stochastic policy, exploration on), so they are not the same as the evaluation numbers in each `SETUP.md`. Episode counts exclude one-episode sessions and partial episodes.
