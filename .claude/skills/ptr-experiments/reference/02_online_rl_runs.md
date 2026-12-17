# 02. Online RL runs (no vision) and their results

All runs: robot tzkm0004, right arm, seed 42, state = F/T + twist + pose, frozen TCN encoder. Evaluation numbers were
told by Yan on 2026-11-11 and are **not computed from logs**. Each evaluation is about 10 trials.

## Results at a glance

| Object | Run | Training success | Eval at training base | Eval after base move |
|---|---|---|---|---|
| Small | `place_small_20260910v4` (3D, fixed start, plain SAC) | 100% | not tested | 10/10 with x 0.01 m + y 0.02 m noise; 5/10 with yaw 10 deg |
| Small | `place_small_jumpstart_20260924v9` (4D, random start, Jump-Start) | high | about 9/10 | about 9/10 |
| Medium | `place_middle_jumpstart_20261016v6.1` | about 80% | 7/10 | 3/10 |
| Large | `place_large_jumpstart_20261010v2.1` | not provided | around 6/10 | 0/10 |

- v4 was never run at the training base; the same result there is only Yan's expectation. The 3/3 base-move success in v4's own `note.md` is an earlier statement.
- Reading "0.01 and 0.02 in x and y" as x 0.01 m, y 0.02 m uniform is an interpretation.
- The three objects are not an equal comparison: gains, horizons and start configuration differ.
- The summary storyline once said "100%, 80%, 50%": the files give 100% and about 80% as *training* success and "about 6/10" as *evaluation* for large. Different quantities.
- Failure analysis: success-classifier lag of about 25 ticks (5 s) of steady push; output smoothing alpha 0.3 delays the first 4 to 8 ticks and the 5-step gate adds 5, so about 25% of each success run cannot fire.

## place_small

| | v4 | v9 |
|---|---|---|
| Method | plain SAC/RLPD (`mmt_online_rl.py`) | Jump-Start RL (`mmt_online_rl_jumpstart.py`) |
| Action | 3D | 4D |
| Initial config | fixed, target bias OFF | random: chassis x +-0.010 m, y +-0.020 m, z 0, tip yaw +-8 deg |
| Last checkpoint in folder | `checkpoint_41807` | `checkpoint_69696` + `best_checkpoint` |
| Commits | ptr `59339b8`, mmt_zebase `5d6d7a4b` (2026-09-10) | ptr `9146fcf`, mmt_zebase `169b6d20` (2026-09-24) |
| Reward GRU | `stateful_gru_wrench_enc_20260910_112245` | same |
| TCN | frozen, warm start `contact_state_tcn_20260831_170901` | same |

- Logged v9 starts (263 episodes, jig frame): x -21.1 to 21.9 mm, y 0.0 to 26.5 mm (mean 15.7), yaw -10.5 to 4.3 deg (mean -3.5). `[inferred]` jig x is chassis y, jig y is chassis x, nominal offset about 16 mm.
- Reset: reward success threshold 0.8, 5 steps, grace 1 s; wait 9 s.
- Gains: default (wrench 0.05/2, pose 16, velocity 16) confirmed from robot log snapshots 2026-09-08 to 09-24.
- On the release `main`, place_small defaults differ from v9 (reset wait 45 s, random-bias ranges, pose normalization, seat calibration); use tag `place_small-v9` for an exact v9 reproduction. The released encoder is v9.

## place_middle `place_middle_jumpstart_20261016v6.1` (run 2026-10-16 19:36 and 19:38)
- Last checkpoint `checkpoint_65125` + `best_checkpoint`; two actor sessions, 184 episodes with logged starts.
- Commits: ptr `28ba6d8` (2026-10-13), mmt_zebase `19f21261` (2026-10-12). Uncommitted edits at run time are not recorded and there are signs of them.
- **Gains differ**: wrench 0.05 / **4**, pose 16 / **4**, velocity 16 / **8** (confirmed from the robot's 2026-10-16 17:39 log snapshot; default at 15:01). Same values committed later in mmt_zebase `4dc4c56a` (2026-10-20, "Retune rotational admittance gains").
- Initial configuration: a **fixed bias** (not randomized). Logged starts: jig x median -22.4 mm (IQR 1.5), y 6.8 mm (IQR 1.7), yaw -1.9 deg (IQR 0.1); compare v9 IQR 16.1 mm, 7.2 mm, 4.5 deg; large IQR 2.4 mm, 5.3 mm, 0.4 deg. How the fixed bias was set and its value are **not recorded** (config alone cannot express a fixed non-zero bias). Later config `0cf5e52` (2026-10-28) has bias x -37 mm, z +20 mm, 150-step horizon, GRU `..._20261016_193013` (leads, not verified).
- Horizon 150 steps (30 s): every failed episode in the actor CSV ends at exactly 150 steps (the committed env said 100).
- Reset frames `middle_insertion_approach` / `middle_insertion_init`; object `middle_metal_object`; demonstration `demonstration-right_arm-middle_metal_object-20261012T121407.json`; jig target (chassis x y z rx ry rz) 0.625820, -0.307666, 0.984996, -3.137105, -0.016995, -1.596600; wait 9 s (30 s with calibration).
- TCN frozen, warm start `data/place_middle/runs/tcn_final_posediff2/w5/contact_state_tcn_20261016_193205` (window 5, pose-difference twist).
- Reward: threshold 0.8, 5 steps, grace 1 s, |F| 30 N, |T| 15 N m. Which GRU was used (`..._20261013_142526`, `..._20261016_153527` or `..._20261016_193013`) is not recorded.
- Not recorded: evaluation dates, which checkpoint (best or last), gains used in evaluation.

## place_large `place_large_jumpstart_20261010v2.1`
- Two sessions: `v2` (2026-10-09; sessions 174307 with 1 episode, 174827 with 97) and `v2.1` (2026-10-10, session 152551, 245 episodes, `random_steps = 0`, resumed from the v2 state). Last checkpoint `checkpoint_102125` + `best_checkpoint`.
- Commits: ptr `742a410` (2026-10-09), mmt_zebase `709c3804` (2026-10-07).
- Gains: default (wrench 0.05/2, pose 16, velocity 16), no gain-file change 2026-09-16 to 10-20; robot log snapshots 2026-10-09 17:55 to 18:47 and 10-10 13:37 to 18:04 confirm.
- Initial config: **fixed** (`random_target_bias_reset = False`). Logged spread v2.1 (245 ep): jig x 31.4 to 48.5 mm (sd 1.6), y -3.9 to 6.5 mm (sd 2.8), yaw -0.8 to 1.8 deg (sd 0.4). The v2 session was wider (x 20.9 to 46.3 mm, sd 4.7; y 1.9 to 28.3 mm, sd 4.1), cause unknown.
- Reset frames `large_insertion_approach` / `large_insertion_init`; object `large_metal_object`; demonstration `demonstration-right_arm-large_metal_object-20261007T205949.json`; jig target 0.586726, -0.179587, 0.927300, 3.138293, -0.104905, -1.508184; wait 12 s (45 s with calibration).
- State box +-0.05 m (x, y, z), widened by `742a410`; orientation range default 0.15 pi (not confirmed).
- TCN frozen, warm start `data/place_large/runs/contact_state_tcn_20261009_150701` (window 5).
- Reward GRU `stateful_gru_wrench_enc_20261007_224023`; threshold 0.8, 5 steps, grace 1 s, |F| 30 N, |T| 6 N m.
- Evaluation log names on tzkm0004, 2026-10-10 (names only, data not opened): `last_checkpoint_without_mobile_base_moved`, `best_checkpoint_without_mobile_based_moved`, `latest_model_with_mobile_based_moved1`, `latest_reward_model_mobile_based_moved2`. Which log belongs to which count and the base-move distance are not recorded.

## Camera-task runs (place_middle_cam, place_large_cam)
- A place_middle_cam online-RL run of 2026-11-27 saved its learner metadata (hyper-parameters as in `01`).
- Later configs (release `main`) use: frozen joint F/T + vision encoder as policy input (`joint_warmstart`), pose normalization, gains tags `ptr-place_middle_cam-gains` and `ptr-place_large_cam-gains` (tzkm0004 variants exist: `ptr-place_middle-gains-tzkm0004`, `ptr-place_large-gains-tzkm0004`; the camera tasks are meant for tzkmc0003).
- No camera-task online-RL result table was recorded. The ResNet18 frozen-attention reward model was not yet tested live on the robot as of 2026-11-10 `[repo]`.
- tzkm0004 place_small setup of 2026-12-01 ("before the pose-error robustness changes", pairs with ptr tag `place_small-no_robustness`, mmt_zebase tag `ptr-place_small-gains-tzkm0004`, map `20261117_143116_yan`).
