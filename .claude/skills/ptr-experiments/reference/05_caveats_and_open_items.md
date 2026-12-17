# 05. Caveats, what was not recorded, open items

## Tables that must not be mixed
- 6.1 / 6.4 (contact clips, F/T whole-task model for medium) versus 6.5 (per-hole F/T models on whole raw episodes): same model family, different windows. Large F/T 85.2% (6.1) is not L1 89.8% (6.5); medium F/T 73.5% (6.1) is not M1 93.3% (6.5).
- Accuracy needs the always-"no success" baseline next to it: large 89.8%, medium 87.0% on the 6.5 test sets.
- Robot evaluations (x/10, told by Yan) versus training success rates versus reward-model accuracy are three different quantities.

## Not recorded
- Exact command lines (extra flags after `--`); local uncommitted edits at run time (place_small, place_middle and place_large runs); the jump-start `p0` and decay.
- Robot gains of the evaluation runs and the training sessions themselves (a robot log snapshot is the config at the start of a logging session, not a measurement).
- Evaluation dates, which checkpoint was evaluated (best or last), how far the base was moved, exact counts behind "about 9/10" and "around 6/10".
- place_middle: the fixed bias value and how it was set; which reward GRU ran.
- Camera rate, hole clearance, object masses, base execution error in mm, SLAM/PRM wording.
- Compliance (fixed-grasp) video file names and gains.
- Imitation-learning status on the real robot: not done.

## Pitfalls found
- **Twist mismatch:** the logged twist led real motion by 1-2 ticks; place_middle was fixed with pose-difference twist, small and large reward models used the old logged twist unless retrained.
- **Success lag:** about 25 ticks of steady push before success fires; EMA alpha 0.3 plus the 5-step gate.
- **Calibration gap:** place_middle_cam `evaluation_teleop` episode_002 has zero valid mobile-base calibration steps; exclude it from pose-dependent evaluation and check `mobile_base_calibration_valid` in new recordings.
- **New map = new frame:** a re-scanned map needs the annotations and demo global poses transformed by one transform D; stale calibration caches bite. The tzkm0004 map `20261117_143116_yan` uses the tzkmc0003 annotations.
- **Reward models trained on the old base position** fail at a new one for vision (new-demo check in `03`).
- **place_small on release `main` is not v9**: reset wait 45 s, random-bias ranges, pose normalization and seat calibration differ; use the tag for an exact reproduction. The camera tasks check the gains tag at start-up (`PTR_ZEBASE_GAINS_TAG`); place_small does not.

## Tags and pairs
| ptr tag | mmt_zebase tag (gains) |
|---|---|
| `place_small-v9` | `ptr-place_small-v9` |
| `place_small-no_robustness` (2026-12-01) | `ptr-place_small-gains-tzkm0004` (map `20261117_143116_yan`) |
| `place_middle_cam_ftvisionfrozen_posenorm` | `ptr-place_middle_cam-gains` (tzkm0004: `ptr-place_middle-gains-tzkm0004`) |
| `place_large_cam_posenorm` | `ptr-place_large_cam-gains` (tzkm0004: `ptr-place_large-gains-tzkm0004`; demo gains: `ptr-place_large_cam-demo-gains`) |

Older mmt_zebase tags kept in the TRI repo: `ptr-place_small-v4`, `ptr-place_large-v2.1`. Camera-task checks refuse to run on a gains-tag mismatch.
Note: the local `ptr-place_small-gains-tzkm0004` tag differed from the remote one at the time of writing (check before use).

## Planned work that was not done (as of December 2026)
1. Does vision make policy learning more efficient and robust (medium, large)? Variants: F/T only; contact encoder frozen; contact encoder refined online; image encoder frozen. Policy warm starts for the large object (F/T TCN and vision head) and the new reward models were prepared but not wired into the config at the time (later wired as `joint_warmstart` in the release configs).
2. Do we need learning at all? Compare with two hand-designed behaviours (the heuristic baseline in the `heuristic-baseline` branch: state machine and insertion spiral, figures `report/images/heuristic`).
3. Imitation learning or RL on the real robot (diffusion policy vs online RL).
4. Reward-model open tests: equal-count control (pooled 34 vs large-only 34), demo-count curve (25/50/100%), AUC or threshold sweep, check of large episode 001 labels, leave-one-object-out test of the pooled recipe, a fair fused-vs-split design test (split pair trained on training2 only).

## When the question is outside these files
Say so. Point to the code (`src/ptr/config/*.py`, `src/ptr/training/`) and to the release `README.md`, and do not invent a number.
