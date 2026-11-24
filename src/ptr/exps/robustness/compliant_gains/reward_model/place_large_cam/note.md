# Compliant-gain robustness of the success classifiers (place_large_cam)

Robot tzkmc0003, large object, teleop at speed 0.2 (fixed). Question: do the success classifiers keep working
when the compliant-controller gains change? "Robust" = similar or better accuracy, FP, FN and lag than at the demo gains.

## Gain cells

Each cell is 2 teleop demos, hole-labelled with `label_holes.py`. All gains are per axis (x, y, z).
Translation wrench gain is 0.05 in every cell. ζ = Gv / (2 √Gp).

| cell | rot wrench | rot pose / vel | trans pose / vel | change from the demo gains |
|---|---|---|---|---|
| `demo` (reference) | 4 | 4 / 8 | 16 / 16 | none (old set `evaluation_teleop_training2`, episodes 000-001) |
| `wrench2` | 2 | 4 / 8 | 16 / 16 | stiffer rotation wrench gain |
| `pose16` | 4 | 16 / 16 | 16 / 16 | stiffer rotation pose and velocity gain |
| `wrench2pose16` | 2 | 16 / 16 | 16 / 16 | both stiffer (the robot's default gains) |
| `trans4_8` | 4 | 4 / 8 | **4 / 8** | softer translation pose gain, ζ = 2 |
| `trans4_16` | 4 | 4 / 8 | **4 / 16** | softer pose gain, more damping, ζ = 4 |
| `trans16_32` | 4 | 4 / 8 | **16 / 32** | demo pose gain, more damping, ζ = 4 |

Demo folders: `comparison_orientation_gains_<cell>/demos/` (the `trans4_8` episodes are numbered 002-003).

## Models (retrained on training2 + training2.1)

Training data: `data/place_large_cam/episodes/training3` (hard links to `training2`, 11 episodes, and `training2.1`,
3 new episodes with B inserted first and held). No relative pose, same recipe and seed 42 as the first runs.
Runs: `data/place_large_cam/runs_training2.1_nopose` and `runs_training2.1_camsplit`.

| model | inputs | outputs |
|---|---|---|
| F/T, whole task | twist + F/T | one |
| F/T, per hole | twist + F/T | one per hole |
| Vision, split | A: left wrist, B: head | one per hole (two models) |
| Vision + F/T, 3 cameras | head + both wrists + F/T | one per hole (one model) |

Whole task = mean of the hole outputs, counted as success when P >= 0.85. FP / FN are frame counts.
Lag = frames (5 Hz) from the label onset to the detection. Verdict margins are placeholders (5 points accuracy,
3 per 100 frames FP / FN, 2 frames lag); the choice is open.

## Results, whole task (accuracy, FP frames, FN frames, lag in frames)

| Model | demo | wrench2 | pose16 | wrench2pose16 | trans4_8 | trans4_16 | trans16_32 |
|---|---|---|---|---|---|---|---|
| F/T, per hole | 85.2%, 22, 43, 6.0 | 92.4%, 0, 29, 10.5 | 94.1%, 12, 8, 4.0 | 85.1%, 8, 58, 17.0 | 91.3%, 5, 26, 10.5 | 90.8%, 4, 23, 3.0 | 96.8%, 3, 7, 2.5 |
| F/T, whole task | 84.1%, 33, 37, 4.0 | 92.1%, 3, 27, 7.0 | 89.4%, 27, 9, 4.5 | 94.1%, 3, 23, 9.0 | 89.9%, 10, 26, 13.0 | 83.0%, 1, 49, 9.5 | 93.2%, 14, 7, 3.5 |
| Vision, split | 97.9%, 0, 9, 4.0 | 95.8%, 0, 16, 7.5 | 96.8%, 0, 11, 2.5 | 94.8%, 0, 23, 9.5 | 97.5%, 6, 3, 1.5 | 94.2%, 9, 8, 0.0 | 97.4%, 4, 4, 2.0 |
| Vision + F/T, 3 cameras | 98.2%, 2, 6, 2.0 | 97.6%, 4, 5, 1.0 | 97.9%, 1, 6, 0.5 | 98.0%, 0, 9, 2.5 | 92.4%, 6, 21, 9.0 | 96.6%, 3, 7, 1.5 | 94.2%, 17, 1, 0.5 |

Full tables (per hole, per episode, verdicts, raw-signal check): `comparison_training2.1_models/`.

Reading:
- The vision-based models stay at 92-98% in every cell. F/T alone is lower (83-97%), with more FN and a later lag.
- Before retraining (training2 only), Vision + F/T 3-camera fell to 79.0% (`trans4_8`) and 81.3% (`trans4_16`), with 67 and
  54 FN frames, and split vision had 31 FP frames at `wrench2pose16` and 37 at `trans16_32` (hole B, head camera).
  After retraining with the B-first episodes both problems are much smaller (table above).
  Tables of the first models: `comparison_orientation_gains_trans16_32/`.

## Fused (3 cameras) against split (per hole), Vision + F/T

Split = hole A from left wrist + F/T, hole B from head + F/T, two separate models (`runs_training2.1_camsplit/ft_hole*`).
Tables and figure: `comparison_fused_vs_split/` (`tables_by_cell.md`, `verdict.md`, `why_split.md`, `images/why_split_hole_B.png`).

Whole task over the 6 non-reference cells:

| | 3 cameras (one model) | split (two models) |
|---|---|---|
| mean accuracy | 96.1% | 95.0% |
| lowest accuracy | 92.4% (`trans4_8`) | 91.9% (`wrench2pose16`) |
| FP frames, total | 31 | **4** |
| FN frames, total | **49** | 107 |
| mean lag | **2.5** frames | 6.6 frames |
| cells "robust" by the verdict rule | **4 of 6** | 3 of 6 |

How the split model differs: it almost removes FP (0 in five cells, 4 at `trans4_8`) and pays with more FN and a later lag.
The 3-camera model has more FP (up to 17 at `trans16_32`) but is faster and misses less.

Why (error rate of each hole output by label state, 7 cells pooled, `why_split.md`):
- Where the holes differ in the label (A out B in, or A in B out), the 3-camera model is not more "tied" than the split one
  (22% against 28% of the frames get the same output for both holes), and it gets both holes right more often (77% against 72%).
  So after retraining there is no sign that the 3-camera model copies hole A into hole B.
- The split model is better where hole B is out: 0.0% hole B error when A is in and B is out (3 cameras: 6.5%), and 0.5% against 0.7% when both are out.
- The 3-camera model is better when both holes are in (hole A error 4.0% against 10.0%; hole B 5.5% against 13.6%).
  A likely reason is that it sees both holes and the F/T together, so it has more evidence (not tested).
- Both models make the most errors on hole A when A is in and B is out (25-42%) and on hole B when A is out and B in (14-19%).

Conclusion for now: the data supports the split models for fewer false successes, not for accuracy or lag.
It does not yet show that the split design is the cause of robustness. The first 3-camera failures (79-81%) went away
after adding B-first episodes, which points to training-data coverage. A fair test of the design needs the split
Vision + F/T pair trained on `training2` only (same data as the first 3-camera model); this is not done.

## Caveats

- One training run per model (seed 42), 2 episodes per cell; differences of a few points are within noise.
- The 3 new training episodes were recorded the same day as the test cells (after `trans16_32`), so the test cells are
  closer to the training data than the first models' test.
- Hole labels of `wrench2` hole A were not re-checked. The `trans4_8` and `trans16_32` labels were not checked by eye;
  the `trans16_32` hole B head-camera frames were looked at once (episode 000) and the labels looked right.
- Hole B head crop (`rgb`, 448,520,1280,900) shows both markers, so the hole B vision model can see hole A.
- The F/T whole-task counts at `pose16` (89.4%, 27, 9, 4.5) are the same for the first and the retrained model. I checked: the scores differ, so this is a coincidence at the 0.85 threshold.

## Scripts

- `score_orientation_gains.py`: scores the cells (`--runs-set training2.1`, `--with-split-ft`, `--cell-episodes`).
- `plot_orientation_fig2.py`: per-episode figures against the hole labels (uses the first runs unless edited).
- `analyze_fused_vs_split.py`: the state-error tables and figure above.
