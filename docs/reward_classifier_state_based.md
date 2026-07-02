# State-Based Reward Classifier (Motion + F/T)

*Pipeline 1 of the [reward-classifier tutorials](reward_classifier_main.md).*

Train a small sequence classifier that predicts **`p(success at time t)`** from the
robot's proprioception (commanded/measured TCP twist + TCP pose) and its **200 Hz
force–torque (wrench)** stream. No cameras — so it is immune to visual occlusion and
runs online at control rate on CPU. This is our first step toward a reward/termination
signal for HITL online RL.

> **Good news:** a working codebase already exists —
> [`libs/insertion_detection/`](../libs/insertion_detection/), built by the team for
> peg-in-hole insertion detection. This tutorial explains what it does, what has
> already been established (which backbone wins, what features matter), how to train
> and evaluate it, and how we will adapt it to our car-part assembly task.

---

## 1. Problem framing

- **Task phase:** a force-controlled search + insertion motion near the target.
- **Signal:** predict, at every control step, whether the part is currently inserted.
- **Constraints that drive the design:**
  - **Occlusion** — gripper/part hide the target, so RGB is unreliable → use F/T + motion.
  - **Small data** — 10–20 demonstrations to start → cross-validate carefully, prefer
    compact models, use physics-informed features and augmentation.
  - **Class imbalance** — "success" frames are a minority of each episode → weight the
    loss, monitor PR-AUC not accuracy.
  - **Online, causal** — the same model must run in real time; no peeking at the future.

The label is **per timestep** (`success[t] ∈ {0,1}`), so training is per-frame binary
classification over sequences, and evaluation is both **frame-level** (ROC-AUC, PR-AUC,
F1) and **event-level** (did we detect the insertion, and how late / with how many
false positives).

---

## 2. Data format

Episodes are `.npz` files, all arrays time-synchronized at the **5 Hz control rate**,
with the wrench captured at **200 Hz** (40 sub-samples per control step). See
[`data/dataset.py`](../libs/insertion_detection/data/dataset.py) (`load_episode`,
`EpisodeData`).

| Array | Shape | Description |
|---|---|---|
| `arm_action` | `(T, 6)` | Commanded TCP twist `[vx, vy, vz, wx, wy, wz]` (chassis frame) |
| `arm_action_without_compliance` | `(T, 6)` | Measured TCP twist after compliance |
| `chassis_T_tcp` | `(T, 6)` | TCP pose `[x, y, z, roll, pitch, yaw]` |
| `wrench_at_TCP` | `(T, 40, 6)` | Force–torque at 200 Hz `[fx, fy, fz, tx, ty, tz]` |
| `timestamp` | `(T,)` | Timestamps (nanoseconds) |
| `success` | `(T,)` | Boolean per-step success label |
| `rgb` | `(T, H, W, 3)` | Images — **not used** here; can be dummy/stripped |
| `arm_action_tcp`, `arm_action_without_compliance_tcp` | `(T, 6)` | *Optional* TCP-frame twists (same frame as wrench) |

A bundled example (`data/episodes/example_episode.npz`, RGB stripped, ~0.1 MB) ships
with the repo so the pipeline can be run end-to-end without recording anything.

**Feature vector per step** is assembled by
[`WindowedDataset`](../libs/insertion_detection/data/dataset.py) /
`DataModule.get_episode_sequences`: concatenate the enabled signals
(`use_arm_action`, `use_arm_action_wo_compliance`, `use_pose`, `use_wrench`), flatten
the wrench to `40×6 = 240` dims (or encode it — see §3), then optionally append
**derived physics features** (§4).

---

## 3. Models (backbones)

All four live in [`models/`](../libs/insertion_detection/models/) and are selected via
`model.type` in the config. All are **causal / unidirectional** so offline == online.

| `model.type` | What it is | Temporal handling |
|---|---|---|
| `mlp` | Flat MLP baseline ([mlp.py](../libs/insertion_detection/models/mlp.py)) | Flattens the whole window into one vector |
| `tcn` | Temporal Conv Net, dilated **causal** convs ([tcn.py](../libs/insertion_detection/models/tcn.py)) | Large receptive field via dilation |
| `gru` | Windowed GRU ([gru.py](../libs/insertion_detection/models/gru.py) `GRUClassifier`) | RNN over a fixed window; resets each window |
| **`stateful_gru`** | **Episode-level GRU** ([gru.py](../libs/insertion_detection/models/gru.py) `StatefulGRU`) | Carries hidden state across the **whole episode** |

**StatefulGRU is the main model.** It is how an RNN is meant to be used: it sees the
entire history, not just the last *W* steps.
- **Training:** full-episode forward → per-timestep loss → full BPTT (batch = 1 episode).
- **Inference:** single-step `step(x_t, h)` with a persistent hidden state → **O(1) per
  step**, ideal for streaming. See `StreamingPredictor` in
  [`infer.py`](../libs/insertion_detection/infer.py) (it auto-detects StatefulGRU and
  skips the sliding-window buffer entirely).

### Wrench Encoder (shared add-on)

[`wrench_encoder.py`](../libs/insertion_detection/models/wrench_encoder.py) replaces the
raw 240-dim flattened wrench with a small **1-D CNN over the `(40, 6)` sub-window** that
**mixes all six F/T axes at every layer** (`groups=1`). Contact geometry couples axes
(e.g. lateral misalignment → simultaneous `fx` and `τy`), so cross-axis temporal
patterns are informative. It outputs a compact per-step embedding (≈16–48 dims). **It
improves every backbone** and is on in all top configs (§5).

> Note: the raw-wrench filtering path (dual EMA/Butterworth, `preprocess/filters.py`) is
> **mutually exclusive** with the wrench encoder — when the encoder is on, filtering is
> disabled automatically ([train.py](../libs/insertion_detection/train.py),
> [infer.py](../libs/insertion_detection/infer.py)).

---

## 4. Derived (physics-informed) features

Optional, cheap, and reduce the learning burden on small data
([`preprocess/features.py`](../libs/insertion_detection/preprocess/features.py), enabled
under `preprocess.derived_features`):

- **Force/torque magnitudes** `|F|`, `|τ|`
- **Velocity magnitudes** `|v_cmd|`, `|v_meas|`
- **Velocity ratio** `|v_meas| / (|v_cmd| + ε)` — low when motion is constrained
- **Constraint proxy** `(|v_cmd| − |v_meas|) / (|F| + ε)` — high when force blocks motion
- **Deltas** first differences of `fz`, `vz`
- **Z-axis emphasis** duplicate `fz`, `vz` (the insertion axis)

Empirically these give only a small lift (+0.006 ROC-AUC, §5) and the very best runs
omit them — treat as a minor knob, not a necessity.

> **Note:** these are *model* features. The signals a **human** reads to set the
> `success` label during dataset prep are summarized separately in **§10 (Appendix)**.

---

## 5. What has already been established (the leaderboard)

The team ran large W&B sweeps under **18-fold Leave-One-Episode-Out (LOEO)** CV on 18
real episodes (2,517 steps). Full detail:
[`LEADERBOARD.md`](../libs/insertion_detection/LEADERBOARD.md). Headlines:

### 5.1 Which backbone wins

| Model | Trials | ROC-AUC mean | ROC-AUC best | Notes |
|---|---|---|---|---|
| **StatefulGRU** | 31 | 0.946 | **0.993** | Highest ceiling; owns ranks #1–#5; most compact (~1.6 MB median) |
| **TCN** | 27 | **0.952** | 0.974 | Highest *floor*, lowest variance → safest / most robust to HPs |
| Flat MLP | 14 | 0.929 | 0.974 | Viable lightweight baseline, but only with a wrench encoder |

**Takeaway:** **StatefulGRU** for best accuracy + smallest/O(1) deployment; **TCN** if
you want the safest bet with least tuning; **MLP** as a sanity-check baseline.

### 5.2 Feature & architecture findings

- **Wrench encoder is universally beneficial** (+0.028 GRU / +0.017 TCN / +0.015 MLP).
  Smaller is better: hidden `[5,5]` or `[16,16]`, embed dim **~30**, `pool: last` (causal).
- **Pose (absolute EE position) is the single most impactful feature** (+0.028 ROC-AUC)
  — *but it is task/fixture-specific and hurts generalization* (see §5.3).
- **Arm action (commanded twist) adds ≈ nothing** on average; measured twist + wrench
  carry the contact dynamics. **Velocity frame (TCP vs chassis) has ~zero effect.**
- **StatefulGRU:** wider + shallower wins — `hidden=128–256`, **`num_layers=1`**,
  low dropout (~0.05–0.15).
- **Windowed models (TCN/MLP):** `window≈5` steps is the sweet spot (TCN tolerates 10);
  `window=15` hurts.
- **Training HPs:** relatively **high LR (1.5e-3–3e-3)**, **low label smoothing (<0.04)**,
  grad-clip 2.0, batch 32–64 (or 1 for StatefulGRU), patience ~30.

### 5.3 Generalizable (pose-free) config — Sweep v2

Because absolute pose is fixture-specific, a second sweep pushed a **pose-free** model
(wrench + measured velocity only). Best pose-free StatefulGRU reached **ROC-AUC 0.982 ±
0.030**, closing ~70% of the gap to the pose-dependent champion and cutting variance 3×.
For a *new part / new fixture*, prefer this configuration.

### 5.4 Robustness to a new part (OOD force scale)

The pose-free champion **failed on real field data from a different part**: it keys on
*absolute force level*, and the field part contacts at ~12 N vs ~4.5 N in training, so
every contact frame looked "inserted." Fixes studied:

- **B — causal high-pass wrench** (subtract a per-step EMA baseline, `ema_alpha≈0.1`):
  removes the slow part-specific offset. **Decisive fix, no in-distribution cost**
  (0.989 ROC-AUC), online-safe. → **recommended default when moving to a new part.**
- **C — wrench-gain domain randomization** (per-episode gain `~logU[0.5,3]`): buys
  force-*scale* invariance that high-pass can't, but costs ~3 pts in-distribution. Use
  only if large per-part scale variation (>2×) is expected; pair with zero-centered
  normalization (A).

### 5.5 Training-free heuristic baseline

There is also a pure, interpretable detector
([`scripts/analyze_episode_heuristic.py`](../libs/insertion_detection/scripts/analyze_episode_heuristic.py))
— soft-window multi-axis F/T coverage with hysteresis and adaptive force references.
Pooled AUC ≈ 0.885 (below learned models) but **structurally scale/rotation invariant,
zero training cost**, and competitive on a "late detection OK, never fire early"
operating point (0.65% pre-GT false positives, 100% within-GT recall). Useful as a
sanity check and for cold-start on a brand-new part with no labels yet.

---

## 6. Training & evaluation methodology

Driven by [`train.py`](../libs/insertion_detection/train.py) +
[`utils/trainer.py`](../libs/insertion_detection/utils/trainer.py) (windowed `Trainer`
and episode-level `EpisodeTrainer`), configured by YAML in
[`configs/`](../libs/insertion_detection/configs/).

- **Cross-validation:** **LOEO** (`evaluation.cv_method: loeo`) — train on all episodes
  but one, test on the held-out episode; repeat for all N. This is the honest test of
  generalization to an *unseen* run and is the number reported everywhere.
- **No normalization leakage:** the feature scaler is **fit on training episodes only**,
  per fold, then applied to the held-out episode (`create_scaler_from_config`, saved as
  `scaler_fold{k}.pkl`).
- **Class imbalance:** `pos_weight = n_neg/n_pos` is auto-computed and fed to the BCE loss.
- **Thresholds — reported three ways** ([`utils/metrics.py`](../libs/insertion_detection/utils/metrics.py)):
  test-optimized (optimistic), **fixed 0.5** (deployment-honest), and **train-set
  threshold** (chosen on training data only — the fair one to deploy).
- **Metrics:**
  - *Frame-level:* accuracy, precision, recall, F1, **ROC-AUC, PR-AUC** (watch PR-AUC on
    imbalanced data).
  - *Event-level:* detection rate, **time-to-detect** (latency vs GT), false positives
    per episode, early/late/missed counts — with **temporal debouncing** (require N
    consecutive frames above threshold).
- **Diagnostics per fold:** inference probability plots and MP4 videos are auto-saved to
  the experiment dir for every held-out episode.

### Quick commands

```bash
cd libs/insertion_detection

# End-to-end smoke test on the bundled example (no training needed):
python infer.py \
  --checkpoint logs/stateful_gru_aypyuei1_20260311_134356/model_fold6_best.pt \
  --input data/episodes/example_episode.npz --output /tmp/example_infer.json

# Train the main model (StatefulGRU) with LOEO over your episodes:
python train.py --config configs/stateful_gru.yaml --data_dir data/episodes

# Train the safe alternative / baselines:
python train.py --config configs/tcn_main.yaml     --data_dir data/episodes
python train.py --config configs/mlp_baseline.yaml --data_dir data/episodes

# Override any config key inline (dot syntax):
python train.py --config configs/stateful_gru.yaml \
  model.stateful_gru.hidden_size=256 training.learning_rate=2e-3

# Evaluate a trained checkpoint:
python eval.py --checkpoint logs/<exp>/model_fold0_best.pt --data_dir data/episodes

# Offline inference + visualization on one episode:
python infer.py --checkpoint logs/<exp>/ --input data/episodes/episode_000.npz --visualize

# Hyperparameter sweep (W&B):
wandb sweep configs/sweep_v2.yaml && ./scripts/launch_agents.sh <sweep_id> 5
```

### Streaming (online) inference

`StreamingPredictor.update(...)` is called once per control step with the live
`arm_action`, `arm_action_wo_compliance`, `pose`, and `(40,6)` wrench; it returns a
`probability`, a thresholded `prediction`, a debounced `stable_prediction`, and latency.
EMA smoothing (`smoothing_alpha`) and debouncing (`debounce_frames`) reduce flicker. For
StatefulGRU it maintains the GRU hidden state internally — **remember to call `reset()`
at the start of each new episode/rollout**. See §"API Usage" in the
[README](../libs/insertion_detection/README.md).

---

## 7. Experiment design for our car-part assembly task

Goal: produce a deployable success classifier for **our** target part that is good
enough to serve as an online-RL reward. Plan:

### 7.1 Data collection

1. **Record demos of the search+insertion phase** on the real setup, logging the arrays
   in §2 (5 Hz control, 200 Hz wrench). Aim for **≥15–20 episodes** to start (the
   existing results are on 18). Include **both successful and failed/aborted attempts**
   so the classifier sees near-miss contact that is *not* success.
2. **Vary nuisance conditions** across episodes so LOEO reflects real generalization:
   part instance, grasp yaw, approach offset, insertion location within the fixture,
   contact force scale. This directly exercises the robustness axes from §5.4.
3. **Label per-timestep success** with the interactive tool
   [`scripts/label_episodes.py`](../libs/insertion_detection/scripts/label_episodes.py)
   (drag to select a region, `s`/`f` to mark success/failure). Use RGB overlay videos
   ([`generate_episode_videos.py`](../libs/insertion_detection/scripts/generate_episode_videos.py))
   to label accurately even though RGB is not a model input. Agree on a **labeling
   convention** (what exactly counts as "inserted", how the onset frame is defined) —
   label noise at the success onset directly caps achievable event-latency metrics.
4. **Clean & trim:** despike the F/T with
   [`clean_wrench.py`](../libs/insertion_detection/scripts/clean_wrench.py) and drop the
   pickup/free-space prefix with
   [`trim_episode.py`](../libs/insertion_detection/scripts/trim_episode.py) so the model
   focuses on the contact phase.
5. *(Optional)* Augment: 180° z-flip
   ([`rotate_episode_z180.py`](../libs/insertion_detection/rotate_episode_z180.py)) or
   the built-in train-time SE(3)/wrench-gain/tool-z-rotation augmentation.

### 7.2 Model & config to start from

- **Default:** the **pose-free StatefulGRU** (Sweep v2 recommendation, §5.3) — it
  generalizes across fixtures and is the most deployment-friendly. Start from the
  bundled `aypyuei1` config: `hidden=256, layers=1, dropout≈0.1–0.27`, wrench encoder
  on (`[16,16]→30, k=5, last`), `use_pose=false`, `use_arm_action=false`, wrench +
  measured velocity only, LR ~2e-3, grad-clip 2.0, patience 30.
- **Add causal high-pass wrench (fix B)** from the start if we expect a different
  contact-force scale than any training part (very likely for a new car part).
- **Baselines to run alongside:** a **TCN** (`configs/tcn_main.yaml`) for robustness and
  the **training-free heuristic** for a zero-cost reference.

### 7.3 Ablations for our part

Run these under LOEO and read them off `metrics.json` / the leaderboard format:

1. **Feature ablation:** wrench-only vs +measured-velocity vs +pose vs +derived.
   (Expected: pose helps in-distribution but hurts cross-part; confirm on our data.)
2. **Wrench encoder:** on/off, and embed dim {16, 30, 48}.
3. **Backbone:** StatefulGRU vs TCN vs MLP.
4. **Robustness (§5.4):** high-pass on/off, wrench-gain DR on/off; evaluate with
   [`eval_robustness.py`](../libs/insertion_detection/scripts/eval_robustness.py)
   (synthetic wrench-scale sweep + a real field-episode trace).

### 7.4 Acceptance criteria (proposed)

- **Frame-level:** ROC-AUC ≥ 0.95 and PR-AUC ≥ 0.95 under LOEO on our episodes.
- **Event-level (deployment thresholds, not test-optimized):** 100% within-GT recall,
  **near-zero pre-GT false positives**, and detection latency within ~1 s of GT onset.
- **OOD:** no saturation on a held-out part instance (the failure mode from §5.4).

The event-level / false-positive target matters most for RL: a **false positive gives
the policy reward for a non-inserted state**, which is far more damaging than a slightly
late detection. Tune the deployment threshold + debounce toward *precision* accordingly.

### 7.5 Handing the classifier to online RL

- **Reward options:** sparse — `stable_prediction` (debounced) as a terminal success
  reward; or shaped — the smoothed `p(success)` as a dense reward. Start sparse for
  robustness; shaped only if reward hacking / calibration is under control.
- **Termination:** use `stable_prediction` to auto-end successful rollouts.
- **HITL:** the human only intervenes when the classifier says "not yet inserted" after
  the expected time — dramatically reducing manual labeling/monitoring.
- **Latency:** StatefulGRU inference is O(1)/step and runs comfortably within the 5 Hz
  budget on CPU (see the latency stats logged by `run_offline_inference`).
- **Per-episode reset:** call `StreamingPredictor.reset()` at each RL episode boundary
  (clears the GRU hidden state and EMA baselines).

---

## 8. Gotchas & open questions

- **Reset the hidden state** between episodes/rollouts — the #1 streaming bug for
  StatefulGRU.
- **Preprocess parity:** the online path must apply the *exact* transforms used in
  training (high-pass EMA, per-step normalization, wrench subsample, velocity frame).
  `infer.py` reads these from the saved `config.json` — always ship the config + scaler
  with the checkpoint.
- **Small-data variance:** LOEO std is large with ~18 episodes; report mean ± std across
  folds, not a single fold, and grow the dataset when a config looks borderline.
- **Label onset noise** bounds the best achievable time-to-detect — invest in a crisp,
  agreed labeling convention.
- **Open items carried over** (from [LEADERBOARD.md](../libs/insertion_detection/LEADERBOARD.md)):
  head-to-head of the robustness variants and the heuristic on a *labeled field-test set*
  for our part; calibration of `p(success)` if we use it as a dense reward.

---

## 9. Where things live (quick map)

| Path | What |
|---|---|
| [`README.md`](../libs/insertion_detection/README.md) | Full project readme, data format, API |
| [`LEADERBOARD.md`](../libs/insertion_detection/LEADERBOARD.md) | Sweep results, robustness & heuristic studies, recommended configs |
| [`train.py`](../libs/insertion_detection/train.py) / [`eval.py`](../libs/insertion_detection/eval.py) / [`infer.py`](../libs/insertion_detection/infer.py) | Train / evaluate / (streaming) infer |
| [`models/`](../libs/insertion_detection/models/) | MLP, TCN, GRU, StatefulGRU, WrenchEncoder |
| [`data/dataset.py`](../libs/insertion_detection/data/dataset.py) | Episode loading, windowing, LOEO/K-fold `DataModule` |
| [`preprocess/`](../libs/insertion_detection/preprocess/) | Scalers, filters, wrench transforms, derived features |
| [`configs/`](../libs/insertion_detection/configs/) | `stateful_gru.yaml`, `tcn_main.yaml`, `mlp_baseline.yaml`, sweeps, `robust/` |
| [`scripts/`](../libs/insertion_detection/scripts/) | Labeling, cleaning, trimming, plotting, sweeps, robustness eval, heuristic detector |

---

## 10. Appendix — key signals for identifying success during labeling

This is the reference for **what a human reads to set the `success` label** during dataset
preparation (Stage 3, [`scripts/label_episodes.py`](../libs/insertion_detection/scripts/label_episodes.py)).
These are the **labeling oracle**, not model inputs — you paint the sustained time region
where these signals *jointly* indicate the part is seated. Each is computed per 5 Hz step
with the wrench averaged over its 40 sub-samples (`update_plots`).

### The four signals the labeler looks at

| # | Signal | Definition | What "success" looks like |
|---|---|---|---|
| 1 | **Force at TCP** | `Fx, Fy, Fz`, and `\|F\| = ‖(Fx,Fy,Fz)‖₂` (per-step mean). `Fz` = insertion axis. | a clear **seating transient then a drop/plateau** — force stops climbing and settles |
| 2 | **Insertion-axis velocity** | commanded vs measured `Vz` (+ measured speed `\|Vmeas\|`), TCP frame | **measured `Vz → ~0`** even though motion is still commanded |
| 3 | **Velocity ratio** | `r = \|Vmeas\| / (\|Vcmd\| + 1e-6)` | **`r` drops low (→0)** = *constrained*: commanding motion but the part can't move ⇒ seated (reference lines at 0.5 and 1.0) |
| 4 | **TCP Z position** | `z` from `chassis_T_tcp` | **z settles** at a stable insertion depth (stops changing) |

### Success signature (mark the region where these co-occur)

1. `Fz` / `|F|` show the contact/seating transient, then **settle** (not still rising);
2. measured `Vz` **collapses** while commanded persists → **`r` low** (constrained);
3. TCP `z` **stops changing** (stable depth).

No single channel is sufficient — success is the **joint** pattern. The tool itself hints:
*"look for force drop + velocity constraint as insertion indicators."*

### Labeling conventions (important for our data)

- **Paint a sustained region**, not a single instant — this defines the success semantics
  the model (and later the RL reward) will reproduce.
- **Cross-check with the RGB video** ([`generate_episode_videos.py`](../libs/insertion_detection/scripts/generate_episode_videos.py))
  so the painted region matches what you *see* seat.
- **Label failed attempts all-0** so the model learns near-miss contact that is *not* success.
- **Do not use the magnetic-gripper-open instant as the success label** — it is a
  teleoperator action, mistimed vs. physical seating, and not observable online (see the
  segmentation discussion). Define success from signals 1–4 above instead.
- Controls: drag-select a time span, `s` = success, `f` = failure; regions auto-save.

---

## 11. Appendix — data pipeline detail (labeling logic, smoothing, augmentation)

Implementation-level reference for three pieces of the pipeline. §11.1 covers the
Stage-3 **labeling logic** (how the `success` ground truth is produced); §11.2–11.3 cover
Stage-4 **smoothing** and **augmentation** (how episodes become model input).

### 11.1 Stage 3 — labeling logic ([`label_episodes.py`](../libs/insertion_detection/scripts/label_episodes.py))

The ripper leaves `success = 0` for every frame, so this interactive tool is where the
ground truth is actually created (the signals you read are in §10).

**Workflow / mechanics:**
- **Load** (`load_episode`): reads the npz, pulls timestamps, and loads existing `success`
  (remembered as `original_success`) or creates a zero array; reports "X/T frames = success".
- **Display** (`update_plots`): 5 time-aligned panels — (1) Force `Fx/Fy/Fz/|F|`,
  (2) Z-velocity cmd vs measured + `|Vmeas|`, (3) velocity ratio `|Vmeas|/|Vcmd|`,
  (4) TCP Z position, (5) the current success track. Existing success regions are shaded
  green across all panels.
- **Select + mark:** a `SpanSelector` on every panel lets you drag a time span
  `[t_start, t_end]`; `_mark_region` sets `success[timestamps ∈ span] = value` and pushes
  the previous labels onto an undo stack.
- **Keys:** `s` = success (1), `f` = failure (0), `c` = clear all, `u` = undo,
  `n`/`p` = next/prev episode (auto-saves if modified), `r` = reset zoom, `q` = save+quit,
  `h` = help. On-screen buttons mirror these.
- **Save** (`save_episode`): writes `success` back as shape `(T, 1)` into the **same file**
  (`np.savez`, in place); the title shows `[MODIFIED]` until saved.

**Key details:**
- **In-place overwrite** — point it at your `_clean_contact` copies and keep backups.
- **Region-based (sustained) labeling by construction** — you paint intervals, never a
  single frame; this is the success semantics the model (and RL reward) will reproduce.
- Saved `(T, 1)`; the dataset loader squeezes to `(T,)`. Multi-episode via glob + `--start-from`.
- Uses TCP-frame velocities in the panels if present, else chassis.
- Labeling **conventions** (sustained region, cross-check RGB video, label failures all-0,
  never use gripper-open as the success instant) are in §10.

### 11.2 Stage 4 — smoothing methods

Smoothing appears in **three** places; only the first is part of feature preprocessing.

**(a) Wrench signal filtering** ([`filters.py`](../libs/insertion_detection/preprocess/filters.py)) —
applied to the 200 Hz wrench, **only when the wrench encoder is OFF** (the two are mutually
exclusive):
- **Light EMA** (low latency, preserves transients): `y_t = α·x_t + (1−α)·y_{t−1}`, `α = 0.3`.
- **Heavy Butterworth** (high SNR, smoother): 2nd-order low-pass, cutoff **5 Hz** @ 200 Hz,
  zero-phase (`scipy.signal.filtfilt`).
- **DualFilter** = `concat[light, heavy]` → doubles the wrench channels (6 → 12), giving the
  model both a fast-reflex and a steady-average view of force. Config:
  `preprocess.filtering.{light_filter, heavy_filter, use_both_as_channels}`.

**(b) Causal high-pass baseline** ([`wrench_transforms.py`](../libs/insertion_detection/preprocess/wrench_transforms.py)) —
also an EMA, but used to *subtract* the slow part (a high-pass, not a smoother):
`b_t = α·s_t + (1−α)·b_{t−1}`, `α ≈ 0.1`, output `W̃_t = W_t − b_t`. See §5.4 (fix B); the
streaming twin is `CausalWrenchHighpass`.

**(c) Decision-time probability smoothing** ([`infer.py`](../libs/insertion_detection/infer.py),
`StreamingPredictor`) — *post-model*, not preprocessing, but worth noting: the output
probability is EMA-smoothed `p̃_t = α_s·p_t + (1−α_s)·p̃_{t−1}` (`smoothing_alpha`, default
0.3), then **debounced** (a `stable_prediction` requires `debounce_frames` consecutive
frames above threshold, default 3). This is what absorbs a one-frame spike online.

### 11.3 Stage 4 — data augmentation methods

Train-time only (never on val/inference), **off by default** in the recommended config.
The first three generate extra episode copies in [`train.py`](../libs/insertion_detection/train.py)
(`train_fold_stateful`); the last is an offline script. Each enabled type appends
`num_copies` copies of every training episode (originals kept) → set grows `(1 + Σ num_copies)×`.

| Technique | Config key `data.augmentation.*` (defaults) | Per-episode param | Mechanism | Invariance |
|---|---|---|---|---|
| **Tool-z rotation** (grasp-yaw) | `tool_z_rotation` (`num_copies=4`, `max_angle_rad=2π`) | `θ ~ U[0, max_angle]` | `rotate_6d_about_z` on velocity **and** wrench, z untouched | grasp **yaw** |
| **Wrench-gain DR** | `wrench_gain` (`num_copies=4`, `log_gain_low=0.5`, `log_gain_high=2.0`, `per_axis_jitter_std=0.1`) | `g ~ logU[lo,hi]` | scale wrench by `g·exp(𝒩(0,jitter))` per axis | force **scale** (fix C, §5.4) |
| **SE(3) offset** | `se3_offset` (`num_copies=5`, `rotation_std=0.3`, `translation_std=0.05`) | random 4×4 transform | perturb reference frame for **relative-pose** features | fixture **pose** (pose features only) |
| **180° z-flip** (offline) | script [`rotate_episode_z180.py`](../libs/insertion_detection/rotate_episode_z180.py) | fixed `θ = 180°` | write a new episode with wrench + TCP twist rotated 180° about tool-z | symmetric-part second grasp |

**Equations:**
- Rotation (tool-z / z-flip): `x' = x·cosθ − y·sinθ`, `y' = x·sinθ + y·cosθ` on the xy of both
  the linear and angular halves; `z`, `rz` unchanged (`z` = insertion axis).
- Wrench gain: `g ~ logU[lo,hi]` (log-uniform ⇒ 0.5× and 2× equally likely),
  `axis_gainᵢ = g·exp(𝒩(0, jitter))`, `wrench_aug = wrench ⊙ axis_gain`.
- SE(3): translation `~𝒩(0, translation_std)` per axis, rotation `~Euler(𝒩(0, rotation_std))`,
  applied as `T₀⁻¹ ← offset⁻¹·T₀⁻¹` inside `compute_relative_pose`.

**When to use (new car part):** enable **tool-z rotation** if grasp yaw varies, and
**wrench-gain DR** if contact-force scale varies >2× (it costs ~3 pts in-distribution AUC,
so pair with zero-centered normalization, robustness A). SE(3) only matters if you keep
pose features; z-flip only for rotationally symmetric parts.
