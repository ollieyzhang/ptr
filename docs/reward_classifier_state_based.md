# State-Based Reward Classifier (Motion + F/T)

Train a small **causal sequence classifier** that predicts **`p(success at time t)`**
from the robot's proprioception (measured TCP twist) and its **200 Hz force–torque
(wrench)** stream. No cameras — so it is immune to visual occlusion and runs online at
control rate on CPU. This is our success/termination signal for HITL online RL on the
car-part assembly task.

The converged learning and inference code lives in
[`src/ptr/rewards/place/`](../src/ptr/rewards/place/). It is a focused port of the
place-task recipe originally developed in `libs/insertion_detection/`, but the active
pipeline no longer imports that research harness. Two bash pipelines in
[`src/ptr/utils/`](../src/ptr/utils/) drive the end-to-end workflow:

| Pipeline | Script | Covered in |
|---|---|---|
| Demo checking → download → rip → merge → preprocess → labeling | [`assembly_reward_demo_preprocessing.sh`](../src/ptr/utils/assembly_reward_demo_preprocessing.sh) | **§4** |
| Training → evaluation | [`assembly_reward_train_eval.sh`](../src/ptr/utils/assembly_reward_train_eval.sh) | **§5** |

---

## 1. Problem framing

- **Task phase:** a force-controlled search + insertion motion near the target.
- **Signal:** predict, at every control step, whether the part is currently inserted.
- **Label:** **per timestep** (`success[t] ∈ {0,1}`), painted as a *sustained region* by a
  human during dataset prep (§4). Training is therefore per-frame binary classification
  over sequences.

**Constraints that drive the design:**

- **Occlusion** — the gripper/part hide the target, so RGB is unreliable → use F/T +
  motion. (RGB is recorded, but only to *help the human label*, never as a model input.)
- **Small data** — 15–20 demonstrations to start → cross-validate carefully (LOEO, §5),
  prefer a compact model, use the wrench encoder to keep the input dimensionality low.
- **Class imbalance** — "success" frames are a minority of each episode → weight the loss,
  monitor **PR-AUC**, not accuracy.
- **Online, causal** — the same model must run in real time; **no peeking at the future**.

The automated LOEO check reports **frame-level** ROC-AUC, PR-AUC, and F1. The inference
videos support the complementary **event-level** review: did detection happen, how late,
and with how many false positives? For RL, the event-level false-positive rate matters
most: a false positive rewards the policy for a *non-inserted* state, which is far more
damaging than a slightly late detection.

---

## 2. Data format

Each **episode** is a single `.npz` with all arrays time-synchronized at the **5 Hz
control rate**, and the wrench additionally captured at **200 Hz** (40 sub-samples per
control step). Our episodes are produced by the ripper + merge steps of §4; the schema
below is exactly what those emit.

| Array | Shape | Description | Used by converged model? |
|---|---|---|---|
| `arm_action_without_compliance` | `(T, 6)` | **Measured** TCP twist `[vx,vy,vz,wx,wy,wz]` (chassis frame) | ❌ fixed recipe uses TCP frame |
| `arm_action_without_compliance_tcp` | `(T, 6)` | Measured TCP twist (TCP frame — same frame as wrench) | ✅ **yes** |
| `wrench_at_TCP` | `(T, 40, 6)` | Force–torque at 200 Hz `[fx,fy,fz,tx,ty,tz]` | ✅ **yes** (via encoder) |
| `chassis_T_tcp` | `(T, 6)` | TCP pose `[x,y,z,roll,pitch,yaw]` | ❌ pose-free (fixture-specific) |
| `arm_action`, `arm_action_tcp` | `(T, 6)` | **Commanded** twist — our ripper writes **zeros** (no `parts_action` in the logs) | ❌ |
| `timestamp` | `(T,)` | Timestamps (nanoseconds) | (bookkeeping) |
| `success` | `(T, 1)` | Per-step success label; ripper writes **1 while the operator held SPACE** (online labeling, §4), else 0; reviewed/corrected in stage 7 | target |
| `rgb` | `(T, H, W, 3)` | Images — **labeling aid only**, not a model input | ❌ |

> **Converged feature set:** **measured TCP twist + wrench (encoded)**, *pose-free*. This is
> the deployment-friendly configuration that generalizes across fixtures/parts. Note our
> ripper leaves the *commanded* twist (`arm_action`) as zeros, which is consistent with the
> converged model not using it — the contact dynamics live in the **measured** twist and
> the wrench.

The feature vector per step is assembled by
[`insertion_gru.py`](../src/ptr/rewards/place/insertion_gru.py): concatenate the measured
TCP twist with the flattened, causally high-passed `(40, 6)` wrench sub-window. The model
then replaces that raw wrench block with the learned encoder output (§3).

---

## 3. Model — StatefulGRU (+ Wrench Encoder)

We have **converged on a single model**: an **episode-level GRU** that carries its hidden
state across the whole episode, fed by measured twist plus a **1-D CNN wrench encoder**.
Both [`StatefulGRU` and `WrenchEncoder`](../src/ptr/rewards/place/insertion_gru.py) live in
the self-contained place module. The model is **causal/unidirectional**, so offline
behavior equals online behavior.

```
   at each 5 Hz control step t:

   measured TCP twist              wrench_at_TCP  (40 × 6)
   arm_action_without_compliance   200 Hz sub-window for step t
        (6,)                                 │
          │                                  ▼
          │                        ┌────────────────────────┐
          │                        │     Wrench Encoder      │  1-D CNN over the 40
          │                        │  1-D CNN, groups=1      │  samples; mixes all
          │                        │  (mixes all 6 F/T axes) │  6 axes at every layer;
          │                        │  pool = last (causal)   │  pool=last is causal
          │                        └────────────────────────┘
          │                                  │  e_t  (embed ≈ 30-dim)
          ▼                                  ▼
          └──────────────►  concat  ◄────────┘
                              │  x_t   (twist ⊕ wrench-embedding)
                              ▼
                   ┌─────────────────────┐        h_{t-1}
                   │      GRU cell        │◄───────────────┐
                   │  hidden = 256        │                │  hidden state carried
                   │  num_layers = 1      │────────────────┘  across the WHOLE episode
                   │  dropout = 0.2       │       h_t
                   └─────────────────────┘
                              │
                              ▼
                    Linear → sigmoid
                              │
                              ▼
                    p(success at time t)
```

**Why StatefulGRU.** It is how an RNN is meant to be used: it sees the *entire* history,
not just the last *W* steps.

- **Training:** full-episode forward → per-timestep BCE loss → full BPTT (batch = 1
  episode). `pos_weight = n_neg/n_pos` is auto-computed for the class imbalance.
- **Inference:** single-step `step(x_t, h)` with a persistent hidden state → **O(1) per
  step**, ideal for streaming at 5 Hz on CPU.
  [`InsertionGruPredictor`](../src/ptr/rewards/place/insertion_gru.py) owns the hidden
  state and streaming preprocessing. **Call `reset()` at each new episode/rollout** —
  the #1 streaming bug is a stale hidden state.

**Wrench Encoder.** Replaces the raw `40×6 = 240`-dim flattened wrench with a small 1-D CNN
over the `(40, 6)` sub-window that **mixes all six F/T axes at every layer** (`groups=1`).
Contact geometry couples axes (lateral misalignment → simultaneous `fx` and `τy`), so
cross-axis temporal patterns are informative. It outputs a compact per-step embedding
(30 dims). The converged encoder uses hidden channels `[16,32,16]`, embed 30, and
`pool: last` (causal).

> The raw-wrench filtering path (EMA/Butterworth) is **mutually exclusive** with the wrench
> encoder. The fixed recipe uses the encoder and keeps filtering disabled.

**Robustness knob (new part).** If the new part contacts at a different *absolute* force
scale than the training parts, add a **causal high-pass wrench** (subtract a per-step EMA
baseline, `ema_alpha ≈ 0.1`): it removes the slow part-specific offset with no
in-distribution cost and is online-safe. Recommended default when moving to a new part.

---

## 4. Dataset preprocessing & labeling

All of this is driven by one interactive script:
[`assembly_reward_demo_preprocessing.sh`](../src/ptr/utils/assembly_reward_demo_preprocessing.sh).

It runs **linearly with a gate before every stage**: each stage prints its resolved
paths/parameters, optionally lets you edit them, then asks `[Enter]=run / s=skip / q=quit`.
A normal pass is "hit Enter seven times"; any stage can be tweaked or skipped without
redoing the others. The shared keys (`ROBOT_HOST`, `DATE`, `COMMENT`, `ARM_SIDE`, …) are set
once in the preamble and every directory is derived from `DATE`.

**Data flow (per collection `DATE`):**

```
robot:~/mmt_logs/logs/log_<DATE>*logset
 └─(2) download──▶ RAW_DIR = ~/nas-1/yan/tzkm_logs/<DATE>          logsets
     └─(3) rip───▶ RIP_DIR = ~/nas-1/yan/tzkm_npzs/<DATE>          ep*_t*.npz  (per timestep)
         └─(4) merge──▶ data/episodes/<DATE>/raw/                  episode_NNN.npz
             └─(5) preprocess──▶ data/episodes/<DATE>/dataset/     *_clean_contact.npz
                 └─(6) videos──▶ data/episodes/<DATE>/videos/      labeling mp4s
                     └─(7) label ─(writes success back into dataset/*_clean_contact.npz)
```

### The seven stages

| # | Stage | Tool it drives | What it does |
|---|---|---|---|
| 1 | **Show** | [`show_log_list.sh`](../src/ptr/utils/show_log_list.sh) | SSH to the robot and list logsets matching `DATE` / `COMMENT`. Read-only preview before downloading. |
| 2 | **Download** | [`download_logs_from_robot.sh`](../src/ptr/utils/download_logs_from_robot.sh) | `rsync` the matched logsets into `RAW_DIR` (via `@mmt_system//scripts:logset_rsync`). |
| 3 | **Rip** | bazel `//mmt/zebase/rippers:insertion_detection_behavior_npz_ripper` | Convert each logset into **per-timestep** `ep<N>_t<T>.npz`, segmented into episodes. |
| 4 | **Merge** | `mmt_zebase/mmt/zebase/rippers/merge_timesteps_to_episode.py` *(external workspace)* | Stack a whole episode's per-timestep files along time → one `episode_NNN.npz` in `raw/`. |
| 5 | **Preprocess** | [`assembly_demo_npz_preprocess.py`](../src/ptr/rewards/assembly_demo_npz_preprocess.py) | Despike wrench + segment to the contact phase; drop no-force / no-motion segments → `dataset/*_clean_contact.npz`. |
| 6 | **Videos** *(optional)* | [`generate_episode_videos.py`](../src/ptr/rewards/place/generate_episode_videos.py) | Render an RGB mp4 per clip (info panel: force / Fz / velocity) to label against. |
| 7 | **Label** *(optional)* | [`label_episodes.py`](../src/ptr/rewards/place/label_episodes.py) | Interactive GUI to paint the sustained success region; writes `success` back in place. |

### Stage details & key parameters

**Stage 3 — Rip (episode segmentation happens here).** The ripper is a bazel C++ target
run from inside the `mmt_zebase` workspace. It consumes `BehaviorStatus` (200 Hz) and
`StereoDepthImageHead` (5 Hz), and:

- **Segments episodes by gripper state** of the selected arm: an episode spans the interval
  while the part is grasped (**gripper closed → open**). Gripper position is the reliable
  delineator for admittance/teleop-collected logs.
- **Trims the zero-velocity tail** of each episode automatically.
- Writes per-timestep `ep<N>_t<T>.npz` with the arrays in §2 — including a per-step
  **`success`**: `1` on the steps where the operator **held SPACE** while logging (see
  *Online labeling* below), `0` everywhere else (so with no key presses it is the all-zero
  placeholder). A merged episode always has a `(T,1)` `success` array; stage 7 edits it.
- Never trims a step labeled success, even in the still tail (the seated hold is usually
  motionless, so a velocity-only trim would otherwise delete exactly those frames).
- Key parameter **`ARM_SIDE`** (`left`/`right`, default `right`) — shown in the stage
  header; press `e` at the gate to change it, since the ripper segments on *that* arm's
  gripper.
- The script loops over every logset in `RAW_DIR` and threads `--starting_episode` (a log
  can yield several episodes) so episode numbers never collide.

**Stage 4 — Merge.** Groups all `ep<N>_t*.npz` by episode, sorts by timestep, stacks each
array along a new time axis → `episode_NNN.npz`, and zeros the timestamps to start at 0.
Output lands in `data/episodes/<DATE>/raw/` (the input side of the preprocess step).

**Stage 5 — Preprocess** ([`assembly_demo_npz_preprocess.py --preprocess`](../src/ptr/rewards/assembly_demo_npz_preprocess.py)).
Reads `raw/`, writes clips to `dataset/`. For each raw episode it despikes the wrench and
**segments/trims to the contact phase**, emitting one or more `*_seg{k}_clean_contact.npz`
clips. Key parameters:

| Param | Default | Meaning |
|---|---|---|
| `FORCE_THR` (`--force-thr`) | `3.0` N | Contact `\|F\|` threshold that defines the contact phase. |
| `VEL_THR` (`--vel-thr`) | `0.0005` m/s | Trim sustained *still* frames from each clip's ends (e.g. the resting hold-tail). `0` disables. |
| `MIN_STILL` (`--min-still`) | `25` frames | Min length of a still run before it is trimmed (~5 s @ 5 fps). |

**Stages 6–7 — Videos & labeling/review.** Videos (`FPS` default 5) are a review aid; with
online labels their border is already green exactly on the held frames. Stage 7 prints a
**yellow reminder** to review those videos first, then launches the labeling GUI
(`--x-axis frame`) over `dataset/*_clean_contact.npz`; existing labels show as shaded
regions, and it writes the `success` track back **in place** (shape `(T,1)`; the loader
squeezes to `(T,)`).

**Online labeling (optional, during logging).** In the mmt_zebase visualizer's **Logger**
window tick **keyboard_labeling** (off each time the visualizer starts; the key then works
even with the Logger window closed, but the visualizer window needs keyboard focus) and
**hold SPACE while the part is seated** — release when it is not. The Logger window shows
green `SUCCESS (held)` / red `failure (not held)` and the number of holds since logging
started. The visualizer publishes key-down/key-up (`TeleopEpisodeLabelMark.success_held`),
the logger records them, and the stage-3 ripper stamps `success=1` on the steps in between.
Time with the key up is failure by default, so a forgotten press can never create a false
success. Requires the mmt_zebase branch `yan-episode-labeling` (visualizer, logger and
ripper) built on the robot. Convention (see above): hold for a **sustained** region once
seating is visible in force/velocity, not at the gripper-open instant; the operator's
reaction delay means the onset can lag the true seating by a few frames, which is exactly
what the stage-7 review is for.

### What the human reads to set the label (the labeling oracle)

The label is **not** produced by a heuristic — a person paints the sustained time region
where the part is seated, using four co-occurring signals (RGB video is the cross-check):

| # | Signal | What "success" looks like |
|---|---|---|
| 1 | **Force at TCP** `Fx,Fy,Fz,\|F\|` (`Fz` = insertion axis) | a seating transient then **drop/plateau** — force stops climbing and settles |
| 2 | **Insertion-axis velocity** cmd vs measured `Vz` | **measured `Vz → ~0`** even though motion is still commanded |
| 3 | **Velocity ratio** `\|Vmeas\| / (\|Vcmd\| + ε)` | **ratio drops low** → *constrained*: commanding motion but the part can't move ⇒ seated |
| 4 | **TCP Z position** `z` | **z settles** at a stable insertion depth |

No single channel suffices — success is the **joint** pattern. Labeling conventions:

- **Paint a sustained region**, not a single instant — this defines the success semantics
  the model (and the RL reward) will reproduce.
- **Label failed attempts all-0**, so the model learns near-miss contact that is *not*
  success.
- **Do not** use the magnetic-gripper-open instant as the label — it is a teleoperator
  action, mistimed vs. physical seating, and not observable online. Use signals 1–4.
- Label onset noise directly caps the best achievable event-latency, so agree on a crisp
  convention up front.

### Environment overrides (all optional)

`ROBOT_USER`, `ZEBASE_ROOT`, `BAZEL`, `LOGS_ROOT`, `NPZS_ROOT`, `RAW_DIR`, `RIP_DIR`,
`EPISODES_DIR` (the per-date root; `raw/` + `dataset/` live under it), `VIDEO_DIR`,
`PYTHON`, `ARM_SIDE`, `RIPPER_TARGET`, `FORCE_THR`, `VEL_THR`, `MIN_STILL`, `FPS`,
`SEG_GLOB`. See the header of the script for the authoritative list.

---

## 5. Training & evaluation

Driven by one interactive script:
[`assembly_reward_train_eval.sh`](../src/ptr/utils/assembly_reward_train_eval.sh). It
consumes the labeled `data/episodes/<DATE>/dataset/*_clean_contact.npz` clips from §4 and
wraps two place-specific tools:

| Tool | Used for |
|---|---|
| [`insertion_gru.py`](../src/ptr/rewards/place/insertion_gru.py) | both training modes (LOEO check and final deployment model) |
| [`generate_inference_video.py`](../src/ptr/rewards/place/generate_inference_video.py) | the optional qualitative evaluation (inference-overlay videos) |

Unlike the preprocessing script's fixed 7-stage line, this one is **mode-first and
loops**: it asks *what* you want to do before asking *which data*, so you can evaluate an
existing model without touching training. The converged §3 recipe is fixed in
`insertion_gru.py`; the default output dir is `data/runs/`.

**Flow:**

```
Preamble: confirm OUTPUT_DIR
   │
   ▼
Training loop  ── pick a mode ────────────────────────────────────────────────┐
   │  [1] CHECK (LOEO)   insertion_gru.py     → data/runs/<exp>_<ts>/metrics.json │
   │                     (no --train-final)    ⇒ prints ROC-AUC / PR-AUC / F1    │
   │  [2] TRAIN FINAL    insertion_gru.py --train-final → data/runs/<exp>_<ts>/  │
   │                                              model_final.pt + scaler.pkl    │
   │                                              + config.json                  │
   │  [q] skip / done ───────────────────────────────────────────────────────┘
   │        (dataset is selected the FIRST time you train, then reused)
   ▼
Post-training (optional): inference-overlay videos
   generate_inference_video.py --checkpoint <model_final.pt> \
       --input <DATE>/dataset -o <DATE>/videos/<VID_TAG>/
```

### The mode loop

The menu doubles as the "do we train at all?" question — `q` skips straight to evaluation.
Dataset selection is **deferred until the first training run** and then reused for the rest
of the loop, so a typical session is: `1` (check the metrics) → `2` (train the deployment
model on the *same* data) → `q`. Both modes drive the **same** `insertion_gru.py`; only
`--train-final` differs.

**Dataset selection.** The script auto-discovers every `data/episodes/<DATE>/dataset/`
that contains `*_clean_contact.npz` and lists them numbered with clip counts; you pick
`0 2`, `0,2`, or `all`. Because `insertion_gru.py --data_dir` takes **one** directory and globs
`*.npz` non-recursively:

- **one date** → `--data_dir` points straight at that `dataset/` folder;
- **several dates** → the script stages a directory of **symlinks** under
  `data/_staged_datasets/<joined>/`, renamed `<DATE>_<clip>.npz`. The rename keeps LOEO's
  per-episode groups distinct across dates (grouping strips `_segNN`/`_clean`/`_contact`,
  so `2026-07-06_episode_000` and `2026-07-07_episode_000` don't merge).

**[1] CHECK / EVALUATE — LOEO cross-validation.** Runs `insertion_gru.py` with no
`--train-final`, i.e. **Leave-One-Episode-Out**: for each episode, train on all the others
and test on the held-out one, repeat for all N. This is the honest generalization estimate.
Key properties (implemented in
[`insertion_gru.py`](../src/ptr/rewards/place/insertion_gru.py)):

- **No normalization leakage** — the feature scaler is fit on the training episodes of each
  fold only, then applied to the held-out one.
- **Class imbalance** — `pos_weight = n_neg/n_pos` is auto-computed and fed to the BCE loss.
- **F1 convention** — the headline `f1` keeps the historical test-set-optimal threshold
  for regression comparability (optimistic); `fixed_f1` in `metrics.json` reports the
  deployment threshold of 0.5.
- Results are aggregated across folds and written to
  `data/runs/<exp>_<timestamp>/metrics.json` under the `test` key
  (`roc_auc_mean`/`_std`, `pr_auc_mean`, `f1_mean`, …). The bash then reads that JSON and
  prints the three headline numbers **in the terminal**:

  ```
  ROC-AUC   :  0.9407 ± 0.0593   (mean ± std over folds)
  PR-AUC    :  0.9587 ± 0.0413   (mean ± std over folds)
  F1        :  0.9359 ± 0.0641   (mean ± std over folds)
  ```

**[2] TRAIN FINAL — deployment model.** Runs `insertion_gru.py --train-final`: one model trained on
**all** episodes (no hold-out), for online use. Writes `model_final.pt`, `scaler.pkl`, and
`config.json` into a fresh `data/runs/<exp>_<timestamp>/` (supported for `stateful_gru`
only). Use a separate CHECK run for the honest performance number — a final model has no
held-out set by construction.

### Post-training — inference-overlay videos (optional, qualitative)

On `q`, the script offers to run
[`generate_inference_video.py`](../src/ptr/rewards/place/generate_inference_video.py)
over a dataset — a **qualitative** cross-check, complementary to the LOEO numbers:

- **Checkpoint** — it suggests the model you just trained this session (else the newest
  `model_final.pt` on disk) and asks yes/no; accepting needs **no path typing**.
- **Dataset** — the *same* numbered picker as training, so you can point it at a **different
  date** than you trained on (a real generalization test).
- It runs **once per selected date**, writing one MP4 per clip to
  `data/episodes/<DATE>/videos/<VID_TAG>/` (`VID_TAG` defaults to
  `stateful_gru_wrench_enc`).
  Per-date output dirs avoid `episode_NNN_..._inference.mp4` filename clashes across dates.

Each frame overlays the model's **streaming** prediction (`InsertionGruPredictor`, hidden
state reset per clip) on the RGB: a green/red border (Inserted / Not Inserted from the
debounced `stable_prediction`), the probability `P=…`, the timestamp, and a probability bar
with the 0.5-threshold tick. You watch whether the border flips green exactly as the part
visually seats — even though the model only saw twist + wrench.

### Key parameters / environment overrides

| Env var | Default | Meaning |
|---|---|---|
| `OUTPUT_DIR` | `<repo>/data/runs` | Where run dirs (`<exp>_<timestamp>/`) are written. |
| `SEG_GLOB` | `*_clean_contact.npz` | Which clips in each `dataset/` folder are used. |
| `VID_TAG` | `stateful_gru_wrench_enc` | Subfolder under `<DATE>/videos/` for inference videos. |
| `PYTHON` | `python3` | Python launcher. |

The converged architecture and preprocessing constants live directly in
`insertion_gru.py`. Direct CLI use exposes `--epochs`, `--lr`, `--seed`, `--seg-glob`,
`--data_dir`, and `--output_dir`; the interactive bash uses their defaults.
