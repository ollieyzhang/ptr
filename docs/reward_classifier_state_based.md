# State-Based Reward Classifier (Motion + F/T)

Train a small **causal sequence classifier** that predicts **`p(success at time t)`**
from the robot's proprioception (measured TCP twist) and its **200 Hz force–torque
(wrench)** stream. No cameras — so it is immune to visual occlusion and runs online at
control rate on CPU. This is our success/termination signal for HITL online RL on the
car-part assembly task.

The learning code lives in [`libs/insertion_detection/`](../libs/insertion_detection/)
(originally built for peg-in-hole insertion detection). Two bash pipelines in
[`src/ptr/utils/`](../src/ptr/utils/) drive the end-to-end workflow:

| Pipeline | Script | Covered in |
|---|---|---|
| Demo checking → download → rip → merge → preprocess → labeling | [`assembly_reward_demo_preprocessing.sh`](../src/ptr/utils/assembly_reward_demo_preprocessing.sh) | **§4** |
| Training → evaluation | [`assembly_reward_train_eval.sh`](../src/ptr/utils/assembly_reward_train_eval.sh) | **§5** (WIP) |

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

Evaluation is both **frame-level** (ROC-AUC, PR-AUC, F1) and **event-level** (did we detect
the insertion, how late, and with how many false positives). For RL, the event-level
false-positive rate matters most: a false positive rewards the policy for a *non-inserted*
state, which is far more damaging than a slightly late detection.

---

## 2. Data format

Each **episode** is a single `.npz` with all arrays time-synchronized at the **5 Hz
control rate**, and the wrench additionally captured at **200 Hz** (40 sub-samples per
control step). Our episodes are produced by the ripper + merge steps of §4; the schema
below is exactly what those emit.

| Array | Shape | Description | Used by converged model? |
|---|---|---|---|
| `arm_action_without_compliance` | `(T, 6)` | **Measured** TCP twist `[vx,vy,vz,wx,wy,wz]` (chassis frame) | ✅ **yes** |
| `arm_action_without_compliance_tcp` | `(T, 6)` | Measured TCP twist (TCP frame — same frame as wrench) | ✅ (frame choice ≈ neutral) |
| `wrench_at_TCP` | `(T, 40, 6)` | Force–torque at 200 Hz `[fx,fy,fz,tx,ty,tz]` | ✅ **yes** (via encoder) |
| `chassis_T_tcp` | `(T, 6)` | TCP pose `[x,y,z,roll,pitch,yaw]` | ❌ pose-free (fixture-specific) |
| `arm_action`, `arm_action_tcp` | `(T, 6)` | **Commanded** twist — our ripper writes **zeros** (no `parts_action` in the logs) | ❌ |
| `timestamp` | `(T,)` | Timestamps (nanoseconds) | (bookkeeping) |
| `success` | `(T, 1)` | Per-step success label; ripper seeds **all-zero**, filled in during labeling (§4) | target |
| `rgb` | `(T, H, W, 3)` | Images — **labeling aid only**, not a model input | ❌ |

> **Converged feature set:** **measured TCP twist + wrench (encoded)**, *pose-free*. This is
> the deployment-friendly configuration that generalizes across fixtures/parts. Note our
> ripper leaves the *commanded* twist (`arm_action`) as zeros, which is consistent with the
> converged model not using it — the contact dynamics live in the **measured** twist and
> the wrench.

The feature vector per step is assembled by
[`WindowedDataset`](../libs/insertion_detection/data/dataset.py) /
`DataModule.get_episode_sequences`: concatenate the enabled signals, then encode the
`(40, 6)` wrench sub-window (§3) rather than flattening it.

---

## 3. Model — StatefulGRU (+ Wrench Encoder)

We have **converged on a single model**: an **episode-level GRU** that carries its hidden
state across the whole episode, fed by measured twist plus a **1-D CNN wrench encoder**.
It is [`StatefulGRU`](../libs/insertion_detection/models/gru.py) +
[`WrenchEncoder`](../libs/insertion_detection/models/wrench_encoder.py). It is
**causal/unidirectional**, so offline behavior equals online behavior.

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
                   │  hidden = 128–256    │                │  hidden state carried
                   │  num_layers = 1      │────────────────┘  across the WHOLE episode
                   │  dropout ≈ 0.05–0.15 │       h_t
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
  step**, ideal for streaming at 5 Hz on CPU. `StreamingPredictor` in
  [`infer.py`](../libs/insertion_detection/infer.py) auto-detects StatefulGRU and skips the
  sliding-window buffer entirely. **Call `reset()` at each new episode/rollout** — the #1
  streaming bug is a stale hidden state.

**Wrench Encoder.** Replaces the raw `40×6 = 240`-dim flattened wrench with a small 1-D CNN
over the `(40, 6)` sub-window that **mixes all six F/T axes at every layer** (`groups=1`).
Contact geometry couples axes (lateral misalignment → simultaneous `fx` and `τy`), so
cross-axis temporal patterns are informative. It outputs a compact per-step embedding
(≈16–48 dims; ~30 is a good default). Smaller is better: hidden `[16,16]`, embed ~30,
`pool: last` (causal).

> The raw-wrench filtering path (EMA/Butterworth) is **mutually exclusive** with the wrench
> encoder — when the encoder is on, filtering is disabled automatically.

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
| 6 | **Videos** *(optional)* | [`generate_episode_videos.py`](../libs/insertion_detection/scripts/generate_episode_videos.py) | Render an RGB mp4 per clip (info panel: force / Fz / velocity) to label against. |
| 7 | **Label** *(optional)* | [`label_episodes.py`](../libs/insertion_detection/scripts/label_episodes.py) | Interactive GUI to paint the sustained success region; writes `success` back in place. |

### Stage details & key parameters

**Stage 3 — Rip (episode segmentation happens here).** The ripper is a bazel C++ target
run from inside the `mmt_zebase` workspace. It consumes `BehaviorStatus` (200 Hz) and
`StereoDepthImageHead` (5 Hz), and:

- **Segments episodes by gripper state** of the selected arm: an episode spans the interval
  while the part is grasped (**gripper closed → open**). Gripper position is the reliable
  delineator for admittance/teleop-collected logs.
- **Trims the zero-velocity tail** of each episode automatically.
- Writes per-timestep `ep<N>_t<T>.npz` with the arrays in §2 — including a **`success = 0`
  placeholder** (so a merged episode already has a `(T,1)` `success` array; labeling just
  overwrites it).
- Key parameter **`ARM_SIDE`** (`left`/`right`, default `right`) — the script **always
  prompts** to confirm or change it, since the ripper segments on *that* arm's gripper.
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

**Stages 6–7 — Videos & labeling.** Videos (`FPS` default 5) are a labeling aid only.
Stage 7 prints a **yellow reminder** to review those videos first, then launches the
labeling GUI (`--x-axis frame`) over `dataset/*_clean_contact.npz`, writing the `success`
track back **in place** (shape `(T,1)`; the loader squeezes to `(T,)`).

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

## 5. Training & evaluation pipeline  *(placeholder — WIP)*

> This section will document [`assembly_reward_train_eval.sh`](../src/ptr/utils/assembly_reward_train_eval.sh)
> once that script is finalized. It will train the StatefulGRU (§3) on the labeled
> `dataset/*_clean_contact.npz` clips (§4) and evaluate under Leave-One-Episode-Out (LOEO)
> cross-validation. Intended stages (from the script's current TODOs):

1. **Choose the dataset** — pick which `data/episodes/<DATE>/dataset/` folder(s) to train
   on (interactive, mirroring the preprocessing script's gated style).
2. **Train** the StatefulGRU (LOEO, no normalization leakage, `pos_weight` for imbalance),
   saving the model + config + scaler into `runs/`.
3. **Evaluate** — frame-level (ROC-AUC, PR-AUC, F1) and event-level (detection rate,
   time-to-detect, false positives per episode) metrics saved into `runs/`.

_To be completed after the bash file is confirmed._
