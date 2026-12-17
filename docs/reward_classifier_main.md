# Reward Classifiers for Car-Part Assembly

## Motivation

We want to train a robot assembly policy for a target car-part insertion task
using **online RL with human-in-the-loop (HITL) intervention** (in the spirit of
HIL-SERL). Online RL needs a **reward signal**, and for contact-rich assembly the
reward that matters is *"is the part successfully inserted/assembled right now?"*.

A reliable **success classifier** gives us exactly this: a function that maps the
robot's live sensor stream to `p(success at time t)`. Once available it serves as:

- the **reward / termination signal** for online RL (sparse success reward, or a
  shaped/continuous `p(success)`),
- an **automatic episode-success detector** so the human only has to intervene on
  failures instead of hand-labeling every rollout,
- an **evaluation metric** for any assembly policy (learned or scripted).

This document is the index for the reward-classifier work. It summarizes the four
pipelines we are considering and links to the per-pipeline tutorials. **We are
currently focused on the state-based method** (the others are planned).

---

## The four pipelines

The task setting is a force-controlled search / insertion phase where the target
region is often **visually occluded** by the gripper and the part, the dataset is
**small** (10–20 demos to start), and detection must run **online at control rate**.
Those constraints shape which pipeline we reach for.

### 1. State — sequential motion + F/T supervised learning  ✅ *active*

Collect sequences of the robot's end-effector motion (commanded/measured TCP twist,
TCP pose) and its force–torque (F/T) sensor readings, then train a small sequence
classifier to predict per-timestep success. No cameras required, so it is immune to
occlusion and runs in real time on CPU.

- **Inputs:** commanded twist, measured twist, TCP pose, 200 Hz wrench (F/T).
- **Models:** MLP baseline, TCN, windowed GRU, **StatefulGRU** (episode-level RNN).
- **Status:** the converged StatefulGRU training and inference path is self-contained in
  [`src/ptr/rewards/place/`](../src/ptr/rewards/place/), without a runtime dependency on
  the historical `libs/insertion_detection/` research harness. StatefulGRU reaches
  ROC-AUC ≈ 0.99 under leave-one-episode-out CV.
- **Tutorial:** **[reward_classifier_state_based.md](reward_classifier_state_based.md)**

This is our initial step because the infrastructure is largely built and F/T alone
is highly discriminative for insertion.

### 2. Vision — image-based identification  🔜 *planned*

Classify success directly from RGB(-D) frames (wrist and/or third-person cameras)
with a CNN / ViT (optionally frozen backbone + small head). Best when there is a
clear visual signature of the assembled state and the view is not occluded.

- **Pros:** captures geometric/appearance evidence F/T can't; reusable across tasks.
- **Cons:** sensitive to occlusion, lighting, and camera placement; needs more data.

### 3. VLM — priors in a vision-language model  🔜 *planned*

Prompt a pretrained VLM ("is the connector fully seated?") to get a success label
or reward with little or no task-specific training, exploiting broad visual priors.

- **Pros:** minimal labeled data; flexible, natural-language task specification.
- **Cons:** latency/cost (may not run at control rate), calibration and reliability
  on fine industrial distinctions, prompt sensitivity.

### 4. Multi-modal reward — vision + F/T + robot state  🔜 *planned*

Fuse the state-based signals (Pipeline 1) with vision (Pipeline 2), and optionally a
VLM prior, into a single classifier. Expected to be the most robust, at the cost of
the most engineering and data.

- **Pros:** redundancy across modalities; robust to single-sensor failure/occlusion.
- **Cons:** heaviest to build, train, and synchronize; hardest to keep real-time.

---

## Roadmap / status

| Pipeline | Status | Doc |
|---|---|---|
| State (F/T + motion) | ✅ Active — learning the existing pipeline, designing our experiment | [state_based](reward_classifier_state_based.md) |
| Vision | 🔜 Planned | *TBD* |
| VLM | 🔜 Planned | *TBD* |
| Multi-modal | 🔜 Planned | *TBD* |

Each tutorial follows the same shape: **problem framing → data collection →
training → evaluation → deployment/inference → experiment design for our task**, so
they double as reproducible how-tos for the rest of the team.
