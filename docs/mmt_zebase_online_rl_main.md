# Online RL on mmt_zebase — main structure & notes

This document summarises the key structures and scripts for online RL training
on the mmt_zebase robot: the vla_foundry inference policy we adapt from, and the
current `ptr` online-RL scaffolding (how the scripts connect). Task-specific
reward designs live in their own docs — see **Tasks** below; this file records
the common structure.

---

## Summary of `mmt_inference_policy.py`

> Reference: `../vla_foundry_internal/vla_foundry/inference/robotics/mmt/mmt_inference_policy.py`
> _Temporary — useful for early-stage development while we port the pieces we need._

### Core logic: chunked receding-horizon control

One class, `ZzkPolicyInference`, runs a trained flow-matching policy on the
robot via the ZZK API. It is **deployment only** (no learning). The per-step
dataflow is the spine we adapt for RL:

```
receive_status() → extract_obs_from_zzk_status() → observation buffers (deque)
   → [every open_loop_steps] prepare_model_input() → generate_actions() → update_action_buffer()
   → step_action()/step_position_action() → send_command()/send_position_command()
```

Read as: read status → buffer observations → every `open_loop_steps` replan an
action **chunk** → execute the chunk step-by-step → repeat.

### Key interfaces, grouped by concern

| Concern | What to look at | Why it matters |
|---|---|---|
| Config/model load | `__init__` (~L148–230) | Loads `cfg`, model, `RoboticsProcessor`, checkpoint (EMA), image size, field layouts |
| Field mapping | `validate_zzk_field_coverage` (L49), `_extract_field_from_zzk` (L355), `MMT_FIELD_LAYOUTS` / `build_runtime_layouts` | The `zzk_source` dispatch (`state_row`, `single_arm_pose`, `status_field_slice`, `joint_status`, …) mapping raw ZZK status → named model fields. **Not copied into ptr** — we hardcode the layout instead. |
| Observation | `extract_obs_from_zzk_status` (L463), `_parse_zzk_state` (L335) | Raw status → `{images, proprioception, timestamp}` |
| Temporal buffering | `reset_buffers` (L447), `step_observations` (L760), `collect_*_from_buffer` (L519/558/584) | Past/current/future timestep deques the model requires |
| Model input | `prepare_model_input` (L647), `build_lowdim_dict` (L613) | Assembles buffers + language instruction into the processor's tensor dict |
| Action generation | `generate_actions` (L687) | Flow-matching denoise (`num_flow_steps`), then per-field denormalize |
| Action → robot | `update_action_buffer` (L736), `step_action` (L777, velocity), `step_position_action` (L821, position), `MmtActionMapper` | Splits the flat action tensor into named parts, converts to ZZK command format |
| Control loop | `run_episode` (L868), `_run_episode_velocity` (L884), `_run_episode_position` (L917) | Velocity = fixed 5 Hz; position = send-and-wait-for-arrival |

### Takeaway

Everything hinges on `RoboticsProcessor` + `MMT_FIELD_LAYOUTS` as the single
source of truth for how data is named, normalized, and shaped. For RL we reuse
the **observation-in / action-out** halves and replace the middle
(`generate_actions`) with our policy, then add a reward + learning update.

---

## Online RL scaffolding in `ptr`

### Design principle

**One shared interface, many task-specific implementations.** The trainer and RL
algorithm never know the task; the task lives entirely in a swappable reward
object (and later, task config). Offline-learned rewards (from
`libs/insertion_detection`) plug into the *same* interface the heuristics use.

### The four scripts and their relationship

```
        ┌─────────────────────────────────────────────────────────┐
        │  src/ptr/rewards/base.py :  SuccessReward (ABC)          │
        │    success_probability(obs, action) -> float  [abstract] │
        │    reward(obs, action) / is_success / reset(obs)         │
        └───────────────▲─────────────────────────────────────────┘
                        │ subclasses / implements the contract
        ┌───────────────┴─────────────────────────────────────────┐
        │  src/ptr/rewards/pick/pick_success_classifier_state.py   │
        │    PickSuccessClassifier                                 │
        │    heuristic = force fz + gripper-close (see pick doc)   │
        │    learned   = offline classifier.predict_proba(features)│
        └───────────────▲─────────────────────────────────────────┘
                        │ injected as reward_fn=...
        ┌───────────────┴─────────────────────────────────────────┐
        │  src/ptr/training/mmt_online_rl.py : OnlineRLTrainer     │
        │    (TASK-AGNOSTIC)                                       │
        │    reset()  → obs ; reward_fn.reset(obs)                 │
        │    step(a)  → obs' ; reward_fn.reward(obs', a)           │
        │    holds reward_fn: SuccessReward  (never names a task)  │
        └──────────────────────────────────────────────────────────┘
```

**Roles:**

- **`src/ptr/rewards/base.py`** — the *contract*. Defines what every reward must
  expose (`success_probability`, `reward`, `is_success`, `reset`). Nothing task-
  or robot-specific. Reward signature is `(obs, action)` (RL-standard).
- **`src/ptr/rewards/pick/pick_success_classifier_state.py`** — one *implementation*
  of the contract (the **pick** task), with two interchangeable estimators
  behind the same `success_probability`: `mode="heuristic"` (a force + gripper
  condition, no data needed) and `mode="learned"` (an offline classifier). The
  force-threshold and gripper-close design live in
  [`mmt_zebase_online_rl_pick.md`](mmt_zebase_online_rl_pick.md).
- **`src/ptr/rewards/gripper.py`** — `GripperCloseDetector` interface +
  `GripperPositionDetector` (covers Robotiq and magnetic grippers from the one
  `gripper_position` scalar). Used by task rewards; details in the pick doc.
- **`src/ptr/training/mmt_online_rl.py`** — the *consumer* (robot I/O + env loop).
  `__init__(..., reward_fn: SuccessReward)`; `reset()` forwards the first obs to
  `reward_fn.reset()`; `step()` calls `reward_fn.reward(obs, action)`. Swapping
  tasks = passing a different `reward_fn`; this file does not change. Provides the
  three robot interfaces: connect (`__init__`), observation parsing
  (`extract_obs_from_zzk_status`), single-step command (`send_action`). Policy
  and RL algorithm are still stubs.

### Offline ↔ online bridge

`libs/insertion_detection` (plus the `*_train_state.py` prep scripts under
`src/ptr/rewards/`) produce a trained model + scaler on disk.
`PickSuccessClassifier(mode="learned", model_path=...)` loads that and serves it
through the *same* `success_probability` the heuristic uses — so the online
trainer is identical whether the reward is hand-tuned or learned.

---

## Tasks

The trainer is task-agnostic; each task supplies its own `SuccessReward` and has
its own design doc (reward signal, thresholds, gripper handling). This file
records only the common structure.

| Task | Reward | Success signal | Doc |
|---|---|---|---|
| **pick** | `PickSuccessClassifier` (`src/ptr/rewards/pick/pick_success_classifier_state.py`) | vertical force `fz` along gravity **AND** gripper-close, quasi-static | [`mmt_zebase_online_rl_pick.md`](mmt_zebase_online_rl_pick.md) |
| **assembly** | offline StatefulGRU (`libs/insertion_detection`); to be wrapped as a `SuccessReward` (learned mode) | wrench + velocity + pose in the **TCP** frame | _(doc TBD)_ |

Adding a task = a new `SuccessReward` subclass + a `mmt_zebase_online_rl_<task>.md`.

---

## ZZK observation reference (as parsed by `OnlineRLTrainer`)

State matrix is `(11, 6)`, each row `[x, y, z, rx, ry, rz]`:

```
state[0]  = local_T_chassis            state[2]  = chassis_T_left_arm_tip
state[4]  = chassis_T_right_arm_tip    state[5]  = chest_T_left_arm_tip
state[6]  = chest_T_right_arm_tip      state[7]  = chassis_T_left_gripper_tip
state[8]  = chassis_T_right_gripper_tip state[9] = chest_T_left_gripper_tip
state[10] = chest_T_right_gripper_tip
```

Wrench arrays `wrench` / `wrench_at_gripper_tip` / `wrench_at_gripper_tip_in_chassis`
are `(2, 6)`: row 0 = left arm `[fx fy fz tx ty tz]`, row 1 = right arm.

---

## Open items / TODOs (common)

Per-task calibration/TODOs live in the task docs (e.g. the pick doc).

- ~~`OnlineRLTrainer.reset()` needs a real home-pose + gripper-open + F/T re-tare~~
  **DONE** in `MmtOnlineRlEnv.reset()`: home the base+arm via `reset_base_arm()`
  (`cfg.reset_posture_name` / `cfg.reset_base_pose_named_frame`, over mmt_zebase's
  `PtrTaskOnlineRl` task via `send_online_rl_reset_command`) → release + re-arm magnet →
  settle → capture baseline. F/T is already tared server-side, so no re-tare call is
  needed for picking.
- Wire in the flow-matching **policy** (action generation) + the **RL algorithm**.
- Image resize in the trainer is a placeholder — use the model's exact
  resize/crop for policy-input parity.
- **Expose the 200 Hz wrench buffer to Python (F/T sensing rate).** The F/T
  sensor runs at 200 Hz and the server already serializes the full 40-sample
  trajectory per 5 Hz tick (`mmt_zebase/.../messages/zzk_api.h`:
  `*_arm_wrench_buffer`, `kMaxWrenchMeasurements = 40`; filled in
  `zzk_api_server_module.cc:1150-1198`). But the Python ctypes client
  (`clients/zzk_api_client.py` `receive_status()`) copies only
  `*_arm_wrench = buffer.back()` — the **latest** sample — so online F/T is
  effectively **5 Hz**, whereas training data `wrench_at_TCP` is `(T, 40, 6)`.
  The buffer is tiny (~3.8 KB vs ~900 KB/RGB frame) and already on the wire, so
  surfacing it is pure plumbing: add `*_arm_wrench_buffer` to the C struct in
  `clients/zzk_api_ctypes_client.cc` **and** the ctypes `ZzkApiStatus` +
  `receive_status()` in `clients/zzk_api_client.py` (rebuild the `.so`; keep
  field order identical or all following fields corrupt). Then aggregate with
  `|mean_40(F)|` online to match training. Until done, aggregate across 5 Hz
  ticks (EMA/median) instead. Handle with the smoke-test pass.
  **UPDATE:** the wrench buffer is now exposed — `receive_status()` returns
  `left/right_arm_wrench_buffer` (N,6) + `num_wrench_measurements`, and it carries
  the **tared** wrench (`tared_force_torque_wrench`). The env consumes it.

## ZZK API exposures to bundle for the next commit

The env (`envs/mmt_online_rl_env.py`) reaches the robot ONLY through `zzk_api_client`.
Two capabilities used by the RL loop are still not on that API (each is a small
C-API + `zzk_api_server` + `zzk_api_client.py` triple, rebuild the `.so`, keep struct
field order stable):

> **Homing.** `reset()` homes the base+arm via `reset_base_arm()`, over mmt_zebase's
> `PtrTaskOnlineRl` task (`send_online_rl_reset_command` — its own earlier zzk_api
> addition). The named-posture `env.move_to_posture(name)` passthrough noted as "dropped"
> here previously **has since been added** (`zzk_client.send_posture_move_command`,
> planned or unplanned) as a general-purpose primitive for moving to any named posture
> from `postures.json` — not wired into the default reset path, but available standalone
> (e.g. for a task that needs a posture other than `cfg.reset_posture_name`).

1. **`parts_action` in `receive_status()`** — the actual applied command (for
   server-side interventions). Env is wired (`pick_config.normalize_action`); reconcile
   the exposed key/shape/units then.

2. *(optional, assembly-only)* **`tare_force_sensors(duration)`** — mirror the GUI Tare /
   `PtrTask::TareForceSensors` (publish a `BehaviorCommand` with
   `parts_action[arm].tare_controller.enabled=true`). Not needed for picking (the exposed
   wrench is already tared + the reward subtracts a per-episode baseline); useful for the
   assembly wrench-window / compliance.
