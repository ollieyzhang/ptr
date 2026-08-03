# Online RL env — `MmtOnlineRlEnv` — design & remaining work (picking first)

Living doc for the real-world online-RL **picking** run (hil-serl / RLPD, state-only):
the **design** of the implemented episode/safety logic (tagged **(common)** vs **(pick)**)
plus the **remaining checkpoints** to a run. Assembly is future work at the end.

## Node graph — information flow

Three blocks — **hil-serl** (learning), **env** (`MmtOnlineRlEnv`, the integration layer),
**real robot** (`mmt_zebase`) — joined by two interfaces:

- **env ↔ robot** via the **`zzk_api_client`**: `receive_status()` carries state **up**
  (robot → env); `send_command()` / `send_position_command()` carry the command **down**
  (env → robot).
- **env ↔ hil-serl** via the env's **`step()` / `reset()`**: the action flows **down**
  (hil-serl → env), and `obs / reward / info` flow **up** (env → hil-serl).

![Online RL — information flow](../media/diagrams/rl_env_flow.svg)

*Diagram source (drag-and-drop editable): [`media/diagrams/rl_env_flow.drawio`](../media/diagrams/rl_env_flow.drawio)
— open at <https://app.diagrams.net>, then **Export → SVG** into `media/diagrams/rl_env_flow.svg`
to refresh the image above. A text-editable Mermaid mirror is in the `<details>` below.*

<details>
<summary>Mermaid mirror (renders inline on GitHub; edit here or at <https://mermaid.live>)</summary>

```mermaid
flowchart LR
  %% ================= hil-serl =================
  subgraph HIL["hil-serl · learning (RLPD / SAC)"]
    direction TB
    ACT["Actor (robot PC / GPU)<br/>sample_actions → env.step<br/>route transitions"]
    LRN["Learner (GPU)<br/>SAC update · RLPD 50/50"]
    RB[("replay_buffer<br/>(interaction)")]
    DB[("replay_buffer<br/>(intervention)")]
    ACT -->|"transitions<br/>agentlace REQ/REP :5588"| LRN
    LRN -->|"policy weights<br/>agentlace PUB/SUB :5589"| ACT
    LRN --- RB
    LRN --- DB
  end

  %% ================= env =================
  subgraph ENV["env · MmtOnlineRlEnv (integration)"]
    direction TB
    STEP["step(action) · reset()"]
    ASM["assemble_state<br/>(state_fn)"]
    DEN["denormalize_action<br/>(action_fn)"]
    NRM["normalize_action<br/>(intervene_fn)"]
    REW["reward_fn(status)"]
    STEP --> ASM & DEN & NRM & REW
  end

  %% ================= robot =================
  subgraph ROB["real robot · mmt_zebase"]
    direction TB
    ZZK["ZZK API server"]
    CTL["admittance / hybrid<br/>Cartesian controller"]
    HW["arm · F/T sensors · gripper"]
    TEL["SpaceMouse teleop<br/>(server-side arbitration)"]
    ZZK --> CTL --> HW --> ZZK
    TEL -. intervention .-> ZZK
  end

  %% ===== hil-serl <-> env =====
  ACT ==>|"action a ∈ [-1,1]"| STEP
  STEP ==>|"obs · reward · terminated · truncated · info"| ACT
  STEP -.->|"info['intervene_action']"| ACT

  %% ===== env <-> robot : zzk_api_client =====
  DEN ==>|"send_command(twist)<br/>send_position_command(pose)"| ZZK
  ZZK ==>|"receive_status()<br/>poses · wrench · wrench_buffer · gripper"| ASM
  ZZK -->|"receive_status() (raw dict)"| REW
  ZZK -.->|"receive_status()<br/>policy_interrupted · parts_action"| NRM
```

</details>

## Questions
* RLPD uses SAC for reusing previous demonstrations, but would need online training with prior data; We can train a base policy with the offline demonstrations to save online training and intervention? The resulting problem will then be how to represente the base policy and how can we combine it with the online rl policy?

* SAC, off-policy method, explores more state-action space for training? More exploration can be helpful for recovery when the robot go to out of distribution state. PPO, on-policy method, explores less but more stable. This will make the online training for specific task faster, however it may result in weeker robustness. How do we choose different RL method, RL and demonstration combination for the best?

## Locked-in decisions (reference)
- **Object pose:** live on-demand estimate, chassis frame. `_reset_robot()` calls
  `_estimate_object_pose()` right after `_randomize_base()` (must be after, not before —
  the object is fixed in the WORLD, but its position expressed in the chassis frame
  changes with the base), which sends `zzk_client.send_object_pose_estimate_command()`
  (a new, one-shot ZZK payload, `PayloadType::kObjectPoseEstimate` on the mmt_zebase
  side) and polls `status["object_pose_estimate_count"]` for it to advance — a real
  completion signal, unlike `reset_base_arm`'s fixed wait. On success this sets
  `env.object_position` (chassis-frame xyz from `status["chassis_T_object"]`);
  `pick_config.assemble_state` reads it, falling back to the fixed `OBJECT_POSITION`
  constant when no estimate has landed yet (fake_env, loopback without
  `estimate_object_pose_on_reset`, or a perception miss). Deliberately NOT part of
  `PtrTaskOnlineRl`/any mmt_zebase task — a direct request/response with
  `metal_parts_absolute_pose_estimator`, decoupled so ptr can trigger it independently
  of the reset task (and, in principle, more than once per episode later).
- **Gripper (picking):** `fixed` (contact/magnetic grasp; not actuated). Plain SAC,
  no `grasp_penalty`. Gripper is NOT in the policy state (v1). Env exposes
  `cfg.gripper_control ∈ {fixed, scripted, learned}` for future tasks.
- **Twist:** never in the ZZK status → finite-diff of the gripper-tip pose. Per-task:
  **picking OFF**, **assembly ON**.
- **State (picking, v1):** object-relative 3D EE **position** only (tool − fixed object),
  clipped to `[-0.5, 0.5]` m/axis. Action = 3-DoF **delta-position**. F/T used ONLY by the
  reward (grasp success), not the policy input.
- **State (assembly, later):** `pose + twist + F/T("window")`.
- **Per-task structure:** one `MmtOnlineRlEnv`, varied by per-task `config/<task>_config.py`
  (no registry, no subclasses). Each task file exposes `env_config` (explicit `state_dim`),
  `make_reward()`, `assemble_state(env, structured)`, `denormalize_action(env, action)`,
  optional `normalize_action(env, status)`, `hyperparams`.
- **F/T frames differ per task:** picking = chassis/gravity (`gripper_tip_in_chassis`);
  assembly = tool frame (`gripper_tip`), tared + high-pass/normalize (matches the offline
  `wrench_at_TCP` dataset).

---

## Pick

### Episode logic & safety — design (implemented)

The env implements a reusable **online-RL-on-hardware** episode structure; picking fills in
the task-specific pieces. Tags: **(common)** = a pattern that generalizes to any real-robot
online-RL task; **(pick)** = a picking-specific choice.

- **Reset.** **(common)** home → settle → capture the reward baseline (`MmtOnlineRlEnv.reset`
  / `_reset_robot`). **Homing is MANUAL today, not automated** — `_reset_robot` only
  prints an operator reminder to return the robot to its home configuration via the
  mmt_zebase visualizer's Postures window; there is no `cfg.home_ee_pose` field on
  `MmtEnvConfig` and no `move_to_posture` call in the reset path. (`env.move_to_posture(pose)`
  → `send_motion_planning_command` exists as a *manually-callable* method — see
  `test_command_sending.py` / ad-hoc use — but `reset()` does not invoke it.) Automating
  homing via a `cfg.home_ee_pose` is a real, open follow-up, not done here. **(pick)**
  RELEASE then re-arm the magnet (`arm_gripper_on_reset`; Cartesian homing doesn't touch
  the gripper, so the drop is explicit) → settle. Object re-presentation is manual/static
  for the fixed-object v1. **(common, new)** optional per-episode mobile-base jitter
  (`cfg.random_base_reset` / `random_base_xy_range` / `random_base_yaw_range`, mirroring
  hil-serl's Franka `RANDOM_RESET` pattern), applied via `move_mobile_base` at the end of
  `_reset_robot` — off by default, used by `reach_config.py`.
- **F/T tare.** **(pick)** none needed — the ZZK status is already *tared* server-side
  (`tared_force_torque_wrench`, incl. `wrench_at_gripper_tip_in_chassis`) and
  `PickSuccessClassifier` also subtracts a per-episode baseline. A `tare_force_sensors` API
  (mirroring the GUI / `PtrTask::TareForceSensors`) is only worth adding for the assembly
  wrench-window / compliance.
- **Safety + expert takeover.** **(common)** `_is_safe` gates the **predicted** next EE
  position (`current + v·dt`) against `workspace_lo/hi` and measured `|F|` against
  `max_force_n`; on a violation the env **latches** into expert control — the policy is
  stopped for the rest of the episode (arm holds), a loud banner requests teleop, and the
  expert drives via server-side SpaceMouse. Clears on `reset()` (or `touch resume_signal_path`
  once safe). The actor skips storing pure holds; expert teleop → `intervene_action` → demo
  buffer. *(Stronger than hil-serl, which soft-clips the workspace and never force-gates.)*
  **(pick)** limits default to `±0.5 m` (chassis frame) / `50 N` — calibrate.
- **Termination.** **(common)** `_compute_terminated` via `reward_fn.is_success`; truncation
  at `max_traj_length`; `masks = 1 − terminated` (bootstrap through truncation, cut on
  success). **(pick)** **sustained-grasp** success — `P(success) ≥ 0.8` for the last 5 steps
  (= 1 s at 5 Hz), a stateful window cleared each `reset()` (so a momentary force spike does
  not terminate). Failure: out-of-bounds → the safety latch (not termination); dropped
  object → probability falls → truncation.

### Calibrate before hardware (pick)
- [ ] `pick_config` safety: `workspace_lo/hi` (chassis frame) + `max_force_n` — defaults
      `±0.5 m` / `50 N`. Set to the real cell before any hardware motion.
- [ ] Automated homing — NOT YET IMPLEMENTED (`_reset_robot` only prints a manual
      reminder). If wanted: add a `cfg.home_ee_pose` field to `MmtEnvConfig` and call
      `env.move_to_posture(pose)` from `_reset_robot` (the method already exists and works
      in loopback — it's just not wired into `reset()`). Until then, homing each episode
      is a manual step.
- [x] Object position — now a live per-reset estimate (`estimate_object_pose_on_reset`
      + `_estimate_object_pose()`), replacing the fixed `OBJECT_POSITION` stand-in; see
      "Locked-in decisions" above. Still TODO: a `random_steps` warmup for the actor.

### Verify → run

First launch the sim once: `cd <mmt_zebase> && bazel run //mmt/zebase/launch:tzkm0004_loopback`,
then in the visualizer **Processes** panel click **Start** on `zzk_api_server` (binds `:8888`).
Test scripts live in `src/ptr/tests/`, each scoped to one concern (all accept
`--robot loopback` or `--robot <real robot profile>` unless noted):

- [ ] **Command interfaces** (no learner, no task reward):
      `test_command_sending.py --robot loopback [--dry-run]`. Four phases in sequence
      (each gated by a human confirmation): arm twist (`send_command`), arm pose
      (`send_position_command` + a compliant-path smoke test), base navigation
      (`send_navigation_command` via `move_mobile_base`), gripper reset (`send_command`
      scalar path). Verifies obs→action→command→send, frame conventions, and that
      `executed_parts_reference_motions` actually echoes what was sent.
- [ ] **Reward** (real robot only — loopback has no contact physics):
      `test_success_reward.py --robot <real robot>`. Read-only grasp-success monitor
      while a human teleoperates.
- [ ] **Action attribution + buffer bookkeeping**:
      `test_action_attribution.py --robot loopback --steps 400`. Dummy random policy +
      human intervention; verifies `info["intervene_action"]`/`info["expert_control"]`
      route correctly (`transition_routing.classify_transition` — the same rule the real
      actor loop uses) and that the online/demo buffer lengths actually grow as expected.
- [ ] **Full RLPD loop** (whole pipeline, one process):
      `test_onlinerl_loop.py --robot loopback --steps 400 [--sim_intervene_prob 0.2]`.
      Real env ↔ loopback + state-only SAC + RLPD 50/50 buffers + inline learner updates.
      Defaults to `--task reach` (`GoalRegionReward`, distance-to-a-point) rather than
      `pick`, because the F/T grasp reward reads ~0 in the kinematic loopback sim (no
      contact physics) — `reach` is what actually proves RLPD learns through the full
      real-env stack; `reach2d` (`sims/reach2d_env.py`) is a separate, algorithm-only 2D
      toy, unrelated to the real env. Pass `--task pick` for a real-robot run. The default
      safety box (±0.5 m) may trip immediately if it doesn't match the arm's real
      chassis-frame position — `test_command_sending.py`'s twist phase is how you'd find
      that out first.
- [ ] **Crash-resume** (run before trusting it on an actual robot session):
      `test_crash_resume.py --robot loopback --steps 400`. Snapshots agent + both buffers
      every episode, simulates a crash, restores from disk, asserts the buffers and the
      restored policy match exactly.
- [ ] Collect teleop **demos** in the same obs/action encoding → seed the demo buffer
      (fill `pick_config.demo_paths`).
- [ ] Autonomous RLPD (state-only, CPU) → validate learning → then enable interventions.

### Interventions — status
Fully wired and no longer blocked: `pick_config.normalize_action` (and
`reach_config.normalize_action`) read the real `executed_parts_reference_motions` ring
from `receive_status()` (teleop-sourced samples' `chassis_V_tcp`), not the old
`parts_action` placeholder that never matched the actual key/shape. Validate on hardware
via `test_action_attribution.py`.

---

## Assembly — future development

**State = `pose(6) + twist(6) + wrench_latent(L)`.** The wrench trajectory is NOT fed to
the policy raw: a **pretrained wrench encoder** compresses the `(T×6)` tared tool-frame
window into an `L`-dim latent that is concatenated into the flat state.

> **Design call — frozen, env-side encoder.** The encoder is pretrained offline and
> **frozen**; it runs env-side on the actor PC's GPU inside `assemble_state`, so the stored
> transition already carries the latent and the learner does plain state-only SAC — no
> agent change, mirrors picking. *(Alt: an agent-side encoder ingesting the raw window for
> end-to-end fine-tuning — heavier "pixels"-style path; defer unless the frozen latent
> underperforms.)*

**Sequence:** (0) pretrain encoder → (1) env features (SO(3) twist, wrench window
transform+tare, tare in `reset`) → (2) `assembly_config` wiring (encoder load,
`assemble_state`, action, reward) → (3) demos + training → (4) run.

### `models/wrench_encoder.py` (new)
- [ ] Encoder arch over a fixed `(T=40, 6)` tared tool-frame window → `L`-dim latent
      (1D-CNN / TCN or small transformer; `L ≈ 8–16`). Deterministic, batched.
- [ ] `load_pretrained(ckpt) -> encoder` (frozen, eval) + `encode(window) -> latent`.
      Keep it JAX/Flax to match the SAC stack; must be sub-ms at 5 Hz on the actor GPU.

### `scripts/pretrain_wrench_encoder.py` (new)
- [ ] Build a wrench-trajectory dataset from teleop / demo logs (tared tool-frame windows).
- [ ] Self-supervised objective (masked reconstruction / forward-prediction / contrastive)
      or supervised on contact-phase labels → train + export checkpoint.
- [ ] Validate the latent separates contact states (linear probe / t-SNE) before using it.

### `envs/mmt_online_rl_env.py` (modify)
- [ ] `twist_feature` → **SO(3)** proper rotation-delta angular velocity (was pick item 1.6);
      turn twist **ON** for assembly.
- [ ] `ft_feature(frame="gripper_tip", mode="window")` → return a **fixed-length `(T,6)`**,
      **tared**, **tool-frame** window: resample/pad the N-sample sensor buffer, transform
      sensor→tool (`rewards/utils.wrench_tool_to_chassis`-style), subtract the reset tare.
- [ ] `reset()` → capture the **wrench tare** baseline (arm settled, no contact) and store
      it; `ft_feature` subtracts it. (Shares the pick `reset()` work.)
- [ ] Surface the raw fixed window in `structured` obs so a task's `assemble_state` can feed
      the encoder — env stays task-agnostic (latent lives in the task config).
- [ ] Mixed-scale state (pose / twist / latent): confirm the SAC `LayerNorm` suffices, else
      add per-component running normalization (the old `_normalize_state`, now relevant).

### `config/assembly_config.py` (new)
- [ ] `env_config = MmtEnvConfig(state_dim = 6 + 6 + L, arm_action_dim = 6,
      command_mode = "velocity"|"position", gripper_control = "fixed",
      ft_frame = "gripper_tip", ft_mode = "window", ft_steps = 40, twist ON)`.
- [ ] Load the pretrained encoder once (module-level) via `models/wrench_encoder`.
- [ ] `assemble_state(env, structured)` = `concat(pose_feature, twist_feature,
      encoder.encode(ft_feature(..., "gripper_tip", "window")))`; assert `len == state_dim`.
- [ ] `denormalize_action(env, action)` for 6-DoF insertion (twist or pose-delta; scale by
      per-axis `MAX_SPEED` / `MAX_ANG_SPEED`) + `normalize_action` inverse for interventions.
- [ ] `make_reward()` → insertion-success classifier; `hyperparams`; `demo_paths`.

### `rewards/insertion_success_classifier_state.py` (new, if not already present)
- [ ] Insertion success from the tared tool-frame wrench window + insertion depth (pose
      gate). Reuse `rewards/base.py` + the tool-frame transform in `rewards/utils.py`.

### `training/mmt_online_rl.py` (mostly unchanged)
- [ ] `--task assembly` already works via dynamic import; a frozen env-side encoder ⇒ flat
      larger state ⇒ `make_sac_state_agent` needs **no** change — just verify `state_dim`
      flows through.
- [ ] Ensure demos are encoded with the **same** frozen encoder (latent in the stored
      state) — preprocess demo pickles through `assembly_config.assemble_state`, or encode
      at load. Then seed the demo buffer from `assembly_config.demo_paths`.
- [ ] *(later)* optional agent-side encoder path for fine-tuning — a "pixels"-style
      `StateEncoder` ingesting the raw window; only if the frozen latent underperforms.

### Demo collection (new/existing script)
- [ ] Collect teleop **insertion** demos in the same obs/action encoding (encoder latent +
      6-DoF action) → seed the demo buffer; point `assembly_config.demo_paths` at them.

### External dependency (`mmt_zebase`)
- [ ] **Transformed wrench buffer** — expose a tool-frame **tared** buffer server-side (for
      `wrench_at_TCP`), or expose `chassis_T_arm_force_sensor` + tare so ptr transforms it;
      confirm buffer tared-vs-raw. Today only `left/right_arm_wrench_buffer` (N,6, **sensor
      frame**) is exposed. `TODO[mmt-zebase]`

---

## Suggested next step
Episode logic + safety is **complete** (`_is_safe` + expert takeover, `reset()`, tare,
`_compute_terminated`). Object pose is now a live per-reset estimate rather than a manual
calibration step (see "Locked-in decisions"). Next: **calibrate** `pick_config` safety
(`workspace_lo/hi`, `max_force_n`), then run the **loopback integration** (Verify → run) to
exercise the full stack — obs/action/reset/timing/agentlace + the workspace safety latch.
