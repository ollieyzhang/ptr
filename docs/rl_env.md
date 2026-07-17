# Online RL env — `MmtOnlineRlEnv` — remaining work (picking first)

Living checklist for the real-world online-RL **picking** run (hil-serl / RLPD,
state-only). Completed phases have been pruned; what's below is what's left.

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
- **Object pose:** fixed for now → state-only picking is viable. (Vision / object-pose
  feature added later.)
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

## Pick — remaining checkpoints

### Episode logic + safety (required before any hardware motion)
- [ ] `_is_safe` — workspace bounds + `|F|` limit → clamp/abort.
      **SAFETY-CRITICAL — must land before any hardware motion.** `TODO[mmt-zebase]`
- [ ] `reset()` — home arm, open/settle gripper, re-tare F/T, (re)present object,
      capture reward baseline. `TODO[mmt-zebase]`
- [ ] **F/T tare** — solve **first** (the grasp-success reward reads payload weight, which
      is meaningless without a zeroed baseline). Capture the wrench baseline at a known
      **no-contact / no-payload** pose (not wherever `reset()` lands), store it, and have
      the reward's F/T read subtract it. Establishes the tare mechanism the assembly
      wrench-window reuses. `TODO[mmt-zebase]`
- [ ] `_compute_terminated` — success via `reward_fn.is_success` (grasp [+ lift]);
      failure (dropped / out-of-bounds); truncation already handled. `TODO[gym-env]`

### Verify → run
- [ ] Dry-run: learner `fake_env=True` + real-robot actor with **learning disabled** —
      verify obs/action shapes, live reward signal, safety trips, control rate.
- [ ] Collect teleop **demos** in the same obs/action encoding → seed the demo buffer
      (fill `pick_config.demo_paths`).
- [ ] Autonomous RLPD (state-only, CPU) → validate learning → then enable interventions.

### Blocked on colleague (`mmt_zebase`)
- [ ] **Interventions** — path is fully wired (env `intervene_fn` + actor routing) but
      inert: reconcile `pick_config.normalize_action` with the **real** `parts_action`
      format once the commit is merged (current `parts_action[<arm>_arm]["translation"]`
      parsing is a placeholder that does NOT match the actual key/shape/units). Not needed
      for autonomous picking. `TODO[mmt-zebase]`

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
**`_is_safe`** (workspace + `|F|` clamp/abort) — safety-critical, gates every hardware run —
then `reset()` and `_compute_terminated`.
