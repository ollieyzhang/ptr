# Online RL for car-part assembly: from HIL-SERL to `ptr` on our robot

> Follow-up implementation guide. This turns the HIL-SERL recipe into a concrete
> build plan for **`ptr`** running on our **`mmt_zebase`** robot (a single arm of the
> dual-arm mobile platform, magnetic gripper, two wrist cameras, SpaceMouse teleop).
>
> **Development strategy:** bring the whole loop up on **object grasping first**, then
> switch the task config to **car-part assembly** (§2). Grasping validates every
> interface with a trivial reward and a solved (model-based) reset; only then do we take
> on the hard reward + contact problem.
>
> Read alongside:
> - [`../README.md`](../README.md) — the target `ptr` module layout this doc builds into.
> - [reward_classifier_main.md](reward_classifier_main.md) — the reward/success signal (the
>   thing online RL cannot run without).
> - The `mmt_zebase` control internals we depend on:
>   [compliance control](mmt_zebase_compliance_control.md),
>   [IK solvers](mmt_zebase_ik_solvers.md),
>   [CUDA collision detection](mmt_zebase_collision_detection_cuda.md),
>   [knowns/unknowns](mmt_zebase_knowns_unkowns.md).
> - Reference implementation: `libs/hil-serl/` (JAX) and `libs/rlpd/` (JAX).

---

## 1. The loop in one picture

HIL-SERL is **RLPD's learner wrapped in real-robot plumbing**, split across two
asynchronous processes. In `ptr` terms:

```
        ACTOR  (on the robot, envs/ + robot/)                 LEARNER  (GPU box, fake_env)
        ────────────────────────────────────                 ──────────────────────────────
        reset() ── move-to-home + randomize                   demo_buffer  ← ~20 teleop demos
           │        (envs/reset.py)                              +  online replay_buffer
           ▼                                                        │
        obs ── wrist imgs + TCP pose/twist + wrench                 │ 50/50 SYMMETRIC SAMPLING
           │                                                        │  (half demo, half online)
        agent.act(obs) ── EE Cartesian delta (+magnet)              ▼
           │                                                   for i in range(UTD):
        SpaceMouse? ── if human moves it, HUMAN ACTION            update critics (ensemble, min-of-subset)
           │            OVERRIDES policy  (wrappers/intervention) update actor + temperature  (once)
           ▼                                                        │
        step() ── send_command() via mmt_zebase compliant ctrl      │ publish weights every N steps
           │                                                        │
        reward ← success signal (F/T payload / classifier)  ◄───────┘  (agentlace-style net link)
           │                                              actor pulls fresh weights
        store transition ──► online replay_buffer
        if intervened ─────► demo/intervention buffer
```

The five RLPD ingredients the learner **must** keep (they are what make it
sample-efficient): symmetric 50/50 sampling, a **critic ensemble** with random-subset
min targets, **LayerNorm on the critic**, a **high UTD ratio** with critic-only inner
updates, and auto-tuned temperature. §5 is about getting these exactly right.

**The key property of this loop: it is task-agnostic.** Nothing above is specific to
grasping or insertion — the task lives entirely in *config* (which env, which reward,
which demos). That is what makes the grasping→assembly path in §2 cheap.

---

## 2. Development pipeline: grasping → assembly

We stand the loop up in two stages. **The RL loop, the robot seam, the buffers, the
agent, and the intervention path are identical across both** — only the task *config*
changes. This deliberately separates the three independent risks in the project so we
debug them one at a time.

| Risk | Stage A — Grasping | Stage B — Assembly |
|---|---|---|
| **Interface / loop** (robot seam, actor↔learner, buffers, teleop) | **This is what Stage A proves.** | Reused unchanged. |
| **Reward** | Trivial: **F/T payload detection** after magnet-engage + lift (threshold, no learning). | Hard: learned success classifier (F/T, then wrist-camera vision), §7. |
| **Contact / compliance** | Low: free-space reach + magnet engage. | High: force-controlled insertion, compliance tuning, §4.3. |
| **Reset** | **Solved** — model-based reset method (place object back to a randomized graspable pose). | Fixture-based reset + part randomization. |

### Stage A — Grasping (interface & loop validation)
Goal: **prove the entire online-RL loop end-to-end** with everything hard held trivial.
- **Reward is nearly free.** With the magnetic gripper, grasp success is directly
  observable from the wrist F/T sensor: engage the magnet, lift, and check for the added
  **payload weight** on the measured wrench. That's a threshold, not a model — a
  near-perfect classifier with zero training. A reward bug therefore cannot be what
  breaks the loop while you debug plumbing.
- **Magnet is scripted** (auto-engage on proximity/contact), so the policy action stays
  continuous EE-delta only — the "no grasp critic" simplification of §4.2.
- **Reset is not a blocker** — a model-based reset method places the object back into a
  randomized graspable pose each episode, so `envs/reset.py` calls that routine and the
  loop runs unattended for hundreds of episodes.
- **Exit criterion:** online RL improves grasp success on hardware, with SpaceMouse
  interventions flowing into the demo buffer. At that point *every interface is proven*.

### Stage B — Assembly (add reward + contact difficulty)
Goal: swap the task config; keep the machinery.
- **New task config only** (`configs/tasks/assembly/…`) — a new env wrapper chain,
  reward source, demos, and compliance params. No changes to `agents/`, `training/`,
  `data/`, or the `robot/` seam.
- **Reward gets real** — the learned success classifier (start with the already-built
  **F/T StatefulGRU**, then add wrist-camera vision), §7.
- **Contact gets real** — tune the hybrid force/position controller for the insertion
  axis, §4.3; conservative force limits first.
- **Reset** — fixture + part randomization.

Everything you build in Stage A (the two seams of §9, the faithful RLPD agent of §5, the
buffers of §8) carries into Stage B unchanged. That is the whole point of the staging.

---

## 3. What is fixed vs. what we change

HIL-SERL targets a Franka + Robotiq gripper in JAX. Everything *above the RL core* is
ours to re-implement against `mmt_zebase`. The core algorithm we keep.

| HIL-SERL assumption | Our setup | Consequence for `ptr` |
|---|---|---|
| Franka Panda, `serl_robot_infra` Flask server | `mmt_zebase` Kinova Gen3 arm, REST+WS Robot API | Rewrite the **robot seam only** (`robot/zebase_client.py`), §6 |
| Robotiq / learned parallel gripper → **hybrid SAC+DQN grasp critic** | **Magnetic gripper** (on/off) | **Drop the grasp critic.** Plain SAC/RLPD, continuous arm action only, §4.2 |
| Single fixed-base arm | One arm of a **mobile dual-arm** platform | Single-arm embodiment; **base + other arm frozen** for the task, §4.1 |
| Impedance at the joint | `mmt_zebase` **admittance / hybrid force-position** (`HybridCartesianController`) | Action = EE Cartesian delta into the **compliant** controller; compliance is our contact safety, §4.3 |
| Image reward classifier (ResNet-10) | Grasp: **F/T payload**; assembly: **two wrist cameras** + built **F/T** StatefulGRU (`libs/insertion_detection`) | Reward is a swappable module per task, §7 |
| SpaceMouse intervention | **Same SpaceMouse** | Reuse the intervention pattern; bridge to `mmt_zebase` teleop, §4.5 |
| JAX / Flax / distrax | `ptr` package (PyTorch-leaning ecosystem) | **Framework decision + faithful-RLPD checklist**, §5 |

---

## 4. Hardware-specific design decisions

### 4.1 Embodiment: one arm, base parked
Configure `robot/embodiment.py` as **single-arm, fixed-base, no head motion** for the
task (grasping first, then assembly), even though the platform is mobile dual-arm.
`robot/spaces.py` derives the obs/action spaces from this. Park the base and the unused
arm at a named posture and keep them out of the action space — the mobile/dual-arm axes
are a *later* scaling step (the README's hardware axis), not part of the first RL tasks.

### 4.2 Magnetic gripper → **no grasp critic** (major simplification)
HIL-SERL's biggest source of extra complexity — the discrete DQN "grasp critic",
`GripperPenaltyWrapper`, and the whole `sac_hybrid_*` path — exists to *learn* when to
grasp. A magnet removes that problem:

- Use **plain SAC/RLPD** (`agents/rl/sac.py` + `agents/rl/rlpd.py`), continuous
  EE-delta action only. **Skip `sac_hybrid.py` entirely** for now.
- Drive the magnet with a **scripted/binary** signal — grasping: auto-engage on
  proximity/contact; assembly: held on throughout — *not* a learned action. If you later
  want the policy to control it, add a single binary action + a small grasp penalty; but
  do not start there.

This alone cuts a large fraction of the HIL-SERL surface area.

### 4.3 Action space: Cartesian deltas into the compliant controller
Send small **6-DoF EE Cartesian pose deltas** (translation + rotation) that `mmt_zebase`
executes through its **admittance / hybrid force-position** law
(`HybridCartesianController`, see [compliance deep dive](mmt_zebase_compliance_control.md)).
The compliant outer loop is what keeps contact forces bounded while the untrained policy
explores. Concretely:

- Action = `Δpose` (scaled small, like HIL-SERL's `ACTION_SCALE`), plus the scripted magnet bit.
- For **assembly**, configure a `wrench_gain_matrix` so the insertion axis is
  **force-controlled** and the others stiff (classic hybrid selection matrices). For
  **grasping** this matters less (mostly free-space), but the same seam and controller serve both.
- Wrap policy commands with **guarded-move `EndConditions`** (F/T stop + fault
  thresholds) and keep **collision avoidance** on
  ([CUDA collision detection](mmt_zebase_collision_detection_cuda.md) feeds the QP IK).
  These three — compliance, guarded moves, collision avoidance — are our real-world safety
  envelope in place of a simulator's forgiving physics.

### 4.4 Observations
- **Proprio** (`encoders/proprio.py`): TCP pose, commanded + measured twist, and the
  **200 Hz wrench**. Wrench is highly discriminative (it is the grasp-success signal in
  Stage A and the insertion-success signal in Stage B).
- **Vision**: the two wrist RGB streams for the policy encoder and/or the reward
  classifier (`encoders/image/resnet.py`). Start **state-based** (proprio+wrench) for the
  policy to de-risk, add vision once the loop runs.

### 4.5 Teleop & intervention (the "HIL" part)
Reuse HIL-SERL's pattern in `envs/wrappers/intervention.py`: each step read the
SpaceMouse; if the operator moves it past a deadband, the **human action replaces** the
policy action and the transition is flagged and routed to the **demo/intervention
buffer**. Bridge the SpaceMouse through `collection/teleop.py` (or `mmt_zebase`'s teleop).
If you use `RelativeFrame`, remember HIL-SERL inverse-transforms the *human* action into
the policy frame — replicate that or interventions get logged in the wrong frame.
Debug this on the easy grasp task; a frame bug is far cheaper to find there.

### 4.6 Reset
`ptr` owns reset (`envs/reset.py`), and it must be **fully autonomous** — online RL does
hundreds of resets, so a human-in-the-loop reset dominates wall-clock.
- **Grasping (Stage A):** a **model-based reset method** places the grasped object back
  into a randomized graspable pose (release the magnet at a planned drop pose / re-stage
  the object). This is already solved on our side — `envs/reset.py` just calls it.
- **Assembly (Stage B):** `move_to_posture(home)` via the Robot API, then fixture/part
  randomization.

---

## 5. The RL agent — building a **faithful** RLPD

> ⚠️ This is the single highest-risk part. A "SAC + mix in demos" implementation that
> *looks* like RLPD but drops its core ingredients will train far slower or diverge. We
> have already audited a third-party port and found it unfaithful — see below.

### 5.1 Framework: JAX (decided)
We build in **JAX/Flax**, directly on **`libs/hil-serl`'s `SACAgent`** — it already
supports RLPD mode (`critic_ensemble_size=10`, `critic_subsample_size=2`,
`use_layer_norm=True`) and is battle-tested on real robots, so we *inherit* a faithful
RLPD instead of re-deriving one. Concretely:

- `ptr.agents.rl` wraps serl_launcher's `SACAgent` + `networks/actor_critic_nets.py`
  (`rlpd.py` = the RLPD-mode config over `sac.py`).
- `ptr.training` reuses its actor/learner loop + data store (agentlace).
- `ptr.encoders` reuses `vision/resnet_v1.py` (frozen pretrained ResNet) when vision is added.

The §5.2 table below is then a **validation checklist against the JAX reference**, not a
reimplementation spec.

> Do **not** use `libs/RLPD-PyTorch` as a base — it is *not* a faithful RLPD (vanilla SAC +
> symmetric sampling + LayerNorm, missing the ensemble, plus a batch-sampler bug that
> returns the same batch every call and an unclipped `log_std`). Kept only as a cautionary
> reference.

**Reward models can stay separate.** Reward is a first-class, independent module (§7): the
F/T classifier from `libs/insertion_detection` is PyTorch and may remain so, exposed to the
env behind a `predict()` interface — it need not be ported to JAX. Only the *policy* stack
is committed to JAX.

### 5.2 The ingredients and how to implement each in `agents/rl/`

| Ingredient | Correct behavior | Common wrong version to avoid |
|---|---|---|
| **Critic ensemble** | `num_qs = 10` critics (vmap/`nn.ModuleList`) | Hardcoding 2 critics (q1,q2) — that's SAC, not RLPD |
| **Target = min of a random subset** | Each update, sample `num_min_qs = 2` of the 10 critics, take `min` over that subset (REDQ) | `min(q1,q2)` over a fixed pair |
| **LayerNorm** | On the **critic only**, applied **before** the activation | LN on actor too, or after activation |
| **UTD schedule** | Loop `for i in range(UTD)`: update **critics only**; update **actor + temperature once**, after the loop | Updating actor+temp every inner iteration |
| **Actor loss** | Use **mean over the ensemble** Q for the policy objective | `min`-Q for the actor |
| **Temperature** | Auto-tuned toward `target_entropy ≈ -|A|/2`; consider `backup_entropy=False` for sparse success reward | Fixed temperature |
| **`log_std` clip** | Clip to `[-20, 2]`, tanh-squashed Gaussian | Unclipped → NaNs |
| **Symmetric sampling** | Each minibatch = **50% demo buffer + 50% online replay** | Sampling only online, or a broken sampler that returns the same batch |

`agents/rl/rlpd.py` should be a thin config over `agents/rl/sac.py` that flips
`num_qs=10, num_min_qs=2, critic_layer_norm=True` and (for sparse reward)
`backup_entropy=False`, mirroring `libs/rlpd/configs/rlpd_config.py`.

### 5.3 Distributed actor/learner
`ptr` already plans `training/actor.py`, `training/learner.py`, `training/train_rl.py`.
Mirror HIL-SERL: the **learner runs headless with `envs/fake_env.py`** (no hardware — it
only needs obs/action specs), trains, and publishes weights; the **actor** runs on the
robot, pulls weights, and streams transitions into two data stores (online + intervention).
Any typed pub/sub link works (HIL-SERL uses `agentlace`); `mmt_zebase`'s own channel
philosophy is the same idea.

---

## 6. The robot seam (`robot/`)

Only `robot/zebase_client.py` imports `mmt_zebase`. It talks to the **Robot API
(REST + WebSockets)** — see `mmt_zebase/docs/robot_api.md` and the example
`clients/zzk_api_client.py`. Implement the `RobotClient` protocol:

- **`read_state()`** → `{ wrist RGB ×2, TCP pose, commanded+measured twist, wrench,
  gripper/magnet state }`. RGB over WS/msgpack; scalars over JSON.
- **`send_command(Δpose, magnet)`** → a compliant Cartesian move: a `HybridCartesianController`
  `Action` (with the insertion-axis `wrench_gain_matrix` from §4.3) + guarded-move
  `EndConditions`. The magnet is a tool/GPIO command.
- **Rate:** run the policy at a modest rate (~10 Hz is typical for HIL-SERL) *over* the
  fast compliant inner loop — don't try to close the RL loop at control rate.
- **Fake env:** `envs/fake_env.py` returns spec-shaped zeros so the learner and CI run
  with no robot (HIL-SERL's `fake_env=True` does exactly this).

Everything above `robot/` stays hardware-agnostic — that's the seam the README promises.

---

## 7. Reward: the thing that gates everything

Reward is a **per-task, swappable module** (`rewards/`), exposed to the env via
`envs/wrappers/reward_wrapper.py`. The task config picks which reward source is wired in.

- **Grasping (Stage A):** rule-based **F/T payload detection** — after magnet-engage +
  lift, success = measured wrench shows the added object weight past a threshold. No
  learning, near-perfect, runs at control rate. This is `rewards/force_classifier.py`'s
  simplest mode (a threshold, not even the GRU).
- **Assembly (Stage B):**
  - Start with the already-built **state-based F/T StatefulGRU** (`libs/insertion_detection`,
    `rewards/force_classifier.py`) — ROC-AUC ≈ 0.99, CPU, occlusion-immune. During the
    insertion/search phase the gripper and part often occlude the target
    ([reward_classifier_main.md](reward_classifier_main.md)), which is exactly why F/T is
    the safer first reward.
  - Then add/fuse the **wrist-camera classifier** (`rewards/image_classifier.py`). Reuse
    HIL-SERL's robustness pattern: fire success only when `sigmoid(classifier) > threshold`
    **AND** a geometric/force gate holds (e.g. TCP depth past a z-threshold) — this also
    **terminates** the episode.
  - Collect labels with `collection/record.py`; train via `scripts/success_classifier/`.

A miscalibrated reward is the #1 way online RL "succeeds" while the robot does nothing
useful — validate the reward's live predictions before trusting it.

---

## 8. Data & buffers

- **Schema** (`data/schema.py`): one `Transition` format for demos, interventions, and
  online steps — the glue that lets symmetric sampling mix them.
- **Demos:** collect ~**20 SpaceMouse demos** (`scripts/collect_demos.py`) into the
  **demo buffer**. This seeds RLPD's offline half.
- **Buffers** (`data/replay_buffer.py`): an **online replay buffer** + a **demo/intervention
  buffer**; interventions append to the latter online. Each learner minibatch draws 50/50
  from the two (§5.2).

---

## 9. Scripts to build in `ptr/` (task-agnostic by construction)

The point of the module layout is that **no script names a task or a robot**. A script
takes `--task <name>`, looks the config up in `configs/registry.py` (`CONFIG_MAPPING`),
builds the env/agent/reward from it, and runs. Grasping and assembly are two *config
entries*, not two scripts. This is exactly HIL-SERL's `examples/experiments/mappings.py`
`CONFIG_MAPPING` pattern — copy it.

### The two-seam rule (how external deps stay out of scripts)
Keep the two big dependencies behind exactly two seams so scripts and task configs stay
clean and portable:

```
  scripts/*        import only  ptr.*        ← never import mmt_zebase or hil-serl directly
      │
      ├─ ptr.training.{actor,learner,train_rl}   (the reusable loop bodies)
      ├─ ptr.envs / ptr.data / ptr.configs
      │
      ├─ ptr.robot.zebase_client   ──►  the ONLY importer of  mmt_zebase
      │        (Robot API client, HybridCartesianController / EndConditions, teleop, move_to_posture, tare)
      │
      └─ ptr.agents / ptr.rewards / ptr.encoders   ──►  where  hil-serl  is reused/ported
               (SACAgent RLPD-mode, actor_critic_nets + ensemble, BinaryClassifier, resnet_v1, replay buffer, intervention wrapper)
```

So `mmt_zebase` enters only through `ptr.robot`, and `hil-serl` only through
`ptr.agents/rewards/encoders/training`. Swapping robots touches one file; swapping
frameworks touches the agent package — never the scripts.

### The scripts (thin CLI wrappers; the logic lives in `src/ptr/`)

| Script | What it runs | Reads config by `--task` | Reuses from `mmt_zebase` (via `ptr.robot`) | Reuses from `hil-serl` (via `ptr.*`) |
|---|---|---|---|---|
| `scripts/collect_demos.py` | Teleop demo recording → `data/schema` pickles | ✅ | Robot client, teleop bridge | Transition/data format, SpaceMouse-intervention logic |
| `scripts/success_classifier/collect_labels.py` | Record success/fail episodes (grasp: **auto-labeled** from F/T payload; assembly: spacebar/human) | ✅ | Robot client, wrench read | `record_success_fail` pattern |
| `scripts/success_classifier/train_classifier.py` | Train reward classifier → `rewards/training` | ✅ | — | `BinaryClassifier`, `resnet_v1`, augmentations |
| `scripts/online_reinforce/train_rlpd.py` | **The main entrypoint** — `--learner` / `--actor` | ✅ | (actor) Robot API client, compliant `Action`, guarded moves | `SACAgent` (RLPD-mode), networks, replay/data store, actor-learner loop skeleton, intervention wrapper |
| `scripts/eval_policy.py` | Load checkpoint, run N eval episodes, report success rate | ✅ | (actor) Robot API client | Agent inference |
| `scripts/offline_mimic/train_bc.py` | BC baseline / demo-seeded policy (a good first grasp policy) | ✅ | — | `BCAgent` |
| `scripts/interactive_mimic/train_dagger.py` | HG-DAgger / IWR (optional interactive-IL) | ✅ | (actor) Robot API client, teleop | HG-DAgger loop pattern |

Notes:
- **Put the loop bodies in `src/ptr/training/`, not in the scripts.** `train_rlpd.py`
  should be ~30 lines: parse `--task`, build config, dispatch to
  `ptr.training.learner.run(...)` or `ptr.training.actor.run(...)`. The actor/learner code
  is shared and task-agnostic.
- **A `--fake`/loopback path is a first-class run mode, not a separate script.**
  `train_rlpd.py --learner` already uses `fake_env`; add `--env fake` (or a config flag)
  so the actor can also run against `envs/fake_env.py` for the no-hardware dry run of §10.
- **A task = one config module.** `configs/tasks/grasp/config.py` and
  `configs/tasks/assembly/config.py` each declare embodiment, env + wrapper chain, reward
  source, encoder, agent hyperparams, image/proprio keys, and demo path — and register in
  `configs/registry.py`. Going grasping→assembly is *adding a config entry*, per §2.

---

## 10. Bring-up milestones

You do **not** need a physics sim of the task, and HIL-SERL doesn't ship one. Exercise
the loop **without risking hardware** via `ptr`'s `envs/fake_env.py` (actor+learner on
your workstation with dummy obs) and `mmt_zebase`'s **loopback / log-replay / Isaac-Sim**
run modes ([knowns/unknowns §B.0](mmt_zebase_knowns_unkowns.md)) for the `robot/` seam.

> **Chosen path (decided):** we skip the sim RL-benchmark step (milestone 1 below) and go
> straight to Stage A grasping bring-up. Two caveats to keep in mind:
> 1. The **`fake_env` dry run (milestone 2) is NOT simulation** — it's a zero-hardware
>    plumbing harness (actor↔learner weight sync, buffer fill, symmetric sampling,
>    transition serialization). Keep it; it catches loop bugs before the robot is in play.
> 2. **`make_sac_agent` (`agents/rl/sac.py`) is on the grasping critical path regardless of
>    sim** — it must be implemented before the grasping *learner* runs. Skipping sim just
>    means it gets first validated on the robot instead of on a benchmark, so lean on the
>    §5.2 `assert_faithful_rlpd` checklist and serl_launcher's trusted agent to keep agent
>    risk low.

| Phase | # | Milestone | Depends on |
|---|---|---|---|
| **0 — Algorithm & plumbing (no hardware)** | 0 | Read the RLPD paper; run `libs/rlpd` in sim to learn the learner core | — |
| | 1 | Faithful RLPD/SAC in `agents/rl`, validated on a sim benchmark vs JAX numbers | §5 |
| | 2 | Learner + actor loop on `fake_env` — buffers fill, weights sync, interventions route | §5.3, §8 |
| **A — Grasping (interface & loop validation)** | 3 | `robot/zebase_client.py` against `mmt_zebase` **loopback** | §6 |
| | 4 | On hardware: teleop jog + SpaceMouse intervention safely inside guarded-move limits | §4.3, §4.5 |
| | 5 | Rule-based **F/T payload reward** live-validated | §7 |
| | 6 | Model-based reset runs unattended; ~10–20 grasp demos recorded | §4.6, §8 |
| | 7 | **Full online RL grasping converges** — every interface proven ✅ | all |
| **B — Assembly (add reward + contact)** | 8 | New `configs/tasks/assembly` config (only config changes) | §2, §9 |
| | 9 | Compliance / hybrid-force tuning for the insertion axis | §4.3 |
| | 10 | Success classifier: **F/T StatefulGRU** first, then wrist-camera vision | §7 |
| | 11 | Fixture-based reset + part randomization | §4.6 |
| | 12 | **Full online RL assembly with interventions** | all |

---

## 11. Pitfalls & safety

- **RLPD faithfulness (§5.2)** — the ensemble + random-subset-min + critic-only-UTD +
  symmetric sampling are not optional; dropping any one degrades sample efficiency badly.
- **Reward hacking** — pair the vision threshold with a force/pose gate; watch for the
  policy "succeeding" without inserting. (Grasping's F/T payload reward is hard to hack —
  another reason it's the right Stage-A validation.)
- **Safety without a sim** — the untrained policy *will* push into contact. Compliance
  (admittance), guarded-move `EndConditions`, and collision avoidance are the envelope;
  set conservative force thresholds and `ACTION_SCALE` first, and keep the SpaceMouse
  intervention live — early interventions are literally your training signal.
- **Keep external deps behind the two seams (§9)** — the moment `mmt_zebase` or `hil-serl`
  is imported from a script or a task config, task-agnosticism is lost.
- **Wall-clock** — autonomous reset and a fast, reliable reward dominate real throughput
  far more than GPU speed.
- **Scope creep** — resist the mobile base, second arm, and learned gripper until the
  single-arm loop closes. They are the README's *later* scaling axes.

---

*This is a `ptr` planning doc; module/script paths follow the layout in
[`../README.md`](../README.md), which is scaffolding under active implementation.*
