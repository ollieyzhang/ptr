# `ptr`

A robot-learning codebase for **car-part assembly** on real-world robots. It unifies
three learning paradigms behind one set of shared building blocks:

- **Offline imitation** — behavior cloning, ACT, diffusion policies from demonstrations.
- **Interactive imitation** — human-in-the-loop correction (HG-DAgger / IWR).
- **Online reinforcement learning** — sample-efficient RL (SAC / RLPD) with human interventions.

The codebase is organized so that **agents, encoders, rewards, and the robot interface are
independent modules that compose**. This lets the project grow gracefully along two axes
without restructuring:

- **Representation:** state-based → vision-based → VLA.
- **Hardware:** a single Kinova arm → dual-arm → the full dual-arm mobile-manipulation platform.

`ptr` drives real hardware through [`mmt_zebase`](../mmt_zebase) (TRI's robot stack), which
provides the interfaces to collect demonstrations, read robot state, and send commands.
`mmt_zebase` is **not** an RL environment — `ptr` owns the gym wrapper, the reset routine, and
the reward function on top of it.

---

## Design principles

1. **One shared core, thin training loops.** Offline IL, interactive IL, and online RL differ
   only in *where data comes from* and *what loss runs*. They share the same env, data schema,
   encoders, buffers, reward, robot client, and teleop.
2. **Agents are pluggable.** Every policy — BC, RLPD, or a future VLA — implements one common
   interface. Training loops and environments never branch on agent type.
3. **Encoders are a dependency, not part of an agent.** Going vision-based means picking an
   encoder by config; the agent code does not change.
4. **Reward is a first-class module.** Success/reward functions (force-based, image, VLM) are
   trained and versioned independently of any policy.
5. **`mmt_zebase` lives behind one seam.** Only the `robot/` module imports it. Everything above
   is hardware-agnostic, and a fake env lets the whole stack run with no hardware.
6. **One data schema is the glue.** A single transition/episode format lets all modules stay
   independent.

---

## Repository layout

```
ptr/
├── pyproject.toml                  # installable package: `pip install -e .`
├── src/ptr/                        # the main package (see "Modules" below)
├── scripts/                        # thin CLI entrypoints (see "Scripts" below)
├── libs/                           # vendored read-only references
│   ├── hil-serl/                   # JAX reference for the RL recipe
│   └── insertion_detection/        # PyTorch force/proprio success detector (StatefulGRU)
├── sim/                            # Isaac Sim / loopback-sim configs for hardware-free dev
├── notebooks/                      # exploration & analysis
└── data/                           # recorded demos, labeled episodes, classifier checkpoints
```

---

## Modules (`src/ptr/`)

### `agents/` — learning policies
Pluggable policies, all implementing one interface in `base.py`
(`act(obs) -> action`, `update(batch) -> info`).

| Path | Corresponds to |
|---|---|
| `agents/base.py` | The `Agent` / `Policy` interface every agent implements. |
| `agents/imitation/` | Offline imitation: `bc.py`, `act.py`, `diffusion_policy.py`. |
| `agents/interactive/` | Interactive imitation: `hg_dagger.py`, `iwr.py` (intervention-weighted). |
| `agents/rl/` | Online RL: `sac.py`, `sac_hybrid.py` (discrete gripper), `rlpd.py`. |
| `agents/vla/` | *(future)* wrap a pretrained VLM/VLA backbone. |

### `encoders/` — shared representation
Perception modules used **by** agents; swapped by config.

| Path | Corresponds to |
|---|---|
| `encoders/base.py` | `Encoder` interface: `(obs) -> latent`. |
| `encoders/image/` | Image encoders: `resnet.py`, `vit.py`, pretrained loaders, spatial pooling, augmentations. |
| `encoders/proprio.py` | Proprioceptive / force-torque state encoders. |
| `encoders/backbones/` | *(future)* VLM/VLA feature extractors shared with `agents/vla/`. |

### `rewards/` — reward & success functions (first-class)
Trained and versioned independently of any policy; exposed to the env via a wrapper.

| Path | Corresponds to |
|---|---|
| `rewards/base.py` | `RewardFn` interface: `predict(obs \| episode) -> reward / probability`. |
| `rewards/force_classifier.py` | Dense per-step reward from force/proprio; wraps `libs/insertion_detection` (StatefulGRU). |
| `rewards/image_classifier.py` | Learned binary success classifier from camera views. |
| `rewards/vlm_judge.py` | VLM-based episode-level success judge (uses `scripts/success_classifier/vlm_prompt.md`). |
| `rewards/training/` | Recipes to train the above classifiers from labeled data. |

### `robot/` — the `mmt_zebase` boundary
The **only** module that imports `mmt_zebase`. Scales single → dual → mobile by config.

| Path | Corresponds to |
|---|---|
| `robot/client.py` | `RobotClient` protocol: `read_state()`, `send_command()`. |
| `robot/zebase_client.py` | Concrete implementation over `mmt_zebase` interfaces. |
| `robot/embodiment.py` | Platform description: arms (1\|2), gripper, base (fixed\|mobile), head. |
| `robot/spaces.py` | Observation/action spaces **derived** from the embodiment. |

### `envs/` — gym tasks
Gym environments built on top of `robot/`; tasks change more often than the driver.

| Path | Corresponds to |
|---|---|
| `envs/assembly_env.py` | `gym.Env` whose `reset()` / `step()` go through a `RobotClient`. |
| `envs/reset.py` | Reset routine: move-to-home + fixture/part randomization (owned by `ptr`). |
| `envs/fake_env.py` | No-hardware env for development, CI, and the RL learner node. |
| `envs/wrappers/` | `relative_frame.py`, `quat2euler.py`, `obs_flatten.py`, `chunking.py`, `reward_wrapper.py`, `intervention.py`, `gripper_penalty.py`. |

### `data/` — the shared contract
| Path | Corresponds to |
|---|---|
| `data/schema.py` | `Transition` / `Episode` format: state, images, action, reward, done, and an optional `language_instruction` (forward-compatible with VLA). |
| `data/replay_buffer.py` | Online + memory-efficient (frame-stacking) replay buffers. |
| `data/dataset.py` | Offline trajectory dataset and demonstration loading. |

### `collection/` — demonstration & label recording
Feeds both `rewards/training` and the imitation agents.

| Path | Corresponds to |
|---|---|
| `collection/teleop.py` | Teleoperation input (spacemouse/gamepad, or bridge to `mmt_zebase` teleop) → actions. |
| `collection/record.py` | Record episodes in the `data/schema.py` format; label success/fail. |

### `training/` — loops & entrypoints
| Path | Corresponds to |
|---|---|
| `training/train_imitation.py` | Offline imitation training loop. |
| `training/train_interactive.py` | Interactive imitation (HG-DAgger / IWR) loop. |
| `training/train_rl.py` | Online RL training (RLPD); orchestrates the actor/learner split. |
| `training/actor.py`, `training/learner.py` | Shared distributed actor and learner loops for online RL. |

### `configs/` — experiment registry
| Path | Corresponds to |
|---|---|
| `configs/base.py` | `DefaultConfig` defaults shared across tasks. |
| `configs/registry.py` | `CONFIG_MAPPING`: experiment name → config class. |
| `configs/tasks/<task>/config.py` | Per-task config: agent, encoder, reward, embodiment, image/proprio keys. |

### `utils/` — shared utilities
Logging (Weights & Biases), checkpointing, timers.

---

## Scripts (`scripts/`)

Thin CLI wrappers around `src/ptr/training` and `src/ptr/rewards`. The directory names match
the project's existing scaffolding.

| Path | Corresponds to |
|---|---|
| `scripts/offline_mimic/train_bc.py` | Launch offline imitation → `ptr.training.train_imitation`. |
| `scripts/interactive_mimic/train_dagger.py` | Launch interactive imitation → `ptr.training.train_interactive`. |
| `scripts/online_reinforce/train_rlpd.py` | Launch online RL → `ptr.training.train_rl`. |
| `scripts/online_reinforce/reward/rl_reward.py` | Reward source wiring for the online RL loop. |
| `scripts/success_classifier/train_classifier.py` | Train a success/reward classifier → `ptr.rewards.training`. |
| `scripts/success_classifier/vlm_prompt.md` | VLM evaluation prompt for image-based success detection. |
| `scripts/collect_demos.py` | Collect teleoperated demonstrations → `ptr.collection`. |

---

## Relationship to `mmt_zebase`

`mmt_zebase` provides the real-world robot interfaces `ptr` depends on:

- **Read state** — robot status: camera RGB-D, joint positions, gripper state, force/torque (wrench).
- **Send command** — end-effector deltas + gripper (and, later, base/head) commands.
- **Collect demonstrations** — teleoperation tooling used during data collection.

`ptr` supplies what `mmt_zebase` does **not**:

- A **gym environment** (`envs/assembly_env.py`) over the robot interface.
- A **reset** routine (`envs/reset.py`).
- A **reward / success** signal (`rewards/`).

This boundary is confined to `robot/`, so the rest of the codebase stays hardware-agnostic and
runs against `envs/fake_env.py` with no robot attached.

---

## Status

Early scaffolding. Module names and script paths above are the planned layout; implementation
is in progress.
