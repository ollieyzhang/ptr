---
name: ptr-onlinerl
description: Guide for using the ptr codebase to reproduce and run online RL (SAC/RLPD, Jump-Start RL, HIL-SERL) for the car-part place tasks (place_small, place_middle_cam, place_large_cam) on the tzkm0004 and tzkmc0003 robots through mmt_zebase, plus the diffusion-policy imitation-learning pipeline. Use when someone asks how to set up ptr, run a learner/actor/eval, pick the matching mmt_zebase branch or tag, test in loopback, find a trained checkpoint, or debug a ptr run.
---

# ptr: online RL for car-part assembly on mmt_zebase

You are helping a TRI teammate use `ptr`. Be a guide, not an autopilot: explain what a command does before
running it, prefer reading the repo's own files over assuming, and never claim something works without checking.
If a path, host or name below does not match what you see in the repo, trust the repo and tell the user.

## Ground rules (safety first)

- `ptr` drives real robots (tzkm0004, tzkmc0003). **Never start an actor, an eval, a reset, or any command that moves a
  robot without the user's explicit go-ahead**, and prefer loopback first. Read-only checks (SSH `ls`, log reads) are fine.
- **Do not run the robot deploy or restart step yourself** (`src/mmt/deploy_to_mmt_robot.sh`, restarting mmt_zebase
  processes). Tell the user the exact command and let them run it. Always suggest `--dry-run` first.
- Do not edit `mmt_zebase` (the robot stack) unless the user explicitly asks. Make changes in `ptr`.
- Do not commit data, checkpoints, demonstrations or replay buffers. They are untracked on purpose.
- Say plainly what you verified and what you did not. Do not invent results.

## Repo map (`src/`)

| Path | What it is |
|---|---|
| `src/ptr/config/` | Per-task settings: `place_small_config.py`, `place_middle_cam_config.py`, `place_large_cam_config.py`, `robot_config.py`, `robots.yaml` (robot profiles) |
| `src/ptr/envs/` | Gym envs over mmt_zebase: `mmt_online_rl_env.py` (base) and one env per task; `seat_pose_reset.py` |
| `src/ptr/rewards/` | Success/reward models (`place/` holds the GRU, F/T and vision classifiers) and reward tooling |
| `src/ptr/training/` | Entry points: `mmt_online_rl.py` (SAC/RLPD actor+learner), `mmt_online_rl_jumpstart.py` (Jump-Start RL), `mmt_online_rl_eval.py`, `mmt_online_rl_reward_labeling.py`; launchers `run_learner.sh`, `run_actor.sh`, `eval_actor.sh`; imitation learning `mmt_online_il*.py` |
| `src/ptr/tests/` | Smoke tests and live viewers (`reward_viewer_while_learning.py`, `pose_action_viewer_while_learning.py`, `plot_onlinerl_loop*.py`) |
| `src/ptr/utils/` | Reward-labeling and log-download helper scripts |
| `src/mmt/` | Robot-side deploy/run scripts (`deploy_to_mmt_robot.sh`, `deploy_exclude.txt`) |
| `libs/hil-serl/` | HIL-SERL (`serl_launcher`, `agentlace`), installed from this folder by `pyproject.toml` |
| `libs/diffusion_policy/` | Submodule used only by the imitation-learning code (`mmt_online_il_dp.py`) |
| `libs/genesis_gs_sim/` | Optional, large submodule (about 2 GB plus Git LFS): the simulator for the imitation-learning pipeline; initialize only when asked to do imitation learning |

Documentation lives in the separate `ptr_doc` repo (ask the user for its location if the README does not link it).
Read it before re-deriving anything about IK, compliance control, hardware, or the online-RL design.

## Setup

- Python 3.10, managed with `uv`. Pick exactly one JAX backend per machine:
  `uv sync --extra cpu` (robot/actor PC) or `uv sync --extra gpu` (learner PC with a GPU).
- Initialize the submodules **by path**: `git submodule update --init libs/hil-serl libs/diffusion_policy`. Do not use `--recursive`: it would also
  pull `libs/genesis_gs_sim` (about 2 GB plus Git LFS), which only imitation learning needs.
- The robot PC cannot reach PyPI; see the install notes in `ptr_doc` for the offline route.
- Run entry points from the repo root with `uv run python ...` (scripts add the repo root to `sys.path`).
- Torch (reward models) runs on CPU; JAX owns the GPU.

## The two codebases must match: ptr <-> mmt_zebase

`ptr` talks to `mmt_zebase` over its ZZK API, and the controller gains are part of the experiment.
Use the `onlinerl` branch of `mmt_zebase` and check out the **tag** for the experiment you reproduce:

| mmt_zebase tag | Meaning |
|---|---|
| `ptr-place_small-v4` / `ptr-place_small-v9` | place_small v4 (plain SAC, 3D, fixed start) / v9 (Jump-Start, 4D, random start) |
| `ptr-place_large-v2.1` | place_large v2/v2.1 (Jump-Start, 4D, fixed start) |
| `ptr-place_middle_cam-gains`, `ptr-place_large_cam-gains` | controller gains the cam tasks are run with (tzkmc0003 map/site) |
| `ptr-place_large_cam-demo-gains` | gains for collecting demonstrations (color-marker experiment) |
| `ptr-switch-to-tzkm0004` | switch to tzkm0004: map `20261117_143116_yan`, middle_cam gains |
| `ptr-place_small-gains-tzkm0004`, `ptr-place_middle-gains-tzkm0004`, `ptr-place_large-gains-tzkm0004` | per-task gains on tzkm0004 |
| `ptr-place_small-no_robustness` | place_small setup before the pose-error robustness changes |
| `ptr-baseline-fixed_grasp` | state-machine insertion baseline with a fixed grasp |

(These names are the original ptr tags; the `onlinerl` branch carries them. If `git tag` shows something different,
trust it.) The `place_middle_cam` and `place_large_cam` configs define `ZEBASE_GAINS_TAG` (override with `PTR_ZEBASE_GAINS_TAG`,
or `--gains_tag TAG` on `run_learner.sh`, `run_actor.sh` and `eval_actor.sh`; **on tzkm0004 pass the tzkm0004 tag**, e.g. `ptr-place_middle-gains-tzkm0004`) and a `check_zebase_gains` check that compares the mmt_zebase checkout with that
tag. `place_small` has no such check, so for it make sure the right tag is checked out yourself.
Point ptr at the checkout with `ZEBASE_ROOT=/path/to/mmt_zebase`. **If the check reports a mismatch, stop and fix the
checkout; do not silence it with `PTR_SKIP_ZEBASE_GAINS_CHECK=1` unless you are debugging.**

## ptr tags and their mmt_zebase partners

ptr keeps one tag per reproducible training setup. Check out the ptr tag **and** the paired mmt_zebase tag:

| Task | ptr tag | mmt_zebase tag (controller gains / setup) |
|---|---|---|
| place_small | `place_small-v9` (Jump-Start RL, 4D action, random start, no vision; base setup of the cam tasks) | `ptr-place_small-v9` |
| place_middle_cam | `place_middle_cam_ftvisionfrozen_posenorm` (joint F/T + vision encoder, pose normalization, 200-step episodes) | `ptr-place_middle_cam-gains` (tzkm0004: `ptr-place_middle-gains-tzkm0004`) |
| place_large_cam | `place_large_cam_posenorm` (bigger hole-B crop box, `large_box2` classifier, `joint_tcn_w5_20261124_box2` encoder) | `ptr-place_large_cam-gains` (tzkm0004: `ptr-place_large-gains-tzkm0004`) |

Read the tag message (`git show <tag>`) for the exact setup of each run.

Building mmt_zebase: use `bazelisk` (a bare `bazel` on some machines is a very old version and fails).
Fetch tags with `git fetch --tags --force` if a tag looks stale.

## Robots and loopback

- Profiles are in `src/ptr/config/robots.yaml` (`tzkm0004`, `tzkmc0003`, `loopback`). Select with `--robot NAME`.
  Any field can be overridden: CLI flag > env var (`ZZK_API_CLIENT_PATH`, `ROBOT_HOSTNAME`, `ROBOT_PORT`) > file.
  **The committed `zzk_api_client_path` values are machine-specific. Check and adjust them for the user's setup.**
- Loopback (no hardware, kinematic only, so contact/force rewards read about zero): from the mmt_zebase checkout run
  `bazelisk run //mmt/zebase/launch:tzkm0004_loopback`, then start `zzk_api_server` (:8888) in the visualizer Processes
  panel. It validates plumbing, not grasp or insertion learning.
- SpaceMouse teleop in loopback needs the spacenavd bundled with mmt_zebase (1.2), not the system 0.7.x; the symptom of
  the wrong one is garbage device ids and dropped events.

## Typical workflows

1. **Smoke test in loopback** (always first): start loopback, then run the actor/eval with `--robot loopback`.
2. **Train (two machines)**
   - Learner PC: `src/ptr/training/run_learner.sh <ckpt_dir> [opts] -- --task <task>`
   - Robot PC: `src/ptr/training/run_actor.sh <ckpt_dir> --task <task> --robot <robot> --ip <learner_host>`
   - Use the same `<ckpt_dir>` and `--train_script` on both. Use `mmt_online_rl_jumpstart.py` as the train script for
     Jump-Start RL. Extra flags go after `--` (e.g. `--actor_max_steps`).
   - **The script defaults (learner host `yan-pc.local`, robot host `tzkm0004.local`, robot user and repo root) belong to
     the original author's setup; pass `--ip`, `--remote_host`, `--remote_user`, `--remote_repo_root` for yours.**
   - **`--task` is required** and must be a config name (`place_small`, `place_middle_cam`, `place_large_cam`);
     `mmt_online_rl.py` stops with a clear error otherwise.
3. **Evaluate a checkpoint** (single process on the robot PC, no learner):
   `src/ptr/training/eval_actor.sh <ckpt_dir> --task <task> --robot <robot> -- --episodes N`.
4. **Demonstrations / reward labeling**: see `ptr_doc` and `src/ptr/utils/` (`reward_labeling_phase.sh`,
   `assembly_reward_*.sh`). Demos are not part of the repo.
5. **Imitation learning (diffusion policy)**: `src/ptr/training/mmt_online_il*.py`; needs the `libs/diffusion_policy` submodule and,
   for the simulator, the optional `libs/genesis_gs_sim` submodule (`git lfs install`, then
   `git submodule update --init libs/genesis_gs_sim`, then `./scripts/setup/sync_env.sh` inside it: its own Python 3.12 environment).
   The IL scripts are run with that environment's python (`libs/genesis_gs_sim/.venv/bin/python`), not the ptr 3.10 one.
   `genesis_gs_sim` is another team member's project; upstream is `github.com/yukinori-kurahashi-tri/genesis_gs_sim`.
6. **Models**: the release shares the **success classifiers** (place_small v9 F/T, one F/T classifier trained on middle and large
   demonstrations, and the vision + F/T classifiers for middle and large) and the frozen **policy-side encoders** of the three tasks, in the
   repo's `data/success_classifier/<task>/` and `data/contact_encoder/<task>/` folders (Git LFS, on `main` only; `git lfs install` first; each folder has a
   README.txt; the F/T classifier trained on middle and large demonstrations is `place_middle_large`). **Policy checkpoints are not part of the release**:
   train the policy from scratch.

## Reproducing a result: checklist to walk the user through

1. Which task and which result (tag in the table above, or checkpoint)?
2. mmt_zebase on branch `onlinerl`, tag checked out, built and running (loopback or robot); gains check passes.
3. ptr deps installed for the right backend; submodules initialized.
4. Robot profile in `robots.yaml` correct; map/site and demonstration for the task present on the robot.
5. Loopback smoke run succeeds before any real-robot run.
6. Learner and actor launched with matching `<ckpt_dir>`, task, train script, and reachable `--ip`.
7. Watch the live viewers (reward, pose/action, loop plots). Stop on anything unexpected; Ctrl+C stops the viewers too.

## Debugging pointers

- Gains check mismatch: wrong mmt_zebase tag checked out (see above).
- Connection refused / hangs at start: `zzk_api_server` not running or wrong `--robot` / hostname / port.
- Actor cannot reach learner: wrong `--ip`, firewall, or learner not started first.
- Import errors for `serl_launcher` / `agentlace`: submodule not initialized or `uv sync` not run with an extra.
- Reward always about 0 in loopback: expected, loopback has no contact physics.
- Eval of a residual checkpoint with the plain eval script (or vice versa) silently runs the wrong behavior: match the
  eval script to the training script.
- When unsure, read the module docstring of the script in question; most entry points document their flags and protocol.
