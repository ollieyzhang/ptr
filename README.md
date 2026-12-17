# ptr

Online reinforcement learning on real robots for car-part assembly. `ptr` trains a policy **on the robot** with
HIL-SERL (SAC/RLPD, Jump-Start RL, human interventions through a SpaceMouse) on the TRI MMT_Zebase mobile manipulators.
It also holds a diffusion-policy imitation-learning pipeline.

The maintained recipes are three **place** tasks, on the robots `tzkm0004` and `tzkmc0003`:

| Task | What it does | ptr tag | mmt_zebase tag (robot gains) |
|---|---|---|---|
| `place_small` | insert the small metal part, no camera | `place_small-v9` | `ptr-place_small-v9` |
| `place_middle_cam` | insert the middle part, F/T + camera reward | `place_middle_cam_ftvisionfrozen_posenorm` | `ptr-place_middle_cam-gains` (tzkm0004: `ptr-place_middle-gains-tzkm0004`) |
| `place_large_cam` | insert the large part (two holes), F/T + camera reward | `place_large_cam_posenorm` | `ptr-place_large_cam-gains` (tzkm0004: `ptr-place_large-gains-tzkm0004`) |

`ptr` drives the robot through [`mmt_zebase`](https://github.shared-services.aws.tri.global/yan-zhang/mmt_zebase) (branch
`onlinerl`) over its ZZK API. The controller gains are part of the experiment: **check out the mmt_zebase tag that matches
the ptr tag you reproduce.** The camera tasks verify this at start-up and refuse to run on a mismatch.

## Documentation

The full guide, **Online RL on TZKM**, is on the `ptr_doc` branch of this repository: [start page](https://github.shared-services.aws.tri.global/yan-zhang/ptr/blob/ptr_doc/onlinerl/index.md) (the sources are Sphinx; build the HTML site with `make html` on that branch). It covers
setup, the matching mmt_zebase stack, robot profiles, the tasks and tags, the success classifier (demonstrations and
reward models), online RL training and evaluation, imitation learning and troubleshooting.

If you use [Claude Code](https://claude.com/claude-code), open this repo and ask it how to get started: the skill
`.claude/skills/ptr-onlinerl/SKILL.md` walks through the same material.

## Quick start

```sh
git lfs install              # first: the shipped models are Git LFS files
git clone <this repo> ptr && cd ptr
git submodule update --init libs/hil-serl libs/diffusion_policy   # by path: --recursive would also pull genesis_gs_sim (about 2 GB)
uv sync --extra gpu          # learner PC; use --extra cpu on the robot PC (exactly one)
```

### Success classifier (demonstrations, labeling, training)

Only needed to retrain the reward model (new jig, new object, or a reward that is not stable). The scripts are in `src/ptr/utils/`
and are interactive. Run them in a separate virtual environment, not in the ptr uv environment: the learner trains the policy with JAX on
the GPU, while the success-classifier code is PyTorch on the GPU, and keeping them apart avoids dependency conflicts and keeps the uv
environment easy to maintain.

```sh
# 1. show and download the logs, rip, merge, preprocess and label the demonstrations
#    (interactive, seven stages; each asks [Enter]=run e=edit s=skip q=quit)
src/ptr/utils/assembly_reward_demo_preprocessing.sh

# 2. train and evaluate the classifier ("train final" writes the deployment model)
src/ptr/utils/assembly_reward_train_eval.sh
```

Once the model is trained:

1. Update the task config (`src/ptr/config/place_*_config.py`: `checkpoint_path`, `run_dir`, `warmstart` or `joint_warmstart`) to the new model folder.
2. Copy the ptr code from your PC to the robot PC with the deploy script (it ships code only and excludes `/data/`; always dry-run first):

   ```sh
   src/mmt/deploy_to_mmt_robot.sh --dry-run <robot>.local
   src/mmt/deploy_to_mmt_robot.sh <robot>.local
   ```

3. Copy the model folder to the same path on the robot PC:

   ```sh
   scp -r data/success_classifier/<task> user@<robot>.local:/home/user/code/ptr/data/success_classifier/
   ```

4. Test the classifier online on the robot PC, without running the actor (read-only: it sends no commands, so you can move the part by hand).
   It asks you to tare the F/T sensor first, then shows the live camera overlay with the success probability:

   ```sh
   uv run python src/ptr/tests/1test_success_reward.py --robot <robot> --task <task>
   ```

   Move the part through seated and not-seated states and check the prediction. Train the policy from an **empty** replay buffer afterwards.

The vision, fused and contact-encoder models have their own training scripts in `src/ptr/rewards/place/` (usage in each module docstring).
The pipeline scripts default to the author's data paths; override them with the environment variables listed at the top of each script.

### Online RL (train and evaluate a policy)

Uses the shipped success classifiers and encoders (`data/success_classifier/`, `data/contact_encoder/`).

```sh
# learner PC (starts the learner, a log sync from the robot, and a live plot)
src/ptr/training/run_learner.sh src/ptr/training/outputs/<run> \
    --remote_host <robot>.local \
    -- --task place_middle_cam

# robot PC (starts two live viewers, then the actor)
src/ptr/training/run_actor.sh src/ptr/training/outputs/<run> \
    --task place_middle_cam --robot tzkmc0003 --ip <learner host>

# evaluate a checkpoint on the robot PC
src/ptr/training/eval_actor.sh <checkpoint dir> --task place_middle_cam --robot tzkmc0003 -- --episodes 10
```

### Before the first real run

- Always pass `--task` (`place_small`, `place_middle_cam`, `place_large_cam`) and `--robot` (`tzkm0004`, `tzkmc0003`,
  `loopback`). Some usage texts still say `--task place`, and `src/ptr/config/robots.yaml` defaults to the **real** robot.
- Adjust the machine-specific defaults: the learner host (`yan-pc.local`), the robot host in the launchers, and
  `zzk_api_client_path` in `robots.yaml`. The robot SSH user (`user`) and the ptr path on the robot (`/home/user/code/ptr`)
  are the launchers' defaults (`--remote_user`, `--remote_repo_root`); leave them unless your robot PC differs.
- Run the loopback smoke test first. Loopback is kinematic (no contact), so it checks the plumbing only.
- The trained success classifiers and policy-side encoders are in `data/success_classifier/` and `data/contact_encoder/`
  (one folder per task, Git LFS: run `git lfs install` before cloning, or `git lfs pull` afterwards). They are on `main` only; the
  release tags contain the code but not the models. Site maps and demonstrations are **not in git**; see the guide for the list.

These commands move real robots. Stay at the robot with the e-stop in reach, and never skip the gains check.

## Layout

| Path | Contents |
|---|---|
| `src/ptr/config/` | per-task configs (`place_*_config.py`), `robot_config.py`, `robots.yaml` (robot profiles) |
| `src/ptr/envs/` | gym environments over the ZZK API (`mmt_online_rl_env.py` base, one env per task) |
| `src/ptr/rewards/` | reward interface and the place-task success classifiers (F/T, vision, fused) and their training scripts |
| `src/ptr/training/` | `mmt_online_rl.py` (SAC/RLPD actor and learner), `..._jumpstart.py`, `..._eval.py`, `..._reward_labeling.py`, the launchers `run_learner.sh`, `run_actor.sh`, `eval_actor.sh`, and the imitation-learning scripts `mmt_online_il*.py` |
| `src/ptr/tests/` | live viewers (reward, pose/action, loop plots), `1test_success_reward.py` (read-only live test of a success classifier) and `record_eval.sh` |
| `src/ptr/utils/` | log download, reward-labeling and reward-model training pipelines |
| `src/mmt/` | `deploy_to_mmt_robot.sh` and its exclude list |
| `libs/hil-serl/` | submodule: `serl_launcher` and `agentlace` |
| `libs/diffusion_policy/` | submodule: used only by the imitation-learning code |
| `libs/genesis_gs_sim/` | optional submodule (about 2 GB plus Git LFS): the simulator for the imitation-learning pipeline, from another team member's project. Initialize it only for imitation learning |

## Requirements

Python 3.10 (exactly), [uv](https://docs.astral.sh/uv/), and for the robot side a built `mmt_zebase`
(`bazelisk`, not a bare `bazel`). The robot PC has no internet; the guide describes the offline install.

## Status

Written for the handover on 2026-12-16. The three tags above are the reproducible states. `main` is the same code plus
this README and the Claude skill.

The imitation-learning pipeline has only been tested with vision + proprioception readings for the medium objects, in the Genesis simulator developed by Yuki (`libs/genesis_gs_sim`).
