# Prerequisites: Setup

You need two machines running ptr, and they can be the same machine:

| Role | Needs | JAX extra |
|---|---|---|
| **Learner PC** | a GPU is recommended (the learner does ~30-70 gradient updates/s on GPU), no robot connection | `gpu` |
| **Robot PC** (tzkm0004 / tzkmc0003) | the robot; runs the actor and the viewers | `cpu` (the actor only does tiny inference) |

A single-box setup (learner and actor both on the robot PC, `--ip localhost`) also works; the code docstring in
`src/ptr/training/mmt_online_rl.py` describes it and how to pin CPU cores with `taskset`.

## 1. Clone with submodules

```sh
git clone <ptr repo URL> ptr
cd ptr
git submodule update --init libs/hil-serl libs/diffusion_policy
```

Initialize the submodules **by path**. `--recurse-submodules` or `--recursive` would also pull `libs/genesis_gs_sim` (about 2 GB plus
Git LFS), which only imitation learning needs.

| Submodule | URL (see `.gitmodules`) | Used for |
|---|---|---|
| `libs/hil-serl` | TRI GitHub, `yan-zhang/hil-serl` | `serl_launcher` (SAC/RLPD) and `agentlace` (actor/learner transport); installed editable by `pyproject.toml` |
| `libs/diffusion_policy` | `github.com/real-stanford/diffusion_policy`, pinned | only the imitation-learning code ({doc}`imitation_learning`) |
| `libs/genesis_gs_sim` | TRI GitHub, `yan-zhang/genesis_gs_sim` (from another team member's upstream), pinned | only the imitation-learning simulator; **optional and large** (about 2 GB plus Git LFS) |

> **To confirm (Yan):** `hil-serl` is meant to move to a team-owned location. Update `.gitmodules` and the pin when it does.

To reproduce a past result, check out the ptr **tag** first, then update the submodules (`git checkout place_small-v9 &&
git submodule update --init libs/hil-serl`). The tags were rewritten on 2026-12-16 so they only reference `hil-serl`.

## 2. Install with uv

ptr needs Python 3.10 exactly and is run as scripts (`uv run python ...` from the repo root), not installed as a package.
Pick **exactly one** JAX backend per machine; `cpu` and `gpu` conflict:

```sh
uv sync --extra gpu     # learner PC with an NVIDIA GPU
uv sync --extra cpu     # robot PC, or a laptop
uv run python -c "import jax; print(jax.__version__, jax.devices())"   # expect 0.4.35
```

- `pyproject.toml` pins `exclude-newer = 2024-11-01`, so the whole tree resolves to versions from the hil-serl era.
- `torch` is the CPU wheel on purpose: the reward models run on CPU and the GPU belongs to JAX.
- **Blackwell GPUs (RTX 50xx):** JAX 0.4.35's `ptxas` cannot target sm_120, so a newer JAX
  is needed (the upgrade has not been applied to `pyproject.toml`).
- A check done while writing this guide: `uv lock --check` and `uv sync --frozen --dry-run` succeed for both extras. A real
  install was not tried.

## 3. The robot PC has no internet

Install through a reverse tunnel and proxy from your own PC, then `uv sync --frozen` on the robot. The exact steps are in
{doc}`install_jax_env_on_robot`. Related facts:

- The `libs/diffusion_policy` URL is public GitHub, which the robot PC cannot reach; the robot does not need that
  submodule (it is excluded from the deploy, see below).
- The robot PC needs `~/code/ptr` (the default deploy target) and its own `uv` environment.

## 4. Get the code onto the robot PC

`src/mmt/deploy_to_mmt_robot.sh` rsyncs ptr to `~/code/ptr` on the robot, excluding data and outputs
(`src/mmt/deploy_exclude.txt`). It uses `rsync --delete` (without `--delete-excluded`), so robot-side outputs survive.

```sh
src/mmt/deploy_to_mmt_robot.sh --dry-run tzkmc0003.local     # always look at the file list first
src/mmt/deploy_to_mmt_robot.sh tzkmc0003.local
```

The script's `ROBOT_USER` is `user` and the target is `/home/user/code/ptr`; edit them if your robot differs.

```{admonition} Who runs the deploy
:class: warning
Deploying overwrites code on a shared robot. Do it only for a robot you are allowed to change, and run `--dry-run` first.
```

## 5. Things that are specific to the original author's setup

These defaults will be wrong for you. Pass flags or edit the file (details in {doc}`robots` and {doc}`run_training`):

| Where | Default | Replace with |
|---|---|---|
| `run_learner.sh` `--remote_host/--remote_user/--remote_repo_root` | `tzkm0004.local`, `user`, `/home/user/code/ptr` | your robot's host, user, repo path |
| `run_actor.sh` and `mmt_online_rl.py` `--ip` | `yan-pc.local` | the learner PC's hostname or IP |
| `robots.yaml` `zzk_api_client_path` | `/home/user/...runfiles/...` and, for loopback, `/home/yanzhang/...` | the runfiles directory on your machine |
| `src/ptr/utils/*.sh` log paths | `~/nas-1/yan/...` | your own storage location |

## Verify

```sh
uv run python src/ptr/training/mmt_online_rl.py --help | head      # imports jax, hil-serl, the envs
bash -n src/ptr/training/run_learner.sh src/ptr/training/run_actor.sh src/ptr/training/eval_actor.sh
```
