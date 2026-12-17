# Deploying `ptr` to an mmt_zebase robot

This folder holds the scripts that push the `ptr` project onto a real
mmt_zebase robot so the online-RL code can run there. It mirrors how
`vla_foundry_internal` deploys its policy (`examples/deployment/`).

For the system design (trainer, rewards, frames), see
[`docs/mmt_zebase_online_rl_main.md`](../../docs/mmt_zebase_online_rl_main.md)
and [`docs/mmt_zebase_online_rl_pick.md`](../../docs/mmt_zebase_online_rl_pick.md).

---

## The mental model: code runs *on the robot*

Deployment here is **not** standing up a separate server. It's a client/server
split where both sides live on the robot's onboard computer:

- **Server = mmt_zebase.** The robot runs the mmt_zebase process graph (a Bazel
  `mmt_launch` target, e.g. `tzkmc0003`), which includes `zzk_api_server_process`
  listening on **port 8888**. That process exposes robot state (images, poses,
  joints, wrench, gripper) and accepts commands — the interface our
  `OnlineRLTrainer` talks to.
- **Client = ptr (this project).** We `rsync` the `ptr` Python code to the robot
  and run `src/ptr/training/mmt_online_rl.py` **on the robot**, connecting to the
  local ZZK API at `localhost:8888`.

So "deploy" = copy our code to the robot with `rsync`, then run it there. The
robot software itself is built/launched separately via mmt_zebase's Bazel
tooling — we do not deploy that.

---

## Files in this folder

| File | Purpose |
|---|---|
| `deploy_to_mmt_robot.sh` | rsync the ptr repo to `user@<robot>:/home/user/code/ptr`. |
| `deploy_exclude.txt` | List of folders/patterns to NOT ship (data, docs, offline libs, …). |
| `run_online_rl.sh` | Config/run wrapper for `mmt_online_rl.py` (`uv run` + GPU-sharing env vars), like vla_foundry's `run_mmt_inference_policy.sh`. |
| `tutorial.md` | This document. |

---

## Usage

```bash
# 1. Preview what would be sent (transfers nothing). ALWAYS do this first.
./deploy_to_mmt_robot.sh --dry-run tzkmc0003.local

# 2. Eyeball the file list — confirm data/, docs/, sim/, offline libs are absent.

# 3. Real deploy.
./deploy_to_mmt_robot.sh tzkmc0003.local
```

Then, **on the robot** (over SSH), build the env from the lockfile and run:

```bash
ssh user@tzkmc0003.local
cd /home/user/code/ptr
uv sync --frozen                      # build .venv/ from the committed uv.lock
./src/mmt/run_online_rl.sh \
    --zzk_api_client_path /path/to/mmt_zebase/zzk_api_client_dir \
    --robot_hostname localhost
```

`run_online_rl.sh` wraps `uv run python src/ptr/training/mmt_online_rl.py`, sets
the JAX/TF GPU-sharing env vars, and defaults `--robot_hostname localhost` /
`--device cpu` (torch reward runs on CPU; JAX owns the GPU).

### Build the ZZK client directory (`zzk_api_client_path`)

`zzk_api_client_path` must be a directory holding **both** `zzk_api_client.py`
**and** `zzk_api_ctypes_client.so`. The `.py` is source; the `.so` is a Bazel
build artifact — so the source dir alone won't work. The one directory that has
both co-located is the Bazel **runfiles** dir, built once on the robot:

```bash
# in the mmt_zebase checkout ON the robot (the .so is arch-specific — build here):
bazel build //mmt/zebase/clients:zzk_api_client_example
# both files live here:
<mmt_zebase>/bazel-bin/mmt/zebase/clients/zzk_api_client_example.runfiles/_main/mmt/zebase/clients
```

This is the path pre-filled in `src/ptr/config/robots.yaml` for `tzkm0004` (adjust
the `<mmt_zebase>` prefix). The config-aware test scripts
(`src/ptr/tests/test_*.py`) read it from that profile via `--robot tzkm0004`, so
you don't pass `--zzk_api_client_path` each run — override only for a one-off.
(`run_online_rl.sh` still takes it via env/CLI.)

---

## Python environment (uv)

ptr uses **uv** (not conda) for its environment, matching vla_foundry. The env
is defined by `pyproject.toml` (intent) + `uv.lock` (exact pinned versions,
committed). The `.venv/` itself is git-ignored and **rebuilt on the robot** — it
is never rsynced (it's arch/CUDA-specific).

- **Locally:** `uv sync` builds `.venv/`; `uv run <cmd>` runs inside it.
- **On the robot (after deploy):** `uv sync --frozen` recreates the exact locked
  env. Needs network to reach the two git deps (`serl_launcher`, `agentlace`) and
  a **CUDA-12 driver** for JAX GPU (`nvidia-smi`).

This env is **online-RL only** (HIL-SERL / JAX on Python 3.10, torch on CPU). The
imitation-learning phase uses a **separate** env (vla_foundry's, Python 3.12,
torch GPU) — the two can't share a venv because their Python versions differ.

`run_online_rl.sh` exports these so JAX/TF don't grab all VRAM (override via env):

```
XLA_PYTHON_CLIENT_PREALLOCATE=false   # JAX won't preallocate ~75% of VRAM
TF_FORCE_GPU_ALLOW_GROWTH=true        # if TF touches the GPU at all
```

---

## How the filtering works

`rsync` decides what to send using **two layers**, both applied by
`deploy_to_mmt_robot.sh`:

1. `--filter=':- .gitignore'` — honors the repo `.gitignore`, so build junk,
   caches, and anything already git-ignored is skipped automatically.
2. `--exclude-from=deploy_exclude.txt` — a **deploy-specific** list for folders
   that ARE tracked in git but shouldn't run on the robot (`data/`, `docs/`,
   `sim/`, offline-only `libs/…`).

### Adding another excluded folder

Edit `deploy_exclude.txt` and add a line. Pattern rules:

- **Leading `/`** anchors to the repo root: `/notebooks/` excludes `ptr/notebooks`
  only (not a nested `notebooks/` elsewhere). **Prefer this form** for top-level
  folders.
- **Trailing `/`** means "a directory".
- **No leading `/`** matches anywhere in the tree (e.g. `__pycache__/`).

Example — also skip `configs/` and a specific lib:

```
/configs/
/libs/some_offline_lib/
```

Re-run with `--dry-run` after editing to confirm the change does what you expect.

### Keep runtime dependencies!

Only exclude a `libs/` entry the **online runtime does not import**. Today
`src/` imports nothing from `libs/` at runtime (the sole reference is a *lazy*
offline-prep import in `src/ptr/rewards/utils.py`), so both current libs are
excluded. The place-task learned reward (`PlaceSuccessClassifier`) does load a
trained StatefulGRU checkpoint, but via `src/ptr/rewards/place/insertion_gru.py`
-- a self-contained port of the model/scaler/inference code that does not
import `libs/insertion_detection` at all, so it stays excludable.

---

## Things a new user should know

- **`--delete`, but not `--delete-excluded`.** The script removes remote files
  that no longer exist locally (keeps the robot in sync with your working tree),
  but it does **not** delete *excluded* paths on the robot. That is deliberate:
  the robot writes RL outputs (checkpoints, logs) to `data/runs/`, which we
  exclude from upload — so those survive every redeploy. (vla_foundry uses
  `--delete-excluded` because its robot side is read-only; we must not.)
- **Always `--dry-run` first.** A mis-anchored pattern can silently ship a huge
  `data/` folder or skip something you need. The dry-run file list is the check.
- **Prerequisites on the robot:**
  - SSH access as `user@<robot>.local` (adjust `ROBOT_USER`/`REMOTE_DIR` in the
    script if your robot differs).
  - The mmt_zebase process graph is running (so `zzk_api_server` is up on 8888).
  - A Python env with `numpy`, `torch` (+ `cv2` for image resize); add
    `vla_foundry` once the flow-matching policy is wired in. ptr has no root
    `pyproject.toml` yet — consider adding one so the robot env is reproducible.
- **Where outputs land.** Training writes under `data/runs/` **on the robot**.
  Pull them back with a separate `rsync` (robot → workstation) when you want to
  inspect or archive them; the deploy script never downloads.
- **Frames/units are already verified**, but two runtime TODOs remain before a
  full run (see the docs): the `reset()` home-pose + F/T **re-tare** sequence,
  and exposing the 200 Hz wrench buffer to Python. The interface **smoke test**
  (`mmt_online_rl.py`'s `main()`) can run without either.
- **Paths in this script assume `ptr/src/mmt/`.** `LOCAL_DIR` is computed as two
  levels up (`../..` → repo root). If you move this folder, fix that.
