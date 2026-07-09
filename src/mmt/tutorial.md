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
| `run_online_rl.sh` | _(to be added)_ config/run wrapper for `mmt_online_rl.py`, like vla_foundry's `run_mmt_inference_policy.sh`. |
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

Then, **on the robot** (over SSH), activate the Python env and run the trainer
(a `run_online_rl.sh` wrapper will encapsulate this later):

```bash
ssh user@tzkmc0003.local
cd /home/user/code/ptr
# activate the env that has numpy + torch (+ cv2), and later vla_foundry
python src/ptr/training/mmt_online_rl.py \
    --zzk_api_client_path /path/to/mmt_zebase/zzk_api_client_dir \
    --robot_hostname localhost --robot_port 8888
```

`--zzk_api_client_path` must point at the mmt_zebase-built client directory on
the robot (contains `zzk_api_client.py` + `zzk_api_ctypes_client.so`) — the same
one vla_foundry uses. It is produced by the mmt_zebase Bazel target
`//mmt/zebase/clients:zzk_api_client_py`, not by ptr.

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
excluded. If you later make the learned reward load a StatefulGRU model
(`mode="learned"`), unpickling it needs `libs/insertion_detection` importable —
remove it from the exclude list in that case.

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
