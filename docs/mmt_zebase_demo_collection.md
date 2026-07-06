# `mmt_zebase` demonstration collection & downloading

> Sibling deep-dives in this folder:
> [compliance / hybrid-force control](mmt_zebase_compliance_control.md),
> [IK solver suite](mmt_zebase_ik_solvers.md),
> [CUDA collision-detection suite](mmt_zebase_collision_detection_cuda.md).
> For the general log-replay flow see `mmt_zebase/docs/getting_started.md` (§ *Log replay*).

Demonstrations are collected on the robot and written out as `.mmt` log files, which are
saved on the robot PC under `~/mmt_logs/logs/`. A demonstration is a `.mmt.logset` — not a
single file but a group of component files for one recording (`.data`, `.index`,
`.auxiliary_data`), so always transfer it with `logset_rsync`, which copies the whole set in
one shot.

## Passwordless SSH (one-time setup)

Every download runs over SSH, so by default it prompts for the robot account's password. Copy
your public key to the robot once and all future transfers authenticate with your key:

```sh
ssh-copy-id -i /home/<username>/.ssh/id_ed25519.pub user@<robot>.local
```

(e.g. `ssh-copy-id -i /home/<username>/.ssh/id_ed25519.pub user@tzkm0004.local`. If you don't
have a key yet, generate one first with `ssh-keygen -t ed25519`.)

## The simplest command — download one specific demonstration

```sh
bazel run @mmt_system//scripts:logset_rsync -- user@tzkm0004.local:/home/user/mmt_logs/logs/TARGET_DEMONSTRATION_NAME.mmt.logset TARGET_LOCAL_PATH
```

- `user@tzkm0004.local` — the robot's shared login (`user`) and hostname. Swap `tzkm0004` for
  your robot (TZT or TZK); use its IP instead of the `.local` name if mDNS isn't set up.
- `TARGET_DEMONSTRATION_NAME.mmt.logset` — the logset you want, under `~/mmt_logs/logs/` on the
  robot. Use the helper scripts below to find its name.
- `TARGET_LOCAL_PATH` — a local directory that already exists; the logset is copied into it.
- Run this from inside your `mmt_zebase` Bazel workspace so `@mmt_system` resolves.

## Helper scripts

Two bash scripts wrap the search and the transfer so you don't have to copy logset names by
hand. Both live in [`ptr/src/ptr/utils/`](../src/ptr/utils/):

| Script | What it does |
|---|---|
| [`show_log_list.sh`](../src/ptr/utils/show_log_list.sh) | SSHes to the robot and **lists** matching logsets. No transfer — use it to preview. |
| [`download_logs_from_robot.sh`](../src/ptr/utils/download_logs_from_robot.sh) | Searches, prints the matches, then **downloads** each one with `logset_rsync`. |

Both take the same positional parameters:

```sh
bash show_log_list.sh            [ROBOT_HOST] [DATE] [COMMENT]
bash download_logs_from_robot.sh [ROBOT_HOST] [DATE] [COMMENT]
```

- **ROBOT_HOST** — robot name, e.g. `tzkm0004` or `tzt0001` (`.local` is appended automatically).
- **DATE** — `YYYY-MM-DD`; defaults to **today**.
- **COMMENT** — a `grep` pattern matched against each logset's `#` comment tag; defaults to
  **empty**, which means *no filter* (every logset for that date).

The usual workflow is: list first to see what's there, then download.

### Examples

```sh
# List every logset collected TODAY on tzkm0004
bash show_log_list.sh tzkm0004

# List every logset from a specific date
bash show_log_list.sh tzkm0004 2026-07-06

# List only logsets whose comment matches a keyword (grep pattern)
bash show_log_list.sh tzkm0004 2026-07-06 "success*"

# Download every logset from a date (no comment filter)
bash download_logs_from_robot.sh tzkm0004 2026-07-06

# Download only the logsets whose comment matches a keyword
bash download_logs_from_robot.sh tzkm0004 2026-07-06 "success*"

# Same, from a TZT robot instead
bash download_logs_from_robot.sh tzt0001 2026-07-06 "success*"
```

`download_logs_from_robot.sh` also honors a few environment overrides (sensible defaults, so
you can usually ignore them):

```sh
# Save somewhere other than the default ~/nas-1/tzkm_logs/<DATE>/
OUTPUT_DIR=~/mydata/logs bash download_logs_from_robot.sh tzkm0004 2026-07-06

# Point at your mmt_zebase checkout if auto-detection guesses wrong
ZEBASE_ROOT=~/Documents/mmt_zebase bash download_logs_from_robot.sh tzkm0004 2026-07-06

# Use a different SSH login than the default "user"
ROBOT_USER=myuser bash download_logs_from_robot.sh tzkm0004 2026-07-06
```

*Copyright 2024 Toyota Research Institute.  All rights reserved.*
