# `mmt_zebase` demonstrations: download → training dataset

> Sibling deep-dives in this folder:
> [compliance / hybrid-force control](mmt_zebase_compliance_control.md),
> [IK solver suite](mmt_zebase_ik_solvers.md),
> [CUDA collision-detection suite](mmt_zebase_collision_detection_cuda.md).
> For general robot bringup see `mmt_zebase/docs/getting_started.md`.

End-to-end flow for turning robot demonstrations into training data:

1. **[Download](#downloading-demonstrations)** the recorded logs from the robot to your machine / NAS.
2. **[Inspect](#inspecting-a-log-replay--visualization)** a log by replaying it (optional but recommended).
3. **[Rip](#creating-the-training-dataset)** the logs into NPZ / image datasets for training.

Demonstrations are collected on the robot and written out as `.mmt` log files, saved on the
robot PC under `~/mmt_logs/logs/`. A demonstration is a `.mmt.logset` — not a single file but a
group of component files for one recording (`.data`, `.index`, `.auxiliary_data`), so always
transfer it with `logset_rsync`, which copies the whole set in one shot.

> [!IMPORTANT]
> **`conda deactivate` before running any `bazel` command below.** An active conda env puts its
> `bin/` ahead of the Bazel toolchain on `PATH` and breaks the build. This applies to every
> download / replay / ripper command in this doc.

---

# Downloading demonstrations

> **Use a wired (cable) connection when possible.** These logs are large — they include image
> recordings at ~5 Hz, so a single log is on the order of ~1 GB. Wi-Fi works but is slow and
> flaky for multi-GB transfers.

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
cd ~/Documents/mmt_zebase

bazel run @mmt_system//scripts:logset_rsync -- user@tzkm0004.local:/home/user/mmt_logs/logs/TARGET_DEMONSTRATION_NAME.mmt.logset TARGET_LOCAL_PATH
```

- `user@tzkm0004.local` — the robot's shared login (`user`) and hostname. Swap `tzkm0004` for
  your robot (TZT or TZK); use its IP instead of the `.local` name if mDNS isn't set up.
- `TARGET_DEMONSTRATION_NAME.mmt.logset` — the logset you want, under `~/mmt_logs/logs/` on the
  robot. Use the helper scripts below to find its name.
- `TARGET_LOCAL_PATH` — a local directory that **already exists**; the logset is copied into it.
- Run this from inside your `mmt_zebase` Bazel workspace so `@mmt_system` resolves.

### Source forms

| `<source>`                          | Downloads                                          |
| ----------------------------------- | -------------------------------------------------- |
| `user@host:~/logs/a.mmt.logset`     | that single remote logset                          |
| `user@host:~/logs`                  | all logsets in that remote directory               |
| `user@host:`                        | all logsets in the default dir (`~/mmt_logs/logs`) |
| `~/logs/*.logset` / `~/logs`        | local files / directory (local-to-local copy)      |

The `<destination>` must be a **local directory that already exists**.

### Useful options

| Flag                      | Meaning                                          |
| ------------------------- | ------------------------------------------------ |
| `--latest`                | Only grab the most recent matching logset        |
| `-l`, `--list`            | List matching logsets without copying (dry run)  |
| `--with_comment "<text>"` | Only logsets whose comment contains `<text>`     |
| `-p <port>`               | ssh/rsync port                                   |
| `-v`, `--verbose`         | Verbose per-step output                          |

```sh
# preview what's on the robot without downloading
bazel run @mmt_system//scripts:logset_rsync -- --list user@<robot-host>.local:

# grab just the latest log into the NAS folder
bazel run @mmt_system//scripts:logset_rsync -- \
  --latest user@<robot-host>.local: /home/yanzhang/nas-1/yan/tzkm_logs
```

## Helper scripts

Two bash scripts wrap the search and the transfer so you don't have to copy logset names by
hand. Both live in [`ptr/src/ptr/utils/`](../src/ptr/utils/):

| Script | What it does |
|---|---|
| [`show_log_list.sh`](../src/ptr/utils/show_log_list.sh) | SSHes to the robot and **lists** matching logsets. No transfer — use it to preview. |
| [`download_logs_from_robot.sh`](../src/ptr/utils/download_logs_from_robot.sh) | Searches, prints the matches, then **downloads** each one with `logset_rsync`. |

Both take the same first three positional parameters; `download_logs_from_robot.sh` accepts an
extra fourth one for the local destination:

```sh
bash show_log_list.sh            [ROBOT_HOST] [DATE] [COMMENT]
bash download_logs_from_robot.sh [ROBOT_HOST] [DATE] [COMMENT] [OUTPUT_DIR]
```

- **ROBOT_HOST** — robot name, e.g. `tzkm0004` or `tzt0001` (`.local` is appended automatically).
- **DATE** — `YYYY-MM-DD`; defaults to **today**.
- **COMMENT** — a `grep` pattern matched against each logset's `#` comment tag; defaults to
  **empty**, which means *no filter* (every logset for that date).
- **OUTPUT_DIR** *(download only)* — local destination directory; defaults to
  `~/nas-1/yan/tzkm_logs/<DATE>/`. Can also be set via the `OUTPUT_DIR` environment variable
  (the positional argument wins if both are given).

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

# Download into a custom directory (4th positional argument)
bash download_logs_from_robot.sh tzkm0004 2026-07-06 "success*" ~/mydata/logs
```

`download_logs_from_robot.sh` also honors a few environment overrides (sensible defaults, so
you can usually ignore them):

```sh
# Save somewhere other than the default ~/nas-1/tzkm_logs/<DATE>/ (same as the 4th argument above)
OUTPUT_DIR=~/mydata/logs bash download_logs_from_robot.sh tzkm0004 2026-07-06

# Point at your mmt_zebase checkout if auto-detection guesses wrong
ZEBASE_ROOT=~/Documents/mmt_zebase bash download_logs_from_robot.sh tzkm0004 2026-07-06

# Use a different SSH login than the default "user"
ROBOT_USER=myuser bash download_logs_from_robot.sh tzkm0004 2026-07-06
```

---

# Inspecting a log: replay & visualization

The easiest way to inspect a log — video, poses, forces, any channel — is to **replay it in the
loopback**, like a rosbag replay. This spins up the robot stack against the recorded data and
lets you plot/visualize any information without writing any code.

```sh
cd ~/Documents/mmt_zebase

bazel run //mmt/zebase/launch:tzkm_replay -- \
  --log_file /home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-44-52.mmt
```

- `--log_file` takes the log **base name** (includes `.mmt`, no extension — same path
  convention as the rippers below).
- `//mmt/zebase/launch:tzkm_replay` replays all logged channels with no live reprocessing. Use
  `//mmt/zebase/launch:tzkm_replay_motion_planner` if you also want the motion-planner processes
  running live on the replayed data. (For TZT robots use the `tzt_replay` targets.)

Because replay exposes every channel (RGB, depth, TCP pose, wrench/F-T, behavior status, ...)
through the normal visualization tooling, it covers all the ad-hoc plotting needs — no separate
offline plotting utility is required.

---

# Creating the training dataset

Two rippers extract training data from the downloaded `.mmt` logs:

1. **`insertion_detection_behavior_npz_ripper`** — per-timestep NPZ files (pose, twist, wrench,
   RGB, timestamp) for insertion-detection training.
2. **`image_ripper`** — left / right / depth image recordings from the same log.

Both live in `//mmt/zebase/rippers` and are run from the `mmt_zebase` repo root.

A follow-up helper, **`merge_timesteps_to_episode.py`** (same `//mmt/zebase/rippers` folder),
then collapses the NPZ ripper's per-timestep files into one NPZ per episode — the shape the
`insertion_detection` repo expects. See [below](#merging-per-timestep-npzs-into-episodes-merge_timesteps_to_episodepy).

## Log layout

A single log is a set of sibling paths that share one **base name** (the base name *includes*
the `.mmt`):

```
log_2026-06-30-14-39-01.mmt.data            # log data
log_2026-06-30-14-39-01.mmt.index           # index
log_2026-06-30-14-39-01.mmt.auxiliary_data  # dir (params, camera config, ...)
```

Both rippers take the **base name** as the positional argument — no extension, no trailing slash:

```
/home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-39-01.mmt
```

The tools append `.auxiliary_data/` to that path to read the robot description and camera
parameters, so the path must point at the log base, **not** the containing folder.

## 1. NPZ ripper (`insertion_detection_behavior_npz_ripper`)

Consumes `BehaviorStatus` (200 Hz) and `StereoDepthImageHead` (5 Hz) and writes one NPZ file per
image timestep, named `epXXXX_tYYYY.npz`.

### Command

```sh
cd ~/Documents/mmt_zebase

bazel run //mmt/zebase/rippers:insertion_detection_behavior_npz_ripper -- \
  --output_dir=/home/yanzhang/nas-1/yan/tzkm_npzs \
  --arm_side=right \
  --starting_episode=0 \
  /home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-39-01.mmt
```

### Options

| Flag                      | Required | Default                                   | Meaning                                          |
| ------------------------- | -------- | ----------------------------------------- | ------------------------------------------------ |
| `<data_log>` (positional) | yes      | —                                         | Log base name (must come with the flags)         |
| `--output_dir`            | no       | `/tmp/<log>_insertion_detection_behavior` | Where NPZ files are written                      |
| `--arm_side`              | no       | `left`                                    | `left` or `right`                                |
| `--starting_episode`      | no       | `0`                                       | First episode index (for continuing across logs) |

### NPZ fields (per timestep)

| Key                                   | Shape     | Notes                                     |
| ------------------------------------- | --------- | ----------------------------------------- |
| `arm_action`, `arm_action_tcp`        | `[6]`     | Zeros (no command source in these logs)   |
| `arm_action_without_compliance`       | `[6]`     | Measured TCP twist in chassis frame       |
| `arm_action_without_compliance_tcp`   | `[6]`     | Measured TCP twist in TCP frame           |
| `chassis_T_tcp`                       | `[6]`     | TCP pose: x, y, z, roll, pitch, yaw       |
| `wrench_at_TCP`                       | `[N, 6]`  | ~40 wrench samples over the 5 Hz interval |
| `rgb`                                 | `[H,W,3]` | Head-camera RGB frame                     |
| `timestamp`                           | `[1]`     | int64 nanoseconds                         |
| `success`                             | `[1]`     | `1` while SPACE was held (online label), else `0` |

### Notes

- Episodes are auto-detected when the hybrid-cartesian controller is active (>5 notch filters).
  If the run prints `Wrote 0 episodes`, the demonstration wasn't recorded with that controller
  and nothing matches.
- Each run prints `Wrote N episodes (X to Y) with M total steps`. Use `Y+1` as the next log's
  `--starting_episode` to keep numbering continuous and avoid overwriting `epXXXX_*.npz` files.

### Merging per-timestep NPZs into episodes (`merge_timesteps_to_episode.py`)

The NPZ ripper writes one file **per timestep** (`epXXXX_tYYYY.npz`), but the
`insertion_detection` repo expects one file **per episode**, with every array stacked along a
leading time dimension `(T, ...)`. This script does that merge.

It's a plain Python script (only needs `numpy`), so run it directly — no `bazel`:

```sh
python mmt/zebase/rippers/merge_timesteps_to_episode.py \
  /home/yanzhang/nas-1/yan/tzkm_npzs \
  --output /home/yanzhang/nas-1/yan/tzkm_episodes
```

- `<input_dir>` (positional, required) — directory holding the ripper's `ep*_t*.npz` files
  (i.e. the NPZ ripper's `--output_dir`).
- `--output`, `-o` — output directory for the merged files; defaults to `episodes/`. Created
  automatically if it doesn't exist.

What it does:

- Groups files by episode id (`epXXXX`) and sorts each group by timestep index.
- Stacks every array along a new axis 0, so e.g. `chassis_T_tcp` becomes `[T, 6]`, `rgb` becomes
  `[T, H, W, 3]`, and so on.
- Zeros each episode's `timestamp` (subtracts the first sample) so it starts at `t=0`.
- Writes `episode_000.npz`, `episode_001.npz`, … (one per episode) into the output directory.

## 2. Image ripper (`image_ripper`)

Replays the log, runs stereo rectification / depth, and saves images. Filenames embed the
left-image timestamp, so they line up with the NPZ `timestamp` field.

### Command

```sh
cd ~/Documents/mmt_zebase

# output folders MUST exist first — the tool does not create them
mkdir -p /home/yanzhang/nas-1/yan/tzkm_images/left \
         /home/yanzhang/nas-1/yan/tzkm_images/depth

bazel run //mmt/zebase/rippers:image_ripper -- \
  /home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-39-01.mmt \
  --stereo_pair_label=head \
  --left=/home/yanzhang/nas-1/yan/tzkm_images/left \
  --depth=/home/yanzhang/nas-1/yan/tzkm_images/depth
```

`--left` gives the same RGB frames embedded as `rgb` in the NPZ files. Drop `--depth` if you only
want RGB.

### Options

| Flag                            | Required     | Meaning                                             |
| ------------------------------- | ------------ | --------------------------------------------------- |
| `<log_file.mmt>` (positional)   | yes          | Log base name                                       |
| `-s`, `--stereo_pair_label`     | yes          | Stereo pair to rip — use `head` for the head camera |
| `-l`, `--left`                  | one of l/r/d | Output folder for left rectified images             |
| `-r`, `--right`                 | one of l/r/d | Output folder for right rectified images            |
| `-d`, `--depth`                 | one of l/r/d | Output folder for depth images                      |
| `-c`, `--camera`                | no           | Output JSON path for the rectified camera model     |
| `-t`, `--image_timestamps_file` | no           | Text file of timestamps to rip exactly              |
| `--image_timestamp`             | no           | Rip a single frame at/after this ns timestamp       |
| `--image_iso_datetime`          | no           | Same, given an ISO-8601 datetime string             |

### Notes

- At least one of `--left` / `--right` / `--depth` is required, and every output folder must
  already exist.
- The stereo pair label comes from the log's `cameras.json` (`stereo_pairs[].name`). For these
  tzkm logs it is `head`.
- The depth module needs the GPU / CUDA stack, and the log must contain the raw `camera_image`
  channel.

*Copyright 2024 Toyota Research Institute.  All rights reserved.*
