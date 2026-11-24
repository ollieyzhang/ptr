# Logs downloading

Demonstration logs are recorded on the robot's onboard PC. Pull them to your
local machine (or the NAS) with `logset_rsync`, which copies a whole **logset**
— the `.data`, `.index`, `.auxiliary_data`, and `.logset` files together — over
ssh/rsync.

> **Use a wired (cable) connection when possible.** These logs are large — they
> include image recordings at ~5 Hz, so a single log is on the order of ~1 GB.
> Wi-Fi works but is slow and flaky for multi-GB transfers.

> **Environment note:** `conda deactivate` first (same reason as everywhere else
> in this doc — an active conda env breaks the Bazel build).

### Template

```bash
cd ~/Documents/mmt_zebase

bazel run @mmt_system//scripts:logset_rsync -- \
  <ROBOT_USER>@<ROBOT_HOST>:<REMOTE_LOG_DIR>/<LOG_NAME>.mmt.logset \
  <LOCAL_DEST_DIR>
```

| Placeholder        | What to put                                      | Example                                       |
| ------------------ | ------------------------------------------------ | --------------------------------------------- |
| `<ROBOT_USER>`     | ssh user on the robot PC                          | `user`                                        |
| `<ROBOT_HOST>`     | robot hostname (`.local`) or IP                   | `tzt0004.local`                               |
| `<REMOTE_LOG_DIR>` | log dir on the robot (default `~/mmt_logs/logs`)  | `/home/user/mmt_logs/logs`                    |
| `<LOG_NAME>`       | log base name (without extension)                 | `log_2026-05-14-16-43-25`                     |
| `<LOCAL_DEST_DIR>` | **existing** local directory to copy into         | `/home/yanzhang/nas-1/yan/tzkm_logs`          |

### Download a single log

```bash
cd ~/Documents/mmt_zebase

# destination MUST be a local directory that already exists
mkdir -p /home/yanzhang/nas-1/yan/tzkm_logs

bazel run @mmt_system//scripts:logset_rsync -- \
  user@tzt0004.local:/home/user/mmt_logs/logs/log_2026-05-14-16-43-25.mmt.logset \
  /home/yanzhang/nas-1/yan/tzkm_logs
```

### Source forms

| `<source>`                                   | Downloads                                        |
| -------------------------------------------- | ------------------------------------------------ |
| `user@host:~/logs/a.mmt.logset`              | that single remote logset                        |
| `user@host:~/logs`                           | all logsets in that remote directory             |
| `user@host:`                                 | all logsets in the default dir (`~/mmt_logs/logs`)|
| `~/logs/*.logset` / `~/logs`                 | local files / directory (local-to-local copy)    |

The `<destination>` must be a **local directory that already exists**.

### Useful options

| Flag                      | Meaning                                             |
| ------------------------- | --------------------------------------------------- |
| `--latest`                | Only grab the most recent matching logset           |
| `-l`, `--list`            | List matching logsets without copying (dry run)     |
| `--with_comment "<text>"` | Only logsets whose comment contains `<text>`        |
| `-p <port>`               | ssh/rsync port                                      |
| `-v`, `--verbose`         | Verbose per-step output                             |

```bash
# preview what's on the robot without downloading
bazel run @mmt_system//scripts:logset_rsync -- --list user@<robot-host>.local:

# grab just the latest log into the NAS folder
bazel run @mmt_system//scripts:logset_rsync -- \
  --latest user@<robot-host>.local: /home/yanzhang/nas-1/yan/tzkm_logs
```

---

# Logs replay and visualization

The easiest way to inspect a log — video, poses, forces, any channel — is to
**replay it in the loopback**, like a rosbag replay. This spins up the robot
stack against the recorded data and lets you plot/visualize any information
without writing any code.

```bash
cd ~/Documents/mmt_zebase

bazel run //mmt/zebase/launch:tzkm_replay -- \
  --log_file /home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-44-52.mmt
```

- `--log_file` takes the log **base name** (includes `.mmt`, no extension — same
  path convention as the rippers below).
- `//mmt/zebase/launch:tzkm_replay` replays all logged channels with no live
  reprocessing. Use `//mmt/zebase/launch:tzkm_replay_motion_planner` if you also
  want the motion-planner processes running live on the replayed data.
- Remember to `conda deactivate` first (see the environment note below).

Because replay exposes every channel (RGB, depth, TCP pose, wrench/F-T, behavior
status, ...) through the normal visualization tooling, it covers all the
ad-hoc plotting needs — no separate offline plotting utility is required.

---

# Ripping training data from `.mmt` logs

This doc covers two rippers used to extract training data from robot demonstration
logs:

1. **`insertion_detection_behavior_npz_ripper`** — per-timestep NPZ files
   (pose, twist, wrench, RGB, timestamp) for insertion-detection training.
2. **`image_ripper`** — left / right / depth image recordings from the same log.

Both live in `//mmt/zebase/rippers` and are run from the `mmt_zebase` repo root.

> **Environment note:** run these with your conda environment **deactivated**
> (`conda deactivate`). An active conda env puts its `bin/` ahead of the Bazel
> toolchain on `PATH` and breaks the build.

---

## Log layout

A single log is a set of sibling paths that share one **base name**
(the base name *includes* the `.mmt`):

```
log_2026-06-30-14-39-01.mmt.data            # log data
log_2026-06-30-14-39-01.mmt.index           # index
log_2026-06-30-14-39-01.mmt.auxiliary_data  # dir (params, camera config, ...)
```

Both rippers take the **base name** as the positional argument — no extension,
no trailing slash:

```
/home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-39-01.mmt
```

The tools append `.auxiliary_data/` to that path to read the robot description and
camera parameters, so the path must point at the log base, **not** the containing
folder.

---

## 1. NPZ ripper (`insertion_detection_behavior_npz_ripper`)

Consumes `BehaviorStatus` (200 Hz) and `StereoDepthImageHead` (5 Hz) and writes
one NPZ file per image timestep, named `epXXXX_tYYYY.npz`.

### Command

```bash
cd ~/Documents/mmt_zebase

bazel run //mmt/zebase/rippers:insertion_detection_behavior_npz_ripper -- \
  --output_dir=/home/yanzhang/nas-1/yan/tzkm_npzs \
  --arm_side=right \
  --starting_episode=0 \
  /home/yanzhang/nas-1/yan/tzkm_logs/log_2026-06-30-14-39-01.mmt
```

### Options

| Flag                 | Required | Default                     | Meaning                                            |
| -------------------- | -------- | --------------------------- | -------------------------------------------------- |
| `<data_log>` (positional) | yes | —                       | Log base name (must come with the flags)           |
| `--output_dir`       | no       | `/tmp/<log>_insertion_detection_behavior` | Where NPZ files are written          |
| `--arm_side`         | no       | `left`                      | `left` or `right`                                  |
| `--starting_episode` | no       | `0`                         | First episode index (for continuing across logs)   |

### NPZ fields (per timestep)

| Key                                   | Shape     | Notes                                    |
| ------------------------------------- | --------- | ---------------------------------------- |
| `arm_action`, `arm_action_tcp`        | `[6]`     | Zeros (no command source in these logs)  |
| `arm_action_without_compliance`       | `[6]`     | Measured TCP twist in chassis frame      |
| `arm_action_without_compliance_tcp`   | `[6]`     | Measured TCP twist in TCP frame          |
| `chassis_T_tcp`                       | `[6]`     | TCP pose: x, y, z, roll, pitch, yaw      |
| `wrench_at_TCP`                       | `[N, 6]`  | ~40 wrench samples over the 5 Hz interval|
| `rgb`                                 | `[H,W,3]` | Head-camera RGB frame                    |
| `timestamp`                           | `[1]`     | int64 nanoseconds                        |
| `success`                             | `[1]`     | `1` while SPACE was held (online label), else `0` |

### Notes

- Episodes are auto-detected when the hybrid-cartesian controller is active
  (>5 notch filters). If the run prints `Wrote 0 episodes`, the demonstration
  wasn't recorded with that controller and nothing matches.
- Each run prints `Wrote N episodes (X to Y) with M total steps`. Use `Y+1` as the
  next log's `--starting_episode` to keep numbering continuous and avoid
  overwriting `epXXXX_*.npz` files.

---

## 2. Image ripper (`image_ripper`)

Replays the log, runs stereo rectification / depth, and saves images. Filenames
embed the left-image timestamp, so they line up with the NPZ `timestamp` field.

### Command

```bash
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

`--left` gives the same RGB frames embedded as `rgb` in the NPZ files. Drop
`--depth` if you only want RGB.

### Options

| Flag                     | Required | Meaning                                            |
| ------------------------ | -------- | -------------------------------------------------- |
| `<log_file.mmt>` (positional) | yes | Log base name                                      |
| `-s`, `--stereo_pair_label` | yes   | Stereo pair to rip — use `head` for the head camera |
| `-l`, `--left`           | one of l/r/d | Output folder for left rectified images        |
| `-r`, `--right`          | one of l/r/d | Output folder for right rectified images       |
| `-d`, `--depth`          | one of l/r/d | Output folder for depth images                 |
| `-c`, `--camera`         | no       | Output JSON path for the rectified camera model    |
| `-t`, `--image_timestamps_file` | no | Text file of timestamps to rip exactly           |
| `--image_timestamp`      | no       | Rip a single frame at/after this ns timestamp      |
| `--image_iso_datetime`   | no       | Same, given an ISO-8601 datetime string            |

### Notes

- At least one of `--left` / `--right` / `--depth` is required, and every output
  folder must already exist.
- The stereo pair label comes from the log's `cameras.json` (`stereo_pairs[].name`).
  For these tzkm logs it is `head`.
- The depth module needs the GPU / CUDA stack, and the log must contain the raw
  `camera_image` channel.

---

