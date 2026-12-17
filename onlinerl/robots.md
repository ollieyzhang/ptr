# Prerequisites: Robots

ptr selects a robot with `--robot NAME`. The profiles are in `src/ptr/config/robots.yaml`:

```yaml
default_robot: tzkm0004           # REAL robot. Always pass --robot explicitly.
robots:
  tzkm0004:   {robot_hostname: tzkm0004.local,  robot_port: 8888, zzk_api_client_path: /home/user/tzkm0004.runfiles/_main/mmt/zebase/clients,  arm: right, gripper: magnetic}
  tzkmc0003:  {robot_hostname: tzkmc0003.local, robot_port: 8888, zzk_api_client_path: /home/user/tzkmc0003.runfiles/_main/mmt/zebase/clients, arm: right, gripper: magnetic}
```

Any field can be overridden for one run. Precedence: **CLI flag > environment variable > `robots.yaml` > built-in default**.

| Field | CLI flag | Environment variable |
|---|---|---|
| host | `--robot_hostname` | `ROBOT_HOSTNAME` |
| port | `--robot_port` | `ROBOT_PORT` |
| client directory | `--zzk_api_client_path` | `ZZK_API_CLIENT_PATH` |
| arm | `--arm` | - |
| use another file | `--config PATH` | - |

```{admonition} Fix before first use
:class: warning
`default_robot` is a real robot: a script run without `--robot` connects to it, including the evaluation script that rolls
out a policy. Pass `--robot` every time (`tzkm0004` or `tzkmc0003`).
The committed `zzk_api_client_path` values are machine specific (`/home/user/...` on the robots). Export
`ZZK_API_CLIENT_PATH` or edit the file.
```

## What `zzk_api_client_path` is

The Bazel runfiles directory that holds `zzk_api_client.py` and `zzk_api_ctypes_client.so` together. Build once on the
machine that runs the actor (the robot PC): `bazelisk build //mmt/zebase/clients:zzk_api_client_example`, then the path is
`<mmt_zebase checkout>/bazel-bin/mmt/zebase/clients/zzk_api_client_example.runfiles/_main/mmt/zebase/clients` (the committed
profiles use `...<launch target>.runfiles/...`; either works if both files are in it). Check with `ls`.

## The two robots

Both have the same arm, lift and magnetic gripper. **tzkmc0003 additionally has a wrist camera**, which the `_cam` tasks
use. Both run with the right arm.

| | tzkm0004 | tzkmc0003 |
|---|---|---|
| mmt_zebase config folder | `mmt/zebase/config/tzkm/` | `mmt/zebase/config/tzkmc/` |
| site map in config | `site.json` -> `mmt_data/sites/hq_mock_welding_station/20261117_143116_yan` | `20261117_143116_yan_tzkmc0003` |
| task assets in config | `task_assets.json` -> `mmt_data/tasks/ptr/hq_mock_welding_station/20261117_143116_yan` | `..._yan_tzkmc0003` |

Things that differ per robot and must not be copied across:

- **Maps are per robot and per scan.** A re-scanned map has its own frame origin; annotations and the demonstration files'
  global poses must be transformed together .
- The camera tasks (`place_middle_cam`, `place_large_cam`) are trained on **tzkmc0003 only**: the camera is there. place_small does not use a camera and can be trained on either robot, tzkm0004 or tzkmc0003.
- The ptr gains check compares **tzkmc** files, see {doc}`mmt_zebase`.

## Reaching the robot

- SSH as the shared robot user to `<robot>.local`; copy your public key once (`ssh-copy-id`) so the log-sync and download
  scripts do not ask for a password.
- Robot ports: ZZK API server on 8888 (on the robot PC itself, so `localhost` when ptr runs there).
- Learner <-> actor use agentlace on ports **5588** and **5589** of the learner PC (`--port_number`, `--broadcast_port`).
  The robot PC must be able to reach them.
