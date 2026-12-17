# Main: Online RL Training

Do the loopback smoke test (section 2) before the first real run on any robot, and after any change to the stack.
Commands are run from the ptr repo root. Replace `<task>` with `place_small`, `place_middle_cam` or `place_large_cam`.

```{admonition} Always pass --task and --robot
:class: warning
`--task` is required (`place_small`, `place_middle_cam`, `place_large_cam`); the scripts stop with an error otherwise.
`robots.yaml` defaults to the **real** robot tzkm0004, so a script run without `--robot` connects to it. Always name the robot.
```

## 1. Preflight checklist

1. mmt_zebase **tag** checked out, built, deployed and running on the robot ({doc}`mmt_zebase`). The tag matches your ptr tag.
2. `ZEBASE_ROOT` exported on the machine that runs the actor; `PTR_ZEBASE_GAINS_TAG` set if you are on tzkm0004.
3. The model directories exist under `data/success_classifier/` and `data/contact_encoder/` (copied to the robot PC with `scp -r`).
4. Robot: site and task assets present, **mobile-base calibration valid** (visualizer), object held in the gripper,
   F/T sensor ready to tare, SpaceMouse working (spacenavd 1.2), e-stop in reach.
5. Learner PC reachable from the robot PC on ports 5588/5589. Learner started **first**.
6. A new, unique checkpoint directory for the experiment (the same path on learner and actor).

## 2. Smoke test in loopback

On the PC running loopback ({doc}`mmt_zebase`): start `//mmt/zebase/launch:tzkm0004_loopback`, then Start `zzk_api_server`.

Two terminals on the same PC (single-box):

```sh
# terminal A: learner (never connects to a robot)
uv run python src/ptr/training/mmt_online_rl.py --learner --task <task> \
    --checkpoint_path src/ptr/training/outputs/smoke_<task>
# terminal B: actor
uv run python src/ptr/training/mmt_online_rl.py --actor --ip localhost --task <task> --robot loopback \
    --checkpoint_path src/ptr/training/outputs/smoke_<task> --actor_max_steps 300
```

Expected: the env asks you to type `yes` for the F/T tare and the teleop settings, then the first reset runs.
Rewards read about zero in loopback; that is normal. It proves connection, reset and action plumbing only. The camera
tasks' gains check and the mobile-base calibration prompts may behave differently without real pose estimation. Skip
calibration in simulation.

> **To confirm (Yan):** which of the three tasks was last smoke-tested in loopback, and any extra step needed (for example
> `PTR_SEAT_CALIBRATION=0`).

## 3. A real run

### Learner PC

```sh
export ZEBASE_ROOT=~/mmt_zebase                      # needed only for the camera tasks' gains check
src/ptr/training/run_learner.sh src/ptr/training/outputs/<run_name> \
    --remote_host tzkmc0003.local --remote_user user --remote_repo_root /home/user/code/ptr \
    --gains_tag ptr-place_middle_cam-gains \
    -- --task place_middle_cam
```

`run_learner.sh` starts three things and stops them together on Ctrl+C: the learner, a background `rsync` loop that
copies the actor's `*.csv` / `*.meta.json` from the robot every 60 s (not the checkpoints), and a live plot window.
Options: `--train_script src/ptr/training/mmt_online_rl_jumpstart.py` for Jump-Start RL, `--sync_interval`, `--plot_interval`,
`--no_plot`. Extra flags go after `--`.

### Robot PC

```sh
export ZEBASE_ROOT=~/mmt_zebase
src/ptr/training/run_actor.sh src/ptr/training/outputs/<run_name> \
    --task place_middle_cam --robot tzkmc0003 --ip <learner host or IP> \
    --gains_tag ptr-place_middle_cam-gains \
    -- --actor_max_steps 100000
```

`run_actor.sh` opens two live viewers (pose/action with the safety box, and reward with the force/torque bars and the
success-probability bar), then starts the actor. `--no_viewers` skips them. `--gains_tag` sets the tag for the gains check (on tzkm0004 use the tzkm0004 tag). 100,000 steps at 5 Hz is about 5.5 hours.
Use `--train_script src/ptr/training/mmt_online_rl_jumpstart.py` **on both sides** for Jump-Start; add
`--jsrl_p0 0.9 --jsrl_decay_steps 5000` after `--`.

Use the **same** `<run_name>` and the **same** `--train_script` on both machines.

### What the operator does

1. **Start-up prompts** (type `yes`): tare the F/T sensor with nothing loaded, then confirm in the visualizer's Teleop
   window that "Use Gripper Tip As TCP" and "Enable Compliance" are checked (click Publish Configuration if you changed them).
   The prompt prints the gains the run assumes; compare them with the robot.
2. **Gains check**: a mismatch raises an error. Fix the mmt_zebase checkout, do not skip.
3. **Seat calibration** (first reset): teleoperate the held part into the seated configuration, release the push, keep the arm still,
   type `yes`. The env reads the tip pose. If the seated pose is further from the configured target than the limit it is rejected:
   seat again.
4. **Each episode**: the arm resets itself (back off, move to the demonstration pose plus a random start offset). The actor
   then runs the policy at 5 Hz. When the policy is about to do something wrong, **take over with the SpaceMouse**; that
   step is stored as an intervention in the demo buffer. The episode ends on sustained success, a safety stop, or the time limit.
5. **Manual reset mode** (`reset_mode="manual"` in the config) skips all automation: you reposition by hand and type `yes` to
   continue. Use it when you do not trust the automatic reset.

### Per-episode reset, at a glance

The reset is performed by `mmt_zebase`'s `PtrTaskOnlineRl` task. Stages (camera-task docstrings in
`envs/mmt_online_rl_place_*_env.py`):

| Task | Stages |
|---|---|
| place_middle_cam | back off 8 cm along chassis +Z with the compliant controller; move to the demonstration's arm-tip pose corrected by the calibrated base delta, plus the random start bias |
| place_large_cam | back off 15 cm; planned move to `ptr_top_down_cam_lar`; hover demonstration (15 cm above the seat); descend |
| place_small | back off, then the demonstration pose plus bias (the seat-pose variant is described in `envs/seat_pose_reset.py`) |

```{figure} images/online_rl_reset_task.png
:alt: The Online RL Reset tab of the Task window in the mmt_zebase visualizer
:width: 70%

The **Online RL Reset** tab of the **Task** window in the mmt_zebase visualizer (an example setting): the reset posture, the base
pose frame, the grasped object and its arm, and the **arm move phases** that make up the reset. Here: phase 0, a planned move to
the reset posture (`ptr_top_down_right_only`); phase 1, a manual relative move of +0.05 m in X; phase 2, a demonstration move;
phase 3, a mobile-base calibration. The per-episode reset runs these phases in order.
```

The mobile base stays parked for the whole run. It is positioned once (`reset_base_to_start()`: a coarse approach frame,
then a final frame, three attempts), and the per-episode reset is arm-only. The base calibration must be valid; the camera tasks refuse to reset on a stale calibration.

To set up the base once, before training:

1. Set the **initial mobile base position** with the same Online RL Reset interface (the screenshot above): check **Reset Base** and set
   the **Reset Base Pose Frame** to the task's insertion approach frame.
2. Right after the base is positioned and will stay fixed, run the **Calibrate Mobile Base** phase, under the mapping robot configuration.
3. Uncheck **Reset Base**. From then on, the per-episode reset uses only the **arm move phases** (planned move, demonstration move, ...),
   with the mobile base already calibrated, so the Calibrate Mobile Base phase is not part of the per-episode phases.

### Stopping and resuming

- Ctrl+C on either script stops its viewers too. The learner saves at every episode reset (agent state, replay and demo
  buffers), so the same command with the **same** `--checkpoint_path` resumes after a crash.
- To start a new experiment use a new path.
- If the learner stops through the patience rule, the actor is **not** told to stop. Stop it yourself.

### Where things end up

In `<checkpoint_path>` on each machine: `checkpoint_<step>/` (the last 20), `best_checkpoint/` (best rolling success rate, kept),
`*.pkl` buffers, and per-run `onlinerl_actor_<task>_<timestamp>.csv` / `.meta.json` plus the learner's own logs. wandb is optional
(`--debug` disables it).

## 4. Monitoring

- Live plots (learner PC): `src/ptr/tests/plot_onlinerl_loop_live.py`, started by `run_learner.sh`.
- Reward and pose viewers (robot PC): started by `run_actor.sh`; they only draw what the actor publishes through a local
  socket and have no robot connection of their own.
- Success rate, episode length and intervention share per run: compute from the actor CSV (`terminated` = sustained success,
  `truncated` = time limit, `route = demo` = intervention step).
- Download robot logs for later analysis: `src/ptr/utils/show_log_list.sh` and `download_logs_from_robot.sh`
  (defaults point at the author's NAS path, see {doc}`setup`).

## 5. Extra environment switches

| Variable | Effect |
|---|---|
| `ZEBASE_ROOT` | mmt_zebase checkout for the gains check |
| `PTR_ZEBASE_GAINS_TAG` | tag the gains check compares with |
| `PTR_SKIP_ZEBASE_GAINS_CHECK=1` | skip the gains comparison (debugging only) |
| `PTR_SEAT_CALIBRATION=0/1` | skip or force the seat calibration prompt |
| `PTR_SEAT_POSE_RESET=0/1` | reset without a demonstration, from the stored seat pose |
| `PTR_RANDOM_RESET=0/1` | random start offsets on or off (read by place_middle_cam only) |
| `PTR_CALIBRATE_EVERY_EPISODE=1` | recalibrate the mobile base at every reset (place_middle_cam and place_small only) |
