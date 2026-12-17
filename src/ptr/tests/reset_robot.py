#!/usr/bin/env python3
"""
Reset the robot before starting (or continuing) an online RL run.

Thin CLI wrapper around each task env's own reset methods --
``env.reset_base_to_start()`` (one-time) and ``env._reset_robot()``
(per-episode) -- so this script and the env can never drift apart. All of the
mmt_zebase-level reset details (reset_posture_name, reset_base_pose_named_frame,
arm_move_phases, grasped_object_name, demonstration_name, ...) live in each
task's own MmtEnvConfig (see src/ptr/envs/mmt_online_rl_<task>_env.py) -- NOT
CLI flags here. Pick a task with --task and this script uses exactly that
task's own reset config.

Two kinds of reset, selected with --reset:
  initial -- env.reset_base_to_start(): ONE-TIME full base (+arm, for Pick/
             Reach/ReachPose/Place's first stage) positioning, run once before
             starting a training loop (or whenever the base needs
             repositioning from scratch). Drives the mobile base -- brackets
             the move with a blocking charger unplug/replug confirmation (see
             MmtOnlineRlEnv._confirm_charger_unplugged()/
             _remind_charger_replugged()).
  episode -- env._reset_robot(): the PER-EPISODE reset, exactly what reset()
             calls at the start of every training episode. Arm-only for every
             task (the base stays fixed once positioned by "initial").

Calls mmt_zebase's PtrTaskOnlineRl task (or, for the lighter per-episode
resets, the posture-move interface) over the ZZK API. See mmt_zebase's
mmt/zebase/modules/task/ptr_task_online_rl.cc for the state machine, and
mmt/zebase/modules/zzk_api_server/zzk_api_server_module.cc for how the
command is forwarded to the Task/TaskModule layer.

There is no live completion signal (see reset_base_arm's docstring) -- this
script waits however long the chosen task's own reset config waits, then
returns; watch the terminal running zzk_api_server (logs "Online RL reset
task started"/"failed to start") and PtrTaskOnlineRl's own per-step checks
("Reset: ... check passed/failed"), or the visualizer's Task window, for the
actual outcome.

Usage:
    uv run python src/ptr/tests/reset_robot.py --robot loopback --task pick --reset initial
    uv run python src/ptr/tests/reset_robot.py --robot loopback --task pick --reset episode
    uv run python src/ptr/tests/reset_robot.py --robot tzkm0004 --task place_small --reset initial
    uv run python src/ptr/tests/reset_robot.py --robot tzkm0004 --task place_small --reset episode --yes
    # Base already positioned/calibrated another way (e.g. the mmt_zebase
    # visualizer's Online RL Reset UI) -- skip forcing a calibrating reset:
    uv run python src/ptr/tests/reset_robot.py --robot tzkm0004 --task place_small --reset episode \
        --skip_initial_calibration --yes

    # Repeat the per-episode reset --iterations times in a row and report the
    # observed spread of the resulting gripper-tip pose -- use this to sanity-
    # check a task's random-initial-configuration range (e.g. place_small_config.py's
    # PlaceResetConfig.random_target_bias_xyz_range/rpy_range) BEFORE actually
    # training with it. See --iterations below.
    uv run python src/ptr/tests/reset_robot.py --robot tzkm0004 --task place_small --reset episode \
        --skip_initial_calibration --iterations 10 --yes

SAFETY: "initial" drives the mobile base (and, for most tasks, the arm too);
"episode" moves the arm(s) only (base stays fixed). Confirm the workspace is
clear before confirming the prompt (skippable via --yes).
"""
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when this script is run directly.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config import (
    place_large_cam_config, place_large_config, place_middle_cam_config, place_middle_config,
    place_small_config)
from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_pick_env import PickEnv
from src.ptr.envs import (
    mmt_online_rl_place_large_cam_env as _large_cam_env,
    mmt_online_rl_place_large_env as _large_env,
    mmt_online_rl_place_middle_cam_env as _middle_cam_env,
    mmt_online_rl_place_middle_env as _middle_env,
    mmt_online_rl_place_small_env as _small_env,
)
from src.ptr.envs.mmt_online_rl_place_small_env import PlaceSmallEnv
from src.ptr.envs.mmt_online_rl_place_middle_cam_env import PlaceMiddleCamEnv
from src.ptr.envs.mmt_online_rl_place_middle_env import PlaceMiddleEnv
from src.ptr.envs.mmt_online_rl_place_large_cam_env import PlaceLargeCamEnv
from src.ptr.envs.mmt_online_rl_place_large_env import PlaceLargeEnv
from src.ptr.envs.mmt_online_rl_reach_env import ReachEnv
from src.ptr.envs.mmt_online_rl_reach_pose_env import ReachPoseEnv
from src.ptr.tests import util
from src.ptr.tests._common import collect_reset_poses, output_path

# Each task's own self-contained env class (reset config, reward, state/action
# assembly all live there -- see that module's docstring). Adding a task here
# is the only wiring this script needs.
TASKS = {
    "pick": PickEnv,
    "reach": ReachEnv,
    "reach_pose": ReachPoseEnv,
    "place_small": PlaceSmallEnv,
    "place_middle": PlaceMiddleEnv,
    "place_middle_cam": PlaceMiddleCamEnv,
    "place_large": PlaceLargeEnv,
    "place_large_cam": PlaceLargeCamEnv,
}

# Per-task config + env module, so the overlay ranges below come from the task being tested
# (not always place_small's).
_PLACE_CONFIGS = {"place_small": place_small_config, "place_middle": place_middle_config,
                  "place_middle_cam": place_middle_cam_config,
                  "place_large": place_large_config, "place_large_cam": place_large_cam_config}
_PLACE_ENV_MODULES = {"place_small": _small_env, "place_middle": _middle_env,
                      "place_middle_cam": _middle_cam_env,
                      "place_large": _large_env, "place_large_cam": _large_cam_env}


def confirm(args, prompt):
    """Human clearance gate before the robot moves. Skipped by --yes."""
    if args.yes:
        return True
    resp = input(f"{prompt} type 'go' (or anything else to cancel): ")
    if resp.strip().lower() != "go":
        print("  Cancelled.")
        return False
    return True


def parse_args():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--task", required=True, choices=sorted(TASKS),
                   help="Which task's own reset config to use -- see "
                        "src/ptr/envs/mmt_online_rl_<task>_env.py.")
    p.add_argument("--reset", required=True, choices=("initial", "episode"),
                   help="'initial' = env.reset_base_to_start(), a ONE-TIME full base "
                        "positioning. 'episode' = env._reset_robot(), the per-episode "
                        "(arm-only) reset. See this script's module docstring.")
    p.add_argument("--skip_initial_calibration", action="store_true",
                   help="place task only: a fresh env normally forces the FIRST "
                        "reset it does (whichever --reset this run picks) to "
                        "request mobile-base calibration, since it has no way to "
                        "know the base is already correctly positioned/"
                        "calibrated from a previous run. Pass this if you've "
                        "already positioned the base yourself this session -- "
                        "e.g. through the mmt_zebase visualizer's Online RL "
                        "Reset UI directly, instead of this script's own "
                        "--reset initial -- to get a regular (non-calibrating) "
                        "reset immediately instead.")
    p.add_argument("--yes", "-y", action="store_true",
                   help="Skip the free-space confirmation prompt.")
    p.add_argument("--iterations", type=int, default=1,
                   help="--reset episode only: repeat the per-episode reset this many "
                        "times in a row and save a plot (PNG, plus the raw CSV it was "
                        "drawn from, under tests/outputs/) of the resulting gripper-tip "
                        "x/y/yaw spread across iterations -- use this to sanity-check a "
                        "task's random-initial-configuration range (e.g. place_small_config.py's "
                        "PlaceResetConfig.random_target_bias_xyz_range/rpy_range) BEFORE "
                        "training with it. Each reset's own sampled target-bias is also "
                        "printed live as it happens -- see PlaceSmallEnv._sample_target_bias.")
    return p.parse_args()


def _chassis_random_bias_range(task):
    """(xy_range_mm, yaw_range_deg) to overlay on the CHASSIS-frame row, read
    from that task's own config -- only the place tasks have one today
    (place_{small,middle,large}_config.py's PlaceResetConfig); any other task
    gets (None, None), so util.plot_initial_configuration_spread just skips
    that overlay. This range is defined in chassis frame (see
    place_small_config.py's field comments) -- do NOT reuse it for the
    jig-frame row, see _jig_reference_range below."""
    if not task.startswith("place"):
        return None, None
    reset_cfg = _PLACE_CONFIGS[task].RESET_DEFAULT
    xr, yr, _ = reset_cfg.random_target_bias_xyz_range
    yaw_r = reset_cfg.random_target_bias_rpy_range[2]
    return (xr * 1000.0, yr * 1000.0), np.degrees(yaw_r)


def _jig_reference_range(task):
    """(xy_range_mm, yaw_range_deg) to overlay on the JIG-frame row, centered
    on that frame's own fixed origin -- PlaceSmallEnv's own STATE_RANGE/
    ORIENTATION_RANGE safety-box constants (the SAME reference
    pose_action_viewer_while_learning.py::XyYawPanel draws around that SAME
    fixed origin), NOT the chassis-frame random-bias range above: the jig/
    EEF-target frame is rotated relative to chassis frame by a task-specific
    amount, so that range's axis-aligned box doesn't transfer directly onto
    this differently-oriented frame's x/y axes -- see
    util.plot_initial_configuration_spread's docstring."""
    if not task.startswith("place"):
        return None, None
    env_mod = _PLACE_ENV_MODULES[task]
    if hasattr(env_mod, "STATE_RANGE_HI"):   # per-axis box (place_large[_cam]); STATE_RANGE is only a scale
        half = np.minimum(-env_mod.STATE_RANGE_LO[:2], env_mod.STATE_RANGE_HI[:2]) * 1000.0
        return (float(half[0]), float(half[1])), np.degrees(env_mod.ORIENTATION_RANGE)
    return ((env_mod.STATE_RANGE * 1000.0, env_mod.STATE_RANGE * 1000.0),
            np.degrees(env_mod.ORIENTATION_RANGE))


def _report_in_safety_box(task, jig_poses):
    """Print, per reset, the EEF-target-frame start pose (x, y, z mm, yaw deg) against the task's
    safety box (STATE_RANGE_LO/HI, ORIENTATION_RANGE) -- including z, which the spread plot does not
    show. Only tasks with a per-axis box (place_large[_cam]) are checked."""
    env_mod = _PLACE_ENV_MODULES.get(task)
    if env_mod is None or not hasattr(env_mod, "STATE_RANGE_HI") or jig_poses is None:
        return
    lo, hi, yaw_max = env_mod.STATE_RANGE_LO, env_mod.STATE_RANGE_HI, env_mod.ORIENTATION_RANGE
    jp = np.asarray(jig_poses, np.float64)
    yaw = (jp[:, 5] + np.pi) % (2 * np.pi) - np.pi   # wrap to [-pi, pi]
    inside = np.all((jp[:, :3] >= lo) & (jp[:, :3] <= hi), axis=1) & (np.abs(yaw) <= yaw_max)
    print(f"[reset_robot] safety box (target frame): x {lo[0]*1e3:.0f}..{hi[0]*1e3:.0f} mm, "
          f"y {lo[1]*1e3:.0f}..{hi[1]*1e3:.0f} mm, z {lo[2]*1e3:.0f}..{hi[2]*1e3:.0f} mm, "
          f"|yaw| <= {np.degrees(yaw_max):.0f} deg")
    for i, (q, w, ok) in enumerate(zip(jp, yaw, inside)):
        print(f"  reset {i:2d}: x {q[0]*1e3:7.1f}  y {q[1]*1e3:7.1f}  z {q[2]*1e3:7.1f} mm  "
              f"yaw {np.degrees(w):6.1f} deg  {'ok' if ok else 'OUTSIDE'}")
    print(f"[reset_robot] {int(inside.sum())}/{len(jp)} resets start inside the safety box; "
          f"min/max  x {jp[:, 0].min()*1e3:.1f}/{jp[:, 0].max()*1e3:.1f}  "
          f"y {jp[:, 1].min()*1e3:.1f}/{jp[:, 1].max()*1e3:.1f}  "
          f"z {jp[:, 2].min()*1e3:.1f}/{jp[:, 2].max()*1e3:.1f} mm")


def main():
    args = parse_args()
    if args.iterations > 1 and args.reset != "episode":
        raise SystemExit("--iterations > 1 only makes sense with --reset episode.")
    cfg = resolve_robot_params(args)
    print(f"[reset_robot] robot='{cfg['robot']}'  task='{args.task}'  reset='{args.reset}'  "
          f"{cfg['robot_hostname']}:{cfg['robot_port']}")

    confirm_prompt = (
        "This drives the mobile base -- is the workspace clear?" if args.reset == "initial"
        else "This moves the arm(s) (mobile base stays fixed) -- is the workspace clear?")
    if not confirm(args, confirm_prompt):
        return

    env_kwargs = dict(
        arm=cfg["arm"], fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"])
    # Place-only constructor kwarg -- see --skip_initial_calibration's help.
    # Other tasks' __init__ don't accept it, so only pass it for place tasks.
    # The *_cam envs never calibrate per episode (they require an already-valid calibration), so
    # they have no such kwarg and the flag is a no-op there. Since 2026-12-01 place_middle and place_large
    # follow the cam reset (no calibration in the reset), so the flag is a no-op for them too; place_small too since 2026-12-01.
    if args.task.startswith("place") and args.skip_initial_calibration:
        if args.task.endswith("_cam") or args.task in ("place_small", "place_middle", "place_large"):
            print(f"[reset_robot] --skip_initial_calibration is a no-op for '{args.task}' "
                  "(its episode reset requires an already-valid calibration).")
        else:
            env_kwargs["calibrate_on_first_reset"] = False
    env = TASKS[args.task](**env_kwargs)
    if args.reset == "initial":
        env.reset_base_to_start()
        return
    if args.iterations == 1:
        env._reset_robot()
        return

    poses, jig_poses = collect_reset_poses(env, args.iterations)
    xy_range_mm, yaw_range_deg = _chassis_random_bias_range(args.task)
    jig_xy_range_mm, jig_yaw_range_deg = _jig_reference_range(args.task)
    stem = f"reset_spread_{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
    csv_path, png_path = output_path(f"{stem}.csv"), output_path(f"{stem}.png")
    util.save_pose_csv(poses, csv_path, jig_poses=jig_poses)
    util.plot_initial_configuration_spread(
        poses, png_path, jig_poses=jig_poses,
        title=f"{args.task}: episode-reset pose spread ({args.iterations} resets)",
        xy_range_mm=xy_range_mm, yaw_range_deg=yaw_range_deg,
        jig_reference_xy_mm=jig_xy_range_mm, jig_reference_yaw_deg=jig_yaw_range_deg)
    _report_in_safety_box(args.task, jig_poses)
    print(f"[reset_robot] spread data -> {csv_path}")
    print(f"[reset_robot] spread plot -> {png_path}")


if __name__ == "__main__":
    main()
