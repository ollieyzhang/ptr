#!/usr/bin/env python3
"""
Reset the robot (mobile base pose + arm posture) before starting an online RL run.

Thin CLI wrapper around ``MmtOnlineRlEnv.reset_base_arm()`` -- the same method
``_reset_robot()`` calls at the start of every episode. Builds a bare env (no
task, no reward_fn: this only needs the ZZK connection) and calls that one
method, so this script and the env can never drift apart.

Calls mmt_zebase's PtrTaskOnlineRl task over the ZZK API
(zzk_client.send_online_rl_reset_command). Drives the mobile base to a fixed
named-frame pose, then resets the arms/lift to a fixed named posture. See
mmt_zebase's mmt/zebase/modules/task/ptr_task_online_rl.cc for the state
machine, and mmt/zebase/modules/zzk_api_server/zzk_api_server_module.cc for
how the command is forwarded to the Task/TaskModule layer.

This is a one-shot command -- meant to run once before an episode starts, not
as a streamed action. Run it standalone to put the robot into a known state
without going through a full training run, or between episodes for a manual
check.

reset_posture_name must exist in the robot's postures.json, and
reset_base_pose_named_frame must exist as a kFrame annotation in the site's
locations_map.json -- the task itself validates both and aborts if either is
missing (see the terminal running the loopback/robot launch for the error).

There is no live completion signal (see reset_base_arm's docstring) -- this
script waits the same fixed --wait_seconds the env does, then returns; watch
the terminal running zzk_api_server (logs "Online RL reset task
started"/"failed to start") and PtrTaskOnlineRl's own per-step checks
("Reset: ... check passed/failed"), or the visualizer's Task window, for the
actual outcome.

Pass --estimate_object_pose to also trigger one on-demand object pose estimate
right after the base+arm reset (MmtOnlineRlEnv._estimate_object_pose() -- the
same call config/pick_config.py's estimate_object_pose_on_reset makes inside a
real episode reset()), and print the result plus how long it took. Useful for
checking the pose-estimator module responds/finds the part BEFORE pointing a
full training run at it.

Usage:
    uv run python src/ptr/tests/reset_robot.py --robot loopback
    uv run python src/ptr/tests/reset_robot.py --robot tzkm0004 --yes
    uv run python src/ptr/tests/reset_robot.py --robot loopback --estimate_object_pose

SAFETY: this drives the mobile base and moves both arms. Confirm the workspace
is clear before confirming the prompt (skippable via --yes).
"""
import argparse
import sys
import time
from pathlib import Path

# Make ``src.ptr...`` importable when this script is run directly.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv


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
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/...
    p.add_argument("--reset_posture_name", default="ptr_top_down",
                   help="Named posture (postures.json) to move the arms/lift to.")
    p.add_argument("--reset_base_pose_named_frame", default="pick_init",
                   help="Named frame (site map annotations) to drive the base to.")
    p.add_argument("--velocity_fraction", type=float, default=0.5)
    p.add_argument("--acceleration_fraction", type=float, default=0.5)
    p.add_argument("--wait_seconds", type=float, default=20.0,
                   help="Fixed wait after sending the command (no live completion "
                        "signal today; see MmtOnlineRlEnv.reset_base_arm).")
    p.add_argument("--estimate_object_pose", action="store_true",
                   help="Also trigger one on-demand object pose estimate after the "
                        "base+arm reset, print the result, and time how long it took.")
    p.add_argument("--yes", "-y", action="store_true",
                   help="Skip the free-space confirmation prompt.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)
    print(f"[reset_robot] robot='{cfg['robot']}'  "
          f"{cfg['robot_hostname']}:{cfg['robot_port']}")

    if not confirm(args, "Is the workspace clear for the base to drive and both arms to move?"):
        return

    env_config = MmtEnvConfig(
        reset_posture_name=args.reset_posture_name,
        reset_base_pose_named_frame=args.reset_base_pose_named_frame,
        reset_velocity_fraction=args.velocity_fraction,
        reset_acceleration_fraction=args.acceleration_fraction,
        online_rl_reset_wait_seconds=args.wait_seconds,
        # object_pose_estimate_poll_attempts/_interval_seconds left at MmtEnvConfig's
        # own defaults (20 attempts, 0.05s) -- no CLI override for these here.
    )
    # No reward_fn/state_fn/action_fn: this script only calls reset_base_arm()
    # (+ _estimate_object_pose(), if asked), which need nothing but zzk_client + cfg.
    env = MmtOnlineRlEnv(
        env_config, fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"])
    env.reset_base_arm()

    if args.estimate_object_pose:
        print("[reset_robot] triggering on-demand object pose estimate...")
        t0 = time.time()
        env._estimate_object_pose()
        dt = time.time() - t0
        if env.object_position is not None:
            print(f"[reset_robot] object pose estimate took {dt:.3f}s -> "
                  f"position (chassis frame) = {env.object_position.tolist()} m")
        else:
            print(f"[reset_robot] object pose estimate took {dt:.3f}s -> "
                  "FAILED (no valid estimate; see messages above).")


if __name__ == "__main__":
    main()
