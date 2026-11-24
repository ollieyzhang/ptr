#!/usr/bin/env python3
"""
Print the gripper-tip end-effector pose corrected into the DEMONSTRATED-
CHASSIS frame -- for capturing a candidate "target jig-pose" live, for online
debugging. Builds a real (fake_env=False) MmtOnlineRlEnv -- same receive_status()
path 1test_success_reward.py exercises on the real robot -- with
enable_compliance=False (this script never sends a command, so the compliance-
gains confirmation prompt doesn't apply) and no reward_fn (pose-only, no
success-reward needed). Reads one receive_status() snapshot, or polls
continuously with --watch.

Why this needs chassis_T_demonstrated_chassis (Δ), not just a raw reading
-----------------------------------------------------------------------
Δ (= current_chassis_T_demonstrated_chassis, see PtrTaskOnlineRl::
HandlePoseEstimationResponse) exists to remove the mobile base's own
EXECUTION/docking error -- which can exceed 5cm -- from anything captured in
THIS session's current chassis frame. That is exactly why the demonstration-
move reset target is corrected as
    corrected_chassis_T_arm_tip = Δ * demonstrated_chassis_T_arm_tip
(ptr_task_online_rl.cc) instead of using the raw recorded target directly --
without that correction, the recorded target is not the actual pose we want
the end effector to reach, because the base didn't dock exactly where it did
when the demonstration was recorded.

The SAME problem applies in reverse to this script: if you drive the end
effector (by hand, via teleop) to the successful peg-insertion configuration
right now and just record chassis_T_gripper_tip, that raw pose is only valid
for THIS session's particular docking error -- it is NOT a reusable "target
jig-pose" any more than an uncorrected demonstration target would be. So this
script inverts Δ and composes it with the live reading:
    demonstrated_chassis_T_current_chassis = inverse(Δ)
    demonstrated_chassis_T_gripper_tip =
        demonstrated_chassis_T_current_chassis * chassis_T_gripper_tip
which is THE target jig-pose this script reports -- expressed in the stable,
docking-error-independent demonstrated-chassis frame, analogous to what would
go into a fresh demonstration's own recorded target. Only trustworthy when
mobile_base_calibration_valid is true; this script refuses to report it
(prints a warning instead) otherwise, rather than silently treating an
unconfirmed/identity Δ as a real correction.

No global_T_local/SLAM composition here (an earlier version of this script
had one, as an independent cross-check) -- the mobile base is fixed for the
whole run (positioned once by reset_base_to_start(), never moved per
episode), so there is no docking-drift-across-sessions problem left for a
global-frame estimate to guard against once Δ is already applied; it would
only have been a second, weaker-precision opinion on the same question Δ
already answers more directly.

All composition via full SE(3) (never per-axis subtraction) -- see
mmt_online_rl_env.py::_compose_rpy_poses's docstring for why.

Usage:
    uv run python src/ptr/tests/print_target_jig_pose.py --robot tzkm0004
    uv run python src/ptr/tests/print_target_jig_pose.py --robot tzkm0004 --watch --interval 0.5
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import (
    STATE_POSE_ROWS, ZZK_STATE_COLS, ZZK_STATE_ROWS, MmtEnvConfig, MmtOnlineRlEnv,
    _compose_rpy_poses, _invert_rpy_pose)
from src.ptr.tests._common import fail, info, ok


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--watch", action="store_true",
                   help="Poll and reprint continuously instead of a single read.")
    p.add_argument("--interval", type=float, default=1.0,
                   help="Seconds between polls when --watch is set.")
    return p.parse_args()


def _parse_state(status: dict) -> np.ndarray | None:
    """Same reshape MmtOnlineRlEnv._parse_state does -- duplicated here (not
    imported) since that's a bound method reading self, and this script has
    no env instance to hang it off of."""
    state = status.get("state")
    if state is None or getattr(state, "size", 0) == 0:
        return None
    state = np.asarray(state, np.float64)
    if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
        return None
    return state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)


def _fmt(pose: np.ndarray) -> str:
    x, y, z, roll, pitch, yaw = pose
    return (f"x={x:+.4f} y={y:+.4f} z={z:+.4f} m   "
            f"roll={np.degrees(roll):+6.1f} pitch={np.degrees(pitch):+6.1f} "
            f"yaw={np.degrees(yaw):+6.1f} deg")


def print_once(status: dict, arm: str) -> None:
    state = _parse_state(status)
    if state is None:
        info("No/invalid state in this status -- skipping.")
        return

    chassis_T_gripper_tip = state[STATE_POSE_ROWS[f"chassis_T_{arm}_gripper_tip"]]
    print(f"[{status.get('timestamp', 0)}] chassis_T_{arm}_gripper_tip (raw, THIS "
          f"session's chassis frame): {_fmt(chassis_T_gripper_tip)}")

    # THE target jig-pose: corrected via inverse(Δ) into the demonstrated-
    # chassis frame, removing THIS session's mobile-base docking error.
    calibration_valid = bool(status.get("mobile_base_calibration_valid", False))
    delta = np.asarray(
        status.get("chassis_T_demonstrated_chassis", np.zeros(6, np.float64)), np.float64)
    if not calibration_valid:
        fail("mobile_base_calibration_valid is False -- no confirmed calibration "
             "this process lifetime, so chassis_T_demonstrated_chassis would be an "
             "unconfirmed/identity Δ. Refusing to report a target jig-pose off of "
             "it (that would silently treat 'no correction available' as 'no "
             "correction needed', which is exactly what this Δ mechanism exists to "
             "avoid). Run a calibrating reset first.")
    else:
        demonstrated_chassis_T_current_chassis = _invert_rpy_pose(delta)
        demonstrated_chassis_T_gripper_tip = _compose_rpy_poses(
            demonstrated_chassis_T_current_chassis, chassis_T_gripper_tip)
        print(f"           chassis_T_demonstrated_chassis (Δ, valid): {_fmt(delta)}")
        print(f"           >>> TARGET JIG-POSE (demonstrated_chassis_T_{arm}_gripper_tip, "
              f"Δ-corrected for base docking error): {_fmt(demonstrated_chassis_T_gripper_tip)}")
    print()


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)
    info(f"Connecting to robot='{cfg['robot']}' arm='{cfg['arm']}' at "
         f"{cfg['robot_hostname']}:{cfg['robot_port']} ...")

    # Same receive_status() path as 1test_success_reward.py (confirmed working on
    # the real robot for the place task) -- MmtOnlineRlEnv._connect_zzk, not a
    # standalone ZzkApiClient built by hand. enable_compliance=False skips the
    # compliance-gains confirmation prompt (this script never sends a command,
    # so it doesn't apply); no reward_fn since only pose is needed here.
    env = MmtOnlineRlEnv(
        MmtEnvConfig(arm=cfg["arm"]), fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
        enable_compliance=False)
    ok("Connected.")

    if not args.watch:
        print_once(env.zzk_client.receive_status(), cfg["arm"])
        return

    info(f"Watching every {args.interval}s -- Ctrl+C to stop.")
    try:
        while True:
            print_once(env.zzk_client.receive_status(), cfg["arm"])
            time.sleep(max(0.0, args.interval))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
