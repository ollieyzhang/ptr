"""Reset WITHOUT a demonstration, shared by place_small, place_middle and place_large (PlaceResetConfig.reset_to_seat_pose / PTR_SEAT_POSE_RESET=1).

The operator teleoperates the held object into the seat once; the seat prompt of the env stores that gripper-tip pose (``env._seat_pose``, raw chassis
frame, the mobile base stays parked, so no pose-estimation correction is involved). Every reset then runs two arm-move phases of the PTR reset task, both on
mmt_zebase's compliant HybridCartesianController: lift 5 cm ("manual_relative"), move the lift joint to its default height, then move the gripper tip to the start ("absolute"): the seated pose plus the
episode's bias.

place_large (Yan, 2026-12-07) lifts 8 cm instead of 5 (``up_meters``); small and middle keep 5 cm."""
from __future__ import annotations

import os
import time

import numpy as np

from src.ptr.envs.mmt_online_rl_env import ArmMovePhase, format_floats

SEAT_RESET_UP_METERS = 0.05
# Fixed wait after the arm-lift command (the reset has no completion signal): a base time plus a time per meter of lift (a guess, tune on the robot).
LIFT_ARM_WAIT_BASE_SECONDS = 4.0
LIFT_ARM_WAIT_SECONDS_PER_METER = 50.0


def seat_start_pose(seat: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Chassis-frame gripper-tip pose [x, y, z, roll, pitch, yaw] (fixed-axis rpy, like every pose of the place envs) of the start of an episode that needs
    no demonstration: the seated pose ``seat`` plus ``bias``. bias[:3] is a chassis-frame position offset (z = 0 is the SAME height as the seat; + is up),
    bias[3:6] a rotation applied in the tip's own frame (yaw is a turn about the tool axis), the same convention as the demonstration reset's bias."""
    from scipy.spatial.transform import Rotation

    seat = np.asarray(seat, np.float64)
    bias = np.asarray(bias, np.float64)
    rotation = Rotation.from_euler("xyz", seat[3:6]) * Rotation.from_euler("xyz", bias[3:6])
    return np.concatenate([seat[:3] + bias[:3], rotation.as_euler("xyz")])


def seat_pose_reset_enabled(reset_cfg) -> bool:
    """PTR_SEAT_POSE_RESET "1" / "0" overrides the config flag ``reset_cfg.reset_to_seat_pose`` (False if the config has none)."""
    flag = os.environ.get("PTR_SEAT_POSE_RESET")
    return bool(getattr(reset_cfg, "reset_to_seat_pose", False)) if flag not in ("0", "1") else flag == "1"


def _sensed_lift_position(env) -> float | None:
    """The lift joint position (m) of the last polled status, or None if the status has none."""
    values = ((getattr(env, "_status", None) or {}).get("sensed_joint_positions") or {}).get("lift")
    return float(values[0]) if values is not None and len(values) else None


def _move_lift_to(env, lift_position: float, tolerance: float, timeout: float, poll: float = 0.2) -> None:
    """Send the lift joint to ``lift_position`` (one joint-position command, the lift only; the arm and head do not move by themselves) and wait until the
    sensed lift position is within ``tolerance`` m of it, at most ``timeout`` s (a warning is printed if it is not reached)."""
    env.zzk_client.send_position_command({"lift": {"joint_position": float(lift_position)}}, tool_center_point=env.tcp)
    start = time.time()
    while time.time() - start < timeout:
        time.sleep(poll)
        env._poll_status()
        now = _sensed_lift_position(env)
        if now is not None and abs(now - lift_position) <= tolerance:
            return
    print(f"WARNING: the lift did not reach {lift_position:.3f} m within {timeout:.0f} s (sensed {_sensed_lift_position(env)}).")


def reset_to_seat_pose(env, bias, wait_seconds: float, lift_position: float | None = None, lift_tolerance: float = 0.005,
                       lift_timeout: float = 30.0, up_meters: float = SEAT_RESET_UP_METERS) -> None:
    """Run the seat-pose reset of ``env`` with the (nominal, random) ``bias`` -- see the module docstring. Steps:
      1. the arm lifts straight up (``manual_relative``), ``up_meters`` (5 cm; 8 cm for place_large), plus the distance the lift joint is about to go DOWN when it is above ``lift_position``
         (lowering the lift lowers the arm by the same amount, so the arm stays at least ``up_meters`` above where it was);
      2. the lift joint moves to ``lift_position`` (e.g. its value in the ptr_top_down_right_only posture; None skips this step), so every episode starts
         from the same lift height;
      3. the gripper tip moves to the start (``absolute`` phase, chassis frame: it does not depend on the lift height).
    The last move is compliant, so with an xy offset the object may touch the jig before the seated height is reached. Needs the seat prompt (it records the
    seated pose) and the grasped object name of the env config, like every compliant reset phase."""
    if getattr(env, "_seat_pose", None) is None:
        raise RuntimeError("The seat-pose reset needs the seated pose from the seat prompt (turn PTR_SEAT_CALIBRATION on, or PTR_SEAT_POSE_RESET=0).")
    target = seat_start_pose(env._seat_pose, np.asarray(bias, np.float64))
    up = float(up_meters)
    if lift_position is not None:
        env._poll_status()
        lift_now = _sensed_lift_position(env)
        if lift_now is not None:
            up += max(0.0, lift_now - lift_position)
    print(f"Seat-pose reset: arm up {up * 100:.1f} cm"
          + (f", lift to {lift_position:.3f} m" if lift_position is not None else "")
          + f", then the tip to the start {format_floats(target[:3])} m (seated pose + x, y, yaw offset).")
    env.reset_base_arm(
        wait_seconds=LIFT_ARM_WAIT_BASE_SECONDS + LIFT_ARM_WAIT_SECONDS_PER_METER * up,
        arm_move_phases=(ArmMovePhase(type="manual_relative", axis="z", positive_direction=True, distance_meters=up),))
    if lift_position is not None:
        _move_lift_to(env, lift_position, lift_tolerance, lift_timeout)
    env.reset_base_arm(
        wait_seconds=wait_seconds,
        arm_move_phases=(ArmMovePhase(type="absolute", absolute_target=tuple(float(v) for v in target)),))
    time.sleep(max(0.0, env.cfg.reset_settle_seconds))
