#!/usr/bin/env python3
"""
Real-robot / loopback test: raw command-sending interfaces (NO policy, no task config).

Four phases, run in sequence, each gated by a human confirmation prompt (skippable
via --dry-run/--yes) so an operator can clear the workspace before each one moves
something different:

  1. twist       — send_command: small chassis-frame delta twists on ONE arm, per axis
                   (orientation then position), oscillating +/- back to start.
  2. position    — send_position_command: a small absolute-pose delta (+ a smoke test
                   of the compliant/force-target request path).
  3. navigation  — send_navigation_command (via MmtOnlineRlEnv.move_mobile_base): a
                   relative [dx, dy, dyaw] base move (or a --nav_square pattern).
  4. gripper     — send_command's scalar gripper path: release then re-engage, reading
                   back {arm}_gripper_position to confirm it actually moved.

After each of phases 1-3, reads back mmt_zebase's ZzkApiStatus v5 executed-reference-
motion feedback (``executed_parts_reference_motions``) and prints the echoed value next
to what was sent, so a MISMATCH (frame convention drift, wrong part_name, compliance
not engaging) shows up immediately instead of only being inferred from watching the
robot. Phase 4 reads back {arm}_gripper_position directly.

SAFETY:
  * Put the arm (and, for phase 3, the base) in FREE SPACE with clearance first.
  * Defaults are tiny; increase only after you've seen it move as expected.
  * Use --dry-run to preview every phase (reads live status, prints what WOULD be
    sent, sends nothing).
  * Use --phases to run a subset (e.g. re-run just one phase without repeating every
    confirmation): --phases twist,gripper

Usage (on the robot or against loopback):
    uv run python src/ptr/tests/test_command_sending.py --robot loopback --dry-run   # preview all 4
    uv run python src/ptr/tests/test_command_sending.py --robot loopback
    uv run python src/ptr/tests/test_command_sending.py --robot tzkm0004 --phases twist,gripper
"""
import argparse
import logging
import signal
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv, STATE_POSE_ROWS
from src.ptr.tests._common import fail, fmt, info, latest_reference_motion, ok, wait_position_idle

# 6-vec layout: [vx, vy, vz, wx, wy, wz]
POS_AXES = [("vx", 0), ("vy", 1), ("vz", 2)]
ROT_AXES = [("wx", 3), ("wy", 4), ("wz", 5)]
ALL_PHASES = ["twist", "position", "navigation", "gripper"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--phases", default="all",
                   help=f"Comma-separated subset of {ALL_PHASES}, or 'all' (default).")
    p.add_argument("--tcp", default="gripper_tip", choices=["gripper_tip", "arm_tip"])
    p.add_argument("--rate", type=float, default=5.0, help="Control rate (Hz).")
    p.add_argument("--dry-run", action="store_true",
                   help="Preview every phase: read live status, print what WOULD be sent.")
    p.add_argument("--yes", action="store_true",
                   help="Skip the free-space confirmation prompt before each phase.")
    p.add_argument("--enable_compliance", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the compliant controller (default). Pass "
                        "--no-enable_compliance for a stiff command-path check.")
    # phase 1: twist
    p.add_argument("--rot-delta", type=float, default=0.04,
                   help="Angular twist (rad/s), phase 1. Default 0.04 = 0.2x the teleop "
                        "arm max (0.2 rad/s, mmt_zebase config/tzkm|tzkmc/common/teleop.json).")
    p.add_argument("--pos-delta", type=float, default=0.025,
                   help="Linear twist (m/s), phase 1. Default 0.025 = 0.2x the teleop "
                        "arm max (0.125 m/s, mmt_zebase config/tzkm|tzkmc/common/teleop.json).")
    p.add_argument("--steps-per-leg", type=int, default=10,
                   help="Steps for the + leg (and again for the - return leg), phase 1.")
    # phase 2: position
    p.add_argument("--echo_delta", type=float, default=0.02,
                   help="Position echo (phase 2): pose-delta magnitude (m).")
    p.add_argument("--echo_tol", type=float, default=0.01,
                   help="Position echo (phase 2): max allowed |echoed - sent| before FAIL.")
    p.add_argument("--echo_timeout", type=float, default=3.0,
                   help="Position echo (phase 2): seconds to wait for a fresh echo / idle.")
    # phase 3: navigation
    p.add_argument("--nav_dx", type=float, default=0.2, help="Relative x delta (m).")
    p.add_argument("--nav_dy", type=float, default=0.0, help="Relative y delta (m).")
    p.add_argument("--nav_dyaw", type=float, default=0.0, help="Relative yaw delta (degrees).")
    p.add_argument("--nav_square", action="store_true",
                   help="Run a fixed 4-move square (+x,+y,-x,-y by 0.3m each) instead of "
                        "the single --nav_dx/--nav_dy/--nav_dyaw move.")
    p.add_argument("--nav_pos_tol", type=float, default=0.05,
                   help="Max allowed position error (m) vs the expected SE(2) target.")
    p.add_argument("--nav_yaw_tol_deg", type=float, default=5.0,
                   help="Max allowed yaw error (degrees) vs the expected target.")
    # phase 4: gripper
    p.add_argument("--gripper_tol", type=float, default=0.1,
                   help="Max |reached - target| gripper position before FAIL.")
    p.add_argument("--gripper_timeout", type=float, default=2.0,
                   help="Seconds to wait for the gripper to reach each target.")
    return p.parse_args()


def confirm(args, prompt):
    """Human clearance gate before a phase moves something. Skipped by --dry-run/--yes."""
    if args.dry_run or args.yes:
        return True
    resp = input(f"{prompt} type 'go' (or anything else to skip this phase): ")
    if resp.strip().lower() != "go":
        print("  Skipped.")
        return False
    return True


# ---------------------------------------------------------------------------
# Phase 1: arm twist (send_command)
# ---------------------------------------------------------------------------
def send_leg(env, arm, tcp, axis_idx, value, steps, rate, dry_run):
    """Send `steps` twist commands with `value` on one axis; zero elsewhere.
    After the last send, read back the echoed twist and compare."""
    arm_key = f"{arm}_arm"
    period = 1.0 / rate
    for _ in range(steps):
        vec = [0.0] * 6
        vec[axis_idx] = value
        obs = env.get_observation()
        ts = obs["timestamp"]
        if dry_run:
            print(f"  DRY  {arm_key} {np.round(vec, 4).tolist()}  tcp={tcp}")
        else:
            env.send_action({arm_key: vec}, ts, tool_center_point=tcp)
            print(f"  send {arm_key} {np.round(vec, 4).tolist()}  ts={ts}")
        time.sleep(period)

    if dry_run:
        return
    sent = np.zeros(6, np.float32)
    sent[axis_idx] = value
    _, motion = latest_reference_motion(env, arm_key, timeout=0.5, poll=0.05)
    if motion is None or motion["chassis_V_tcp"] is None:
        fail(f"[echo] no executed twist sample for '{arm_key}' — status did not report "
             f"what we sent.")
        return
    echoed = np.asarray(motion["chassis_V_tcp"], np.float32)
    d = float(np.abs(echoed - sent).max())
    if d <= max(abs(value) * 0.5, 1e-3):
        ok(f"[echo] chassis_V_tcp={fmt(echoed)} vs sent {fmt(sent)} (|Δ|={d:.4f})")
    else:
        fail(f"[echo] chassis_V_tcp={fmt(echoed)} vs sent {fmt(sent)} (|Δ|={d:.4f}) MISMATCH")


def run_twist_phase(env, args, name, axes, delta):
    print(f"\n-- {name} phase (delta={delta}) --")
    for axis_name, idx in axes:
        print(f"axis {axis_name}: +{delta} x{args.steps_per_leg}, then -{delta} "
              f"x{args.steps_per_leg} (return)")
        send_leg(env, args.arm, args.tcp, idx, +delta, args.steps_per_leg, args.rate, args.dry_run)
        send_leg(env, args.arm, args.tcp, idx, -delta, args.steps_per_leg, args.rate, args.dry_run)


def phase_twist(env, args):
    print("\n=== Phase 1: arm twist (send_command) ===")
    if not confirm(args, f"Is the {args.arm} arm in FREE SPACE with clearance?"):
        return
    run_twist_phase(env, args, "ORIENTATION", ROT_AXES, args.rot_delta)
    run_twist_phase(env, args, "POSITION", POS_AXES, args.pos_delta)
    if not args.dry_run:
        obs = env.get_observation()
        env.send_action({f"{args.arm}_arm": [0.0] * 6}, obs["timestamp"],
                        tool_center_point=args.tcp)
        print("[stop] sent zero twist.")


# ---------------------------------------------------------------------------
# Phase 2: arm position (send_position_command)
# ---------------------------------------------------------------------------
def _current_full_pose(env):
    """Full 6D chassis-frame [x,y,z,rx,ry,rz] pose of the TCP send_position_command
    targets (arm tip or gripper tip, per env.tcp)."""
    state = env._parse_state(env.zzk_client.receive_status())
    if state is None:
        raise RuntimeError("could not read the current pose from the ZZK status.")
    suffix = "gripper_tip" if env.tcp == "gripper_tip" else "arm_tip"
    return state[STATE_POSE_ROWS[f"chassis_T_{env.arm}_{suffix}"]].astype(np.float32).copy()


def _check_position_echo(env, args):
    part_name = f"{env.arm}_arm"
    target = _current_full_pose(env)
    target[0] += args.echo_delta
    if args.dry_run:
        print(f"  DRY  position echo: would send {part_name} target "
              f"{np.round(target, 4).tolist()} (tcp={env.tcp})")
        return True
    info(f"position echo: sending {part_name} target {np.round(target, 4).tolist()} "
         f"(tcp={env.tcp})")
    env.zzk_client.send_position_command(
        {part_name: {"pose": [float(x) for x in target]}}, tool_center_point=env.tcp)
    wait_position_idle(env, args.echo_timeout)

    _, motion = latest_reference_motion(env, part_name, timeout=args.echo_timeout)
    if motion is None:
        fail(f"position echo: no executed_parts_reference_motions sample for "
             f"'{part_name}' arrived within {args.echo_timeout}s.")
        return False
    passed = True
    if motion["chassis_V_tcp"] is not None:
        fail("position echo: chassis_V_tcp is populated for a position-sourced command "
             "(expected None).")
        passed = False
    echoed = np.asarray(motion["chassis_T_tcp_reference"], np.float32)
    d = float(np.abs(echoed[:3] - target[:3]).max())
    if d > args.echo_tol:
        fail(f"position echo: sent target {target.tolist()} but status echoed "
             f"{echoed.tolist()} (position |Δ|={d:.4f} > {args.echo_tol}).")
        passed = False
    else:
        ok(f"position echo: status echoed {echoed.tolist()} (position |Δ|={d:.4f})")
    return passed


def _check_compliant_position_echo(env, args):
    part_name = f"{env.arm}_arm"
    target = _current_full_pose(env)
    target[0] -= args.echo_delta   # roughly cancel _check_position_echo's move
    if args.dry_run:
        print(f"  DRY  compliant position echo: would send {part_name} target "
              f"{np.round(target, 4).tolist()} with compliance enabled")
        return True
    info(f"compliant position echo: sending {part_name} target "
         f"{np.round(target, 4).tolist()} with compliance enabled (force=torque=0)")
    try:
        env.zzk_client.send_position_command(
            {part_name: {"pose": [float(x) for x in target],
                        "compliance": {"force": (0.0, 0.0, 0.0), "torque": (0.0, 0.0, 0.0)}}},
            tool_center_point=env.tcp)
        wait_position_idle(env, args.echo_timeout)
    except Exception as e:
        fail(f"compliant position echo: send_position_command raised: {e}")
        return False
    status = env.zzk_client.receive_status()
    if status.get("parts_position_command_running"):
        fail("compliant position echo: parts_position_command_running is still True "
             "after waiting -- the move did not complete.")
        return False
    ok("compliant position echo: compliant send_position_command accepted and completed "
       "(the force/torque target itself is not echoed in status -- verify its effect via "
       "test_success_reward.py / the F/T reward).")
    return True


def phase_position(env, args):
    print("\n=== Phase 2: arm position (send_position_command) ===")
    if not confirm(args, f"Is the {args.arm} arm in FREE SPACE with clearance?"):
        return
    _check_position_echo(env, args)
    _check_compliant_position_echo(env, args)


# ---------------------------------------------------------------------------
# Phase 3: base navigation (send_navigation_command via move_mobile_base)
# ---------------------------------------------------------------------------
def _wrap_angle(a):
    """Wrap an angle (rad) to [-pi, pi] — needed since yaw error can cross the +-pi seam."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def _chassis_xyyaw(env):
    pose = env.get_observation()["cartesian"].get("local_T_chassis")
    if pose is None:
        raise RuntimeError("local_T_chassis missing from get_observation() — check the ZZK status.")
    return float(pose[0]), float(pose[1]), float(pose[5])


def phase_navigation(env, args):
    print("\n=== Phase 3: base navigation (send_navigation_command) ===")
    if not confirm(args, "Is the mobile base in FREE SPACE with clearance?"):
        return
    moves = ([(0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (-0.3, 0.0, 0.0), (0.0, -0.3, 0.0)]
             if args.nav_square else [(args.nav_dx, args.nav_dy, np.radians(args.nav_dyaw))])

    for i, (dx, dy, dyaw) in enumerate(moves):
        x0, y0, yaw0 = _chassis_xyyaw(env)
        if args.dry_run:
            print(f"  DRY  move {i}: at x={x0:.3f} y={y0:.3f} yaw={np.degrees(yaw0):.1f}deg -> "
                  f"would command delta dx={dx:.3f} dy={dy:.3f} dyaw={np.degrees(dyaw):.1f}deg")
            continue
        info(f"move {i}: current pose x={x0:.3f} y={y0:.3f} yaw={np.degrees(yaw0):.1f}deg | "
             f"commanding delta dx={dx:.3f} dy={dy:.3f} dyaw={np.degrees(dyaw):.1f}deg")
        env.move_mobile_base([dx, dy, dyaw])
        x1, y1, yaw1 = _chassis_xyyaw(env)

        exp_x = x0 + dx * np.cos(yaw0) - dy * np.sin(yaw0)
        exp_y = y0 + dx * np.sin(yaw0) + dy * np.cos(yaw0)
        exp_yaw = yaw0 + dyaw
        d_pos = float(np.hypot(x1 - exp_x, y1 - exp_y))
        d_yaw = abs(float(_wrap_angle(yaw1 - exp_yaw)))
        info(f"  reached x={x1:.3f} y={y1:.3f} yaw={np.degrees(yaw1):.1f}deg | "
             f"pos err={d_pos * 1000:.1f}mm yaw err={np.degrees(d_yaw):.2f}deg")

        if d_pos > args.nav_pos_tol or d_yaw > np.radians(args.nav_yaw_tol_deg):
            fail(f"move {i}: pose error exceeds tolerance (pos {d_pos * 1000:.1f}mm > "
                 f"{args.nav_pos_tol * 1000:.0f}mm, or yaw {np.degrees(d_yaw):.2f}deg > "
                 f"{args.nav_yaw_tol_deg}deg)")
        else:
            ok(f"move {i}: reached target within tolerance")


# ---------------------------------------------------------------------------
# Phase 4: gripper reset (send_command scalar path)
# ---------------------------------------------------------------------------
def _set_gripper_and_check(env, arm, position, label, args):
    if args.dry_run:
        print(f"  DRY  gripper {label}: would send {arm}_gripper -> {position:.3f}")
        return True
    obs = env.get_observation()
    env.send_action({f"{arm}_gripper": float(position)}, obs["timestamp"],
                    tool_center_point=env.tcp)
    print(f"  sent {label}: {arm}_gripper -> {position:.3f}")
    start = time.time()
    last = None
    while time.time() - start < args.gripper_timeout:
        status = env.zzk_client.receive_status()
        last = status.get(f"{arm}_gripper_position")
        if last is not None and abs(last - position) <= args.gripper_tol:
            ok(f"gripper {label}: reached {last:.3f} (target {position:.3f})")
            return True
        time.sleep(0.05)
    fail(f"gripper {label}: did not reach {position:.3f} within {args.gripper_timeout:.1f}s "
         f"(last read: {last!r})")
    return False


def phase_gripper(env, args):
    print("\n=== Phase 4: gripper reset (send_command scalar path) ===")
    if not confirm(args, f"Is it OK to cycle the {args.arm} gripper (release then re-arm)?"):
        return
    cfg = env.cfg
    arm = args.arm
    before = env.get_observation()["gripper"].get(arm)
    info(f"gripper position before: {before}")
    _set_gripper_and_check(env, arm, cfg.gripper_release_position, "release", args)
    _set_gripper_and_check(env, arm, cfg.gripper_engage_position, "engage", args)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
PHASE_FNS = {
    "twist": phase_twist,
    "position": phase_position,
    "navigation": phase_navigation,
    "gripper": phase_gripper,
}


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)  # surface the env's connect + compliance logs
    phases = ALL_PHASES if args.phases == "all" else [s.strip() for s in args.phases.split(",")]
    for p in phases:
        if p not in ALL_PHASES:
            raise SystemExit(f"Unknown phase {p!r}; choose from {ALL_PHASES}.")

    cfg = resolve_robot_params(args)  # CLI > env > configs/mmt/robots.yaml > default
    args.arm = cfg["arm"]
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} arm={cfg['arm']}")
    env = MmtOnlineRlEnv(
        MmtEnvConfig(arm=cfg["arm"]), fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
        enable_compliance=args.enable_compliance,
    )
    print(f"\nCommand-sending test | arm={args.arm} tcp={args.tcp} phases={phases} "
          f"compliance={'ON' if args.enable_compliance else 'OFF (stiff)'} "
          f"dry_run={args.dry_run}")

    try:
        for p in phases:
            PHASE_FNS[p](env, args)
    finally:
        env.close()
    print("\nDone.")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
