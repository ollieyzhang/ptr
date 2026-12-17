#!/usr/bin/env python3
"""
Real-robot / loopback test: raw command-sending interfaces (NO policy, no task config).

Four phases, run in sequence, each gated by a human confirmation prompt (skippable
via --yes) so an operator can clear the workspace before each one moves something
different. Every magnitude (twist deltas, position delta, navigation moves, gripper
tolerances) is a FIXED, safe default -- not a CLI flag -- and is printed to the operator
as part of each phase's confirmation prompt, so what's about to happen is always visible
before it happens:

  1. twist          — send_command: small chassis-frame delta twists on ONE arm, per axis
                      (orientation then position), oscillating +/- back to start.
  2. position       — send_position_command: the SAME per-axis oscillation trajectory as
                      phase 1 (orientation axes then position axes, +delta then back to
                      the baseline pose, each leg sent STEPS_PER_LEG times), but as
                      absolute-pose targets instead of twists -- so BOTH position and
                      orientation tracking get verified, not just one axis. The env always
                      connects with enable_compliance=True, so env._send_position_command
                      wraps each pose into a compliant request (see
                      MmtOnlineRlEnv._wrap_position_for_compliance). Moves to each target
                      as fast as possible then holds.
  3. navigation     — send_navigation_command (via MmtOnlineRlEnv.move_mobile_base): the
                      fixed 4-move square, then rotate in place +30deg then -30deg (both
                      directions).
  4. gripper        — send_command's scalar gripper path: release then re-engage, reading
                      back {arm}_gripper_position to confirm it actually moved.

After each of phases 1-3, reads back mmt_zebase's ZzkApiStatus v5 executed-reference-
motion feedback (``executed_parts_reference_motions``) and prints the echoed value next
to what was sent, so a MISMATCH (frame convention drift, wrong part_name, compliance
not engaging) shows up immediately instead of only being inferred from watching the
robot. Phase 4 reads back {arm}_gripper_position directly.

Task mode (--task place_large_cam): builds that task's REAL env (the same constructor
arguments mmt_online_rl.py's make_env() uses) and runs a fifth phase, ``policy_step``, that
drives the env's own ``step()`` with scripted normalized actions -- i.e. exactly the training
pipeline: denormalize -> tilt hold -> safety/box check -> velocity ``_send_command`` ->
5 Hz sleep -> observation + live reward. It records the twist actually sent, the obs
timestamp it was stamped with, the executed twist the server echoes, the measured TCP
velocity, and the step timing. With --task the default phase is ``policy_step`` only.
  python src/ptr/tests/2test_command_sending.py --robot tzkmc0003 --task place_large_cam

SAFETY:
  * Put the arm (and, for phase 3, the base) in FREE SPACE with clearance first.
  * All magnitudes are fixed, safe defaults -- printed before each phase's confirmation.
  * Use --phases to run a subset (e.g. re-run just one phase without repeating every
    confirmation): --phases twist,gripper

Usage (on the robot or against loopback):
    uv run python src/ptr/tests/test_command_sending.py --robot loopback
    uv run python src/ptr/tests/test_command_sending.py --robot tzkm0004 --phases twist,gripper

Saving readings: by default each PHASE gets its own CSV file -- every command sent +
every echo/verification result for that phase, appended in order -- so you can plot the
readings later and line them up with a separately-recorded video. Each row carries a
wall-clock ``wall_time`` (unix epoch seconds) -- sync it against your recording's own
start time. Rows are flushed to disk immediately (Ctrl+C kills this process abruptly,
without a graceful shutdown -- see ``_connect_zzk``), so nothing up to the last printed
line is lost. Always saved into THIS SAME ``src/ptr/tests/`` folder's ``outputs/``
subfolder (no path to configure; shared across every test script, see
``_common.output_path``): one ``command_sending_<robot>_<arm>_<phase>_<timestamp>.csv``
per phase run, plus a single shared
``command_sending_<robot>_<arm>_<timestamp>.meta.json`` for the whole session (run
config + which script produced it + which phase maps to which CSV). Turn saving off
with ``--no_save``.
"""
import argparse
import csv
import json
import logging
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv, STATE_POSE_ROWS
from src.ptr.tests._common import (SOURCE_POLICY, fail, fmt, info, latest_reference_motion,
                                   ok, output_path, wait_position_idle)

# 6-vec twist layout: [vx, vy, vz, wx, wy, wz]
POS_AXES = [("vx", 0), ("vy", 1), ("vz", 2)]
ROT_AXES = [("wx", 3), ("wy", 4), ("wz", 5)]
# Same indices, pose-style labels -- a pose is also [x, y, z, rx, ry, rz], so phase 2
# reuses the exact axis/index scheme phase 1 uses, just naming them for a pose context.
POSE_POS_AXES = [("x", 0), ("y", 1), ("z", 2)]
POSE_ROT_AXES = [("rx", 3), ("ry", 4), ("rz", 5)]
ALL_PHASES = ["twist", "position", "navigation", "gripper"]
TASK_PHASES = ["policy_step"]   # only with --task (needs the task env)

# --- Fixed, safe defaults for every phase -- NOT CLI flags. Printed + confirmed
# before each phase sends anything (see the phase_* functions). ------------------
# Phase 1 (twist): 0.2x the teleop arm max (0.2 rad/s / 0.125 m/s, mmt_zebase
# config/tzkm|tzkmc/common/teleop.json).
ROT_DELTA = 0.04     # rad/s
POS_DELTA = 0.025    # m/s
STEPS_PER_LEG = 50   # steps per +/- leg

# Phase 2 (position echo) -- deltas ALIGNED with phase 1's twist: the same TOTAL
# displacement phase 1's velocity achieves over one leg (STEPS_PER_LEG steps at the
# actual control rate), not an independent fixed constant. A small one-shot delta
# (e.g. 0.01 m/rad) can sit inside the compliant position controller's tracking
# deadband and produce no visible motion at all; matching phase 1's own achieved
# displacement guarantees phase 2 moves the arm by a comparable, visible amount.
def echo_deltas(rate):
    """(pos_delta_m, rot_delta_rad) for phase 2 = phase 1's POS_DELTA/ROT_DELTA
    velocities integrated over one full leg's duration (STEPS_PER_LEG / rate
    seconds) at the given control rate -- same total displacement as phase 1."""
    leg_duration = STEPS_PER_LEG / rate
    return POS_DELTA * leg_duration, ROT_DELTA * leg_duration


ECHO_TOL = 0.01      # max |echoed - sent| before FAIL (shared: m for position axes, rad for orientation axes)
ECHO_TIMEOUT = 3.0   # seconds to wait for a fresh echo / idle

# Phase 4 (navigation): a fixed square, then rotate in place +/-30 deg (two directions).
NAV_SQUARE_MOVES = [(0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (-0.3, 0.0, 0.0), (0.0, -0.3, 0.0)]
NAV_ROTATION_DEG = 30.0
NAV_POS_TOL = 0.05        # max allowed position error (m)
NAV_YAW_TOL_DEG = 5.0     # max allowed yaw error (degrees)

# Phase 5 (gripper).
GRIPPER_TOL = 0.1        # max |reached - target| before FAIL
GRIPPER_TIMEOUT = 2.0    # seconds to wait for the gripper to reach each target


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--phases", default=None,
                   help=f"Comma-separated subset of {ALL_PHASES + TASK_PHASES}, or 'all'. Default: "
                        "'all' without --task, 'policy_step' with --task.")
    p.add_argument("--task", default=None,
                   help="Task name (src/ptr/envs/mmt_online_rl_<task>_env.py, e.g. place_large_cam): "
                        "build that task's real env and enable the 'policy_step' phase.")
    p.add_argument("--amp", type=float, default=0.2,
                   help="policy_step: normalized action amplitude of the per-axis legs (1.0 = the "
                        "env's full per-axis speed).")
    p.add_argument("--leg_steps", type=int, default=15,
                   help="policy_step: env steps per +/- leg (15 steps = 3 s at 5 Hz).")
    p.add_argument("--seed", type=int, default=0, help="policy_step: seed of the random-action leg.")
    p.add_argument("--no_compliance", action="store_true",
                   help="DIAGNOSTIC (--task only): build the env with enable_compliance=False, so "
                        "velocity commands are sent as plain 6-element twists with no compliance "
                        "request (the training run always uses compliance ON). Use it to see "
                        "whether shaking comes from the admittance controller.")
    p.add_argument("--reset_first", action="store_true",
                   help="policy_step: run the task env's own reset() (moves the arm through the "
                        "reset stages) before the legs. Without it the arm must already be inside "
                        "the task's safety box.")
    p.add_argument("--tcp", default="gripper_tip", choices=["gripper_tip", "arm_tip"])
    p.add_argument("--rate", type=float, default=5.0, help="Control rate (Hz).")
    p.add_argument("--yes", action="store_true",
                   help="Skip the free-space confirmation prompt before each phase.")
    p.add_argument("--no_save", action="store_true",
                   help="Don't save readings to disk (default: always save into this "
                        "same tests/ folder) — print only.")
    return p.parse_args()


class CommandLog:
    """Per-command CSV logger -- ALWAYS saved into this tests/ folder (see main()), no
    path to configure. One row per significant event across all 4 phases (a command
    sent, or an echo/verification result), so a plotting script can reconstruct exactly
    what was commanded and what the robot reported back, in order. ``sent``/``echoed``
    are JSON-encoded lists (``json.loads()`` them when plotting); ``wall_time`` is a
    unix epoch, for lining this run up against a separately-recorded video."""
    COLUMNS = ["wall_time", "phase", "event", "part", "axis", "sent", "echoed",
               "delta", "tol", "passed", "note"]

    def __init__(self, path):
        self.file = open(path, "w", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(self.COLUMNS)
        self.file.flush()

    def row(self, phase, event, part="", axis="", sent=None, echoed=None,
            delta="", tol="", passed="", note=""):
        self.writer.writerow([
            f"{time.time():.3f}", phase, event, part, axis,
            json.dumps([float(x) for x in sent]) if sent is not None else "",
            json.dumps([float(x) for x in echoed]) if echoed is not None else "",
            delta, tol, passed, note,
        ])
        self.file.flush()   # Ctrl+C kills abruptly (SIG_DFL) -- flush every row

    def close(self):
        self.file.close()


class _NullLog:
    """No-op logger for --no_save, so call sites never need an `if log:` guard."""
    def row(self, *args, **kwargs):
        pass

    def close(self):
        pass


def confirm(args, prompt):
    """Human clearance gate before a phase moves something. Skipped by --yes."""
    if args.yes:
        return True
    resp = input(f"{prompt} type 'go' (or anything else to skip this phase): ")
    if resp.strip().lower() != "go":
        print("  Skipped.")
        return False
    return True


# ---------------------------------------------------------------------------
# Phase 1: arm twist (send_command)
# ---------------------------------------------------------------------------
def send_leg(env, arm, tcp, axis_idx, axis_name, value, steps, rate, log):
    """Send `steps` twist commands with `value` on one axis; zero elsewhere.
    After the last send, read back the echoed twist and compare.

    Also reads back the REAL executed chassis_V_tcp after EVERY send (not just
    once at the end of the leg) and logs it as this row's `echoed` value --
    mirrors send_position_leg's per-step `_current_full_pose` readback, and is
    what plot_command_sending.py needs to draw a dense actual-twist curve
    instead of a single end-of-leg point."""
    arm_key = f"{arm}_arm"
    period = 1.0 / rate

    for _ in range(steps):
        vec = [0.0] * 6
        vec[axis_idx] = value

        # generate a dict of structured status.
        obs = env.get_observation()
        ts = obs["timestamp"]
        print(f"observed timestamp={ts:.3f}  sending {arm_key} twist {np.round(vec, 4).tolist()} ")
        t_send = time.time()
        env._send_command({arm_key: vec}, ts, tcp)

        # Real-time readback: same ring/source filter as the end-of-leg check
        # below, but polled every step with a budget capped well under the
        # control period so it can't blow the loop's rate.
        _, motion = latest_reference_motion(env, arm_key, timeout=min(0.5 * period, 0.1),
                                            poll=0.02, source=SOURCE_POLICY)
        echoed = (np.asarray(motion["chassis_V_tcp"], np.float32)
                  if motion is not None and motion["chassis_V_tcp"] is not None else None)
        log.row("twist", "send", part=arm_key, axis=axis_name, sent=vec, echoed=echoed)

        elapsed = time.time() - t_send
        if elapsed < period:
            time.sleep(period - elapsed)

    sent = np.zeros(6, np.float32)
    sent[axis_idx] = value
    _, motion = latest_reference_motion(env, arm_key, timeout=0.5, poll=0.05, source=SOURCE_POLICY)
    if motion is None or motion["chassis_V_tcp"] is None:
        fail(f"[echo] no executed twist sample for '{arm_key}' — status did not report "
             f"what we sent.")
        log.row("twist", "echo", part=arm_key, axis=axis_name, sent=sent, passed=False,
                note="no executed_parts_reference_motions sample")
        return
    echoed = np.asarray(motion["chassis_V_tcp"], np.float32)
    d = float(np.abs(echoed - sent).max())
    tol = max(abs(value) * 0.5, 1e-3)
    passed = d <= tol
    if passed:
        ok(f"[echo] chassis_V_tcp={fmt(echoed)} vs sent {fmt(sent)} (|Δ|={d:.4f})")
    else:
        fail(f"[echo] chassis_V_tcp={fmt(echoed)} vs sent {fmt(sent)} (|Δ|={d:.4f}) MISMATCH")
    log.row("twist", "echo", part=arm_key, axis=axis_name, sent=sent, echoed=echoed,
            delta=f"{d:.4f}", tol=f"{tol:.4f}", passed=passed)


def run_twist_phase(env, args, name, axes, delta, log):
    print(f"\n-- {name} phase (delta={delta}) --")
    for axis_name, idx in axes:
        print(f"axis {axis_name}: +{delta} x{STEPS_PER_LEG}, then -{delta} "
              f"x{STEPS_PER_LEG} (return)")
        send_leg(env, args.arm, args.tcp, idx, axis_name, +delta, STEPS_PER_LEG, args.rate, log)
        send_leg(env, args.arm, args.tcp, idx, axis_name, -delta, STEPS_PER_LEG, args.rate, log)


def phase_twist(env, args, log):
    print("\n=== Phase 1: arm twist (send_command) ===")
    print(f"  Fixed deltas: rotation={ROT_DELTA} rad/s, translation={POS_DELTA} m/s, "
          f"{STEPS_PER_LEG} steps/leg @ {args.rate} Hz")
    if not confirm(args, f"Is the {args.arm} arm in FREE SPACE with clearance? "
                         f"(will oscillate rot={ROT_DELTA} rad/s, pos={POS_DELTA} m/s)"):
        return
    run_twist_phase(env, args, "ORIENTATION", ROT_AXES, ROT_DELTA, log)
    run_twist_phase(env, args, "POSITION", POS_AXES, POS_DELTA, log)
    obs = env.get_observation()
    stop_vec = [0.0] * 6
    env._send_command({f"{args.arm}_arm": stop_vec}, obs["timestamp"], args.tcp)
    log.row("twist", "send", part=f"{args.arm}_arm", axis="stop", sent=stop_vec)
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


def linear_reference_trajectory(start, end, steps):
    """``steps`` waypoints linearly interpolating from ``start`` to ``end``
    (excludes ``start`` itself, includes ``end`` as the final waypoint). Each
    waypoint steps by exactly ``(end - start) / steps`` -- a CONSTANT per-step
    increment, not a single repeated target. This is what makes the velocity
    constraint satisfied by construction: per-step increment / control period
    == (end-start)/steps * rate == POS_DELTA or ROT_DELTA exactly (see
    ``echo_deltas``, which sizes ``end-start`` as ``velocity * steps/rate`` in the
    first place) -- so this trajectory moves the reference at exactly the same
    velocity phase 1's twist uses, just expressed as a sequence of absolute-pose
    waypoints instead of a twist."""
    start = np.asarray(start, np.float32)
    end = np.asarray(end, np.float32)
    step_vec = (end - start) / steps
    return [start + step_vec * (i + 1) for i in range(steps)]


def _check_leg_echo(env, part_name, axis_name, phase, target, log):
    """Shared tail of send_position_leg: read back the reference-motion echo ONCE
    after a leg finishes and confirm the echoed ``chassis_T_tcp_reference`` matches
    the leg's final waypoint (``target``, all 6 dims, so BOTH position and
    orientation axes are checked, not just whichever axis this leg moved) and that
    ``chassis_V_tcp`` stays None (pose-sourced, not velocity-sourced)."""
    _, motion = latest_reference_motion(env, part_name, timeout=ECHO_TIMEOUT, source=SOURCE_POLICY)
    if motion is None:
        fail(f"{phase} echo ({axis_name}): no executed_parts_reference_motions sample "
             f"for '{part_name}' arrived within {ECHO_TIMEOUT}s.")
        log.row(phase, "echo", part=part_name, axis=axis_name, sent=target, passed=False,
                note="no executed_parts_reference_motions sample")
        return False
    passed = True
    if motion["chassis_V_tcp"] is not None:
        fail(f"{phase} echo ({axis_name}): chassis_V_tcp is populated for a "
             f"position-sourced command (expected None).")
        passed = False
    echoed = np.asarray(motion["chassis_T_tcp_reference"], np.float32)
    d = float(np.abs(echoed - target).max())
    if d > ECHO_TOL:
        fail(f"{phase} echo ({axis_name}): sent target {target.tolist()} but status "
             f"echoed {echoed.tolist()} (|Δ|={d:.4f} > {ECHO_TOL}).")
        passed = False
    else:
        ok(f"{phase} echo ({axis_name}): status echoed {echoed.tolist()} (|Δ|={d:.4f})")
    log.row(phase, "echo", part=part_name, axis=axis_name, sent=target, echoed=echoed,
            delta=f"{d:.4f}", tol=f"{ECHO_TOL}", passed=passed)
    return passed


def send_position_leg(env, part_name, axis_name, start, end, steps, rate, log,
                      *, phase="position", send_fn=None):
    """Send a LINEAR, velocity-limited reference trajectory from ``start`` to
    ``end`` (see ``linear_reference_trajectory``) -- ``steps`` DIFFERENT waypoints,
    one per control tick, not the same fixed target repeated. This is what tests
    TRACKING a moving reference (matching phase 1's twist velocity exactly), not
    just holding a static one. Each waypoint is a bare ``{part: [x,y,z,rx,ry,rz]}``
    list, the SAME shape ``_twist_to_command`` builds. ``send_fn`` (default
    ``env._send_position_command``) wraps this into the dict form the ZZK send
    path needs to request a compliant move (``{"pose": [...], "compliance": {...}}``
    -- see ``_wrap_position_for_compliance``); a bare list stays exactly 6 elements
    as required by ``zzk_api_client.py::_extract_position_target``, unlike the
    velocity path's 12-element ``_pad_arm_actions_for_compliance`` padding.

    Every step ALSO reads back the actual measured pose (from the ZZK state, not the
    reference-motion ring) right after sending, so both the REFERENCE (commanded
    waypoint) and the ACTUAL position/orientation trajectories get recorded across
    the whole leg -- lets you plot tracking response/lag against a moving target,
    not just convergence to a static one. This never stops or shortens the leg
    based on how large that per-step mismatch is -- a large tracking error is
    itself something worth recording (e.g. under compliance the arm may lag or not
    fully reach the reference if it meets resistance), not a reason to abort.

    After the leg, ALSO reads back the reference-motion echo ONCE (mirrors
    ``send_leg``, see ``_check_leg_echo``). Calling the env's own send method (not
    ``zzk_client``'s directly) means this exercises the REAL code path ``step()``
    uses."""
    send_fn = send_fn or env._send_position_command
    period = 1.0 / rate
    waypoints = linear_reference_trajectory(start, end, steps)
    for wp in waypoints:
        send_fn({part_name: [float(x) for x in wp]}, env.tcp)
        actual = _current_full_pose(env)   # measured pose right after this send -- ACTUAL trajectory
        d_step = float(np.abs(actual - wp).max())
        print(f"sending {part_name} {phase} waypoint {np.round(wp, 4).tolist()} -> "
              f"actual {np.round(actual, 4).tolist()} (|Δ|={d_step:.4f}) "
              f"(tcp={env.tcp}, compliance=ON)")
        # sent=waypoint/echoed=actual every step, regardless of |Δ| -- never stop
        # the leg on a large mismatch, just keep recording both trajectories.
        log.row(phase, "send", part=part_name, axis=axis_name, sent=wp,
                echoed=actual, delta=f"{d_step:.4f}", note="compliance=ON")
        time.sleep(period)
    wait_position_idle(env, ECHO_TIMEOUT)
    return _check_leg_echo(env, part_name, axis_name, phase, waypoints[-1], log)


def run_position_phase(env, args, part_name, name, axes, delta, baseline, log, *, phase="position"):
    """Mirrors run_twist_phase's per-axis oscillation, but as a linear reference
    TRAJECTORY of absolute-pose waypoints instead of a twist: for each axis, ramp
    from the BASELINE pose to +delta over STEPS_PER_LEG waypoints, then ramp back
    to the exact baseline over STEPS_PER_LEG more -- so, unlike a twist's open-loop
    integration, the arm always ends this phase exactly where it started (no
    cumulative drift across axes or repeated runs), while still moving the
    reference at the SAME velocity phase 1 uses (see linear_reference_trajectory)."""
    print(f"\n-- {name} phase (delta={delta}) --")
    passed = True
    for axis_name, idx in axes:
        print(f"axis {axis_name}: ramp +{delta} over {STEPS_PER_LEG} steps, "
              f"then ramp back to baseline over {STEPS_PER_LEG} steps")
        target = baseline.copy()
        target[idx] += delta
        passed = send_position_leg(env, part_name, axis_name, baseline, target,
                                   STEPS_PER_LEG, args.rate, log, phase=phase) and passed
        passed = send_position_leg(env, part_name, f"{axis_name}_return", target, baseline,
                                   STEPS_PER_LEG, args.rate, log, phase=phase) and passed
    return passed


def phase_position(env, args, log):
    print("\n=== Phase 2: arm position (send_position_command, compliance ON) ===")
    echo_pos_delta, echo_rot_delta = echo_deltas(args.rate)
    print(f"  Fixed deltas: rotation={echo_rot_delta:.4f} rad, translation={echo_pos_delta:.4f} m, "
          f"{STEPS_PER_LEG} steps/leg @ {args.rate} Hz (aligned with phase 1's twist velocity "
          f"integrated over one leg -- same total displacement, as absolute-pose targets)")
    if not confirm(args, f"Is the {args.arm} arm in FREE SPACE with clearance?"):
        return
    part_name = f"{env.arm}_arm"
    baseline = _current_full_pose(env)
    info(f"position baseline: {np.round(baseline, 4).tolist()}")
    run_position_phase(env, args, part_name, "ORIENTATION", POSE_ROT_AXES, echo_rot_delta, baseline, log)
    run_position_phase(env, args, part_name, "POSITION", POSE_POS_AXES, echo_pos_delta, baseline, log)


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


def phase_navigation(env, args, log):
    """Fixed sequence: the 4-move square, then rotate in place +NAV_ROTATION_DEG and
    -NAV_ROTATION_DEG (two directions) to exercise both rotation signs."""
    print("\n=== Phase 3: base navigation (send_navigation_command) ===")
    print(f"  Fixed moves: nav_square (0.3m legs) then rotate "
          f"+{NAV_ROTATION_DEG:.0f}deg then -{NAV_ROTATION_DEG:.0f}deg")
    if not confirm(args, "Is the mobile base in FREE SPACE with clearance?"):
        return
    moves = list(NAV_SQUARE_MOVES) + [(0.0, 0.0, np.radians(NAV_ROTATION_DEG)),
                                       (0.0, 0.0, -np.radians(NAV_ROTATION_DEG))]

    for i, (dx, dy, dyaw) in enumerate(moves):
        x0, y0, yaw0 = _chassis_xyyaw(env)
        info(f"move {i}: current pose x={x0:.3f} y={y0:.3f} yaw={np.degrees(yaw0):.1f}deg | "
             f"commanding delta dx={dx:.3f} dy={dy:.3f} dyaw={np.degrees(dyaw):.1f}deg")
        log.row("navigation", "send", part="chassis", axis=i, sent=[dx, dy, dyaw],
                note=f"before x={x0:.3f} y={y0:.3f} yaw={np.degrees(yaw0):.1f}deg")
        env.move_mobile_base([dx, dy, dyaw])
        x1, y1, yaw1 = _chassis_xyyaw(env)

        exp_x = x0 + dx * np.cos(yaw0) - dy * np.sin(yaw0)
        exp_y = y0 + dx * np.sin(yaw0) + dy * np.cos(yaw0)
        exp_yaw = yaw0 + dyaw
        d_pos = float(np.hypot(x1 - exp_x, y1 - exp_y))
        d_yaw = abs(float(_wrap_angle(yaw1 - exp_yaw)))
        info(f"  reached x={x1:.3f} y={y1:.3f} yaw={np.degrees(yaw1):.1f}deg | "
             f"pos err={d_pos * 1000:.1f}mm yaw err={np.degrees(d_yaw):.2f}deg")

        passed = not (d_pos > NAV_POS_TOL or d_yaw > np.radians(NAV_YAW_TOL_DEG))
        if not passed:
            fail(f"move {i}: pose error exceeds tolerance (pos {d_pos * 1000:.1f}mm > "
                 f"{NAV_POS_TOL * 1000:.0f}mm, or yaw {np.degrees(d_yaw):.2f}deg > "
                 f"{NAV_YAW_TOL_DEG}deg)")
        else:
            ok(f"move {i}: reached target within tolerance")
        log.row("navigation", "echo", part="chassis", axis=i, sent=[dx, dy, dyaw],
                echoed=[x1 - x0, y1 - y0, _wrap_angle(yaw1 - yaw0)],
                delta=f"pos={d_pos * 1000:.1f}mm,yaw={np.degrees(d_yaw):.2f}deg",
                tol=f"pos={NAV_POS_TOL * 1000:.0f}mm,yaw={NAV_YAW_TOL_DEG}deg",
                passed=passed)


# ---------------------------------------------------------------------------
# Phase 4: gripper reset (send_command scalar path)
# ---------------------------------------------------------------------------
def _set_gripper_and_check(env, arm, position, label, log):
    # env's own gripper helper -- always send_command (mode-independent), matching how
    # _reset_robot() cycles the gripper. env.send_action() would wrongly dispatch this
    # through send_position_command given this script's default cfg.command_mode="position".
    env._set_gripper(float(position))
    print(f"  sent {label}: {arm}_gripper -> {position:.3f}")
    log.row("gripper", "send", part=f"{arm}_gripper", sent=[position], note=label)
    start = time.time()
    last = None
    while time.time() - start < GRIPPER_TIMEOUT:
        status = env.zzk_client.receive_status()
        last = status.get(f"{arm}_gripper_position")
        if last is not None and abs(last - position) <= GRIPPER_TOL:
            ok(f"gripper {label}: reached {last:.3f} (target {position:.3f})")
            log.row("gripper", "echo", part=f"{arm}_gripper", sent=[position],
                    echoed=[last], delta=f"{abs(last - position):.4f}", tol=f"{GRIPPER_TOL}",
                    passed=True, note=label)
            return True
        time.sleep(0.05)
    fail(f"gripper {label}: did not reach {position:.3f} within {GRIPPER_TIMEOUT:.1f}s "
         f"(last read: {last!r})")
    log.row("gripper", "echo", part=f"{arm}_gripper", sent=[position],
            echoed=[last] if last is not None else None,
            delta=f"{abs(last - position):.4f}" if last is not None else "",
            tol=f"{GRIPPER_TOL}", passed=False, note=label)
    return False


def phase_gripper(env, args, log):
    print("\n=== Phase 4: gripper reset (send_command scalar path) ===")
    cfg = env.cfg
    print(f"  Fixed positions: release={cfg.gripper_release_position:.3f} "
          f"engage={cfg.gripper_engage_position:.3f}")
    if not confirm(args, f"Is it OK to cycle the {args.arm} gripper (release then re-arm)?"):
        return
    arm = args.arm
    before = env.get_observation()["gripper"].get(arm)
    info(f"gripper position before: {before}")
    log.row("gripper", "before", part=f"{arm}_gripper",
            echoed=[before] if before is not None else None)
    _set_gripper_and_check(env, arm, cfg.gripper_release_position, "release", log)

    time.sleep(5)
    
    _set_gripper_and_check(env, arm, cfg.gripper_engage_position, "engage", log)


# ---------------------------------------------------------------------------
# Phase 5 (--task only): the task env's REAL step() pipeline
# ---------------------------------------------------------------------------
def policy_step_patterns(n_dims, amp, leg_steps, seed):
    """[(name, [normalized action, ...])]: hold, then +amp / -amp on each action axis, then a
    uniform-random [-1, 1] leg (what the actor's random_steps phase sends), then a short hold."""
    zero = np.zeros(n_dims, np.float32)
    axis_names = ["x", "y", "z", "yaw", "wx", "wy", "wz"][:n_dims]
    patterns = [("hold", [zero] * leg_steps)]
    for i, name in enumerate(axis_names):
        up = zero.copy()
        up[i] = amp
        patterns += [(f"{name}+", [up] * leg_steps), (f"{name}-", [-up] * leg_steps)]
    rng = np.random.default_rng(seed)
    patterns.append(("random", [rng.uniform(-1.0, 1.0, n_dims).astype(np.float32)
                                for _ in range(2 * leg_steps)]))
    patterns.append(("hold_end", [zero] * 5))
    return patterns


def phase_policy_step(env, args, log):
    from scipy.spatial.transform import Rotation
    mod = sys.modules[type(env).__module__]
    mode = env.action_config.mode
    scale = np.asarray(mod._ACTION_SCALES[mode], np.float64)
    arm_key = f"{env.arm}_arm"
    period = env.control_period
    print(f"\n=== Phase 5: {type(env).__name__}.step() pipeline (velocity, compliance "
          f"{'ON' if env.enable_compliance else 'OFF'}) ===")
    print(f"  command_mode={env.cfg.command_mode} tcp={env.tcp} control={1.0 / period:.1f} Hz "
          f"action mode={mode} per-axis scale (m/s | rad/s)={np.round(scale, 4).tolist()}")
    print(f"  tilt hold: gain={env.cfg.orientation_hold_gain} /s, max={env.cfg.max_orientation_hold_rate} rad/s")
    print(f"  legs: amp={args.amp} ({np.round(args.amp * scale, 4).tolist()}) x {args.leg_steps} steps, "
          f"then a uniform-random [-1,1] leg ({2 * args.leg_steps} steps)")

    # The tilt hold regulates the tool +Z axis to the orientation captured ONCE when the env was
    # built (env.reset_ee_orientation) -- a stale reference makes the arm rotate at up to
    # max_orientation_hold_rate on every step.
    cur = Rotation.from_euler("xyz", np.asarray(env.current_ee_pose()[3:6], np.float64))
    ref = Rotation.from_euler("xyz", np.asarray(env.reset_ee_orientation, np.float64)[:3])
    tilt_deg = float(np.degrees(np.arccos(np.clip(np.dot(cur.apply([0, 0, 1]), ref.apply([0, 0, 1])), -1, 1))))
    hold_w = float(np.linalg.norm(mod._roll_pitch_hold_velocity(env)))
    info(f"tilt-hold reference vs current tool axis: {tilt_deg:.2f} deg  (hold would command "
         f"{hold_w:.4f} rad/s now)")

    if args.reset_first:
        if not confirm(args, f"policy_step will run {type(env).__name__}.reset() (the arm moves through "
                             f"the reset stages). Workspace clear?"):
            return
        env.reset()
    pose_t = env.current_ee_pose_eef_target_frame()
    if pose_t is None:
        fail("no target-frame pose (mobile base calibration invalid?) -- step() would hold every step.")
        return
    inside = bool(np.all(pose_t[:3] >= mod.STATE_RANGE_LO) and np.all(pose_t[:3] <= mod.STATE_RANGE_HI))
    info(f"target-frame pose x,y,z={np.round(pose_t[:3] * 1e3, 1).tolist()} mm  box lo={np.round(mod.STATE_RANGE_LO * 1e3, 0).tolist()} "
         f"hi={np.round(mod.STATE_RANGE_HI * 1e3, 0).tolist()} mm -> {'inside' if inside else 'OUTSIDE'}")
    if not inside:
        fail("the arm is outside the safety box, so step() would hold every step. Move it inside "
             "(e.g. run the episode reset) or pass --reset_first.")
        return
    if not confirm(args, f"Is the {args.arm} arm in FREE SPACE (not touching the part or the jig)? "
                         f"It will move up to ~{args.amp * scale[0] * args.leg_steps * period * 1e3:.0f} mm per leg."):
        return

    if env.reward_fn is not None and env._status is not None:
        env.reward_fn.reset(env._status)
    env._poll_status()   # fresh obs timestamp for the first step

    sent = []   # (wall time, obs timestamp ns, commanded twist) of every _send_command call
    orig_send = env._send_command

    def _capture(command, observation_timestamp, tcp):
        sent.append((time.time(), int(observation_timestamp),
                     np.asarray(command[arm_key], np.float64)[:6]))
        return orig_send(command, observation_timestamp, tcp)

    env._send_command = _capture
    step_ms, gaps_ms, obs_dts_ms, triggered, latched = [], [], [], 0, 0
    last_start = None
    try:
        for name, actions in policy_step_patterns(len(scale), args.amp, args.leg_steps, args.seed):
            cmd_v, meas_v, flips, prev_sign = [], [], 0, None
            print(f"-- {name} ({len(actions)} steps)")
            for a in actions:
                n_before = len(sent)
                ts0, p0 = env._status.get("timestamp"), np.asarray(env.current_ee_pose()[:3], np.float64)
                t0 = time.time()
                _, _, _, _, step_info = env.step(a)
                dur = time.time() - t0
                step_ms.append(dur * 1e3)
                if last_start is not None:
                    gaps_ms.append((t0 - last_start) * 1e3)
                last_start = t0
                ts1, p1 = env._status.get("timestamp"), np.asarray(env.current_ee_pose()[:3], np.float64)
                v_meas = (p1 - p0) / ((ts1 - ts0) * 1e-9) if ts0 and ts1 and ts1 > ts0 else np.full(3, np.nan)
                _, motion = latest_reference_motion(env, arm_key, timeout=0.05, poll=0.01, source=SOURCE_POLICY)
                echoed = (np.asarray(motion["chassis_V_tcp"], np.float32)
                          if motion is not None and motion["chassis_V_tcp"] is not None else None)
                if len(sent) > n_before:
                    wall, obs_ts, twist = sent[-1]
                    if len(sent) > 1 and n_before > 0:
                        obs_dts_ms.append((obs_ts - sent[n_before - 1][1]) * 1e-6)
                    cmd_v.append(twist[:3])
                    sign = np.sign(twist[:3])
                    if prev_sign is not None:
                        flips += int(np.sum((sign != prev_sign) & (sign != 0) & (prev_sign != 0)))
                    prev_sign = sign
                    log.row("policy_step", "send", part=arm_key, axis=name, sent=twist, echoed=echoed,
                            delta=f"{dur * 1e3:.1f}",
                            note=f"action={np.round(a, 3).tolist()} meas_v={np.round(v_meas, 4).tolist()} "
                                 f"obs_ts={obs_ts} range_trip={bool(step_info.get('state_range_triggered'))}")
                meas_v.append(v_meas)
                triggered += bool(step_info.get("state_range_triggered"))
                latched += bool(step_info.get("expert_control"))
            if cmd_v:
                c, m = np.mean(cmd_v, axis=0), np.nanmean(np.array(meas_v), axis=0)
                print(f"   commanded mean v={np.round(c * 1e3, 2).tolist()} mm/s | measured={np.round(m * 1e3, 2).tolist()} mm/s "
                      f"| per-axis sign flips in the commanded twist: {flips}")
    finally:
        env._send_command = orig_send
        env.step(np.zeros(len(scale), np.float32))   # leave the arm with a zero-twist command
    st, gp = np.asarray(step_ms), np.asarray(gaps_ms)
    print(f"[timing] env.step(): mean {st.mean():.0f} ms, p95 {np.percentile(st, 95):.0f} ms, max {st.max():.0f} ms "
          f"(period {period * 1e3:.0f} ms); step-start gap mean {gp.mean():.0f} ms, max {gp.max():.0f} ms")
    if obs_dts_ms:
        d = np.asarray(obs_dts_ms)
        print(f"[stamp] obs timestamp change between consecutive commands: mean {d.mean():.0f} ms, min {d.min():.0f} ms, "
              f"max {d.max():.0f} ms, repeated (0 ms) {int(np.sum(d == 0))}x of {len(d)}")
    print(f"[flags] state-range holds: {triggered}, safety-latch steps: {latched}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
PHASE_FNS = {
    "policy_step": phase_policy_step,
    "twist": phase_twist,
    "position": phase_position,
    "navigation": phase_navigation,
    "gripper": phase_gripper,
}


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)  # surface the env's connect + compliance logs
    allowed = ALL_PHASES + (TASK_PHASES if args.task else [])
    if args.phases is None:
        phases = list(TASK_PHASES) if args.task else list(ALL_PHASES)
    elif args.phases == "all":
        phases = list(ALL_PHASES)
    else:
        phases = [s.strip() for s in args.phases.split(",")]
    for p in phases:
        if p not in allowed:
            raise SystemExit(f"Unknown phase {p!r}; choose from {allowed}"
                             f"{'' if args.task else ' (policy_step needs --task)'}.")

    cfg = resolve_robot_params(args)  # CLI > env > src/ptr/config/robots.yaml > default
    args.arm = cfg["arm"]
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} arm={cfg['arm']}")
    if args.task:
        # Same constructor arguments as mmt_online_rl.py's make_env() (task class lookup as in
        # load_task_and_apply_hyperparams). render_reward off: only the live viewer's IPC.
        import importlib
        module = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{args.task}_env")
        task_cls = getattr(module, "".join(w.capitalize() for w in args.task.split("_")) + "Env")
        env = task_cls(
            arm=cfg["arm"], fake_env=False,
            zzk_api_client_path=cfg["zzk_api_client_path"],
            robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
            enable_compliance=not args.no_compliance, render_reward=False,
        )
        if args.no_compliance:
            print("[diagnostic] compliance OFF -- NOT the training configuration.")
    else:
        env = MmtOnlineRlEnv(
            MmtEnvConfig(arm=cfg["arm"]), fake_env=False,
            zzk_api_client_path=cfg["zzk_api_client_path"],
            robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
            enable_compliance=True,   # always on -- no --enable_compliance flag
        )
    print(f"\nCommand-sending test | arm={args.arm} tcp={args.tcp} phases={phases} "
          f"compliance=ON")

    # One CSV per phase actually run, sharing a single timestamp + a single meta.json
    # for the whole session -- always this same tests/ folder's outputs/ subfolder,
    # no path to configure.
    csv_paths = {}
    if not args.no_save:
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_paths = {p: output_path(f"command_sending_{cfg['robot']}_{args.arm}_{p}_{run_ts}.csv")
                    for p in phases}
        meta_path = output_path(f"command_sending_{cfg['robot']}_{args.arm}_{run_ts}.meta.json")
        echo_pos_delta, echo_rot_delta = echo_deltas(args.rate)
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name,   # which script produced this dataset
                "robot": cfg["robot"], "robot_hostname": cfg["robot_hostname"],
                "robot_port": cfg["robot_port"], "arm": args.arm, "tcp": args.tcp,
                "rate": args.rate, "phases": phases, "task": args.task,
                "amp": args.amp, "leg_steps": args.leg_steps, "seed": args.seed,
                "compliance": not (args.task and args.no_compliance),
                "files": {p: str(path) for p, path in csv_paths.items()},
                "rot_delta": ROT_DELTA, "pos_delta": POS_DELTA, "steps_per_leg": STEPS_PER_LEG,
                "echo_rot_delta": echo_rot_delta, "echo_pos_delta": echo_pos_delta,
                "echo_tol": ECHO_TOL, "echo_timeout": ECHO_TIMEOUT,
                "nav_square_moves": NAV_SQUARE_MOVES, "nav_rotation_deg": NAV_ROTATION_DEG,
                "nav_pos_tol": NAV_POS_TOL, "nav_yaw_tol_deg": NAV_YAW_TOL_DEG,
                "gripper_tol": GRIPPER_TOL, "gripper_timeout": GRIPPER_TIMEOUT,
                "started_wall_time": time.time(),   # sync point for a video recording
            }, f, indent=2)
        print(f"[save] metadata -> {meta_path}")
        for p, path in csv_paths.items():
            print(f"[save] {p} readings -> {path}")
        print()

    for p in phases:
        log = CommandLog(csv_paths[p]) if not args.no_save else _NullLog()
        PHASE_FNS[p](env, args, log)
        log.close()
    # Deliberately NOT env.close(): no stop/hold command after the last phase -- the
    # arm is left exactly where it is (position control holds it there already), and
    # a subsequent online-RL training run's own reset() is what re-initializes it,
    # not this script.
    print("\nDone.")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
