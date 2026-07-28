#!/usr/bin/env python3
"""
Real-robot-only test: grasp success reward (READ-ONLY, no commands sent).

Teleoperate the mmt_zebase robot by hand; this script continuously reads the
ZZK status (wrench + gripper), runs the PickSuccessClassifier, and prints whether
the object is judged grasped. It never sends an action, so it is safe to run
while a human drives the arm.

REAL ROBOT ONLY — the loopback sim is kinematic (no contact physics), so the
force-based reward always reads ~0 there; there is nothing to validate in loopback.

Baseline: at startup it captures the tared vertical-force baseline from the first
observation — so START WITH THE GRIPPER EMPTY / NOT HOLDING ANYTHING. Then grasp
an object and watch `grasped` flip.

Also prints ZzkApiStatus's command-source attribution (`active_command_source`)
and whether the grasp arm's part appears in the executed-reference-motion ring
(`executed_parts_reference_motions`, ZzkApiStatus v5) — while you teleoperate by
hand this should read `src=teleop, ref=yes`; anything else means the status/command
alignment for this arm/part_name is off.

Usage (on the robot):
    uv run python src/ptr/tests/test_success_reward.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir \
        --arm right --gripper magnetic
"""
import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.rewards.gripper import GripperPositionDetector
from src.ptr.rewards.pick_success_classifier_state import PickSuccessClassifier
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.tests._common import SOURCE_NAMES


def build_detector(gripper, args):
    if gripper == "magnetic":
        return GripperPositionDetector.magnetic(closed_below=args.gripper_closed_below)
    if gripper == "robotiq":
        return GripperPositionDetector.robotiq((args.gripper_closed_lo, args.gripper_closed_hi))
    return None  # force-only (no gripper gate)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--gripper", default=None,
                   choices=["none", "robotiq", "magnetic"],
                   help="Override gripper-close detector; 'none' = force-only.")
    p.add_argument("--frame", default="gripper_tip_in_chassis",
                   help="Wrench frame (gravity-aligned recommended).")
    p.add_argument("--force-threshold", type=float, default=3.0,
                   help="|fz| (N) at logistic midpoint = payload weight for p=0.5.")
    p.add_argument("--force-scale", type=float, default=1.0)
    p.add_argument("--gripper-closed-below", type=float, default=0.2,
                   help="magnetic: closed when gripper_position <= this (rad).")
    p.add_argument("--gripper-closed-lo", type=float, default=0.01,
                   help="robotiq: closed band low.")
    p.add_argument("--gripper-closed-hi", type=float, default=0.05,
                   help="robotiq: closed band high.")
    p.add_argument("--rate", type=float, default=5.0, help="Print rate (Hz).")
    p.add_argument("--duration", type=float, default=0.0,
                   help="Seconds to run; 0 = until Ctrl+C.")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)  # CLI > env > configs/mmt/robots.yaml > default
    if cfg["robot"] == "loopback":
        raise SystemExit(
            "test_success_reward.py is real-robot only: the loopback sim is kinematic "
            "(no contact physics), so the force-based reward always reads ~0 there — "
            "there is nothing to validate. Pass --robot <a real robot profile>.")
    gripper = args.gripper or cfg["gripper"]
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} "
          f"arm={cfg['arm']} gripper={gripper}")

    reward = PickSuccessClassifier(
        arm=cfg["arm"], frame=args.frame,
        force_threshold=args.force_threshold, force_scale=args.force_scale,
        gripper_detector=build_detector(gripper, args),
    )

    trainer = MmtOnlineRlEnv(
        MmtEnvConfig(arm=cfg["arm"]), fake_env=False, reward_fn=reward,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
    )

    arm = cfg["arm"]
    # The reward now consumes the RAW receive_status() dict. Map the frame name to
    # its raw wrench key (each is (2,6): row 0 = left, row 1 = right).
    frame_key = {
        "sensor": "wrench",
        "gripper_tip": "wrench_at_gripper_tip",
        "gripper_tip_in_chassis": "wrench_at_gripper_tip_in_chassis",
    }.get(args.frame, args.frame)
    arm_row = {"left": 0, "right": 1}[arm]

    print(f"\n[baseline] capturing tared fz baseline for arm='{arm}' — "
          f"ENSURE THE GRIPPER IS EMPTY NOW.")
    status = trainer.zzk_client.receive_status()   # RAW status = reward input
    reward.reset(status)                            # captures reward._baseline
    print(f"[baseline] fz0 = {reward._baseline!r}  frame={args.frame}  "
          f"gripper={gripper}\n")
    print(f"{'t(s)':>6} {'fz':>8} {'fz-net':>8} {'|F|':>8} "
          f"{'grip':>8} {'closed':>6} {'p':>6}  grasped  {'src':>7} {'ref':>3}")

    part_name = f"{arm}_arm"
    period = 1.0 / args.rate
    t0 = time.time()
    while True:
        status = trainer.zzk_client.receive_status()
        w = status.get(frame_key)                   # (2,6) or None
        row = np.asarray(w, np.float32)[arm_row] if w is not None else None
        fz = float(row[2]) if row is not None else float("nan")
        fmag = float(np.linalg.norm(row[:3])) if row is not None else float("nan")
        fz_net = fz - (reward._baseline or 0.0)
        grip = status.get(f"{arm}_gripper_position")
        det = reward.gripper_detector
        closed = det.is_closed(status, arm) if det is not None else True
        p = reward.success_probability(status)
        grasped = p >= 0.5
        t = time.time() - t0
        grip_s = f"{grip:.3f}" if isinstance(grip, (int, float)) else "  n/a"
        # ZzkApiStatus v5 command/status alignment: which source is actually driving
        # this arm right now, and whether it's showing up in the executed-reference
        # -motion ring under the part_name we expect.
        source = SOURCE_NAMES.get(status.get("active_command_source"), "?")
        motions = status.get("executed_parts_reference_motions") or []
        has_ref = bool(motions) and part_name in motions[-1].get("part_motions", {})
        print(f"{t:6.1f} {fz:8.3f} {fz_net:8.3f} {fmag:8.3f} "
              f"{grip_s:>8} {str(closed):>6} {p:6.3f}  {'YES' if grasped else '-':<7} "
              f"{source:>7} {'yes' if has_ref else 'no':>3}")

        if args.duration and t >= args.duration:
            break
        time.sleep(period)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
