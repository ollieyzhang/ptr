#!/usr/bin/env python3
"""
Real-robot test: grasp success identifier (READ-ONLY, no commands sent).

Teleoperate the mmt_zebase robot by hand; this script continuously reads the
ZZK status (wrench + gripper), runs the PickSuccessClassifier, and prints whether
the object is judged grasped. It never sends an action, so it is safe to run
while a human drives the arm.

Baseline: at startup it captures the tared vertical-force baseline from the first
observation — so START WITH THE GRIPPER EMPTY / NOT HOLDING ANYTHING. Then grasp
an object and watch `grasped` flip.

Usage (on the robot):
    uv run python src/ptr/tests/test_success_identifier.py \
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
from src.ptr.training.mmt_online_rl import OnlineRLTrainer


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
    gripper = args.gripper or cfg["gripper"]
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} "
          f"arm={cfg['arm']} gripper={gripper}")

    reward = PickSuccessClassifier(
        arm=cfg["arm"], frame=args.frame,
        force_threshold=args.force_threshold, force_scale=args.force_scale,
        gripper_detector=build_detector(gripper, args),
    )

    trainer = OnlineRLTrainer(
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
        device="cpu", cameras=(), reward_fn=reward,
    )

    arm = cfg["arm"]
    print(f"\n[baseline] capturing tared fz baseline for arm='{arm}' — "
          f"ENSURE THE GRIPPER IS EMPTY NOW.")
    trainer.reset()  # captures reward._baseline from the first observation
    print(f"[baseline] fz0 = {reward._baseline!r}  frame={args.frame}  "
          f"gripper={gripper}\n")
    print(f"{'t(s)':>6} {'fz':>8} {'fz-net':>8} {'|F|':>8} "
          f"{'grip':>8} {'closed':>6} {'p':>6}  grasped")

    period = 1.0 / args.rate
    t0 = time.time()
    while True:
        obs = trainer.get_observation()
        w = obs["wrench"].get(args.frame, {}).get(arm)
        fz = float(w[2]) if w is not None else float("nan")
        fmag = float(np.linalg.norm(np.asarray(w)[:3])) if w is not None else float("nan")
        fz_net = fz - (reward._baseline or 0.0)
        grip = obs["gripper"].get(arm)
        det = reward.gripper_detector
        closed = det.is_closed(obs, arm) if det is not None else True
        p = reward.success_probability(obs)
        grasped = p >= 0.5
        t = time.time() - t0
        grip_s = f"{grip:.3f}" if isinstance(grip, (int, float)) else "  n/a"
        print(f"{t:6.1f} {fz:8.3f} {fz_net:8.3f} {fmag:8.3f} "
              f"{grip_s:>8} {str(closed):>6} {p:6.3f}  {'YES' if grasped else '-'}")

        if args.duration and t >= args.duration:
            break
        time.sleep(period)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
