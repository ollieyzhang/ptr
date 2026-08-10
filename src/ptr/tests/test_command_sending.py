#!/usr/bin/env python3
"""
Real-robot test: command sending (NO policy, small chassis-frame delta twists).

Sends per-step twist commands to ONE arm to verify the command path and frame
conventions. Each command is a 6-vector [vx, vy, vz, wx, wy, wz] interpreted by
the ZZK server as a TCP twist in the **chassis frame** (see mmt_zebase
`arm_action` = "measured TCP twist in chassis frame"), applied at `--tcp`.

Sequence (per axis, isolated): push +delta for N steps, then -delta for N steps
to return to the start, then move to the next axis. Orientation axes first
(wx, wy, wz), then position axes (vx, vy, vz). Ends with a zero (stop) command.

SAFETY:
  * Put the arm in FREE SPACE with clearance first.
  * Defaults are tiny; increase only after you've seen it move as expected.
  * Use --dry-run to print commands without sending.
  * The numeric meaning (per-step delta vs velocity) is server-defined — start
    small. The +/- oscillation returns to start regardless of exact scaling.

Usage (on the robot):
    uv run python src/ptr/tests/test_command_sending.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir \
        --arm right --dry-run           # preview first
    uv run python src/ptr/tests/test_command_sending.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right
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
from src.ptr.envs.mmt_online_rl_env import MmtEnvConfig, MmtOnlineRlEnv

# 6-vec layout: [vx, vy, vz, wx, wy, wz]
POS_AXES = [("vx", 0), ("vy", 1), ("vz", 2)]
ROT_AXES = [("wx", 3), ("wy", 4), ("wz", 5)]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--tcp", default="gripper_tip", choices=["gripper_tip", "arm_tip"])
    p.add_argument("--rate", type=float, default=5.0, help="Control rate (Hz).")
    p.add_argument("--rot-delta", type=float, default=0.04,
                   help="Angular twist (rad/s) for the orientation phase. Default "
                        "0.04 = 0.2x the teleop arm max (0.2 rad/s, mmt_zebase "
                        "config/tzkm|tzkmc/common/teleop.json).")
    p.add_argument("--pos-delta", type=float, default=0.025,
                   help="Linear twist (m/s) for the position phase. Default "
                        "0.025 = 0.2x the teleop arm max (0.125 m/s, mmt_zebase "
                        "config/tzkm|tzkmc/common/teleop.json).")
    p.add_argument("--steps-per-leg", type=int, default=10,
                   help="Steps for the + leg (and again for the - return leg).")
    p.add_argument("--enable_compliance", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="Use the compliant controller (default; matches the RL loop). "
                        "Arm twists are padded 6->12 dims (last 6 = F/T targets). "
                        "Pass --no-enable_compliance for a stiff command-path check.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print commands without sending them.")
    p.add_argument("--yes", action="store_true",
                   help="Skip the free-space confirmation prompt.")
    return p.parse_args()


def send_leg(trainer, arm, tcp, axis_idx, value, steps, rate, dry_run):
    """Send `steps` twist commands with `value` on one axis; zero elsewhere."""
    arm_key = f"{arm}_arm"
    period = 1.0 / rate
    for i in range(steps):
        vec = [0.0] * 6
        vec[axis_idx] = value
        action = {arm_key: vec}
        obs = trainer.get_observation()
        ts = obs["timestamp"]
        if dry_run:
            print(f"  DRY  {arm_key} {np.round(vec, 4).tolist()}  tcp={tcp}")
        else:
            trainer.send_action(action, ts, tool_center_point=tcp)
            print(f"  send {arm_key} {np.round(vec, 4).tolist()}  ts={ts}")
        time.sleep(period)


def run_phase(trainer, args, name, axes, delta):
    print(f"\n=== {name} phase (delta={delta}) ===")
    for axis_name, idx in axes:
        print(f"-- axis {axis_name}: +{delta} x{args.steps_per_leg}, "
              f"then -{delta} x{args.steps_per_leg} (return) --")
        send_leg(trainer, args.arm, args.tcp, idx, +delta, args.steps_per_leg, args.rate, args.dry_run)
        send_leg(trainer, args.arm, args.tcp, idx, -delta, args.steps_per_leg, args.rate, args.dry_run)


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)  # surface the trainer's connect + compliance logs
    cfg = resolve_robot_params(args)  # CLI > env > configs/mmt/robots.yaml > default
    args.arm = cfg["arm"]             # resolved arm used by run_phase / stop below
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} arm={cfg['arm']}")
    trainer = MmtOnlineRlEnv(
        MmtEnvConfig(arm=cfg["arm"]), fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
        enable_compliance=args.enable_compliance,
    )

    print(f"\nCommand-sending test | arm={args.arm} tcp={args.tcp} "
          f"rate={args.rate}Hz rot={args.rot_delta} pos={args.pos_delta} "
          f"steps/leg={args.steps_per_leg} "
          f"compliance={'ON' if args.enable_compliance else 'OFF (stiff)'} "
          f"dry_run={args.dry_run}")
    
    if not args.yes and not args.dry_run:
        resp = input(f"Is the {args.arm} arm in FREE SPACE with clearance? type 'go': ")
        if resp.strip().lower() != "go":
            print("Aborted."); return

    try:
        run_phase(trainer, args, "ORIENTATION", ROT_AXES, args.rot_delta)
        run_phase(trainer, args, "POSITION", POS_AXES, args.pos_delta)
    finally:
        # Always end with a zero (stop) command.
        if not args.dry_run:
            obs = trainer.get_observation()
            trainer.send_action({f"{args.arm}_arm": [0.0] * 6}, obs["timestamp"],
                                tool_center_point=args.tcp)
            print("\n[stop] sent zero twist.")
    print("Done.")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
