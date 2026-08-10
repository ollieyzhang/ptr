#!/usr/bin/env python3
"""
collect_demos.py — record teleoperated demonstrations for a task.

Pipeline stage
    Collect ~10-20 SpaceMouse demonstrations that seed RLPD's demo buffer (the "offline
    half" of symmetric sampling). Run this before online RL. Episodes are saved in the
    shared ``data/schema.py`` Transition format so the learner, BC, and DAgger all read
    them. See docs/mmt_zebase_online_rl.md §8.

Task-agnostic
    ``--task <name>`` builds the env + teleop from the task config; the same script
    collects grasping or assembly demos.

Two-seam rule
    Imports only ``ptr.*``. The robot/teleop hardware enters through ``ptr.robot`` and
    ``ptr.collection.teleop``; nothing here imports mmt_zebase directly.

Usage
    python scripts/collect_demos.py --task grasp_v0 --num-episodes 20 \
        --out data/demos/grasp_v0.pkl

Status
    Thin CLI implemented. Dispatches into ``ptr.collection.record`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record teleop demonstrations.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--num-episodes", type=int, default=20, help="Number of successful demos to record.")
    p.add_argument("--out", required=True, help="Output .pkl path for the recorded demos.")
    p.add_argument("--seed", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.collection import record
    except ImportError as e:
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "collect_demos.py dispatches into ptr.collection.record.collect_demonstrations "
            "(see docs/mmt_zebase_online_rl.md §8)."
        )

    config = get_config(args.task)
    n = record.collect_demonstrations(
        config,
        num_episodes=args.num_episodes,
        out_path=args.out,
        seed=args.seed,
    )
    print(f"[collect_demos] wrote {n} demos for task={args.task} -> {args.out}")


if __name__ == "__main__":
    main()
