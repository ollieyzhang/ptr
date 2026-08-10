#!/usr/bin/env python3
"""
train_dagger.py — interactive imitation (HG-DAgger / IWR).

Pipeline stage
    Interactive imitation learning: the policy rolls out on the robot, the human takes
    over via SpaceMouse on failures, and those corrections are aggregated to improve the
    policy (HG-DAgger; IWR up-weights interventions). Shares the *same* env, robot seam,
    teleop, and intervention wrapper as online RL — the difference from ``train_rlpd.py``
    is only the loss (imitation of interventions vs. RL from reward). A useful middle
    rung between BC and full online RL, and a good way to exercise the intervention path.
    See README ``agents/interactive/`` and docs/mmt_zebase_online_rl.md §4.5.

Task-agnostic
    ``--task <name>`` selects env/agent; the loop lives in ``ptr.training.train_interactive``.

Two-seam rule
    Imports only ``ptr.*`` (robot/teleop via ptr.robot + ptr.collection.teleop).

Usage
    python scripts/interactive_mimic/train_dagger.py --task grasp_v0 \
        --demo-path data/demos/grasp_v0.pkl --out-dir data/checkpoints/dagger/grasp_v0 \
        --ip 10.0.0.5

Status
    Thin CLI implemented. Dispatches into ``ptr.training.train_interactive`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Interactive imitation (HG-DAgger / IWR).")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--demo-path", default=None, help="Demos for the BC pretrain phase (override config).")
    p.add_argument("--out-dir", default=None, help="Override the checkpoint output dir.")
    p.add_argument("--method", choices=["hg_dagger", "iwr"], default="hg_dagger",
                   help="Interactive-IL variant.")
    p.add_argument("--ip", default="localhost", help="Learner host, if actor/learner are split.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug", action="store_true", help="Verbose logging, disable W&B.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.training import train_interactive
    except ImportError as e:
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "train_dagger.py dispatches into ptr.training.train_interactive.run "
            "(see docs/mmt_zebase_online_rl.md §9)."
        )

    config = get_config(args.task)
    if args.demo_path is not None:
        config.demo_path = args.demo_path
    if args.out_dir is not None:
        config.checkpoint_dir = args.out_dir

    train_interactive.run(
        config,
        method=args.method,
        learner_ip=args.ip,
        seed=args.seed,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
