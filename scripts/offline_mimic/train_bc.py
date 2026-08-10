#!/usr/bin/env python3
"""
train_bc.py — offline behavior cloning from demonstrations.

Pipeline stage
    Trains a BC policy purely from recorded demos (``collect_demos.py``). Useful as a
    baseline and as a warm-start policy: a BC-pretrained grasp policy is a good first
    thing to sanity-check the whole hardware loop before turning on RL. Shares the env,
    data schema, and encoders with online RL — only the loss differs. See README "Design
    principles" and docs/mmt_zebase_online_rl.md §9.

Task-agnostic
    ``--task <name>`` selects the env/encoder/agent config; the loop lives in
    ``ptr.training.train_imitation``.

Two-seam rule
    Imports only ``ptr.*`` (hil-serl's BCAgent is wrapped inside ptr.agents.imitation).

Usage
    python scripts/offline_mimic/train_bc.py --task grasp_v0 \
        --demo-path data/demos/grasp_v0.pkl --out-dir data/checkpoints/bc/grasp_v0

Status
    Thin CLI implemented. Dispatches into ``ptr.training.train_imitation`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Offline behavior cloning.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--demo-path", default=None, help="Override the config's demo pickle.")
    p.add_argument("--out-dir", default=None, help="Override the checkpoint output dir.")
    p.add_argument("--steps", type=int, default=None, help="Override the number of training steps.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug", action="store_true", help="Verbose logging, disable W&B.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.training import train_imitation
    except ImportError as e:
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "train_bc.py dispatches into ptr.training.train_imitation.run "
            "(see docs/mmt_zebase_online_rl.md §9)."
        )

    config = get_config(args.task)
    if args.demo_path is not None:
        config.demo_path = args.demo_path
    if args.out_dir is not None:
        config.checkpoint_dir = args.out_dir

    train_imitation.run(
        config,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
