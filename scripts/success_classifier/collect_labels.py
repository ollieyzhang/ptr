#!/usr/bin/env python3
"""
collect_labels.py — record labeled success/failure data to train a reward classifier.

Pipeline stage
    Produces the labeled dataset consumed by ``train_classifier.py``. Two labeling modes:
      * ``--auto`` (grasping): success is read directly from the wrist F/T sensor
        (payload weight after magnet-engage + lift), so episodes are auto-labeled — no
        human in the loop.
      * manual (assembly): the operator marks positives (e.g. hold spacebar) during
        teleop, mirroring HIL-SERL's ``record_success_fail.py``.
    See docs/mmt_zebase_online_rl.md §7 (reward) and reward_classifier_main.md.

Task-agnostic
    ``--task <name>`` builds the env from the task config; grasping uses ``--auto``,
    assembly uses manual labeling.

Two-seam rule
    Imports only ``ptr.*`` (robot + wrench read via ptr.robot; recording in ptr.collection).

Usage
    # Grasping — auto-labeled from F/T payload:
    python scripts/success_classifier/collect_labels.py --task grasp_v0 --auto \
        --num-episodes 40 --out-dir data/classifier/grasp_v0

    # Assembly — human-labeled:
    python scripts/success_classifier/collect_labels.py --task assembly_v0 \
        --num-episodes 40 --out-dir data/classifier/assembly_v0

Status
    Thin CLI implemented. Dispatches into ``ptr.collection.record`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Record labeled success/failure episodes.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--num-episodes", type=int, default=40, help="Total episodes to record.")
    p.add_argument("--out-dir", required=True, help="Directory for the labeled dataset (success/*.pkl, failure/*.pkl).")
    p.add_argument("--auto", action="store_true",
                   help="Auto-label from the F/T success signal (grasping). Omit for manual/human labeling.")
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
            "collect_labels.py dispatches into ptr.collection.record.collect_success_failure "
            "(see docs/mmt_zebase_online_rl.md §7)."
        )

    config = get_config(args.task)
    counts = record.collect_success_failure(
        config,
        num_episodes=args.num_episodes,
        out_dir=args.out_dir,
        auto_label=args.auto,
        seed=args.seed,
    )
    print(f"[collect_labels] task={args.task} -> {args.out_dir}  ({counts})")


if __name__ == "__main__":
    main()
