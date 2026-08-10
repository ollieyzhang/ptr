#!/usr/bin/env python3
"""
train_classifier.py — train a success/reward classifier from labeled data.

Pipeline stage
    Consumes the labeled dataset from ``collect_labels.py`` and trains the reward model
    the online-RL env wraps as its reward signal (``rewards/`` + ``envs/wrappers/
    reward_wrapper.py``). For assembly this is the wrist-camera image classifier and/or
    the F/T StatefulGRU; for grasping the F/T payload reward is rule-based and usually
    needs no training. See docs/mmt_zebase_online_rl.md §7 and reward_classifier_main.md.

Task-agnostic
    ``--task <name>`` selects which reward model + which sensor keys to train on; the
    training recipe lives in ``ptr.rewards.training``.

Two-seam rule
    Imports only ``ptr.*``. The classifier architecture (e.g. hil-serl's BinaryClassifier
    + pretrained ResNet, or insertion_detection's StatefulGRU) is wrapped inside
    ``ptr.rewards``; this script does not import hil-serl or insertion_detection directly.

Usage
    python scripts/success_classifier/train_classifier.py --task assembly_v0 \
        --data-dir data/classifier/assembly_v0 --out-dir data/checkpoints/reward/assembly_v0 \
        --epochs 100

Status
    Thin CLI implemented. Dispatches into ``ptr.rewards.training`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train a success/reward classifier.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--data-dir", required=True, help="Labeled dataset dir (from collect_labels.py).")
    p.add_argument("--out-dir", required=True, help="Where to write the classifier checkpoint.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.rewards import training as reward_training
    except ImportError as e:
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "train_classifier.py dispatches into ptr.rewards.training.train_classifier "
            "(see docs/mmt_zebase_online_rl.md §7)."
        )

    config = get_config(args.task)
    ckpt = reward_training.train_classifier(
        config,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
    )
    print(f"[train_classifier] task={args.task} -> {ckpt}")


if __name__ == "__main__":
    main()
