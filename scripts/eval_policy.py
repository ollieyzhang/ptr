#!/usr/bin/env python3
"""
eval_policy.py — evaluate a trained policy and report its success rate.

Pipeline stage
    Runs after (or alongside) online RL. Loads a checkpoint, rolls the policy out
    deterministically for N episodes, and reports success rate / return using the same
    reward/success signal the task config defines. This is just the actor loop with
    learning and interventions turned off. See docs/mmt_zebase_online_rl.md §10.

Task-agnostic
    ``--task <name>`` resolves the env, agent, and reward through ptr.configs.registry;
    the same script evaluates grasping or assembly.

Two-seam rule
    Imports only ``ptr.*`` (mmt_zebase via ptr.robot; hil-serl via ptr.agents).

Usage
    python scripts/eval_policy.py --task grasp_v0 \
        --checkpoint data/checkpoints/grasp_v0/step_50000 --n-episodes 20

    # Sanity-check the eval harness with no robot:
    python scripts/eval_policy.py --task grasp_v0 --checkpoint <ckpt> --env fake

Status
    Thin CLI implemented. Dispatches into ``ptr.training.train_rl.evaluate`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate a trained ptr policy.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")
    p.add_argument("--checkpoint", required=True, help="Path to the checkpoint to evaluate.")
    p.add_argument("--n-episodes", type=int, default=20, help="Number of evaluation episodes.")
    p.add_argument("--env", choices=["real", "fake"], default="real")
    p.add_argument("--save-video", action="store_true", help="Record rollouts to the task's video dir.")
    p.add_argument("--seed", type=int, default=0)
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.training import train_rl
    except ImportError as e:
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "eval_policy.py dispatches into ptr.training.train_rl.evaluate "
            "(see docs/mmt_zebase_online_rl.md §10)."
        )

    config = get_config(args.task)
    metrics = train_rl.evaluate(
        config,
        checkpoint=args.checkpoint,
        n_episodes=args.n_episodes,
        use_fake_env=(args.env == "fake"),
        save_video=args.save_video,
        seed=args.seed,
    )
    print(f"[eval] task={args.task} checkpoint={args.checkpoint}")
    for k, v in (metrics or {}).items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
