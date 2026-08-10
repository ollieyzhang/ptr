#!/usr/bin/env python3
"""
train_rlpd.py — main entrypoint for online RL (RLPD + human-in-the-loop).

Pipeline stage
    The core online-RL loop. Launched as TWO processes that talk over the network:
      * ``--learner``  runs headless on a GPU box against ``envs/fake_env.py`` (no
        hardware), trains the RLPD agent, and publishes fresh weights.
      * ``--actor``    runs on the robot, pulls weights, rolls out the policy, accepts
        SpaceMouse interventions, and streams transitions back to the learner.
    See docs/mmt_zebase_online_rl.md §1 (the loop), §5 (faithful RLPD), §5.3 (actor/learner).

Task-agnostic
    This script never names a task. ``--task <name>`` is resolved through
    ``ptr.configs.registry`` (CONFIG_MAPPING); grasping and assembly are two config
    entries, not two scripts. The reusable loop bodies live in ``ptr.training`` — this
    file only parses args, builds the config, and dispatches.

Two-seam rule
    Imports only ``ptr.*``. ``mmt_zebase`` enters through ``ptr.robot`` (Robot API client,
    compliant Cartesian ``Action``, guarded moves); ``hil-serl`` (SACAgent RLPD-mode,
    networks, replay/data store, intervention wrapper) enters through
    ``ptr.agents``/``ptr.training``.

Usage
    # Terminal 1 — learner (GPU box, no robot):
    python scripts/online_reinforce/train_rlpd.py --task grasp_v0 --learner

    # Terminal 2 — actor (on the robot):
    python scripts/online_reinforce/train_rlpd.py --task grasp_v0 --actor --ip 10.0.0.5

    # No-hardware dry run of the whole loop (both roles use fake env):
    python scripts/online_reinforce/train_rlpd.py --task grasp_v0 --actor --env fake

Status
    Thin CLI implemented. Dispatches into ``ptr.training.train_rl`` (under construction).
"""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Online RL (RLPD + HIL) launcher.")
    p.add_argument("--task", required=True, help="Task name registered in ptr.configs.registry.")

    role = p.add_mutually_exclusive_group(required=True)
    role.add_argument("--learner", action="store_true", help="Run the learner (training) node.")
    role.add_argument("--actor", action="store_true", help="Run the actor (rollout) node.")

    p.add_argument("--env", choices=["real", "fake"], default="real",
                   help="'fake' runs the actor against envs/fake_env.py for a no-hardware dry run. "
                        "The learner always uses the fake env.")
    p.add_argument("--ip", default="localhost", help="Learner host the actor connects to.")
    p.add_argument("--demo-path", default=None, help="Override the config's demo pickle (seeds the demo buffer).")
    p.add_argument("--checkpoint-dir", default=None, help="Override where checkpoints are written/read.")
    p.add_argument("--checkpoint-step", type=int, default=None, help="Resume the learner / load the actor from this step.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--debug", action="store_true", help="Verbose logging, disable W&B.")
    return p


def main() -> None:
    args = build_parser().parse_args()

    try:
        from ptr.configs.registry import get_config
        from ptr.training import train_rl
    except ImportError as e:  # scaffolding: src/ptr is still under construction
        raise SystemExit(
            f"[ptr scaffolding] required package not available yet: {e}\n"
            "train_rlpd.py is a thin CLI that dispatches into src/ptr/training/train_rl.py.\n"
            "Implement ptr.configs.registry.get_config and ptr.training.train_rl.run first "
            "(see docs/mmt_zebase_online_rl.md §5.3, §9)."
        )

    config = get_config(args.task)
    if args.demo_path is not None:
        config.demo_path = args.demo_path
    if args.checkpoint_dir is not None:
        config.checkpoint_dir = args.checkpoint_dir

    train_rl.run(
        config,
        role="learner" if args.learner else "actor",
        use_fake_env=(args.env == "fake"),
        learner_ip=args.ip,
        checkpoint_step=args.checkpoint_step,
        seed=args.seed,
        debug=args.debug,
    )


if __name__ == "__main__":
    main()
