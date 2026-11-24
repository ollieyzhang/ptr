#!/usr/bin/env python3
"""
Evaluate a trained online-RL checkpoint (deterministic rollout) -- for video recording.

Loads the SAC agent checkpoint saved by ``4test_onlinerl_loop.py`` (its
``outputs/onlinerl_loop_<task>_<timestamp>_agent/`` dir) and runs it against the REAL
``MmtOnlineRlEnv`` (loopback or real robot) with NO learning, NO random exploration,
and -- by default -- NO stochastic action sampling: just the trained policy's mean
action each step (pass ``--stochastic`` to sample instead).

This script does NOT capture video itself. Same convention as
``1test_success_reward.py``/``2test_command_sending.py``: it prints and saves a
wall-clock ``started_wall_time`` anchor so a SEPARATELY recorded video (phone,
webcam, or the mmt_zebase visualizer's screen) can be lined up against this run's
CSV afterward -- e.g. to jump straight to the timestamp where an episode's `reward`
column hits 1.0 (success).

Prereqs (loopback): same as 4test_onlinerl_loop.py -- start the loopback sim +
zzk_api_server first.

Usage:
    # uses the most recently modified outputs/onlinerl_loop_<task>_*_agent/ checkpoint
    uv run python src/ptr/tests/evaluate_onlinerl.py --robot loopback --task reach --episodes 10

    # a specific checkpoint
    uv run python src/ptr/tests/evaluate_onlinerl.py --robot loopback --task reach \\
        --checkpoint_path src/ptr/tests/outputs/onlinerl_loop_reach_20260803_183405_agent
"""
import argparse
import csv
import json
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from flax.training import checkpoints

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args
from src.ptr.tests._common import (_c, build_env, fail, info, load_task, ok, output_path,
                                    print_env_setup)

_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


def find_latest_checkpoint(task_name):
    """Most recently modified outputs/onlinerl_loop_<task_name>_*_agent/ dir."""
    matches = sorted(_OUTPUTS_DIR.glob(f"onlinerl_loop_{task_name}_*_agent"),
                      key=lambda p: p.stat().st_mtime)
    if not matches:
        raise SystemExit(
            f"No onlinerl_loop_{task_name}_*_agent/ checkpoint found in {_OUTPUTS_DIR}. "
            f"Pass --checkpoint_path explicitly, or run 4test_onlinerl_loop.py first.")
    return matches[-1]


def run_eval(task, args):
    print(_c("\n=== online-RL eval rollout (deterministic policy, no learning) ===", "93"))
    import jax
    from src.ptr.training.mmt_online_rl import make_sac_state_agent

    env = build_env(task, args, with_reward=True)
    agent = make_sac_state_agent(   # discount is structural only here -- no learning happens
        args.seed, env.observation_space.sample(), env.action_space.sample(), discount=0.97,
        # MUST match whatever encoder the checkpoint being restored below was
        # trained with, or restore_checkpoint's param pytree won't line up.
        encoder_cls=getattr(task, "encoder_cls", None))

    ckpt_path = (Path(args.checkpoint_path) if args.checkpoint_path
                 else find_latest_checkpoint(args.task)).resolve()   # restore_checkpoint needs an absolute path
    agent = agent.replace(state=checkpoints.restore_checkpoint(str(ckpt_path), agent.state))
    ok(f"restored agent from {ckpt_path}")

    key = jax.random.PRNGKey(args.seed)
    argmax = not args.stochastic
    t0 = time.time()

    csv_file = writer = None
    if not args.no_save:
        run_id = args.tag or f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = output_path(f"onlinerl_eval_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["episode", "step", "wall_time", "reward", "terminated", "truncated"])
        csv_file.flush()
        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "task": args.task,
                "checkpoint_path": str(ckpt_path), "episodes": args.episodes,
                "deterministic": argmax, "seed": args.seed,
                "started_wall_time": t0,   # sync point for a separately-recorded video
            }, f, indent=2)
        info(f"eval log -> {csv_path}")
        info(f"metadata (incl. video-sync wall_time) -> {meta_path}")

    info(f"started_wall_time = {t0:.3f}  <- note this down (or the meta.json above) to "
         f"sync a separately recorded video against this run")

    obs, _ = env.reset()
    print_env_setup(env, task)
    n_success = 0
    for ep in range(args.episodes):
        if ep > 0:
            obs, _ = env.reset()
        ep_return, ep_len, success = 0.0, 0, False
        for t in range(env.cfg.max_traj_length + 1):   # env truncates by max_traj_length itself
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=argmax)))
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_return += reward
            ep_len += 1
            if writer is not None:
                writer.writerow([ep, t, f"{time.time():.3f}", f"{reward:.4f}",
                                  bool(terminated), bool(truncated)])
                csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see main) -- flush every row
            if terminated:
                success = True
            if terminated or truncated:
                break
        n_success += int(success)
        (ok if success else fail)(
            f"episode {ep:3d} | {'SUCCESS' if success else 'timeout'} | "
            f"len={ep_len:3d} | return={ep_return:+.2f}")

    ok(f"{n_success}/{args.episodes} episodes succeeded "
       f"({100 * n_success / args.episodes:.0f}%)")
    if csv_file is not None:
        csv_file.close()
        ok(f"eval log saved -> {csv_path}")
    env.close()
    return True


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)                             # --robot/--config/--zzk_api_client_path/...
    p.add_argument("--task", default="reach", help="src/ptr/config/<task>_config.py")
    p.add_argument("--checkpoint_path", default=None,
                   help="Agent checkpoint dir (default: the most recently modified "
                        "outputs/onlinerl_loop_<task>_*_agent/).")
    p.add_argument("--episodes", type=int, default=10, help="Number of eval episodes to run.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stochastic", action="store_true",
                   help="Sample actions instead of using the policy's deterministic mean "
                        "(default: deterministic, for a repeatable/clean eval video).")
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    p.add_argument("--no_save", action="store_true",
                   help="Disable the per-step CSV log under tests/outputs/ (saved by default).")
    p.add_argument("--tag", default=None,
                   help="Run identifier for output filenames (default: <task>_<timestamp>). "
                        "Set by record_eval.sh so the video and the eval CSV/meta share one stem.")
    return p.parse_args()


def main():
    args = parse_args()
    print(_c(f"MMT online-RL eval | task={args.task} | episodes={args.episodes}", "96"))
    task = load_task(args.task)
    try:
        passed = run_eval(task, args)
    except Exception as e:
        print(_c(f"\n  [FAIL] {e}", "91"))
        traceback.print_exc()
        passed = False
    print(_c("\n=== summary ===", "93"))
    print(_c(f"  {'PASS' if passed else 'FAIL'}", "92" if passed else "91"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
