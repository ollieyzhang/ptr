#!/usr/bin/env python3
"""
Policy-vs-expert action-attribution test (loopback or real robot).

Runs a DUMMY random policy against the real ``MmtOnlineRlEnv`` and lets a human
intervene via teleop (SpaceMouse, server-side arbitration — see
``docs/mmt_zebase_online_rl_main.md``). Verifies:

  1. A server-side intervention is correctly surfaced as ``info["intervene_action"]``
     and the actual command source (``active_command_source``) matches what you're
     doing (hold the SpaceMouse -> "teleop"; let go -> "policy").
  2. Transitions are routed correctly (`src/ptr/training/transition_routing.py`,
     the SAME routing rule the real actor loop in ``mmt_online_rl.py`` uses):
     intervened -> BOTH the online replay buffer and the demo buffer; a pure
     safety-latch hold (no intervention) -> skipped; everything else -> online only.
  3. The online/demo buffer LENGTHS actually grow as expected — printed live so you
     can correlate "I am holding the SpaceMouse now" with the demo buffer's count.

No SAC agent, no agentlace — the "policy" is pure random sampling
(``env.action_space.sample()``) for every step, decoupling this check from whether a
trained policy exists yet. Uses the same ``ReplayBufferDataStore`` class production
training uses (not a mock), so this validates the actual buffer machinery.

Usage:
    uv run python src/ptr/tests/test_action_attribution.py --robot loopback --steps 400
    uv run python src/ptr/tests/test_action_attribution.py --robot tzkm0004 --steps 400
"""
import argparse
import signal
import sys
import time
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args
from src.ptr.tests._common import build_env, fmt, info, load_task, ok, SOURCE_NAMES
from src.ptr.training.transition_routing import classify_transition


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--task", default="pick", help="src/ptr/config/<task>_config.py")
    p.add_argument("--steps", type=int, default=400, help="env steps to run.")
    p.add_argument("--print_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    return p.parse_args()


def main():
    args = parse_args()
    print(f"Action-attribution test | task={args.task} | steps={args.steps}")
    task = load_task(args.task)

    from serl_launcher.data.data_store import ReplayBufferDataStore
    env = build_env(task, args, with_reward=True)
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)

    rng = np.random.default_rng(args.seed)
    obs, _ = env.reset()
    n_online = n_demo = n_skip = n_ep = 0

    for t in range(args.steps):
        action = env.action_space.sample()   # dummy policy: pure random, every step

        next_obs, reward, terminated, truncated, step_info = env.step(action)
        route = classify_transition(step_info)
        if route == "demo":
            action = step_info.pop("intervene_action")

        if route != "skip":
            transition = dict(
                observations=obs, actions=np.asarray(action, np.float32),
                next_observations=next_obs, rewards=float(reward),
                masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(transition)
            if route == "demo":
                demo.insert(transition)

        n_online += route == "online"
        n_demo += route == "demo"
        n_skip += route == "skip"

        if t % args.print_every == 0:
            # active_command_source lives in the raw ZZK status, not info — env._status
            # is the raw receive_status() dict this step() call just read.
            raw_source = env._status.get("active_command_source") if env._status else None
            src = SOURCE_NAMES.get(raw_source, "?")
            # Direct check of the workspace-out-of-bounds hypothesis: the EE position
            # itself vs. the configured box (reset()'s workspace_half_extent box, see
            # MmtEnvConfig.workspace_lo/hi) -- independent of the (currently disabled)
            # _is_safe latch, so this still shows up even while that enforcement is off.
            ee_pos = env.current_ee_pose()[:3]
            lo = env.cfg.workspace_lo
            hi = env.cfg.workspace_hi
            print(f"end-effector workspace box: lo={fmt(lo)} hi={fmt(hi)}")
            
            out_of_box = ""
            if lo is not None and hi is not None:
                lo_arr, hi_arr = np.asarray(lo, np.float32), np.asarray(hi, np.float32)
                if np.any(ee_pos < lo_arr) or np.any(ee_pos > hi_arr):
                    out_of_box = f" OUT_OF_WORKSPACE(lo={fmt(lo_arr)} hi={fmt(hi_arr)})"

            print(f"  t={t:4d} route={route:<6} src={src:<7} "
                  f"replay={len(replay):4d} demo={len(demo):3d} "
                  f"a={fmt(action)} ee={fmt(ee_pos)}{out_of_box}")

        obs = next_obs
        if terminated or truncated:
            n_ep += 1
            obs, _ = env.reset()

    env.close()
    print(f"\n=== summary ===")
    print(f"  steps={args.steps}  episodes={n_ep}")
    print(f"  online-only={n_online}  intervened(demo)={n_demo}  safety-hold(skip)={n_skip}")
    print(f"  replay buffer: {len(replay)} transitions  (expect == online+intervened = "
          f"{n_online + n_demo})")
    print(f"  demo buffer:   {len(demo)} transitions  (expect == intervened = {n_demo})")

    if len(replay) != n_online + n_demo:
        print("  [FAIL] replay buffer length doesn't match online+intervened count.")
        sys.exit(1)
    if len(demo) != n_demo:
        print("  [FAIL] demo buffer length doesn't match intervened count.")
        sys.exit(1)
    ok("buffer bookkeeping matches the routing counts.")
    if n_demo == 0:
        info("no interventions were recorded this run — hold the SpaceMouse during a "
             "future run to actually exercise the demo-buffer path.")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
