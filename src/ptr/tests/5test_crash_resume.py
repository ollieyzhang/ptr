#!/usr/bin/env python3
"""
Crash-recovery test for the online-RL checkpoint path (loopback or real robot).

Runs the loopback/real-robot RLPD loop while snapshotting the agent + both buffers
every episode (exactly what ``mmt_online_rl.py``'s ``learner()`` does), SIMULATES a
crash (drops agent + buffers from memory), then rebuilds fresh objects and restores
from disk using the production ``save_buffer``/``restore_buffer`` + flax checkpoint
calls. Asserts the buffers come back to the EXACT last-saved size/index (so a crash
loses <= 1 episode), the restored policy reproduces the saved policy's action, and
training resumes on the restored state.

Run this BEFORE trusting crash-resume during an actual (expensive) robot session —
it's cheap and catches a broken buffer/checkpoint path in isolation.

Usage:
    uv run python src/ptr/tests/test_crash_resume.py --robot loopback --steps 400
    uv run python src/ptr/tests/test_crash_resume.py --robot loopback --steps 400 --keep_ckpt
"""
import argparse
import os
import shutil
import signal
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args
from src.ptr.tests._common import _c, build_env, fail, info, load_task, ok
from src.ptr.training.transition_routing import classify_transition


def run_resume(task, args):
    print(_c("\n=== resume: per-episode checkpoint + simulated crash + restore ===", "93"))
    import jax
    from flax.training import checkpoints
    from serl_launcher.data.data_store import ReplayBufferDataStore
    from src.ptr.training.mmt_online_rl import (
        _buffer_paths, make_sac_state_agent, restore_buffer, sample_rlpd, save_buffer)

    ckpt_dir = os.path.abspath(args.checkpoint_path or tempfile.mkdtemp(prefix="mmt_resume_ckpt_"))
    os.makedirs(ckpt_dir, exist_ok=True)
    rb_path, db_path = _buffer_paths(ckpt_dir)
    info(f"checkpoint dir: {ckpt_dir}")

    env = build_env(task, args, with_reward=True)
    probe_obs = env.observation_space.sample()        # fixed obs -> deterministic action probe
    probe_key = jax.random.PRNGKey(0)

    def probe(ag):
        """Deterministic (argmax) action for the fixed probe obs — a params fingerprint."""
        return np.asarray(jax.device_get(ag.sample_actions(
            observations=jax.device_put(probe_obs), seed=probe_key, argmax=True)))

    agent = make_sac_state_agent(
        args.seed, env.observation_space.sample(), env.action_space.sample(), discount=args.discount,
        encoder_cls=getattr(task, "encoder_cls", None))
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    ok("built state-only SAC agent + online/demo RLPD buffers")

    saved = {}          # state captured at the LAST save == what a crash would restore
    n_saves = 0

    def snapshot(ag, step):
        """Mirror learner.save_all: persist both buffers + the agent as one episode snapshot."""
        save_buffer(replay, rb_path)
        save_buffer(demo, db_path)
        checkpoints.save_checkpoint(ckpt_dir, ag.state, step=step, keep=5, overwrite=True)
        saved.update(replay_size=len(replay), demo_size=len(demo),
                     replay_idx=replay._insert_index, demo_idx=demo._insert_index, action=probe(ag))

    # ---- phase 1: collect + learn, snapshotting every episode -----------------
    obs, _ = env.reset()
    key = jax.random.PRNGKey(args.seed)
    for step in range(args.steps):
        if step < args.random_steps:
            action = env.action_space.sample()
        else:
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=False)))
        next_obs, reward, terminated, truncated, step_info = env.step(action)

        route = classify_transition(step_info)
        if route == "demo":
            action = step_info.pop("intervene_action")
        if route != "skip":
            tr = dict(observations=obs, actions=np.asarray(action, np.float32),
                      next_observations=next_obs, rewards=float(reward),
                      masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(tr)
            if route == "demo":
                demo.insert(tr)
        obs = next_obs

        if len(replay) >= args.training_starts:
            for _ in range(args.cta_ratio - 1):
                agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                        networks_to_update=frozenset({"critic"}))
            agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                    networks_to_update=frozenset({"critic", "actor", "temperature"}))

        if terminated or truncated:
            snapshot(agent, step)                     # per-episode crash-resume point
            n_saves += 1
            obs, _ = env.reset()

    if n_saves == 0:
        fail("no episode completed -> no per-episode snapshot; raise --steps.")
        env.close()
        return False
    in_mem_replay = len(replay)
    ok(f"phase 1: {n_saves} per-episode snapshots; last-saved replay={saved['replay_size']} "
       f"demo={saved['demo_size']}")
    info(f"in-memory replay={in_mem_replay} >= last-saved {saved['replay_size']} "
         f"(the gap = the <=1 episode a crash drops)")

    # ---- simulate the crash ---------------------------------------------------
    del agent, replay, demo
    ok("simulated crash: dropped agent + buffers from memory")

    # ---- phase 2: fresh objects, restore from disk ----------------------------
    agent2 = make_sac_state_agent(                    # different seed -> different fresh init
        args.seed + 1, env.observation_space.sample(), env.action_space.sample(), discount=args.discount,
        # MUST match agent's encoder (same task) -- restore_checkpoint below needs
        # an identical param pytree structure to restore into.
        encoder_cls=getattr(task, "encoder_cls", None))
    action_fresh = probe(agent2)
    replay2 = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo2 = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    n_rb = restore_buffer(replay2, rb_path)
    n_db = restore_buffer(demo2, db_path)
    agent2 = agent2.replace(state=checkpoints.restore_checkpoint(ckpt_dir, agent2.state))
    action_restored = probe(agent2)

    passed = True
    # 1) buffers restored to EXACTLY the last-saved state (the <=1-episode guarantee)
    if n_rb == saved["replay_size"] and replay2._insert_index == saved["replay_idx"]:
        ok(f"online buffer restored exactly: {n_rb} transitions, idx={replay2._insert_index}")
    else:
        fail(f"online buffer mismatch: got {n_rb}/idx {replay2._insert_index}, "
             f"expected {saved['replay_size']}/idx {saved['replay_idx']}")
        passed = False
    if n_db == saved["demo_size"] and demo2._insert_index == saved["demo_idx"]:
        ok(f"demo buffer restored exactly: {n_db} transitions, idx={demo2._insert_index}")
    else:
        fail(f"demo buffer mismatch: got {n_db}/idx {demo2._insert_index}, "
             f"expected {saved['demo_size']}/idx {saved['demo_idx']}")
        passed = False
    # 2) agent (params + optimizer) restored: policy action matches the saved policy,
    #    and differs from the fresh re-init (proves the checkpoint, not the init, won).
    d_restored = float(np.abs(action_restored - saved["action"]).max())
    d_fresh = float(np.abs(action_fresh - saved["action"]).max())
    if d_restored < 1e-5 and d_fresh > 1e-4:
        ok(f"agent restored: policy action matches saved (|Δ|={d_restored:.2e}; "
           f"fresh-init differed by {d_fresh:.3f})")
    else:
        fail(f"agent restore suspect: |Δ restored|={d_restored:.2e}, |Δ fresh|={d_fresh:.2e} "
             f"(want restored~0, fresh>>0)")
        passed = False
    # 3) training resumes on the restored state without error
    try:
        for _ in range(args.cta_ratio):
            agent2, _ = agent2.update(sample_rlpd(replay2, demo2, args.batch_size),
                                      networks_to_update=frozenset({"critic", "actor", "temperature"}))
        ok("training resumed: RLPD updates run on the restored agent + buffers")
    except Exception as e:
        fail(f"resumed update failed: {e}")
        passed = False

    env.close()
    if args.checkpoint_path is None and not args.keep_ckpt:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    else:
        info(f"left checkpoint dir in place: {ckpt_dir}")
    return passed


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)                             # --robot/--config/--zzk_api_client_path/...
    p.add_argument("--task", default="reach", help="src/ptr/config/<task>_config.py")
    p.add_argument("--steps", type=int, default=400, help="env steps to run.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--random_steps", type=int, default=20)
    p.add_argument("--training_starts", type=int, default=100)
    p.add_argument("--cta_ratio", type=int, default=2)
    p.add_argument("--checkpoint_path", default=None,
                   help="Checkpoint dir (default: a temp dir, removed on exit).")
    p.add_argument("--keep_ckpt", action="store_true",
                   help="Keep the temp checkpoint dir after the test (for inspection).")
    return p.parse_args()


def main():
    args = parse_args()
    print(_c(f"MMT crash-resume test | task={args.task} | steps={args.steps}", "96"))
    task = load_task(args.task)
    try:
        passed = run_resume(task, args)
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
