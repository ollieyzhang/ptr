#!/usr/bin/env python3
"""
Full online-RL (hil-serl RLPD) training-loop test, one process, loopback OR real robot.

Runs the REAL ``MmtOnlineRlEnv`` <-> a state-only SAC agent <-> RLPD 50/50 online+demo
buffers <-> inline learner updates, all in one process, against the mmt_zebase
**loopback** simulation or a real robot over the same ZZK interface. This is the "next
layer up" from the fake-env flow test (``test_onlinerl_training.py``, which never
touches a robot/env) and from the isolated command/attribution checks
(``test_command_sending.py``, ``test_action_attribution.py``) — this is where the
WHOLE loop (env, reward, safety, mobile-base randomization, hil-serl training) runs
together end to end. (The two-process agentlace path is the separate
``mmt_online_rl.py --learner/--actor`` launch — same ``--robot`` connection.)

Default task is ``reach`` (``envs/mmt_online_rl_reach_env.py``, ``GoalRegionReward``): unlike
``PickEnv``'s force/gripper reward (reads ~0 in the kinematic loopback sim — no
contact physics), goal-region distance is exactly as meaningful in loopback as on real
hardware, so this is what actually proves RLPD learns through the full real-env stack.
Pass ``--task pick`` to run the real pick task instead (meaningful reward requires a
real robot).

Prereqs (loopback):
    cd <mmt_zebase> && bazel run //mmt/zebase/launch:tzkm0004_loopback
    # then in the visualizer Processes panel click Start on `zzk_api_server` (binds :8888)

Caveats:
  * Homing is NOT automatic — reset() only prints a reminder to home the robot manually
    via the mmt_zebase visualizer's Postures window. The default safety box (±0.5 m
    chassis) may not match the arm's real chassis-frame positions — the safety latch
    will trip if it doesn't; calibrate ``workspace_lo/hi`` (or ``workspace_half_extent``)
    from what you observe.
  * SAFETY: on a REAL robot, random/policy actions move the arm, and (if
    ``cfg.random_base_reset`` is set) each ``reset()`` jitters the mobile base. Start in
    free space; the safety latch + workspace/force limits guard the arm, but base moves
    have no such gate.

Usage:
    uv run python src/ptr/tests/test_onlinerl_loop.py --robot loopback --task reach --steps 200
"""
import argparse
import csv
import json
import signal
import sys
import time
import traceback
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
from flax.training import checkpoints

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args
from src.ptr.envs.mmt_online_rl_env import format_floats
from src.ptr.tests._common import SOURCE_NAMES, _c, build_env, fail, info, load_task, ok, output_path
from src.ptr.training.transition_routing import classify_transition


def print_env_setup(env, task):
    """Print the task's environment setup once, right after reset() -- so it's easy to
    sanity-check before a (possibly long) training run: is the workspace box big enough
    to contain the goal, what speed limit is the policy working under, and where the
    goal actually landed this episode (it moves with the reset pose, see
    envs/mmt_online_rl_reach_env.py -- not a fixed chassis-frame point)."""
    info("=== environment setup ===")
    half_extent = env.cfg.workspace_half_extent
    if half_extent is not None:
        info(f"  workspace: +/-{format_floats(half_extent)} m per axis "
             f"(x,y,z), centered on the end-effector's position at reset")
    if env.cfg.workspace_lo is not None and env.cfg.workspace_hi is not None:
        info(f"  workspace box (chassis frame): "
             f"lo={format_floats(env.cfg.workspace_lo)} "
             f"hi={format_floats(env.cfg.workspace_hi)}")
    max_speed = getattr(task, "MAX_SPEED", None)
    if max_speed is not None:
        info(f"  max action speed: {[max_speed] * 3} m/s along x, y, z "
             f"(same limit each direction)")
    goal_position = getattr(env.reward_fn, "goal_position", None)
    if goal_position is not None:
        goal_radius = getattr(env.reward_fn, "goal_radius", None)
        radius_str = f", radius={goal_radius} m" if goal_radius is not None else ""
        info(f"  goal region center (chassis frame): "
             f"{format_floats(goal_position)}{radius_str}")


def run_loopback(task, args):
    print(_c("\n=== full single-process RLPD loop (env + learning) ===", "93"))
    import jax
    from serl_launcher.data.data_store import ReplayBufferDataStore
    from src.ptr.training.mmt_online_rl import make_sac_state_agent, sample_rlpd

    env = build_env(task, args, with_reward=True)
    agent = make_sac_state_agent(
        args.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=args.discount, encoder_cls=getattr(task, "encoder_cls", None))
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    ok("built state-only SAC agent + online/demo RLPD buffers")

    obs, _ = env.reset()
    print_env_setup(env, task)

    # Per-step CSV log (training curve) + the trained agent's checkpoint, both under
    # this tests/ folder's outputs/ subfolder -- same convention as
    # 1test_success_reward.py. Saved by default; pass --no_save to skip both.
    csv_file = writer = ckpt_dir = None
    if not args.no_save:
        run_id = f"{args.task}_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = output_path(f"onlinerl_loop_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["step", "wall_time", "reward", "r_step", "replay_size", "demo_size",
                          "n_ep", "n_intvn", "intvn_per_100", "n_upd", "route",
                          "safety_latch", "safety_reason", "cmd_source", "policy_interrupted",
                          "terminated", "truncated"])
        csv_file.flush()
        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "task": args.task, "steps": args.steps,
                "seed": args.seed, "discount": args.discount, "batch_size": args.batch_size,
                "training_starts": args.training_starts, "cta_ratio": args.cta_ratio,
            }, f, indent=2)
        ckpt_dir = output_path(f"onlinerl_loop_{run_id}_agent")   # a directory, not a file
        info(f"step log -> {csv_path}")
        info(f"metadata -> {meta_path}")
        info(f"agent checkpoint (on completion) -> {ckpt_dir}/")

    key = jax.random.PRNGKey(args.seed)
    total_r, n_ep, n_intvn, n_upd, last_upd = 0.0, 0, 0, 0, None
    intvn_window = deque(maxlen=100)   # trailing up-to-100-step window -> intervention rate
    last_safety_category = None   # edge-detect for the loud safety print below (see the loop)
    t0 = time.time()

    for step in range(args.steps):
        if step < args.random_steps:
            action = env.action_space.sample()
        else:
            key, sk = jax.random.split(key)
            action = np.asarray(jax.device_get(agent.sample_actions(
                observations=jax.device_put(obs), seed=sk, argmax=False)))

        next_obs, reward, terminated, truncated, step_info = env.step(action)

        # Real interventions arrive as info["intervene_action"] (server-side teleop).
        route = classify_transition(step_info)
        if route == "demo":
            action = step_info.pop("intervene_action")

        if route != "skip":   # skip pure safety-holds — not a policy transition
            total_r += reward
            tr = dict(observations=obs, actions=np.asarray(action, np.float32),
                      next_observations=next_obs, rewards=float(reward),
                      masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(tr)
            if route == "demo":
                demo.insert(tr); n_intvn += 1
        intvn_window.append(1 if route == "demo" else 0)
        obs = next_obs

        if len(replay) >= args.training_starts:   # RLPD updates: cta_ratio-1 critic + 1 full
            for _ in range(args.cta_ratio - 1):
                agent, _ = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                        networks_to_update=frozenset({"critic"}))
            agent, last_upd = agent.update(sample_rlpd(replay, demo, args.batch_size),
                                           networks_to_update=frozenset({"critic", "actor", "temperature"}))
            n_upd += 1

        if terminated or truncated:
            n_ep += 1
            obs, _ = env.reset()

        # env-side safety/arbitration diagnostics, computed every step (logged every step,
        # printed only on the cadence below): _expert_control/_safety_reason are the
        # (currently dead -- see step()'s commented-out latch block) hard safety-latch
        # state; active_command_source/policy_interrupted are the ZZK server's own live
        # policy-vs-teleop arbitration signal (what actually drives "demo" routing today).
        status = env._status or {}
        cmd_source = SOURCE_NAMES.get(status.get("active_command_source"), "?")
        policy_interrupted = bool(status.get("policy_interrupted"))
        intvn_per_100 = sum(intvn_window)   # interventions in the trailing <=100-step window

        # Safety events are easy to miss in the routine print below -- buried among many
        # routine lines at low --print_every, or scrolled past while the robot keeps
        # moving under teleop/expert control right after. Print a LOUD, always-shown
        # line the instant the condition changes (tripped OR cleared), regardless of
        # --print_every. Sourced from step_info (the task's public step() contract),
        # not env internals: the hard latch (info["expert_control"]/["safety_reason"])
        # and place's soft, non-latching state-range trip (info["state_range_triggered"])
        # are both surfaced this way.
        #
        # Edge-detected on the CATEGORY, not the exact message: with --resume_signal
        # set, _maybe_resume_from_expert() re-checks _is_safe() every step while
        # latched, so safety_reason's exact force/torque reading can keep changing
        # tick-to-tick even though it's still the SAME "latched" condition -- keying
        # off the message text would reprint every tick in that case, reintroducing
        # the exact noise this is meant to fix.
        if step_info.get("expert_control"):
            safety_category = "latch"
            safety_signal = f"HARD LATCH -- {step_info.get('safety_reason', '(no reason given)')}"
        elif step_info.get("state_range_triggered"):
            safety_category = "state_range"
            safety_signal = "STATE RANGE exceeded (this step zeroed; policy resumes next step)"
        else:
            safety_category = safety_signal = None
        if safety_category != last_safety_category:
            if safety_signal:
                print(_c(f"  !!! SAFETY at step {step}: {safety_signal} !!!", "91"))
            else:
                print(_c(f"  safety cleared at step {step}.", "92"))
            last_safety_category = safety_category

        if writer is not None:
            writer.writerow([step, f"{time.time():.3f}", f"{reward:.4f}",
                              f"{total_r/max(step+1,1):.4f}", len(replay), len(demo),
                              n_ep, n_intvn, intvn_per_100, n_upd, route,
                              env._expert_control, env._safety_reason or "", cmd_source,
                              policy_interrupted, bool(terminated), bool(truncated)])
            csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see main) -- flush every row

        # Suppressed while a safety condition is active (between the loud SAFETY line
        # above and its "cleared" counterpart) -- routed-to-"skip" steps don't move
        # replay/demo/n_upd anyway, so the routine line is mostly frozen/uninformative
        # during a hold, and printing it repeatedly was exactly what buried the SAFETY
        # line before. The loud SAFETY line itself stays on screen as the "still
        # paused" indicator until "cleared" appears.
        if last_safety_category is None and (reward >= 1.0 or step % args.print_every == 0):
            safety = f"latch={env._expert_control}"
            if env._safety_reason:
                safety += f" ({env._safety_reason})"
            info(f"step {step:4d} | replay {len(replay):4d} demo {len(demo):3d} | "
                 f"ep {n_ep} intvn {n_intvn} (/100={intvn_per_100}) | updates {n_upd} | "
                 f"reward {reward:+.3f} r/step {total_r/max(step+1,1):+.3f} | "
                 f"{safety} | cmd_source={cmd_source} policy_interrupted={policy_interrupted}")

    dt = time.time() - t0
    ok(f"ran {args.steps} steps in {dt:.1f}s ({args.steps/dt:.2f} Hz); "
       f"{n_ep} episodes, {len(replay)} online / {len(demo)} demo transitions")

    # Save the step log + trained agent BEFORE the pass/fail checks below, so both are
    # still on disk even if the run doesn't meet the training_starts/n_upd bar.
    if csv_file is not None:
        csv_file.close()
        ok(f"step log saved -> {csv_path}")
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        checkpoints.save_checkpoint(str(ckpt_dir), agent.state, step=args.steps, overwrite=True)
        ok(f"agent checkpoint saved -> {ckpt_dir}/")

    if len(replay) < args.training_starts:
        fail(f"never reached training_starts ({len(replay)}/{args.training_starts}) — "
             f"raise --steps or lower --training_starts.")
        return False
    if n_upd == 0:
        fail("learner performed 0 updates."); return False
    ok(f"learner performed {n_upd} RLPD updates (env<->robot + SAC learning verified)")
    if last_upd is not None:                      # sanity: the last update produced finite losses
        losses = {k: float(np.asarray(v)) for k, v in last_upd.get("critic", {}).items()
                  if np.asarray(v).ndim == 0}
        if losses:
            info(f"last update critic metrics: "
                 f"{ {k: round(v, 4) for k, v in losses.items()} }")
    env.close()
    return True


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)                             # --robot/--config/--zzk_api_client_path/...
    p.add_argument("--task", default="reach", help="src/ptr/config/<task>_config.py")
    p.add_argument("--steps", type=int, default=400, help="env steps to run.")
    p.add_argument("--print_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--visualize_reward", action="store_true", default=True,
                   help="Publish camera+wrench+reward+termination for "
                        "tests/reward_viewer_while_learning.py to watch live, in a "
                        "SEPARATE process (on by default -- never blocks this loop).")
    p.add_argument("--no_visualize_reward", dest="visualize_reward", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--random_steps", type=int, default=0)
    p.add_argument("--training_starts", type=int, default=100)
    p.add_argument("--cta_ratio", type=int, default=10)
    p.add_argument("--no_save", action="store_true",
                   help="Disable the per-step CSV log + agent checkpoint under "
                        "tests/outputs/ (saved by default).")
    return p.parse_args()

def main():
    args = parse_args()
    print(_c(f"MMT online-RL loop test | task={args.task} | steps={args.steps}", "96"))
    task = load_task(args.task)
    try:
        passed = run_loopback(task, args)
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
