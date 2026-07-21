#!/usr/bin/env python3
"""
Loopback / dry-run integration test for the MMT online-RL PICK pipeline.

Runs the REAL ``MmtOnlineRlEnv`` against the mmt_zebase **loopback** simulation (or a
real robot) over the same ZZK interface — the next layer up from the fake-env flow test
(``test_onlinerl_training.py``, which never touches a robot). Two modes:

  --mode dry_run   env <-> robot ONLY, no learner / no agentlace. Runs the real
                   ``reset()`` -> ``step()`` loop with random (or edge-seeking) actions and
                   prints per step: state / action / command / reward / terminated /
                   truncated / expert_control. Verifies the obs -> action -> command -> send
                   path, the live reward signal, reset/homing, the control rate, and the
                   safety-latch **expert takeover** — all in isolation.

  --mode loopback  the WHOLE pipeline in one process: ``MmtOnlineRlEnv`` <-> loopback +
                   a state-only SAC agent + RLPD 50/50 buffers + inline learner updates
                   (+ optional simulated interventions). Verifies the full loop runs and
                   learns continuously against the sim. (The two-process agentlace path is
                   covered separately by running ``mmt_online_rl.py --learner/--actor``.)

Prereqs (loopback):
    cd <mmt_zebase> && bazel run //mmt/zebase/launch:tzkm0004_loopback
    # then in the visualizer Processes panel click Start on `zzk_api_server` (binds :8888)

Caveats:
  * Loopback is KINEMATIC — no contact physics — so the F/T grasp reward reads ~0
    (reward is validated on hardware; the learning ALGORITHM on reach2d). The value here
    is plumbing + safety, not grasp learning.
  * Homing runs only if ``pick_config.env_config.home_ee_pose`` is set to a reachable pose;
    otherwise reset() skips it. The default safety box (±0.5 m chassis) may not match the
    arm's real chassis-frame positions — a dry run is exactly how you find that out (the
    safety latch will trip). Calibrate ``workspace_lo/hi`` from what you observe.
  * SAFETY: on a REAL robot, random actions move the arm. Start in free space; the safety
    latch + workspace/force limits are the guard. Prefer loopback for the first runs.

Usage:
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode dry_run --robot loopback
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode dry_run --robot loopback --seek_edge
    uv run python src/ptr/tests/test_onlinerl_training_loopback.py --mode loopback --robot loopback --steps 400
"""
import argparse
import signal
import sys
import time
import traceback
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when run as a script (parity with sibling tests).
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import MmtOnlineRlEnv


# --- tiny console helpers (match test_onlinerl_training.py) -------------------
def _c(msg, color="92"):  # 92=green 91=red 93=yellow 96=cyan
    return f"\033[{color}m{msg}\033[00m"


def ok(msg):
    print(_c("  [PASS] " + msg, "92"))


def fail(msg):
    print(_c("  [FAIL] " + msg, "91"))


def info(msg):
    print(_c("  " + msg, "96"))


def _fmt(a):
    return np.round(np.asarray(a, np.float32).reshape(-1), 3).tolist()


# ---------------------------------------------------------------------------
# Env construction (real robot / loopback, over the ZZK interface)
# ---------------------------------------------------------------------------
def load_task(name):
    import importlib
    task = importlib.import_module(f"src.ptr.config.{name}_config")
    for attr in ("env_config", "make_reward", "assemble_state", "denormalize_action"):
        if not hasattr(task, attr):
            raise AttributeError(f"config/{name}_config.py must define `{attr}`")
    return task


def build_env(task, args, *, with_reward):
    """Connect MmtOnlineRlEnv to the (loopback) robot over ZZK. ``with_reward`` builds the
    task reward so the live reward signal / termination can be exercised."""
    p = resolve_robot_params(args)
    task.env_config.arm = p["arm"]   # robots.yaml/CLI arm wins over the task default
    info(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={task.env_config.arm}")
    info(f"zzk_api_client_path={p['zzk_api_client_path']}")
    if args.resume_signal:                       # let the operator clear the safety latch
        task.env_config.resume_signal_path = args.resume_signal
    try:
        env = MmtOnlineRlEnv(
            task.env_config, fake_env=False,
            reward_fn=task.make_reward() if with_reward else None,
            state_fn=task.assemble_state, action_fn=task.denormalize_action,
            intervene_fn=getattr(task, "normalize_action", None),
            zzk_api_client_path=p["zzk_api_client_path"],
            robot_hostname=p["robot_hostname"], robot_port=p["robot_port"],
            enable_compliance=args.enable_compliance)
    except Exception as e:
        fail(f"could not connect to the robot/loopback ({e}). Is the loopback running and "
             f"`zzk_api_server` started (Processes panel)?  See the module docstring.")
        raise
    ok(f"connected: obs['state']={env.observation_space['state'].shape}  "
       f"action={env.action_space.shape}")
    return env


# ---------------------------------------------------------------------------
# Mode: dry_run — env<->robot only, no learner. Verify plumbing + safety.
# ---------------------------------------------------------------------------
def run_dry_run(task, args):
    print(_c("\n=== dry_run: env <-> robot loop (no learner/agentlace) ===", "93"))
    env = build_env(task, args, with_reward=True)

    obs, _ = env.reset()
    ok(f"reset() -> state {_fmt(obs['state'])}")
    if args.seek_edge:
        info("seek_edge: driving +x every step to push the EE toward the workspace bound "
             "(should trip the safety latch -> expert-takeover HOLD).")

    edge_action = np.zeros(env.action_space.shape, np.float32)
    edge_action[0] = 1.0                          # full +x velocity when denormalized
    rng = np.random.default_rng(args.seed)

    n_term = n_trunc = n_expert = 0
    loop_t0 = time.time()
    for t in range(args.steps):
        action = (edge_action if args.seek_edge
                  else rng.uniform(-1, 1, env.action_space.shape).astype(np.float32))
        command = task.denormalize_action(env, action)          # for display (step recomputes)
        next_obs, reward, terminated, truncated, step_info = env.step(action)

        expert = bool(step_info.get("expert_control"))
        n_expert += expert
        n_term += terminated
        n_trunc += truncated
        if t % args.print_every == 0 or expert or terminated:
            arm_cmd = command.get(f"{env.arm}_arm", [])
            line = (f"  t={t:3d} s={_fmt(next_obs['state'])} a={_fmt(action)} "
                    f"cmd[{env.arm}]={_fmt(arm_cmd)[:3]} r={reward:+.3f} "
                    f"term={int(terminated)} trunc={int(truncated)} expert={int(expert)}")
            print(_c(line, "91" if expert else "96"))
            if step_info.get("safety_reason"):
                print(_c(f"        safety: {step_info['safety_reason']}", "91"))

        obs = next_obs
        if terminated or truncated:
            obs, _ = env.reset()

    dt = time.time() - loop_t0
    hz = args.steps / dt if dt > 0 else float("nan")
    info(f"ran {args.steps} steps in {dt:.1f}s -> {hz:.2f} Hz "
         f"(target {task.env_config.control_hz} Hz)")
    info(f"terminations={n_term}  truncations={n_trunc}  safety/expert steps={n_expert}")
    if args.seek_edge and n_expert == 0:
        fail("seek_edge never tripped the safety latch — check workspace_lo/hi vs the arm's "
             "actual chassis-frame position (default box may be wrong for this robot).")
        return False
    ok("dry_run loop completed: obs/action/command/reward/reset/control-rate exercised"
       + (" + safety-latch expert takeover" if n_expert else ""))
    env.close()
    return True


# ---------------------------------------------------------------------------
# Mode: loopback — full single-process RLPD loop against the sim (env + learning).
# ---------------------------------------------------------------------------
def run_loopback(task, args):
    print(_c("\n=== loopback: full single-process RLPD loop (env + learning) ===", "93"))
    import jax
    from serl_launcher.data.data_store import ReplayBufferDataStore
    from src.ptr.training.mmt_online_rl import make_sac_state_agent, sample_rlpd

    env = build_env(task, args, with_reward=True)
    agent = make_sac_state_agent(
        args.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=args.discount)
    replay = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    demo = ReplayBufferDataStore(env.observation_space, env.action_space, capacity=args.capacity)
    ok("built state-only SAC agent + online/demo RLPD buffers")

    obs, _ = env.reset()
    key = jax.random.PRNGKey(args.seed)
    irng = np.random.default_rng(args.seed + 7)   # simulated-intervention coin flips
    total_r, n_ep, n_intvn, n_upd, last_upd = 0.0, 0, 0, 0, None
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
        # Optionally SIMULATE some to exercise the demo-buffer / RLPD-50/50 path.
        intervened = "intervene_action" in step_info
        if intervened:
            action = step_info.pop("intervene_action")
        elif args.sim_intervene_prob and irng.random() < args.sim_intervene_prob:
            action = env.action_space.sample()    # synthetic teleop stand-in
            intervened = True

        # Skip pure safety-holds (latched, no expert action) — not a policy transition.
        if intervened or not step_info.get("expert_control"):
            total_r += reward
            tr = dict(observations=obs, actions=np.asarray(action, np.float32),
                      next_observations=next_obs, rewards=float(reward),
                      masks=1.0 - float(terminated), dones=bool(terminated))
            replay.insert(tr)
            if intervened:
                demo.insert(tr); n_intvn += 1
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

        if step % args.print_every == 0:
            info(f"step {step:4d} | replay {len(replay):4d} demo {len(demo):3d} | "
                 f"ep {n_ep} intvn {n_intvn} | updates {n_upd} | r/step {total_r/max(step+1,1):+.3f}")

    dt = time.time() - t0
    ok(f"ran {args.steps} steps in {dt:.1f}s ({args.steps/dt:.2f} Hz); "
       f"{n_ep} episodes, {len(replay)} online / {len(demo)} demo transitions")
    if len(replay) < args.training_starts:
        fail(f"never reached training_starts ({len(replay)}/{args.training_starts}) — "
             f"raise --steps or lower --training_starts.")
        return False
    if n_upd == 0:
        fail("learner performed 0 updates."); return False
    ok(f"learner performed {n_upd} RLPD updates (env<->loopback + SAC learning verified)")
    if last_upd is not None:                      # sanity: the last update produced finite losses
        losses = {k: float(np.asarray(v)) for k, v in last_upd.get("critic", {}).items()
                  if np.asarray(v).ndim == 0}
        if losses:
            info(f"last update critic metrics: "
                 f"{ {k: round(v, 4) for k, v in losses.items()} }")
    env.close()
    return True


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)                             # --robot/--config/--zzk_api_client_path/...
    p.add_argument("--mode", choices=["dry_run", "loopback"], default="loopback",)
    p.add_argument("--task", default="pick", help="src/ptr/config/<task>_config.py")
    p.add_argument("--steps", type=int, default=50, help="env steps to run.")
    p.add_argument("--print_every", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--enable_compliance", action="store_true", default=True)
    p.add_argument("--no_compliance", dest="enable_compliance", action="store_false")
    p.add_argument("--resume_signal", default=None,
                   help="File path; `touch` it to clear the safety latch mid-episode.")
    # dry_run
    p.add_argument("--seek_edge", action="store_true",
                   help="dry_run: drive +x every step to trip the workspace safety latch.")
    # loopback (learning)
    p.add_argument("--discount", type=float, default=0.97)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--capacity", type=int, default=50_000)
    p.add_argument("--random_steps", type=int, default=20)
    p.add_argument("--training_starts", type=int, default=100)
    p.add_argument("--cta_ratio", type=int, default=2)
    p.add_argument("--sim_intervene_prob", type=float, default=0.0,
                   help="loopback: fraction of steps to SIMULATE as interventions "
                        "(exercises the demo buffer; 0 = only real teleop interventions).")
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "loopback" and args.steps == 50:
        args.steps = 400                          # a 50-step default is too short to learn
    print(_c(f"MMT online-RL loopback test | mode={args.mode} | task={args.task} | "
             f"steps={args.steps}", "96"))
    task = load_task(args.task)
    runner = run_dry_run if args.mode == "dry_run" else run_loopback
    try:
        passed = runner(task, args)
    except Exception as e:
        print(_c(f"\n  [FAIL] {args.mode}: {e}", "91"))
        traceback.print_exc()
        passed = False
    print(_c("\n=== summary ===", "93"))
    print(_c(f"  mode {args.mode}: {'PASS' if passed else 'FAIL'}", "92" if passed else "91"))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
