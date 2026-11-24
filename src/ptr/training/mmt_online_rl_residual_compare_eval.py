#!/usr/bin/env python3
"""
Paired baseline-vs-residual comparison eval: for each of --episodes
iterations, runs the hand-written BASE policy (e.g. envs/mmt_online_rl_
place_env.py::bang_bang_attractor_action) and the trained RESIDUAL RL agent
(a checkpoint from mmt_online_rl_residual.py) back-to-back from the SAME
randomized initial configuration, then reports both success rates together.

WHY PAIRED (not two separate --episodes runs): a residual run's own success
rate, taken alone, can't distinguish "the learned correction is doing real
work" from "this batch of random initial configs happened to be easy ones
the base policy would have solved anyway" -- the base policy's own success
rate turned out to be worth measuring in its own right (see
mmt_online_rl_jumpstart.py's design discussion). Replaying the EXACT same
sampled reset bias for both policies' rollouts removes that confound: any
per-iteration difference is attributable to the policy, not to which random
config each one happened to get.

Mechanism: PlaceEnv.reset() now accepts ``options={"target_bias": (...)}"``
to replay a specific reset bias instead of sampling a fresh one, and always
returns the bias actually used in ``info["target_bias"]`` (see that method's
own docstring). Each iteration here: (1) reset with no options (fresh random
bias) and run the base policy, capturing the bias reset returned; (2) reset
again with ``options={"target_bias": <that same bias>}`` and run the
residual agent. Both rollouts share ONE env/robot connection (residual is
just the SAME PlaceEnv wrapped in ResidualActionWrapper -- see that class's
own docstring) -- nothing here connects twice.

Prints a "[BASELINE]"/"[RESIDUAL]" tag on every single step (not just once
per episode) specifically so it's obvious, live in the terminal, which
policy is currently driving the robot -- useful for diagnosing which one is
about to fail/succeed as it happens, not just after the fact.

Only "place" defines a base_policy_fn today -- this refuses to run for any
other --task, same guard as mmt_online_rl_residual.py.

Usage (run via eval_actor.sh for the live pose/action + reward viewers too):
    uv run python src/ptr/training/mmt_online_rl_residual_compare_eval.py --task place \\
        --robot tzkm0004 --episodes 10 \\
        --checkpoint_path src/ptr/training/outputs/place_small_residual_20260923v8.1/best_checkpoint

    ./src/ptr/training/eval_actor.sh \\
        src/ptr/training/outputs/place_small_residual_20260923v8.1/best_checkpoint \\
        --task place --robot tzkm0004 \\
        --eval_script src/ptr/training/mmt_online_rl_residual_compare_eval.py -- --episodes 10
"""
import csv
import json
import os
import signal
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import jax
import numpy as np
from absl import app, flags
from flax.training import checkpoints

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Registers mmt_online_rl.py's flags (--task/--checkpoint_path/--robot/...)
# AND mmt_online_rl_eval.py's own (--episodes/--stochastic/--tag/
# --manual_disturbance) -- same reuse-not-redeclare convention as every other
# eval entry point in this directory. run_eval()/_reset_episode() themselves
# are NOT reused: _reset_episode() discards reset()'s info dict, which this
# script needs (target_bias) -- see _reset_episode_with_bias() below instead.
from src.ptr.training import mmt_online_rl as train
from src.ptr.training import mmt_online_rl_eval as _eval_flags   # noqa: F401
from src.ptr.training.mmt_online_rl_residual import _wrap_with_residual
from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.tests._common import fail, info, ok

FLAGS = flags.FLAGS


def _reset_episode_with_bias(env, *, target_bias=None):
    """Like mmt_online_rl_eval.py's own _reset_episode(), plus: (a) can
    replay a specific ``target_bias`` instead of sampling a fresh one, and
    (b) returns the bias actually used (from reset()'s info dict) instead of
    discarding it."""
    options = {"target_bias": target_bias} if target_bias is not None else None
    obs, reset_info = env.reset(options=options)
    if FLAGS.manual_disturbance:
        print(
            "\n" + "=" * 72 +
            "\n  Episode reset. Add any manual initial position/orientation "
            "disturbance now."
            "\n" + "=" * 72)
        while input("Finished initial disturbance? type 'yes' to start this "
                    "episode: ").strip().lower() != "yes":
            pass
    return obs, reset_info.get("target_bias")


def _run_episode(env, obs, action_fn, *, tag, iteration, writer, csv_file):
    """Runs ONE rollout to termination/timeout, printing a ``[tag]`` line
    every step (live diagnosis of which policy is currently driving the
    robot) and logging every step to ``writer`` if given.
    ``action_fn(obs) -> np.ndarray`` is the ONLY thing that differs between a
    baseline and a residual rollout."""
    ep_return, ep_len, success = 0.0, 0, False
    for t in range(env.cfg.max_traj_length + 1):   # env truncates by max_traj_length itself
        action = action_fn(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        ep_return += reward
        ep_len += 1
        print(f"[{tag}] iter {iteration:3d} | step {t:3d} | reward={reward:+.3f}")
        if writer is not None:
            writer.writerow([iteration, tag, t, f"{time.time():.3f}", f"{reward:.4f}",
                              bool(terminated), bool(truncated)])
            csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see bottom of file)
        if terminated:
            success = True
        if terminated or truncated:
            break
    return success, ep_len, ep_return


def run_compare_eval():
    module, task = train.load_task_and_apply_hyperparams(FLAGS.task)
    base_policy_fn = getattr(task, "base_policy_fn", None)
    if base_policy_fn is None:
        raise SystemExit(
            f"{task.__name__} has no base_policy_fn -- baseline-vs-residual "
            f"comparison is only wired for 'place' today (see "
            f"envs/mmt_online_rl_place_env.py::bang_bang_attractor_action).")

    if not FLAGS.checkpoint_path:
        raise SystemExit(
            "--checkpoint_path is required (the RESIDUAL agent to restore -- "
            "pass the SAME --checkpoint_path mmt_online_rl_residual.py used, "
            "e.g. its best_checkpoint/ subdir).")
    ckpt_path = os.path.abspath(FLAGS.checkpoint_path)
    latest = ckpt_path and os.path.exists(ckpt_path) and checkpoints.latest_checkpoint(ckpt_path)
    if not latest:
        raise SystemExit(f"No checkpoint found at {ckpt_path}.")

    p = resolve_robot_params(FLAGS)
    train.print_green(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  "
                      f"arm={p['arm']}")

    # ONE env/robot connection, shared by both policies -- residual is just
    # this SAME env wrapped in ResidualActionWrapper (see module docstring).
    raw_env = train.make_env(task, fake_env=False, arm=p["arm"],
                            zzk_api_client_path=p["zzk_api_client_path"],
                            robot_hostname=p["robot_hostname"], robot_port=p["robot_port"])
    residual_env = _wrap_with_residual(raw_env, task)

    temperature_init_used = 1e-2 if FLAGS.temperature_init is None else FLAGS.temperature_init
    encoder_cls = getattr(task, "encoder_cls", None)
    agent = train.make_sac_state_agent(
        FLAGS.seed, raw_env.observation_space.sample(), raw_env.action_space.sample(),
        discount=FLAGS.discount, ensemble_size=FLAGS.critic_ensemble_size,
        subsample_size=FLAGS.critic_subsample_size,
        target_entropy=FLAGS.target_entropy,
        temperature_init=temperature_init_used,
        encoder_cls=encoder_cls)
    agent = agent.replace(state=checkpoints.restore_checkpoint(ckpt_path, agent.state))
    train.print_green(f"restored residual agent from {latest}")

    key = jax.random.PRNGKey(FLAGS.seed)
    argmax = not FLAGS.stochastic

    def baseline_action(_obs):
        return np.asarray(base_policy_fn(raw_env), np.float32)

    def residual_action(obs):
        nonlocal key
        key, sk = jax.random.split(key)
        return np.asarray(jax.device_get(agent.sample_actions(
            observations=jax.device_put(obs), seed=sk, argmax=argmax)))

    t0 = time.time()
    csv_file = writer = None
    summary_csv_file = summary_writer = None
    if not FLAGS.no_save:
        run_id = FLAGS.tag or f"{FLAGS.task}_compare_{datetime.now():%Y%m%d_%H%M%S}"
        csv_path = train._run_output_path(ckpt_path, f"onlinerl_compare_steps_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["iteration", "policy", "step", "wall_time", "reward",
                          "terminated", "truncated"])
        csv_file.flush()

        summary_path = train._run_output_path(ckpt_path, f"onlinerl_compare_summary_{run_id}.csv")
        summary_csv_file = open(summary_path, "w", newline="")
        summary_writer = csv.writer(summary_csv_file)
        summary_writer.writerow([
            "iteration", "bias_x", "bias_y", "bias_z", "bias_roll", "bias_pitch", "bias_yaw",
            "baseline_success", "baseline_len", "baseline_return",
            "residual_success", "residual_len", "residual_return"])
        summary_csv_file.flush()

        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "task": FLAGS.task,
                "checkpoint_path": ckpt_path, "episodes": FLAGS.episodes,
                "deterministic": argmax, "seed": FLAGS.seed,
                "started_wall_time": t0,
            }, f, indent=2)
        train.print_green(f"per-step log -> {csv_path}")
        train.print_green(f"per-iteration summary -> {summary_path}")
        train.print_green(f"metadata -> {meta_path}")

    print(
        "\n" + "=" * 72 +
        "\n  Please confirm the mmt_zebase visualizer/loopback UI has LOGGING "
        "turned ON"
        "\n  before this comparison rollout starts."
        "\n" + "=" * 72)
    while input("Loopback UI logging enabled? type 'yes' to continue: ").strip().lower() != "yes":
        pass

    n_baseline_success = n_residual_success = 0
    both_success = only_residual = only_baseline = both_fail = 0
    for i in range(FLAGS.episodes):
        print(f"\n{'=' * 72}\niteration {i + 1}/{FLAGS.episodes}\n{'=' * 72}")

        print(f"[BASELINE] resetting (fresh random initial configuration)...")
        obs, target_bias = _reset_episode_with_bias(raw_env)
        b_success, b_len, b_return = _run_episode(
            raw_env, obs, baseline_action, tag="BASELINE", iteration=i,
            writer=writer, csv_file=csv_file)
        (ok if b_success else fail)(
            f"[BASELINE] iter {i:3d} | {'SUCCESS' if b_success else 'timeout'} | "
            f"len={b_len:3d} | return={b_return:+.2f}")

        print(f"[RESIDUAL] resetting (replaying SAME initial config: "
              f"target_bias={target_bias})...")
        obs, _ = _reset_episode_with_bias(residual_env, target_bias=target_bias)
        r_success, r_len, r_return = _run_episode(
            residual_env, obs, residual_action, tag="RESIDUAL", iteration=i,
            writer=writer, csv_file=csv_file)
        (ok if r_success else fail)(
            f"[RESIDUAL] iter {i:3d} | {'SUCCESS' if r_success else 'timeout'} | "
            f"len={r_len:3d} | return={r_return:+.2f}")

        n_baseline_success += int(b_success)
        n_residual_success += int(r_success)
        if b_success and r_success:
            both_success += 1
        elif r_success and not b_success:
            only_residual += 1
        elif b_success and not r_success:
            only_baseline += 1
        else:
            both_fail += 1

        if summary_writer is not None:
            bias = target_bias or (None,) * 6
            summary_writer.writerow([i, *bias, b_success, b_len, b_return,
                                      r_success, r_len, r_return])
            summary_csv_file.flush()

    print("\n=== comparison summary ===")
    ok(f"baseline: {n_baseline_success}/{FLAGS.episodes} "
       f"({100 * n_baseline_success / FLAGS.episodes:.0f}%)   |   "
       f"residual: {n_residual_success}/{FLAGS.episodes} "
       f"({100 * n_residual_success / FLAGS.episodes:.0f}%)")
    info(f"paired breakdown (same initial config each iteration): "
         f"both succeeded={both_success}  only residual={only_residual}  "
         f"only baseline={only_baseline}  both failed={both_fail}")

    if csv_file is not None:
        csv_file.close()
        summary_csv_file.close()
        ok(f"per-step log saved -> {csv_path}")
        ok(f"per-iteration summary saved -> {summary_path}")
    raw_env.close()
    return only_residual >= only_baseline   # PASS iff residual didn't do net worse than baseline


def main(_):
    print(f"MMT online-RL baseline-vs-residual comparison | task={FLAGS.task} | "
          f"episodes={FLAGS.episodes}")
    try:
        passed = run_compare_eval()
    except Exception as e:
        fail(str(e))
        traceback.print_exc()
        passed = False
    print("\n=== summary ===")
    (ok if passed else fail)("PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    app.run(main)
