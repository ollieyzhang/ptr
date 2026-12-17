#!/usr/bin/env python3
"""
MMT_Zebase online-RL EVALUATION entry point -- deterministic (or --stochastic)
rollout of a checkpoint saved by mmt_online_rl.py, no learning, no random
exploration, no replay buffer, no agentlace. This is the eval-only sibling of
that script.

Shares mmt_online_rl.py's ENTIRE flag surface by literally importing that
module below (registers every flag it defines: --task/--checkpoint_path/
--robot/--critic_ensemble_size/--critic_subsample_size/--target_entropy/
--temperature_init/--seed/--arm/--enable_compliance/--visualize_reward/...),
rather than re-declaring a second copy of them -- this file only adds the
handful of flags an eval run needs that training doesn't (--episodes/
--stochastic/--tag). Also reuses mmt_online_rl.load_task_and_apply_hyperparams,
the exact logic that decides critic_ensemble_size etc. for a given --task: this
is precisely the step 6evaluate_onlinerl.py's now-superseded eval skipped,
hardcoding make_sac_state_agent's kwargs instead -- restoring `place`'s
checkpoint (trained with critic_ensemble_size=10, applied only via that
hyperparams path) into a freshly-built ensemble_size=2 agent is a param-shape
mismatch, the same failure mode this session already diagnosed once for the
replay buffer.

--learner/--actor/--single_process (mmt_online_rl.py's mode flags) are simply
unused here -- this script IS the "eval" mode, no branching needed.

This script evaluates a checkpoint trained by PLAIN mmt_online_rl.py, i.e.
one whose action IS the absolute executed action. For a checkpoint trained
by mmt_online_rl_residual.py (whose action is a RESIDUAL added to a fixed
base/attractor policy -- see that script's module docstring), use the
separate mmt_online_rl_residual_eval.py instead -- restoring a residual
checkpoint here (no wrapper) or a plain checkpoint there (with the wrapper)
won't error (identical param shapes either way), it'll just silently
execute the wrong behavior.

Usage:
    uv run python src/ptr/training/mmt_online_rl_eval.py --task place_small \\
        --checkpoint_path src/ptr/training/outputs/place_small_20260908v3.1 \\
        --robot loopback --episodes 10

    # sample instead of the policy's deterministic mean, on a real robot:
    uv run python src/ptr/training/mmt_online_rl_eval.py --task place_small \\
        --checkpoint_path src/ptr/training/outputs/place_small_20260908v3.1 \\
        --robot tzkm0004 --stochastic --episodes 20

Prereqs (loopback): same as mmt_online_rl.py's --actor -- start the loopback
sim + zzk_api_server first (--robot loopback).

Video recording: src/ptr/tests/record_eval.sh wraps this script (pass it the
same flags) to synchronize an ffmpeg screen recording against this run's
--tag'd CSV/meta.json (meta.json's "started_wall_time" is the sync anchor).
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
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Importing this registers every flag mmt_online_rl.py defines -- see module
# docstring for why this eval script reuses them instead of re-declaring a
# second, possibly-drifting copy.
from src.ptr.training import mmt_online_rl as train
from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.tests._common import fail, info, ok

FLAGS = flags.FLAGS
flags.DEFINE_integer("episodes", 10, "Number of eval episodes to run.")
flags.DEFINE_boolean(
    "stochastic", False,
    "Sample actions instead of the policy's deterministic mean (default: "
    "deterministic, for a repeatable eval).")
flags.DEFINE_string(
    "tag", None,
    "Run identifier for output filenames (default: <task>_<timestamp>). Set by "
    "record_eval.sh so the video and this run's CSV/meta.json share one stem.")
flags.DEFINE_boolean(
    "random_reset", True,
    "Randomize the start pose of every episode reset (the random target bias around the seat, as in training). "
    "On by default; pass --norandom_reset to evaluate from the fixed seat-center start instead. Sets the "
    "PTR_RANDOM_RESET env var before the env is made, so it is honored by tasks whose env reads it "
    "(place_middle_cam); the task's config file is not changed.")
flags.DEFINE_boolean(
    "seat_calibration", True,
    "Run the seated-object check at the first reset (you teleoperate the held object into the seat and type 'yes'; the "
    "mobile-base correction then shifts every reset). On by default, as in training; pass --noseat_calibration to skip "
    "it (resets then use the uncorrected center). Sets the PTR_SEAT_CALIBRATION env var before the env is made, so it is "
    "honored by tasks whose env reads it (place_middle_cam, place_large_cam); the task's config file is not changed.")
flags.DEFINE_boolean(
    "calibrate_base_each_reset", False,
    "Also run the mobile-base calibration (jig pose estimate) at the start of EVERY episode reset: the reset then runs the calibrating "
    "demonstration move and waits longer (about 30 s), and stops with an error if the calibration count does not advance or the "
    "calibration is invalid. Off by default: the reset never calibrates (the old behaviour; calibrate once from the visualizer). Sets the "
    "PTR_CALIBRATE_EVERY_EPISODE env var before the env is made; honored by place_middle_cam and place_small (other tasks ignore it, see the warning at start).")
flags.DEFINE_boolean(
    "manual_disturbance", False,
    "After every episode reset, pause and print a prompt so you can manually "
    "add an initial position/orientation disturbance to the robot before the "
    "episode's rollout starts -- type 'yes' once done. Off by default (reset "
    "-> straight into the rollout, no pause); pass --manual_disturbance to "
    "enable this prompt.")


def _reset_episode(env, target_bias=None):
    """env.reset() + (if --manual_disturbance) a blocking prompt so a manual
    initial position/orientation disturbance can be applied before the
    episode's rollout starts -- same confirm-before-proceeding pattern as
    PlaceSmallEnv's own teleop-TCP/compliance and F/T-tare checks."""
    obs, _ = env.reset(options=None if target_bias is None else {"target_bias": target_bias})
    if FLAGS.manual_disturbance:
        print(
            "\n" + "=" * 72 +
            "\n  Episode reset. Add any manual initial position/orientation "
            "disturbance now."
            "\n" + "=" * 72)
        while input("Finished initial disturbance? type 'yes' to start this "
                    "episode: ").strip().lower() != "yes":
            pass
    return obs


def run_eval(env_wrapper_fn=None):
    """``env_wrapper_fn(env, task) -> env``, if given, is called right after
    ``train.make_env()`` (before ``RecordEpisodeStatistics``) -- same hook
    shape as ``mmt_online_rl.main()``'s own ``env_wrapper_fn``, e.g.
    ``mmt_online_rl_residual_eval.py`` wrapping the env in
    ``envs/mmt_online_rl_env.py::ResidualActionWrapper`` to correctly
    evaluate a checkpoint trained by ``mmt_online_rl_residual.py``. ``None``
    (the default, what ``main()`` below passes) keeps today's plain
    behavior."""
    module, task = train.load_task_and_apply_hyperparams(FLAGS.task)

    if not FLAGS.checkpoint_path:
        raise SystemExit(
            "--checkpoint_path is required for eval (no auto-default -- pass the "
            "SAME --checkpoint_path the training run used).")
    ckpt_path = os.path.abspath(FLAGS.checkpoint_path)
    latest = ckpt_path and os.path.exists(ckpt_path) and checkpoints.latest_checkpoint(ckpt_path)
    if not latest:
        raise SystemExit(f"No checkpoint found at {ckpt_path}.")

    # Eval always connects to a real/loopback robot (unlike --learner, which
    # never does) -- same resolve_robot_params() call main() makes for
    # --actor/--single_process.
    p = resolve_robot_params(FLAGS)
    train.print_green(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  "
                      f"arm={p['arm']}")

    if not FLAGS.seat_calibration:
        os.environ["PTR_SEAT_CALIBRATION"] = "0"
        train.print_green("--noseat_calibration: no seated-object check at the first reset (PTR_SEAT_CALIBRATION=0)")
    if FLAGS.calibrate_base_each_reset:
        if FLAGS.task not in ("place_middle_cam", "place_small"):
            train.print_green(f"WARNING: --calibrate_base_each_reset is only implemented for place_middle_cam and place_small; task '{FLAGS.task}' ignores it")
        os.environ["PTR_CALIBRATE_EVERY_EPISODE"] = "1"
        train.print_green("--calibrate_base_each_reset: every episode reset also calibrates the mobile base (PTR_CALIBRATE_EVERY_EPISODE=1)")
    else:
        os.environ["PTR_CALIBRATE_EVERY_EPISODE"] = "0"
    if not FLAGS.random_reset:
        os.environ["PTR_RANDOM_RESET"] = "0"
        train.print_green("--norandom_reset: no random start offset (PTR_RANDOM_RESET=0); resets land at the seat center")
    env = train.make_env(task, fake_env=False, arm=p["arm"],
                        zzk_api_client_path=p["zzk_api_client_path"],
                        robot_hostname=p["robot_hostname"], robot_port=p["robot_port"])
    if env_wrapper_fn is not None:
        env = env_wrapper_fn(env, task)
    env = RecordEpisodeStatistics(env)

    # Resolved (not raw-FLAGS) value -- see mmt_online_rl.py main()'s own
    # temperature_init_used for why (make_sac_state_agent's 1e-2 fallback
    # applies when neither the task's hyperparams nor --temperature_init set
    # this).
    temperature_init_used = 1e-2 if FLAGS.temperature_init is None else FLAGS.temperature_init
    encoder_cls = getattr(task, "encoder_cls", None)
    agent = train.make_sac_state_agent(
        FLAGS.seed, env.observation_space.sample(), env.action_space.sample(),
        discount=FLAGS.discount, ensemble_size=FLAGS.critic_ensemble_size,
        subsample_size=FLAGS.critic_subsample_size,
        target_entropy=FLAGS.target_entropy,
        temperature_init=temperature_init_used,
        encoder_cls=encoder_cls)
    agent = agent.replace(state=checkpoints.restore_checkpoint(ckpt_path, agent.state))
    train.print_green(f"restored agent from {latest}")

    key = jax.random.PRNGKey(FLAGS.seed)
    argmax = not FLAGS.stochastic
    t0 = time.time()

    csv_file = writer = None
    if not FLAGS.no_save:
        run_id = FLAGS.tag or f"{FLAGS.task}_{datetime.now():%Y%m%d_%H%M%S}"
        # Saved INSIDE checkpoint_path (mmt_online_rl.py's own convention --
        # see _run_output_path), NOT a generic tests/outputs/ dir, so an eval
        # run's log lives right alongside the checkpoint it evaluated.
        csv_path = train._run_output_path(ckpt_path, f"onlinerl_eval_{run_id}.csv")
        csv_file = open(csv_path, "w", newline="")
        writer = csv.writer(csv_file)
        writer.writerow(["episode", "step", "wall_time", "reward", "terminated", "truncated"])
        csv_file.flush()
        meta_path = csv_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name, "task": FLAGS.task,
                "checkpoint_path": ckpt_path, "episodes": FLAGS.episodes,
                "deterministic": argmax, "seed": FLAGS.seed, "random_reset": FLAGS.random_reset, "seat_calibration": FLAGS.seat_calibration, "calibrate_base_each_reset": FLAGS.calibrate_base_each_reset,
                "started_wall_time": t0,   # sync point for a separately-recorded video
            }, f, indent=2)
        train.print_green(f"eval log -> {csv_path}")
        train.print_green(f"metadata (incl. video-sync wall_time) -> {meta_path}")

    info(f"started_wall_time = {t0:.3f}  <- note this down (or the meta.json above) to "
         f"sync a separately recorded video against this run")

    # Same confirm-before-proceeding pattern as PlaceSmallEnv's own teleop-TCP/
    # compliance and F/T-tare checks (mmt_online_rl_place_small_env.py) -- this
    # script's own CSV only logs reward/success, not video/telemetry, so
    # without this the loopback UI's own recording is easy to forget to
    # switch on before an eval run you actually want to review afterward.
    print(
        "\n" + "=" * 72 +
        "\n  Please confirm the mmt_zebase visualizer/loopback UI has LOGGING "
        "turned ON"
        "\n  before this eval rollout starts (so this run's video/telemetry is "
        "\n  captured there too, not just this script's own reward/success CSV)."
        "\n" + "=" * 72)
    while input("Loopback UI logging enabled? type 'yes' to continue: ").strip().lower() != "yes":
        pass

    obs = _reset_episode(env, None)
    n_success = 0
    for ep in range(FLAGS.episodes):
        if ep > 0:
            obs = _reset_episode(env, None)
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
                csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL, see bottom of file)
            if terminated:
                success = True
            if terminated or truncated:
                break
        n_success += int(success)
        (ok if success else fail)(
            f"episode {ep:3d} | {'SUCCESS' if success else 'timeout'} | "
            f"len={ep_len:3d} | return={ep_return:+.2f}")

    ok(f"{n_success}/{FLAGS.episodes} episodes succeeded "
       f"({100 * n_success / FLAGS.episodes:.0f}%)")
    if csv_file is not None:
        csv_file.close()
        ok(f"eval log saved -> {csv_path}")
    env.close()
    return n_success == FLAGS.episodes or n_success > 0   # PASS iff >=1 success


def main(_, env_wrapper_fn=None):
    """``env_wrapper_fn``: forwarded to :func:`run_eval` -- see that
    function's docstring."""
    print(f"MMT online-RL eval | task={FLAGS.task} | episodes={FLAGS.episodes}")
    try:
        passed = run_eval(env_wrapper_fn=env_wrapper_fn)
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
