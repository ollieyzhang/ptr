#!/usr/bin/env python3
"""
PTR state-machine baseline driver: run mmt_zebase's PTR state machine from the SAME random
start configurations as the online-RL eval and the bang-bang baseline, with the SAME success
rule and the SAME trajectory length. Nothing here moves the arm after the reset -- the state
machine does, started by you from the mmt_zebase Task window.

Per episode:
  1. env.reset(options={"target_bias": <row i of the shared init-config file>})
     -> the normal RL reset (arm to the biased start, object held, valid base calibration required).
  2. The script prints a prompt. In the mmt_zebase Task window (PTR tab): select the
     demonstration, tick "Baseline: start at held-object align + insert", check that "Baseline episode
     (log note)" shows this episode's number (it counts up by itself after every Run) and press Run.
     The task logs the insertion itself, with the note "ptr baseline insertion, <object>, episode N".
     No key press here: the script starts observing when the gripper tip moves (--start_motion_threshold).
  3. The script only OBSERVES (env.observe(): classifier tick, NO command is sent), one tick per
     control period (5 Hz), for at most --traj_steps ticks (default: the env's max_traj_length, i.e.
     the same fixed trajectory length as the RL eval, 100 steps = 20 s). The episode ENDS EARLY, as a
     success, on the first tick where the env's own success rule fires (env._compute_terminated: the
     success classifier above its threshold for its window -- the rule the RL eval and the bang-bang
     baseline use). The classifier is the judge for every method.
  4. The state machine itself is not stopped by the script: when the episode is over, stop the PTR
     task in the Task window if it is still running, then press Enter (--noconfirm_stop skips this
     prompt; then the next reset happens right away).

Outputs (in --out_dir, default src/ptr/training/baseline_outputs/<tag>/):
  ticks.csv     one row per observed tick
  episodes.csv  one row per episode: bias, run start wall time, number of ticks, success (the
                classifier's), success step, max probability, optional y/n label
  meta.json     flags, init-config file, start time

Usage (robot PC, zzk_api_server + mmt_zebase running with the heuristic_baseline_tzkm0004 build,
loopback UI logging ON):
    ./src/ptr/training/ptr_baseline.sh --task place_small --robot tzkm0004
    (the run settings -- start list, episodes, calibrate each episode, trajectory length, output name -- are BASELINE_DEFAULT in place_small_config.py; flags after -- override one run)

The other two methods from the SAME file (see utils/heuristic_init_configs.py -- never regenerate it):
    uv run python src/ptr/training/mmt_bang_bang_baseline.py --task place_small --robot tzkm0004 \\
        --init_configs src/ptr/baselines/configs/place_small_init_seed0.json --episodes 30 --tag bangbang_small_seed0
    ./src/ptr/training/eval_actor.sh <checkpoint> --task place_small --robot tzkm0004 -- \\
        --episodes 30 --init_configs src/ptr/baselines/configs/place_small_init_seed0.json
and merge the three logs with src/ptr/training/compare_baselines.py.
"""
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from absl import app, flags

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Registers every flag mmt_online_rl.py defines (--task/--robot/--arm/...); same trick as
# mmt_online_rl_eval.py.
from src.ptr.training import mmt_online_rl as train
from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.tests._common import fail, info, ok
from src.ptr.utils.heuristic_init_configs import load_init_configs
from src.ptr.utils.wait_for_motion import wait_for_motion

FLAGS = flags.FLAGS
# The run settings below default to the task config's BASELINE_DEFAULT (place_small_config.py::BaselineRunConfig); a flag overrides it for one run.
flags.DEFINE_string("init_configs", None,
                    "JSON from utils/heuristic_init_configs.py: one target_bias per episode. Default: BASELINE_DEFAULT.init_configs.")
flags.DEFINE_integer("episodes", None, "Number of episodes (must not exceed the file's length). Default: BASELINE_DEFAULT.episodes.")
flags.DEFINE_integer("start_episode", None, "First row of the init-config file to use (to resume). Default: BASELINE_DEFAULT.start_episode.")
flags.DEFINE_integer("traj_steps", None,
                     "Fixed trajectory length in ticks (5 Hz). 0 = the env's max_traj_length, the same horizon the RL eval uses. Default: BASELINE_DEFAULT.traj_steps.")
flags.DEFINE_boolean("calibrate_each_episode", None,
                     "Calibrate the mobile base before EVERY demonstration-based reset (the real-world protocol: park the base by hand and leave it fixed; the per-episode "
                     "jig pose estimate is logged and summarized at the end). Sets PTR_CALIBRATE_EVERY_EPISODE. Default: BASELINE_DEFAULT.calibrate_each_episode.")
flags.DEFINE_boolean("label_outcome", False,
                     "Also ask for a y/n/s ground-truth label after each episode (off by default: the "
                     "success classifier is the judge).")
flags.DEFINE_float("start_motion_threshold", 0.003,
                   "The episode starts when the gripper tip has moved farther than this many meters from where it was after the reset "
                   "(the run itself is started by hand with Run in the Task window; no key press is needed).")
flags.DEFINE_boolean("confirm_stop", True,
                     "After each episode, wait for Enter so you can stop the PTR task in the Task window "
                     "before the next reset moves the arm.")
flags.DEFINE_string("tag", None, "Output folder name (default: <BASELINE_DEFAULT.tag_prefix>_<timestamp>).")
flags.DEFINE_string("out_dir", None, "Output root (default: src/ptr/training/baseline_outputs).")

_TICK_HEADER = ["episode", "tick", "wall_time", "t_since_enter_s", "robot_timestamp",
                "success_probability", "reward", "terminated",
                "pose_x", "pose_y", "pose_z", "pose_roll", "pose_pitch", "pose_yaw"]
_EPISODE_HEADER = ["episode", "init_row", "bias_x", "bias_y", "bias_z", "bias_roll",
                   "bias_pitch", "bias_yaw", "enter_wall_time", "n_ticks", "success",
                   "success_step", "max_probability", "label",
                   "calibration_count", "delta_x", "delta_y", "delta_z", "delta_roll", "delta_pitch", "delta_yaw"]


def _pose6(env):
    pose = env.current_ee_pose_eef_target_frame() if hasattr(env, "current_ee_pose_eef_target_frame") else None
    if pose is None:
        return [""] * 6
    return [f"{float(v):.5f}" for v in np.asarray(pose).ravel()[:6]]


def _setting(run_cfg, name):
    """The flag's value if given, else the task config's BASELINE_DEFAULT field (None if the task has no such config)."""
    value = getattr(FLAGS, name)
    return value if value is not None else getattr(run_cfg, name, None)


def _ask(prompt, allowed):
    while True:
        answer = input(prompt).strip().lower()
        if answer in allowed:
            return answer


def main(_):
    module, task = train.load_task_and_apply_hyperparams(FLAGS.task)
    run_cfg = getattr(module.place_config, "BASELINE_DEFAULT", None)   # the run settings live in <task>_config.py
    init_path = _setting(run_cfg, "init_configs")
    episodes = _setting(run_cfg, "episodes")
    start_episode = _setting(run_cfg, "start_episode") or 0
    traj_steps = _setting(run_cfg, "traj_steps") or 0
    calibrate_each_episode = bool(_setting(run_cfg, "calibrate_each_episode"))
    if not init_path or not episodes:
        raise SystemExit(f"{FLAGS.task}: no BASELINE_DEFAULT in its config -- pass --init_configs and --episodes "
                         f"(see utils/heuristic_init_configs.py).")
    configs = load_init_configs(init_path)
    last = start_episode + episodes
    if last > len(configs):
        raise SystemExit(f"init-config file has {len(configs)} rows; start_episode + episodes = {last}.")
    if configs.task != FLAGS.task:
        raise SystemExit(f"init-config file is for task {configs.task!r}, --task is {FLAGS.task!r}.")
    os.environ["PTR_CALIBRATE_EVERY_EPISODE"] = "1" if calibrate_each_episode else "0"
    info("calibration: " + ("every episode, before the demonstration-based reset" if calibrate_each_episode
                            else "none in the reset (a valid calibration from the visualizer is required)"))
    p = resolve_robot_params(FLAGS)
    train.print_green(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={p['arm']}")
    env = train.make_env(task, fake_env=False, arm=p["arm"],
                         zzk_api_client_path=p["zzk_api_client_path"],
                         robot_hostname=p["robot_hostname"], robot_port=p["robot_port"])
    max_steps = traj_steps or int(env.cfg.max_traj_length)
    info(f"fixed trajectory length: {max_steps} ticks ({max_steps * env.control_period:.0f} s at "
         f"{env.cfg.control_hz:g} Hz); an episode ends earlier at the classifier's success")

    tag = FLAGS.tag or f"{getattr(run_cfg, 'tag_prefix', 'baseline_' + FLAGS.task)}_{datetime.now():%Y%m%d_%H%M%S}"
    root = Path(FLAGS.out_dir) if FLAGS.out_dir else _REPO_ROOT / "src/ptr/training/baseline_outputs"
    out = root / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (out / "meta.json").write_text(json.dumps({
        "source_script": Path(__file__).name, "method": "ptr_state_machine", "task": FLAGS.task,
        "init_configs": str(Path(init_path).resolve()),
        "init_seed": configs.seed, "init_action_mode": configs.action_mode,
        "start_episode": start_episode, "episodes": episodes,
        "traj_steps": max_steps, "calibrate_each_episode": calibrate_each_episode, "control_hz": float(env.cfg.control_hz),
        "started_wall_time": t0}, indent=2))
    ticks_f = open(out / "ticks.csv", "a", newline="")
    eps_f = open(out / "episodes.csv", "a", newline="")
    ticks_w, eps_w = csv.writer(ticks_f), csv.writer(eps_f)
    if ticks_f.tell() == 0:
        ticks_w.writerow(_TICK_HEADER)
    if eps_f.tell() == 0:
        eps_w.writerow(_EPISODE_HEADER)
    train.print_green(f"baseline logs -> {out}")

    print("\n" + "=" * 72 +
          "\n  Before starting: mmt_zebase visualizer/loopback UI LOGGING must be ON, and"
          "\n  the Task window ready (PTR tab, demonstration selected)."
          "\n" + "=" * 72)
    while input("Ready? type 'yes' to continue: ").strip().lower() != "yes":
        pass

    n_success = n_done = 0
    deltas = []
    for i in range(start_episode, last):
        bias = configs.bias(i)
        info(f"episode {i}: reset with bias xyz={np.round(bias[:3], 4).tolist()} m, "
             f"rpy={np.round(np.degrees(bias[3:]), 2).tolist()} deg")
        env.reset(options={"target_bias": bias})
        status = env._status or {}
        delta = np.asarray(status.get("chassis_T_demonstrated_chassis", np.full(6, np.nan)), np.float64).ravel()[:6]
        cal_count = status.get("mobile_base_calibration_count", "")
        deltas.append(delta)
        info(f"episode {i}: calibration count {cal_count}, Δ = x {100 * delta[0]:+.1f} y {100 * delta[1]:+.1f} "
             f"z {100 * delta[2]:+.1f} cm, yaw {np.degrees(delta[5]):+.1f} deg")
        print("\n  Reset done. In the Task window: tick 'Baseline: start at held-object align + "
              f"insert', check that 'Baseline episode (log note)' shows {i} (it counts up by itself after every Run; "
              "type the number if it is different) and press Run. Nothing to press here: the script starts "
              "observing when the arm moves.")
        first_obs = wait_for_motion(env, threshold=FLAGS.start_motion_threshold)
        enter = first_obs["wall_time"]
        n_ticks, success_step, max_prob = 0, None, 0.0
        for tick in range(max_steps):
            obs = first_obs if tick == 0 else env.observe()
            t_rel = obs["wall_time"] - enter
            prob = obs["success_probability"]
            if prob is not None:
                max_prob = max(max_prob, prob)
            ticks_w.writerow([i, tick, f"{obs['wall_time']:.3f}", f"{t_rel:.3f}",
                              obs["timestamp"], "" if prob is None else f"{prob:.4f}",
                              f"{obs['reward']:.4f}", bool(obs["terminated"]), *_pose6(env)])
            n_ticks += 1
            if obs["terminated"]:
                success_step = tick
                break
        ticks_f.flush()
        success = success_step is not None
        n_success += int(success)
        n_done += 1

        label = "n/a"
        if FLAGS.label_outcome:
            label = _ask("  Ground-truth label (y = inserted, n = not, s = skip): ", {"y", "n", "s"})
        eps_w.writerow([i, i, *[f"{v:.6f}" for v in bias], f"{enter:.3f}", n_ticks, success,
                        "" if success_step is None else success_step, f"{max_prob:.4f}", label,
                        cal_count, *[f"{v:.5f}" for v in delta]])
        eps_f.flush()
        (ok if success else fail)(
            f"episode {i}: {'SUCCESS at step ' + str(success_step) if success else 'no success in ' + str(n_ticks) + ' steps'}"
            f" (max_p={max_prob:.2f})")
        if FLAGS.confirm_stop and i < last - 1:
            input("  Stop the PTR task in the Task window if it is still running, then press Enter "
                  "for the next reset: ")

    if n_done:
        ok(f"{n_success}/{n_done} episodes succeeded by the classifier ({100 * n_success / n_done:.0f}%)")
    d = np.asarray([x for x in deltas if np.all(np.isfinite(x))])
    if len(d) > 1:
        info(f"calibration Δ over {len(d)} episodes: mean x {100 * d[:, 0].mean():+.1f} y {100 * d[:, 1].mean():+.1f} "
             f"z {100 * d[:, 2].mean():+.1f} cm, yaw {np.degrees(d[:, 5].mean()):+.1f} deg;  std x {100 * d[:, 0].std(ddof=1):.1f} "
             f"y {100 * d[:, 1].std(ddof=1):.1f} z {100 * d[:, 2].std(ddof=1):.1f} cm, yaw {np.degrees(d[:, 5].std(ddof=1)):.1f} deg"
             + ("  <- with the base fixed this spread is the pose-estimation error" if calibrate_each_episode else ""))
    ticks_f.close()
    eps_f.close()
    env.close()


if __name__ == "__main__":
    app.run(main)
