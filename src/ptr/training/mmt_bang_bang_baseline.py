#!/usr/bin/env python3
"""
Bang-bang baseline driver: run the hand-written constant-speed base policy of the place env
(``task.base_policy_fn`` = ``bang_bang_attractor_action``: -sign(component) toward the target-frame
origin on x, y, z and yaw, at the fixed speeds of ``PlaceResidualConfig``; 4D action mode only)
from the SAME random start configurations as the online-RL eval and the PTR state-machine
baseline, with the SAME success rule and the SAME trajectory length.

By default the sequence is x and y first, then z (PlaceResidualConfig.xy_first, tolerance --xy_tolerance, 5 mm): the z
command stays 0 until |x| and |y| in the target frame are within the tolerance; x, y and yaw keep being
corrected throughout. --noxy_first gives the original all-axes-at-once bang-bang.

Per episode: env.reset(options={"target_bias": <row i of the shared init-config file>}), then
up to --traj_steps control steps (default: the env's max_traj_length = 100 steps = 20 s at 5 Hz,
the RL eval's horizon). The episode ends early as a success when env.step() returns
terminated, i.e. the env's own success rule (the success classifier above its threshold for its
window) fires -- the same rule for every method; it ends as a failure when the env truncates.
No human input is needed after the start prompt.

Real-world deployment test (base fixed by hand, --calibrate_each_episode): every episode is
  mobile-base calibration -> demonstration-based reset on the estimated pose -> bang-bang insertion.
The calibration Δ (chassis_T_demonstrated_chassis) of every episode is written to episodes.csv; with the base
fixed it only varies by the pose-estimation error, and its mean/std are printed at the end.

Outputs (in --out_dir, default src/ptr/training/baseline_outputs/<tag>/), same layout as
mmt_heuristic_baseline.py:
  ticks.csv     one row per control step (the reward is logged; success_probability is empty here,
                since env.step() does not return it)
  episodes.csv  one row per episode: bias, n steps, success (the classifier's), success step
  meta.json     flags, init-config file, start time

Usage (robot PC, zzk_api_server + mmt_zebase running; the base calibrated once in the visualizer):
    uv run python src/ptr/training/mmt_bang_bang_baseline.py --task place_small --robot tzkm0004 \\
        --init_configs src/ptr/baselines/configs/place_small_init_seed0.json --episodes 30 \\
        --tag bangbang_small_seed0
"""
import csv
import dataclasses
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

# Registers every flag mmt_online_rl.py defines (--task/--robot/--arm/...).
from src.ptr.training import mmt_online_rl as train
from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.tests._common import fail, info, ok
from src.ptr.utils.heuristic_init_configs import load_init_configs

FLAGS = flags.FLAGS
# The run settings below default to the task config's BASELINE_DEFAULT (place_small_config.py::BaselineRunConfig); a flag overrides
# the config for one run. All default to None here so "not given" can be told from a value.
flags.DEFINE_string("init_configs", None,
                    "JSON from utils/heuristic_init_configs.py: one target_bias per episode. Default: BASELINE_DEFAULT.init_configs.")
flags.DEFINE_integer("episodes", None, "Number of episodes (must not exceed the file's length). Default: BASELINE_DEFAULT.episodes.")
flags.DEFINE_integer("start_episode", None, "First row of the init-config file to use (to resume). Default: BASELINE_DEFAULT.start_episode.")
flags.DEFINE_integer("traj_steps", None,
                     "Fixed trajectory length in control steps (5 Hz). 0 = the env's max_traj_length, the same "
                     "horizon the RL eval and the state-machine baseline use. Default: BASELINE_DEFAULT.traj_steps.")
flags.DEFINE_boolean("xy_first", None,
                     "Reach x and y first, then z: the z command stays 0 until |x| and |y| (target frame) are within "
                     "--xy_tolerance. Default: PlaceResidualConfig.xy_first (True). --noxy_first = the original all-axes bang-bang.")
flags.DEFINE_float("xy_tolerance", None,
                   "With --xy_first: the x and y tolerance in m (default: PlaceResidualConfig.xy_reach_tolerance, 0.005).")
flags.DEFINE_boolean("calibrate_each_episode", None,
                     "Real-world deployment protocol: before EVERY episode's demonstration-based reset the mobile base is calibrated "
                     "(the jig pose estimate), then the reset runs on the estimated pose, then the bang-bang policy inserts. With the "
                     "base fixed, the calibration (Δ) differs between episodes only by the estimation error; it is logged per "
                     "episode and summarized at the end. Sets PTR_CALIBRATE_EVERY_EPISODE=1 (place_small and place_middle_cam). "
                     "Off: the reset only checks that a valid calibration exists (calibrate once from the visualizer). "
                     "Default: BASELINE_DEFAULT.calibrate_each_episode.")
flags.DEFINE_string("tag", None, "Output folder name (default: <BASELINE_DEFAULT.tag_prefix>_<timestamp>).")
flags.DEFINE_string("out_dir", None, "Output root (default: src/ptr/training/baseline_outputs).")

_TICK_HEADER = ["episode", "tick", "wall_time", "t_since_start_s", "robot_timestamp",
                "success_probability", "reward", "terminated",
                "pose_x", "pose_y", "pose_z", "pose_roll", "pose_pitch", "pose_yaw"]
_EPISODE_HEADER = ["episode", "init_row", "bias_x", "bias_y", "bias_z", "bias_roll",
                   "bias_pitch", "bias_yaw", "start_wall_time", "n_ticks", "success",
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
        raise SystemExit(f"init-config file has {len(configs)} rows; "
                         f"start_episode + episodes = {last}.")
    if configs.task != FLAGS.task:
        raise SystemExit(f"init-config file is for task {configs.task!r}, --task is {FLAGS.task!r}.")

    base_policy_fn = getattr(task, "base_policy_fn", None)
    if base_policy_fn is None:
        raise SystemExit(f"{task.__name__} has no base_policy_fn (the bang-bang policy); only the place tasks define it.")
    # Switch the sequential reach on/off for this process only (the config file is not changed): the env's
    # bang_bang_attractor_action reads place_config.RESIDUAL_DEFAULT at every call.
    res_cfg = module.place_config.RESIDUAL_DEFAULT
    if not hasattr(res_cfg, "xy_first"):
        raise SystemExit(f"{FLAGS.task}: PlaceResidualConfig has no xy_first option yet (only place_small has it).")
    tol = res_cfg.xy_reach_tolerance if FLAGS.xy_tolerance is None else FLAGS.xy_tolerance
    os.environ["PTR_CALIBRATE_EVERY_EPISODE"] = "1" if calibrate_each_episode else "0"
    info("calibration: " + ("every episode, before the demonstration-based reset" if calibrate_each_episode
                            else "none in the reset (a valid calibration from the visualizer is required)"))
    xy_first = res_cfg.xy_first if FLAGS.xy_first is None else FLAGS.xy_first
    module.place_config.RESIDUAL_DEFAULT = dataclasses.replace(res_cfg, xy_first=xy_first, xy_reach_tolerance=tol)
    info(f"bang-bang: {'x and y first (tolerance %.1f mm), then z' % (1000 * tol) if xy_first else 'all axes at once'}")
    p = resolve_robot_params(FLAGS)
    train.print_green(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={p['arm']}")
    env = train.make_env(task, fake_env=False, arm=p["arm"],
                         zzk_api_client_path=p["zzk_api_client_path"],
                         robot_hostname=p["robot_hostname"], robot_port=p["robot_port"])
    max_steps = traj_steps or int(env.cfg.max_traj_length)
    info(f"fixed trajectory length: {max_steps} steps ({max_steps * env.control_period:.0f} s at "
         f"{env.cfg.control_hz:g} Hz); an episode ends earlier at the classifier's success")

    tag = FLAGS.tag or f"{getattr(run_cfg, 'tag_prefix', 'bangbang_' + FLAGS.task)}_{datetime.now():%Y%m%d_%H%M%S}"
    root = Path(FLAGS.out_dir) if FLAGS.out_dir else _REPO_ROOT / "src/ptr/training/baseline_outputs"
    out = root / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    (out / "meta.json").write_text(json.dumps({
        "source_script": Path(__file__).name, "method": "bang_bang", "task": FLAGS.task,
        "init_configs": str(Path(init_path).resolve()),
        "init_seed": configs.seed, "init_action_mode": configs.action_mode,
        "start_episode": start_episode, "episodes": episodes,
        "traj_steps": max_steps, "xy_first": xy_first, "calibrate_each_episode": calibrate_each_episode, "xy_tolerance": tol, "control_hz": float(env.cfg.control_hz),
        "started_wall_time": t0}, indent=2))
    ticks_f = open(out / "ticks.csv", "a", newline="")
    eps_f = open(out / "episodes.csv", "a", newline="")
    ticks_w, eps_w = csv.writer(ticks_f), csv.writer(eps_f)
    if ticks_f.tell() == 0:
        ticks_w.writerow(_TICK_HEADER)
    if eps_f.tell() == 0:
        eps_w.writerow(_EPISODE_HEADER)
    train.print_green(f"bang-bang logs -> {out}")

    print("\n" + "=" * 72 +
          "\n  Before starting: mmt_zebase visualizer/loopback UI LOGGING should be ON and the"
          "\n  mobile base calibrated (the reset refuses to run without a valid calibration)."
          "\n" + "=" * 72)
    while input("Ready? type 'yes' to continue: ").strip().lower() != "yes":
        pass

    n_success = n_done = 0
    deltas = []
    for i in range(start_episode, last):
        bias = configs.bias(i)
        info(f"episode {i}: reset with bias xyz={np.round(bias[:3], 4).tolist()} m, "
             f"rpy={np.round(np.degrees(bias[3:]), 2).tolist()} deg")
        obs, _ = env.reset(options={"target_bias": bias})
        start = time.time()
        status = env._status or {}
        delta = np.asarray(status.get("chassis_T_demonstrated_chassis", np.full(6, np.nan)), np.float64).ravel()[:6]
        cal_count = status.get("mobile_base_calibration_count", "")
        deltas.append(delta)
        info(f"episode {i}: calibration count {cal_count}, Δ = x {100 * delta[0]:+.1f} y {100 * delta[1]:+.1f} "
             f"z {100 * delta[2]:+.1f} cm, yaw {np.degrees(delta[5]):+.1f} deg")
        n_ticks, success_step, max_reward = 0, None, 0.0
        for tick in range(max_steps):
            action = np.asarray(base_policy_fn(env), np.float32)
            obs, reward, terminated, truncated, _ = env.step(action)
            max_reward = max(max_reward, float(reward))
            ticks_w.writerow([i, tick, f"{time.time():.3f}", f"{time.time() - start:.3f}",
                              "" if env._status is None else env._status.get("timestamp"), "",
                              f"{float(reward):.4f}", bool(terminated), *_pose6(env)])
            n_ticks += 1
            if terminated:
                success_step = tick
                break
            if truncated:
                break
        ticks_f.flush()
        success = success_step is not None
        n_success += int(success)
        n_done += 1
        eps_w.writerow([i, i, *[f"{v:.6f}" for v in bias], f"{start:.3f}", n_ticks, success,
                        "" if success_step is None else success_step, "", "n/a",
                        cal_count, *[f"{v:.5f}" for v in delta]])
        eps_f.flush()
        (ok if success else fail)(
            f"episode {i}: {'SUCCESS at step ' + str(success_step) if success else 'no success in ' + str(n_ticks) + ' steps'}")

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
