#!/usr/bin/env python3
"""
Real-robot tool: judge a set of compliant-controller gains (mmt_zebase wrench / pose / velocity gain
matrices) on place_large_cam or place_middle_cam, in two ways. It changes NO gains: edit the two JSON
files (see exps/robustness/compliant_gains/reward_model/place_middle_cam/set_gains.py), deploy them,
restart zzk_api_server and teleop, then run this. Each run is labeled with the gains the controller loads:
on the robot, its own loaded config files (and whether zzk_api_server started
after the last file change); on the PC, the mmt_zebase checkout.

  --mode teleop   READ-ONLY. You drive the arm with the SpaceMouse; nothing is commanded. Records the
                  gripper-tip wrench (200 Hz buffer), the pose in the target (jig) frame and the time, for
                  --duration seconds. Use it to feel the compliance (e.g. place_middle_cam insertion).
  --mode random   Put the object in the SUCCESSFULLY INSERTED pose by teleop first (the most unstable
                  configuration), then run. The script sends --steps uniform-random normalized actions in
                  [-1, 1] x --amp through the task env's own step() (what the untrained actor sends in its
                  random_steps phase), so denormalizing, tilt hold, state-range box and the force/torque
                  safety latch are the same as in training. The same --seed gives the same action sequence,
                  so two gain settings can be compared. Ctrl+C or a latch trip stops the run and sends a
                  zero twist. After each run (--runs N) you re-seat the object by teleop and press Enter.

Both modes print and save a shaking summary: peak force / torque, torque-z, high-frequency wrench RMS
(wrench minus its 0.1 s moving mean), the strongest torque frequency (1-50 Hz), pose deviation from the start (mm, deg),
and for random mode the state-range holds, latch trips and reward. Note the compliance pose-deviation limits
(0.02 m, 0.2 rad in the JSON) are printed with the gains; the status does not give the reference pose, so the
deviation here is the pose change from the start, not the controller's deviation from its reference.

Files go to tests/outputs/: gain_eval_<task>_<mode>_<stamp>.{csv,npz,meta.json}. The .npz holds the raw
wrench windows (T, 40, 6), poses, actions and rewards for plotting; wall_time lines up with a video.

Usage (on the robot, repo root):
    uv run python src/ptr/tests/task_gain_eval.py --robot tzkmc0003 --task place_middle_cam --mode teleop --duration 60
    uv run python src/ptr/tests/task_gain_eval.py --robot tzkmc0003 --task place_middle_cam --mode random --steps 100 --amp 1.0 --runs 3
"""
import argparse
import csv
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# The gains test deliberately runs gains that no git tag holds yet; print them instead of comparing with a tag.
os.environ.setdefault("PTR_SKIP_ZEBASE_GAINS_CHECK", "1")

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.tests._common import build_env, fail, info, ok, output_path

TASKS = {
    "place_large_cam": ("src.ptr.envs.mmt_online_rl_place_large_cam_env", "PlaceLargeCamEnv",
                        "src.ptr.config.place_large_cam_config"),
    "place_middle_cam": ("src.ptr.envs.mmt_online_rl_place_middle_cam_env", "PlaceMiddleCamEnv",
                         "src.ptr.config.place_middle_cam_config"),
}
WRENCH_HZ = 200.0     # the F/T buffer rate
HF_WINDOW = 20        # samples (0.1 s) of the moving mean that is subtracted for the high-frequency part
LIMIT_KEYS = ("pose_deviation_limit_translation", "pose_deviation_limit_rotation",
              "linear_deceleration_to_deviation_limit", "angular_deceleration_to_deviation_limit")


# --- gains the controller actually loads -----------------------------------------------------------------
def _gain_entries(cfg_mod, files):
    out = {}
    for name, part, key in (("policy (zzk_api_server)", None, "zzk"), ("teleop left", "left", "teleop"),
                            ("teleop right", "right", "teleop")):
        p = cfg_mod._hybrid_params(files[key], part)
        entry = {k: [p[f"{k}_gain_matrix"]["data"][i][i] for i in range(6)] for k in ("wrench", "pose", "velocity")}
        entry.update({k: p.get(k) for k in LIMIT_KEYS})
        out[name] = entry
    return out


def _runfiles_gains(cfg_mod, robot):
    """The robot's own launch: <robot>_parameters_file.txt lists the config files the processes load (priority
    order); files with the same name are merged key by key, earlier entries win (mmt_zebase
    robot_api/parameters.py), and /home/user/<robot>_local_parameters overrides all of them. Returns
    (gains, description) or None when this machine has no such launch."""
    run = Path.home() / f"{robot}.runfiles"
    plist = run / "_main/mmt/zebase/launch" / f"{robot}_parameters_file.txt"
    if not plist.exists():
        return None
    layers = [run / x for x in plist.read_text().split()]
    local = Path.home() / f"{robot}_local_parameters"
    layers = sorted(local.glob("*.json")) + layers
    merged, used = {}, {}
    for name, key in (("zzk_api_server.json", "zzk"), ("teleop.json", "teleop")):
        merged[key], used[name] = {}, []
        for path in reversed([x for x in layers if x.name == name]):
            merged[key].update(json.loads(path.read_text()))
            used[name].append(path)
    ps = subprocess.run(["ps", "-eo", "lstart=,args="], capture_output=True, text=True).stdout.splitlines()
    lines = [f"{robot}: gains merged from the robot's loaded files (local overrides: {sorted(x.name for x in local.glob('*.json') if x.name in used) or 'none'})"]
    newest = 0.0
    for name, paths in used.items():
        for path in paths:
            real = path.resolve()
            newest = max(newest, real.stat().st_mtime)
            lines.append(f"  {name}: {real} (modified {datetime.fromtimestamp(real.stat().st_mtime):%m-%d %H:%M:%S})")
    for proc, gain_file in (("zzk_api_server_process", "policy"), ("teleop_process", "teleop")):
        started = [l[:24] for l in ps if f"--robot_name {robot}" in l and proc in l]
        if not started:
            lines.append(f"  {proc} is not running now (the gains load when it starts)")
            continue
        st = datetime.strptime(" ".join(started[0].split()), "%a %b %d %H:%M:%S %Y")
        stale = st.timestamp() < newest
        lines.append(f"  {proc} running since {st:%m-%d %H:%M:%S}" +
                     ("  -> STARTED BEFORE a gain file changed: it still runs the OLD gains, restart it" if stale else "  (after the last file change)"))
    return _gain_entries(cfg_mod, merged), "\n".join(lines)


def read_gains(cfg_mod, robot=None):
    """Gains the controller uses: the robot's own loaded files when this machine is the robot (no git checkout
    exists there), else the mmt_zebase checkout (+ its git state)."""
    found = _runfiles_gains(cfg_mod, robot) if robot else None
    if found:
        return found
    root = cfg_mod._find_zebase_root()
    if root is None:
        return None, "no robot launch and no mmt_zebase checkout found (set ZEBASE_ROOT)"
    files = [json.loads((root / f).read_text()) for f in cfg_mod._ZEBASE_GAIN_FILES]
    git = lambda *a: subprocess.run(["git", "-C", str(root), *a], capture_output=True, text=True).stdout.strip()
    dirty = git("status", "--porcelain", "--", *cfg_mod._ZEBASE_GAIN_FILES)
    state = f"{git('rev-parse', '--short', 'HEAD')} {'+ UNCOMMITTED gain files' if dirty else '(gain files = HEAD)'}"
    return _gain_entries(cfg_mod, dict(zzk=files[0], teleop=files[1])), f"checkout {root} @ {state}"


def print_gains(gains, where):
    print("  " + where)
    if gains is None:
        return
    for name, e in gains.items():
        print(f"  {name:24s} wrench {e['wrench']}  pose {e['pose']}  velocity {e['velocity']}")
        print(f"  {'':24s} limits: trans {e['pose_deviation_limit_translation']} m, rot {e['pose_deviation_limit_rotation']} rad")
    if where.startswith("checkout"):
        info("These are the checkout's values; deploy + restart zzk_api_server and teleop so the robot runs them.")


# --- measurements ---------------------------------------------------------------------------------------
def tick_reading(env, mod):
    """(wrench window (40, 6) in the gripper-tip frame, target-frame pose (6,)) from the last status."""
    w = np.asarray(mod._wrench_window_feature(env), np.float64)[:, :6]
    pose = env.current_ee_pose_eef_target_frame()
    return w, (np.full(6, np.nan) if pose is None else np.asarray(pose, np.float64)[:6])


def rot_deg(pose, ref):
    """Angle (deg) of the rotation between two xyz-Euler poses."""
    if np.isnan(pose).any() or np.isnan(ref).any():
        return float("nan")
    return float(np.degrees((Rotation.from_euler("xyz", pose[3:6]) * Rotation.from_euler("xyz", ref[3:6]).inv()).magnitude()))


def summarize(windows, poses, extra=None):
    """Shaking numbers from the per-tick wrench windows (T, 40, 6) and target-frame poses (T, 6)."""
    w = np.concatenate(windows, axis=0)                              # (T*40, 6) at 200 Hz
    k = np.ones(HF_WINDOW) / HF_WINDOW
    hf = w - np.stack([np.convolve(w[:, i], k, mode="same") for i in range(6)], axis=1)
    fmag, tmag = np.linalg.norm(w[:, :3], axis=1), np.linalg.norm(w[:, 3:], axis=1)
    freq, share = float("nan"), float("nan")
    if len(tmag) >= 128:                                             # strongest 1-50 Hz line of the torque axis that varies most
        x = w[:, 3 + int(np.argmax(w[:, 3:].std(0)))] - w[:, 3 + int(np.argmax(w[:, 3:].std(0)))].mean()
        sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        fr = np.fft.rfftfreq(len(x), 1 / WRENCH_HZ)
        band = (fr >= 1.0) & (fr <= 50.0)
        if band.any() and sp[band].sum() > 0:
            j = np.flatnonzero(band)[int(np.argmax(sp[band]))]
            freq, share = float(fr[j]), float(sp[j] / sp[band].sum())
    p = poses[~np.isnan(poses).any(axis=1)]
    out = dict(
        ticks=len(windows),
        force_max_N=float(fmag.max()), torque_max_Nm=float(tmag.max()), torque_z_absmax_Nm=float(np.abs(w[:, 5]).max()),
        force_hf_rms_N=float(np.sqrt((hf[:, :3] ** 2).sum(1).mean())), torque_hf_rms_Nm=float(np.sqrt((hf[:, 3:] ** 2).sum(1).mean())),
        torque_z_hf_rms_Nm=float(np.sqrt((hf[:, 5] ** 2).mean())),
        torque_peak_freq_hz=freq, torque_peak_freq_share=share)
    if len(p):
        out.update(pos_dev_max_mm=float(1e3 * np.linalg.norm(p[:, :3] - p[0, :3], axis=1).max()),
                   pos_dev_end_mm=float(1e3 * np.linalg.norm(p[-1, :3] - p[0, :3])),
                   rot_dev_max_deg=float(max(rot_deg(q, p[0]) for q in p)), rot_dev_end_deg=rot_deg(p[-1], p[0]))
    out.update(extra or {})
    return out


def print_summary(s):
    print("  --- shaking summary ---")
    for k, v in s.items():
        print(f"  {k:26s} {v:.4g}" if isinstance(v, float) else f"  {k:26s} {v}")


# --- one run ---------------------------------------------------------------------------------------------
def start_run(args, label):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"gain_eval_{args.task}_{args.mode}_{stamp}"
    f = None if args.no_save else open(output_path(base + ".csv"), "w", newline="")
    w = csv.writer(f) if f else None
    if w:
        w.writerow(["wall_time", "tick", "action", "pose_target_xyzrpy", "wrench_last", "wrench_absmax", "reward", "range_hold", "latched"])
    return base, f, w


def finish_run(args, base, f, gains, where, windows, poses, actions, rewards, summary, extra_meta):
    if f:
        f.close()
        np.savez_compressed(output_path(base + ".npz"), wrench=np.asarray(windows), pose=np.asarray(poses),
                            action=np.asarray(actions), reward=np.asarray(rewards))
        meta = dict(script=Path(__file__).name, args=vars(args), gains=gains, gains_where=where, summary=summary, **extra_meta)
        output_path(base + ".meta.json").write_text(json.dumps(meta, indent=2, default=str))
        ok(f"saved {output_path(base + '.csv')} (+ .npz, .meta.json)")


def log_tick(w, t, windows, poses, a, pose, win, reward, hold, latched):
    if w:
        w.writerow([f"{time.time():.3f}", t, json.dumps([float(x) for x in a]) if a is not None else "",
                    json.dumps([float(x) for x in pose]), json.dumps([float(x) for x in win[-1]]),
                    json.dumps([float(x) for x in np.abs(win).max(0)]), reward, int(hold), int(latched)])


def run_teleop(env, mod, args, gains, where):
    base, f, w = start_run(args, "teleop")
    windows, poses = [], []
    input(f"  Teleop mode: nothing is commanded. Drive the arm for {args.duration:.0f} s; Enter to start (Ctrl+C ends early): ")
    env._poll_status()
    t_end, tick, nxt = time.time() + args.duration, 0, time.time()
    try:
        while time.time() < t_end:
            env._poll_status()
            win, pose = tick_reading(env, mod)
            windows.append(win); poses.append(pose)
            log_tick(w, tick, windows, poses, None, pose, win, "", False, False)
            tick += 1
            nxt += env.control_period
            time.sleep(max(0.0, nxt - time.time()))
    except KeyboardInterrupt:
        print("\n  stopped by Ctrl+C")
    s = summarize(windows, np.asarray(poses)) if windows else {}
    print_summary(s)
    finish_run(args, base, f, gains, where, windows, poses, [], [], s, {})


def run_random(env, mod, args, gains, where, seed):
    mode = env.action_config.mode
    dim = len(mod._ACTION_SCALES[mode])
    base, f, w = start_run(args, "random")
    pose0 = env.current_ee_pose_eef_target_frame()
    if pose0 is None:
        fail("no target-frame pose (mobile base calibration invalid?); step() would hold every step.")
        return None
    inside = bool(np.all(pose0[:3] >= mod.STATE_RANGE_LO) and np.all(pose0[:3] <= mod.STATE_RANGE_HI))
    info(f"target-frame pose x,y,z = {np.round(pose0[:3] * 1e3, 1).tolist()} mm; box lo={np.round(mod.STATE_RANGE_LO * 1e3).tolist()} "
         f"hi={np.round(mod.STATE_RANGE_HI * 1e3).tolist()} mm -> {'inside' if inside else 'OUTSIDE'}")
    if not inside:
        fail("outside the state-range box, so step() would hold every step. Move the arm inside by teleop.")
        return None
    if not args.yes:
        if input(f"  Object in the INSERTED pose and the robot ready? {args.steps} random steps (amp {args.amp}, seed {seed}) "
                 f"will move the arm. Type 'go': ").strip().lower() != "go":
            print("  skipped"); return None
    # the tilt hold regulates the tool axis to this orientation: use the inserted pose, not the one at construction
    env._reset_ee_orientation = np.asarray(env.current_ee_pose()[3:6], np.float32).copy()
    if env.reward_fn is not None and env._status is not None:
        env.reward_fn.reset(env._status)
    env._poll_status()
    rng = np.random.default_rng(seed)
    windows, poses, actions, rewards = [], [], [], []
    holds = latched_steps = success_ticks = 0
    try:
        for t in range(args.steps):
            a = (rng.uniform(-1.0, 1.0, dim) * args.amp).astype(np.float32)
            _, r, term, _, step_info = env.step(a)
            win, pose = tick_reading(env, mod)
            hold, lat = bool(step_info.get("state_range_triggered")), bool(step_info.get("expert_control"))
            windows.append(win); poses.append(pose); actions.append(a); rewards.append(float(r))
            holds += hold; latched_steps += lat; success_ticks += bool(term)
            log_tick(w, t, windows, poses, a, pose, win, float(r), hold, lat)
            if lat:
                print(f"  safety latch tripped at step {t}: stopping the run")
                break
    except KeyboardInterrupt:
        print("\n  stopped by Ctrl+C")
    finally:
        env.step(np.zeros(dim, np.float32))          # leave the arm with a zero-twist command
    extra = dict(range_holds=holds, latch_steps=latched_steps, steps_done=len(windows), reward_mean=float(np.mean(rewards)) if rewards else float("nan"),
                 reward_max=float(np.max(rewards)) if rewards else float("nan"), terminated_ticks=success_ticks, seed=seed, amp=args.amp)
    s = summarize(windows, np.asarray(poses), extra) if windows else extra
    print_summary(s)
    finish_run(args, base, f, gains, where, windows, poses, actions, rewards, s, {})
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(ap)
    ap.add_argument("--task", default="place_middle_cam", choices=sorted(TASKS))
    ap.add_argument("--mode", default="random", choices=["teleop", "random"])
    ap.add_argument("--duration", type=float, default=60.0, help="teleop: seconds to record")
    ap.add_argument("--steps", type=int, default=100, help="random: env steps per run (5 Hz -> 100 = 20 s)")
    ap.add_argument("--amp", type=float, default=1.0, help="random: actions are uniform in [-amp, amp] (normalized units)")
    ap.add_argument("--seed", type=int, default=0, help="random: seed of the first run (run i uses seed+i)")
    ap.add_argument("--runs", type=int, default=1, help="random: number of runs; you re-seat the object between them")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompts")
    ap.add_argument("--no_save", action="store_true")
    args = ap.parse_args()
    args.visualize_reward = False
    args.enable_compliance = True

    mod_name, cls_name, cfg_name = TASKS[args.task]
    mod = importlib.import_module(mod_name)
    cfg_mod = importlib.import_module(cfg_name)
    print(f"=== task_gain_eval: {args.task}, mode {args.mode} ===")
    gains, where = read_gains(cfg_mod, resolve_robot_params(args)["robot"])
    print_gains(gains, where)
    env = build_env(getattr(mod, cls_name), args, with_reward=True)
    try:
        if args.mode == "teleop":
            run_teleop(env, mod, args, gains, where)
        else:
            results = []
            for i in range(args.runs):
                if i:
                    input("  Re-seat the object in the inserted pose by teleop, then press Enter: ")
                s = run_random(env, mod, args, gains, where, args.seed + i)
                if s is None:
                    break
                results.append(s)
            if len(results) > 1:
                print("\n=== runs compared ===")
                keys = ("force_max_N", "torque_max_Nm", "torque_z_absmax_Nm", "torque_hf_rms_Nm", "torque_peak_freq_hz",
                        "pos_dev_max_mm", "rot_dev_max_deg", "range_holds", "latch_steps", "reward_mean")
                print("  run " + " ".join(f"{k[:14]:>14s}" for k in keys))
                for i, s in enumerate(results):
                    print(f"  {i:3d} " + " ".join(f"{s.get(k, float('nan')):14.4g}" for k in keys))
    finally:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
