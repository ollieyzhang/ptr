#!/usr/bin/env python3
"""
COLLECT step of the reward-model robustness experiment under compliant-controller gains -- place_large_cam
(tzkmc0003, cameras on the robot). Scored offline by score_gain_models.py in this folder.

Question. Do the three reward models (F/T only, vision only, vision + F/T) keep working when the controller
gains change what the arm DOES in contact (the force / twist / pose they read)?

Four gain modes, in this order, ALL with the same trial setup (see below):
    actual   the gains the RL training ran with (mmt_zebase tag ptr-place_large_cam-gains, 0912c546)
    same     the gains of the demonstration training data (training2, mmt_zebase 4dc4c56a)
    half     'same' with every pose-gain entry x0.5
    double   'same' with every pose-gain entry x2
'half' and 'double' change only the pose gain; 'actual' differs from 'same' in several gains. All modes stay
over-damped (zeta = G_v / (2 sqrt(G_p)) >= 1, checked at start).

Trials, the same in every mode: four starting configurations (CONFIGS), one trial each:
    both     BOTH holes inserted (the successful insertion)
    holeA    ONLY hole A inserted          (the two one-hole cases)
    holeB    ONLY hole B inserted
    none     NO hole inserted
For each configuration (1) YOU move the arm into it by teleop and leave it still (the env's "manual" reset moves
nothing: it just waits for you to type 'yes'), (2) the script logs --hold_steps steps (default 20) of ZERO command,
the robot standing in the configuration, then (3) --random_steps steps (default 50) of MOVEMENT: random NOISE in x and
y, a CONSTANT downward z velocity (--z_speed, default -0.01 m/s, chassis frame, negative = down) and no yaw. Each
step's x and y action is uniform noise of amplitude --xy_noise (default 1.0 = the full +-MAX_SPEED range of the env,
+-25 mm/s at max_vel_ratio 0.2); z is the constant z_speed / MAX_SPEED (-0.4). The noise of a configuration comes from
a generator seeded with --seed + the configuration's index, so every gain mode gets the SAME noise for the same
configuration. Nothing ends a trial early; there is no base policy and no replay.
The tip pose in the jig frame at the start of each trial is printed, saved in the manifest, and compared with the
same configuration in an earlier mode's manifest (--start_tol, default 5 mm; a warning only): put the arm in the
same place in every mode. The movement phase can hit the safety limits: a force / torque spike stops the policy for the
rest of the trial (zero command) and a step that would leave the state box is held, as in RL training.

One mode per run. Run the script once per mode (--mode actual, then stop, change the gains, --mode same, ...). At
the start it prints three gain sets -- the gains of the reward-model (demonstration) training data, the CURRENT
gains read from the --gain_json files, and the gains this mode needs -- flags any difference, and waits until you
type 'yes' (files only, not the live robot; restart the module after editing them).

Logger and labels. One trial = one robot log. ``--log_mode auto`` starts it right after you confirm the
configuration, with the note
    'robust to gain evaluation: <gain setup> for place_large_cam, max_vel_ratio 0.2; start configuration <name>:
     <what is inserted>; 20 hold + 50 steps of xy noise, z -10 mm/s | <tag>__<mode>__ep<NNN>__<name>'
(the first line of the logset; e.g. 'robust to gain evaluation: actual RL training gain for place_large_cam,
max_vel_ratio 0.2; start configuration holeA: ONLY hole A inserted; 20 hold + 50 steps of xy noise, z -10 mm/s | ...'),
and stops it
right after the last step with the closing note 'END <same text>: finished <n> steps, random seed, peak force,
safety reasons', through the ZZK logging command. MODE_NOTES holds the gain-setup wording (max_vel_ratio is 0.2 in
every mode; the robot's teleop.json value is shown and checked). A comment filter such as "actual RL training gain"
or "start configuration both" picks the right logsets when downloading. The visualizer's Logger window checkbox
"keyboard_labeling" must be ticked ALL THE TIME: it is a visualizer-only setting (no API), so this script cannot
switch it on; it asks you to confirm it at the start and reminds you before every trial. HOLD key 1 (hole A) and/or
2 (hole B) while that hole is inserted; keep the visualizer focused. After the trials: rip the logs with the camera
pipeline into <this folder>/<mode>/{raw,dataset}, check / correct the holes with the per-hole labeling tool, then run
score_gain_models.py. This script appends the trial order to <this folder>/<mode>/episode_kinds.json
({"episode_000": "both", ...}); that file assumes the ripped episodes of a mode come out in trial order (one log
each) -- check it after ripping. A trial with no force or motion may be dropped by the contact segmentation of
stage 5 (clip dataset); check that every configuration has a clip.

Gains are edited by you in the mmt_zebase config (the zzk_api_server.json / teleop.json the robot uses) and the
module restarted; the --gain_json files (default: zzk_api_server.json) are compared with the full diagonals
(files only, not the live robot).

Usage (robot PC; --robot defaults to tzkmc0003; one mode per run -- actual, same, half, double):
    uv run python src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam/replay_gain_robustness.py \\
        --mode actual
    add --configs both,holeA to run only some configurations (default: all four, in that order)
    add --gain_json FILE... to check other config files (default: common/zzk_api_server.json)
    add --dry_run to print the plan without touching the robot.
"""
import argparse
import dataclasses
import importlib
import json
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[7]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "place_small"))   # RobotLogger, GainChecker, load_env, ...

import collect_gain_robustness as cgr   # noqa: E402
from src.ptr.config import place_large_cam_config as place_cfg   # noqa: E402
from src.ptr.config.robot_config import resolve_robot_params   # noqa: E402
from src.ptr.tests._common import _c, fail, info, ok   # noqa: E402

TASK = "place_large_cam"
ROBOT = "tzkmc0003"     # the robot of this experiment (the default of --robot)
DATA_ROOT = Path(__file__).resolve().parent     # <this folder>/<mode>/runs/<tag>/, <mode>/episode_kinds.json


def _zebase_config() -> Path:
    """The mmt_zebase config folder whose gain files are shown / checked: $ZEBASE_CONFIG, else this PC's checkout, else
    (on the robot PC, which has no checkout) the deployed copy under ~/tzkmc0003.runfiles -- the files its running
    stack was launched with."""
    candidates = [os.environ.get("ZEBASE_CONFIG"), Path.home() / "Documents/mmt_zebase/mmt/zebase/config",
                  Path.home() / "tzkmc0003.runfiles/_main/mmt/zebase/config"]
    for c in candidates:
        if c and (Path(c) / "common/zzk_api_server.json").exists():
            return Path(c)
    return Path.home() / "Documents/mmt_zebase/mmt/zebase/config"


ZEBASE_CONFIG = _zebase_config()
# The replay sends its commands through the ZZK API, so zzk_api_server.json is the file that governs it (teleop.json
# only matters for a live SpaceMouse; add it with --gain_json to see / check it too).
DEFAULT_GAIN_FILES = (ZEBASE_CONFIG / "common/zzk_api_server.json",)
TELEOP_JSON = ZEBASE_CONFIG / "tzkmc/common/teleop.json"    # holds the robot's teleop max_velocity_fraction

# Controller gain diagonals (x, y, z, rx, ry, rz) of the grasp arm. DEMO = the training2 demonstration data
# (mmt_zebase 4dc4c56a); RL = the RL-training gains (tag ptr-place_large_cam-gains; z pose 4 / z velocity 32 since 2026-10-31).
DEMO = {"wrench": [0.05, 0.05, 0.05, 4.0, 4.0, 4.0],
        "pose": [16.0, 16.0, 16.0, 4.0, 4.0, 4.0],
        "velocity": [16.0, 16.0, 16.0, 8.0, 8.0, 8.0]}
RL = {"wrench": [0.05, 0.05, 0.05, 2.0, 2.0, 4.0],
      "pose": [4.0, 4.0, 4.0, 16.0, 16.0, 4.0],
      "velocity": [32.0, 32.0, 32.0, 16.0, 16.0, 16.0]}


def _scaled_pose(scale: float) -> dict:
    return {**DEMO, "pose": [g * scale for g in DEMO["pose"]]}


# mode -> (gain diagonals, trial protocol), in run order; the protocol is the same in every mode (see CONFIGS)
PROTOCOL = "hold + random"
GAIN_MODES = {"actual": (RL, PROTOCOL), "same": (DEMO, PROTOCOL),
              "half": (_scaled_pose(0.5), PROTOCOL), "double": (_scaled_pose(2.0), PROTOCOL)}


# mode -> (name of the gain setup, max_vel_ratio of that setup). max_vel_ratio = the teleop max_velocity_fraction:
# the demo data (training2, Oct 24) was recorded at 0.2 (teleop_module.h default; no key in teleop.json yet). For this
# experiment the 'actual' mode is run at 0.2 as well (set by the operator, 2026-10-31); the repo's committed value
# (TELEOP_VELOCITY_FRACTION, teleop.json, tag ptr-place_large_cam-gains) was 0.1; all three were set to 0.2 on
# 2026-10-31 (tag commit 0912c546; the robot needs a rebuild and restart).
MODE_NOTES = {"actual": ("actual RL training gain", 0.2),
              "same": ("demo-data gain (same as the reward-model training data)", 0.2),
              "half": ("demo-data gain with pose gain x0.5", 0.2),
              "double": ("demo-data gain with pose gain x2", 0.2)}
EVAL_PURPOSE = "robust to gain evaluation"


def gain_note(mode: str) -> str:
    """The logger note of every trial of ``mode``: the gain setup, max_vel_ratio and what the data is for."""
    label, ratio = MODE_NOTES[mode]
    return f"{EVAL_PURPOSE}: {label} for {TASK}, max_vel_ratio {ratio:g}"


def trial_note(mode: str, name: str, description: str, hold_steps: int, motion: str) -> str:
    """The start note of one trial's log: the gain note (what the data is for and the gain setup) plus the starting
    configuration and the trial protocol."""
    return (f"{gain_note(mode)}; start configuration {name}: {description}; "
            f"{hold_steps} hold + {motion}")


def read_teleop_fraction(path: Path) -> float | None:
    """The robot's teleop max_velocity_fraction in ``path`` (the teleop module's own default 0.2 when the key is
    absent), or None if the file cannot be read."""
    try:
        return float(json.loads(path.read_text()).get("max_velocity_fraction", 0.2))
    except Exception:   # noqa: BLE001
        return None


def check_zeta(modes: list[str]) -> None:
    """Refuse a plan with an under-damped axis (zeta = G_v / (2 sqrt(G_p)) < 1)."""
    for name in modes:
        d = GAIN_MODES[name][0]
        for i, (gp, gv) in enumerate(zip(d["pose"], d["velocity"])):
            zeta = gv / (2.0 * gp ** 0.5)
            if zeta < 1.0 - 1e-9:
                raise SystemExit(f"{name}: axis {i} under-damped (zeta {zeta:.2f} < 1): raise the velocity gain")


def check_robot(args) -> None:
    """Refuse to run against any robot but ROBOT: the default of --robot is ROBOT here (robots.yaml's default_robot
    is another robot), but an explicit --robot or a ROBOT_HOSTNAME / ZZK_API_CLIENT_PATH environment variable can
    still point somewhere else -- the ZZK client then retries silently ("Did not receive status in expected time")."""
    p = resolve_robot_params(args)
    host = str(p["robot_hostname"])
    print(f"  robot: {p['robot']}  host {host}:{p['robot_port']}  arm {p['arm']}")
    if p["robot"] != ROBOT or not (host.startswith(ROBOT) or host in ("localhost", "127.0.0.1")):
        raise SystemExit(f"this experiment runs on {ROBOT}, but the robot resolves to '{p['robot']}' at {host} "
                         f"(check --robot and the ROBOT_HOSTNAME / ZZK_API_CLIENT_PATH environment variables)")


# ======================================================================================
# Gain files: full diagonals
# ======================================================================================
def read_diags(path: Path, arm: str) -> dict | None:
    """{wrench, pose, velocity: 6 diagonal entries} of the grasp arm's hybrid_cartesian_controller_parameters in
    ``path`` (first match), or None. Same lookup as GainChecker.read, but without averaging."""
    data = json.loads(path.read_text())
    found: list = []
    cgr.GainChecker._find_parts(data, f"{arm}_arm", found)
    if not found and isinstance(data, dict) and "hybrid_cartesian_controller_parameters" in data:
        found.append(data["hybrid_cartesian_controller_parameters"])
    if not found:
        return None
    try:
        return {k: [float(v) for v in np.diag(np.array(found[0][f"{k}_gain_matrix"]["data"], float))]
                for k in ("wrench", "pose", "velocity")}
    except KeyError:
        return None


def diag_mismatches(paths: list[Path], arm: str, want: dict) -> list[str]:
    problems = []
    for path in paths:
        try:
            live = read_diags(path, arm)
        except Exception as e:   # noqa: BLE001 -- a bad file must not crash the run
            problems.append(f"{path}: unreadable ({e})")
            continue
        if live is None:
            problems.append(f"{path}: no gain matrices for part '{arm}_arm'")
            continue
        for key, w in want.items():
            if not np.allclose(live[key], w, rtol=1e-6):
                problems.append(f"{path.name}: {key} gain diagonal {live[key]}, expected {w}")
    return problems


def _fmt_set(d: dict | None) -> str:
    if d is None:
        return "    (not found in the file)"
    return "\n".join(f"    {k:8s}: {[round(v, 4) for v in d[k]]}" for k in ("wrench", "pose", "velocity"))


_EXAMPLE_TRIAL = ("both", "BOTH holes inserted (the successful insertion)", 20, "50 steps of xy noise, z -10 mm/s")   # only for the panel's example note


def confirm_gain_mode(name: str, paths: list[Path], arm: str) -> dict:
    """Print the gains of the reward-model training data, the current gains (files) and this mode's gains; flag any
    difference; wait for 'yes'. Also confirms keyboard labeling (a visualizer-only checkbox)."""
    want, kind = GAIN_MODES[name]
    bar = "=" * 76
    while True:
        print(f"\n{bar}\n  MODE '{name}'  ({kind} trials)   gains as [x, y, z, rx, ry, rz]\n"
              f"  1) gains of the reward-model (demonstration) training data:\n{_fmt_set(DEMO)}\n"
              f"  2) gains this mode needs:\n{_fmt_set(want)}", flush=True)
        current = {}
        for path in paths:
            try:
                current[str(path)] = read_diags(path, arm)
            except Exception as e:   # noqa: BLE001 -- a bad file must not crash the run
                current[str(path)] = None
                print(_c(f"  [warn] {path}: unreadable ({e})", "93"))
            print(f"  3) CURRENT gains in {path}:\n{_fmt_set(current[str(path)])}")
        intended = MODE_NOTES[name][1]
        robot_ratio = read_teleop_fraction(TELEOP_JSON)
        env_ratio = getattr(place_cfg, "TELEOP_VELOCITY_FRACTION", None)
        print(f"  4) max_vel_ratio: this mode {intended:g} (demo data was recorded at 0.2; the repo's committed value is 0.1)\n"
              f"     robot teleop max_velocity_fraction in {TELEOP_JSON.name}: "
              f"{'unreadable' if robot_ratio is None else format(robot_ratio, 'g')}"
              f"   |   env action scale (place_large_cam_config.TELEOP_VELOCITY_FRACTION): {env_ratio}\n"
              f"  Logger note of each trial (example, first configuration):\n"
              f"    \"{trial_note(name, *_EXAMPLE_TRIAL)} | <tag>__{name}__ep000__{_EXAMPLE_TRIAL[0]}\"")
        problems = diag_mismatches(paths, arm, want) if paths else []
        if robot_ratio is not None and abs(robot_ratio - intended) > 1e-9:
            problems.append(f"{TELEOP_JSON.name}: max_velocity_fraction {robot_ratio:g}, this mode needs {intended:g}")
        if not paths:
            print(_c("  no --gain_json file: the current gains cannot be shown or checked", "93"))
        elif problems:
            print(_c("  CURRENT gains do NOT match what this mode needs:", "91"))
            for p in problems:
                print(f"    {p}")
        else:
            ok("current gains match what this mode needs")
        print(f"  (files only, not the live robot: restart the module after editing them)\n{bar}", flush=True)
        if problems:
            ans = input("  fix the files and press Enter to re-check (type 'skip' to go on anyway): ").strip().lower()
            if ans != "skip":
                continue
        if input("  double-check the gains above. Correct? type 'yes': ").strip().lower() != "yes":
            continue
        if input("  keyboard_labeling is ticked in the visualizer's Logger window, and stays ticked? type 'yes': "
                 ).strip().lower() == "yes":
            break
    return {"reward_training_gains": DEMO, "expected": want, "current_files": current,
            "max_vel_ratio": {"mode": intended, "robot_teleop_json": robot_ratio, "env": env_ratio},
            "note": gain_note(name)}


# ======================================================================================
# Trials: four starting configurations, each = hold still, then random movement
# ======================================================================================
# name -> (what the operator sets up, hole A inserted, hole B inserted); the order is the default run order
CONFIGS = {"both": ("BOTH holes inserted (the successful insertion)", 1, 1),
           "holeA": ("ONLY hole A inserted", 1, 0),
           "holeB": ("ONLY hole B inserted", 0, 1),
           "none": ("NO hole inserted", 0, 0)}


@dataclass
class Trial:
    name: str            # key of CONFIGS
    description: str
    holes: tuple         # (A, B) inserted at the start, as set up by the operator
    seed: int
    actions: np.ndarray  # (hold_steps + move_steps, 4) normalized [vx, vy, vz, wz]: zeros, then the movement
    hold_steps: int
    motion: str          # text of the movement phase, for the logger note


def make_trials(names: list[str], seed0: int, hold_steps: int, move_steps: int, max_speed: float, z_speed: float,
                xy_noise: float, yaw_noise: float = 0.0) -> list[Trial]:
    """One trial per configuration: ``hold_steps`` of zero command, then ``move_steps`` of movement -- uniform noise of
    amplitude ``xy_noise`` (fraction of the env's max action, 1 = full range) in x and y, the CONSTANT normalized
    z = z_speed / max_speed (m/s over m/s; negative = down) and, only if ``yaw_noise`` > 0, yaw noise. The noise comes
    from a generator seeded with seed0 + the configuration's position in CONFIGS, so every gain mode (a separate run
    of this script) gets the SAME sequence."""
    motion = (f"{move_steps} steps of xy noise, z {1000 * z_speed:g} mm/s"
              + (f", yaw noise {yaw_noise:g}" if yaw_noise > 0 else ""))
    trials = []
    for name in names:
        seed = seed0 + list(CONFIGS).index(name)
        rng = np.random.default_rng(seed)
        move = np.zeros((move_steps, 4), np.float32)
        move[:, 0:2] = rng.uniform(-xy_noise, xy_noise, size=(move_steps, 2))
        move[:, 2] = np.clip(z_speed / max_speed, -1.0, 1.0)
        if yaw_noise > 0:
            move[:, 3] = rng.uniform(-yaw_noise, yaw_noise, size=move_steps)
        actions = np.concatenate([np.zeros((hold_steps, 4), np.float32), np.clip(move, -1.0, 1.0)])
        desc, a, b = CONFIGS[name]
        trials.append(Trial(name, desc, (a, b), seed, actions, hold_steps, motion))
    return trials


# ======================================================================================
# Collection
# ======================================================================================
class Replayer:
    STEP_FIELDS = ("step", "robot_ts", "wall_time", "hold_phase", "action", "tip_chassis", "tip_in_jig",
                   "force_max_n", "torque_max_nm")

    def __init__(self, args, env, arm, tag: str, env_module):
        self.args, self.env, self.arm, self.tag, self.mod = args, env, arm, tag, env_module
        self.base = env.unwrapped
        self.hz = self.base.cfg.control_hz
        self.robot_logger = cgr.RobotLogger(args.log_mode, getattr(self.base, "zzk_client", None),
                                            args.log_settle_seconds, args.log_tail_seconds)
        if args.log_mode == "auto" and self.robot_logger.client is None:
            raise SystemExit("--log_mode auto needs env.zzk_client (not found); use --log_mode manual")
        self.manifests: dict[str, dict] = {}
        # The operator moves the arm into each configuration by hand: the env's "manual" reset moves nothing and waits
        # for 'yes' (it still resets the step counter, the safety latch and the reward state). The env reads
        # place_cfg.RESET_DEFAULT when it resets, so this takes effect for every reset of this run.
        place_cfg.RESET_DEFAULT = dataclasses.replace(place_cfg.RESET_DEFAULT, reset_mode="manual")

    def ensure_horizon(self, trials: list[Trial]) -> None:
        need = max(len(t.actions) for t in trials) + self.args.end_hold_steps + 2
        if need > self.base.cfg.max_traj_length:
            info(f"longest trial needs {need} steps; raising the env's max_traj_length from "
                 f"{self.base.cfg.max_traj_length} to {need} for this run")
            self.base.cfg.max_traj_length = need

    def manifest(self, mode: str) -> dict:
        if mode not in self.manifests:
            self.manifests[mode] = {"tag": self.tag, "mode": mode, "task": TASK, "protocol": PROTOCOL,
                                    "hold_steps": self.args.hold_steps, "random_steps": self.args.random_steps,
                                    "gain_diagonals": GAIN_MODES[mode][0], "started_wall_time": time.time(),
                                    "gains": None, "episodes": []}
        return self.manifests[mode]

    def save_manifest(self, mode: str) -> None:
        d = DATA_ROOT / mode / "runs" / self.tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "manifest.json").write_text(json.dumps(self.manifest(mode), indent=2))

    @staticmethod
    def next_episode_index(mode: str) -> int:
        f = DATA_ROOT / mode / "episode_kinds.json"
        return len(json.loads(f.read_text())) if f.exists() else 0

    @staticmethod
    def record_kind(mode: str, episode_idx: int, name: str) -> None:
        f = DATA_ROOT / mode / "episode_kinds.json"
        kinds = json.loads(f.read_text()) if f.exists() else {}
        kinds[f"episode_{episode_idx:03d}"] = name
        f.write_text(json.dumps(kinds, indent=2))

    @staticmethod
    def reference_start(name: str):
        """(mode, tip pose in the jig frame) of the earliest recorded trial of configuration ``name`` in any mode's
        manifests, or None: the start every later mode is compared with."""
        best = None
        for mp in DATA_ROOT.glob("*/runs/*/manifest.json"):
            try:
                m = json.loads(mp.read_text())
            except (OSError, ValueError):
                continue
            for ep in m.get("episodes", []):
                if ep.get("source") == name and ep.get("start_tip_in_jig") is not None:
                    if best is None or m.get("started_wall_time", 0) < best[0]:
                        best = (m.get("started_wall_time", 0), m.get("mode"), np.asarray(ep["start_tip_in_jig"], float))
        return None if best is None else (best[1], best[2])

    def _tip_in_jig(self) -> np.ndarray:
        tip = self.base.current_ee_pose_eef_target_frame()
        return np.full(6, np.nan) if tip is None else np.asarray(tip, float)

    def run_trial(self, mode: str, trial: Trial) -> dict:
        args, env, base = self.args, self.env, self.base
        episode_idx = self.next_episode_index(mode)
        trial_id = f"{self.tag}__{mode}__ep{episode_idx:03d}__{trial.name}"
        # the log's start note (first line of its logset)
        description = (f"{trial_note(mode, trial.name, trial.description, trial.hold_steps, trial.motion)} | {trial_id}")
        print(_c(f"\n--- {mode} | episode {episode_idx} | configuration '{trial.name}': {trial.description} ---", "96"))
        print("  Move the arm into this configuration by teleop and leave it still. The env's manual reset below "
              "moves nothing: type 'yes' at its prompt when the arm is in place.")
        env.reset()
        start_tip = self._tip_in_jig()
        print(f"  tip in the jig frame: xyz {np.round(start_tip[:3] * 1000, 1).tolist()} mm, "
              f"rpy {np.round(np.degrees(start_tip[3:]), 1).tolist()} deg")
        start_dev, ref_mode = None, None
        ref = self.reference_start(trial.name)
        if ref is not None and np.all(np.isfinite(start_tip[:3])):
            ref_mode, ref_tip = ref
            start_dev = float(np.linalg.norm(start_tip[:3] - ref_tip[:3]))
            msg = f"{start_dev * 1000:.1f} mm from the '{trial.name}' start of mode '{ref_mode}'"
            if start_dev > args.start_tol:
                print(_c(f"  [warn] {msg} (tolerance {args.start_tol * 1000:.1f} mm): the configuration differs "
                         f"from the earlier mode.", "93"))
            else:
                print(f"  {msg}: ok")
        print(f"  keyboard_labeling must be ON: HOLD key 1 (hole A) / 2 (hole B) while that hole is inserted "
              f"(now: A={trial.holes[0]}, B={trial.holes[1]}), also while the random movement runs.")
        input("  press Enter to start the log and the trial (Ctrl+C aborts): ")
        rec = {k: [] for k in self.STEP_FIELDS}
        safety: list[str] = []
        n_actions = len(trial.actions)
        closing_note = f"END {description}: aborted before the end"     # replaced below when the trial finishes
        self.robot_logger.start(description)
        try:
            for step in range(n_actions + args.end_hold_steps):
                hold_phase = step < trial.hold_steps or step >= n_actions
                action = trial.actions[step] if step < n_actions else np.zeros(4, np.float32)
                _, _, _, truncated, step_info = env.step(action)
                status = base._status
                f_max, t_max = cgr.force_torque_peaks(status, self.arm)
                rec["step"].append(step)
                rec["robot_ts"].append(status.get("timestamp", 0))
                rec["wall_time"].append(time.time())
                rec["hold_phase"].append(hold_phase)
                rec["action"].append(action)
                rec["tip_chassis"].append(np.asarray(base.current_ee_pose(), float))
                rec["tip_in_jig"].append(self._tip_in_jig())
                rec["force_max_n"].append(f_max)
                rec["torque_max_nm"].append(t_max)
                if step_info.get("safety_reason"):
                    safety.append(str(step_info["safety_reason"]))
                if truncated:
                    break
            closing_note = (f"END {description}: finished {len(rec['step'])} steps, random seed {trial.seed}, "
                            f"peak F {np.nanmax(rec['force_max_n']):.1f} N, safety {sorted(set(safety)) or '-'}")
        finally:
            self.robot_logger.stop(closing_note)    # the logger stores this as the closing comment; also on Ctrl+C / error
        d = DATA_ROOT / mode / "runs" / self.tag
        np.savez_compressed(d / f"episode_{episode_idx:03d}.npz", **{k: np.asarray(v) for k, v in rec.items()})
        self.record_kind(mode, episode_idx, trial.name)
        return {"episode": episode_idx, "source": trial.name, "kind": "config", "description": trial.description,
                "holes_at_start": list(trial.holes), "seed": trial.seed, "hold_steps": trial.hold_steps,
                "random_steps": n_actions - trial.hold_steps, "num_steps": len(rec["step"]),
                "start_tip_in_jig": [float(v) for v in start_tip], "start_dev_from_reference_m": start_dev,
                "reference_mode": ref_mode, "peak_force_n": float(np.nanmax(rec["force_max_n"])),
                "safety_reasons": sorted(set(safety)), "log_description": description, "gain_note": gain_note(mode),
                "trial_note": trial_note(mode, trial.name, trial.description, trial.hold_steps, trial.motion),
                "movement": {"xy_noise": self.args.xy_noise, "z_speed_m_s": self.args.z_speed,
                             "yaw_noise": self.args.yaw_noise}}

    @staticmethod
    def done_modes(order: list[str]) -> list[str]:
        """Modes with at least one finished trial: this run's, plus those already in episode_kinds.json."""
        return sorted(set(order) | {m for m in GAIN_MODES if (DATA_ROOT / m / "episode_kinds.json").exists()})

    def run(self, order: list[str], trials: list[Trial], gain_paths: list[Path]) -> None:
        self.ensure_horizon(trials)
        print(f"\n{'=' * 76}\n  Do NOT start logging yourself (auto mode): this script starts / stops ONE log per "
              f"trial.\n  Keep the visualizer focused for the labeling keys. Keep the e-stop in reach.\n{'=' * 76}")
        if self.args.reset_base_first:
            self.base.reset_base_to_start()
        for mode in order:
            m = self.manifest(mode)
            m["gains"] = confirm_gain_mode(mode, gain_paths, self.arm)
            self.save_manifest(mode)
            for trial in trials:
                summary = self.run_trial(mode, trial)
                m["episodes"].append(summary)
                self.save_manifest(mode)   # after EVERY episode: Ctrl+C keeps what is done
                dev = summary["start_dev_from_reference_m"]
                ok(f"{mode} episode {summary['episode']}: {trial.name}  peak F={summary['peak_force_n']:.1f} N  "
                   f"start vs {summary['reference_mode'] or 'no earlier mode'}: "
                   f"{'-' if dev is None else format(dev * 1000, '.1f') + ' mm'}  safety={summary['safety_reasons'] or '-'}")
        left = [m for m in GAIN_MODES if m not in self.done_modes(order)]
        ok(f"done: {', '.join(order)}. Modes still to run: {', '.join(left) or 'none'} (set their gains first). "
           f"Then rip the logs of each mode folder under {DATA_ROOT}, check the holes, run score_gain_models.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cgr.add_robot_args(ap)
    ap.set_defaults(robot=ROBOT)    # robots.yaml's default_robot is another robot
    ap.add_argument("--mode", choices=list(GAIN_MODES), default=None,
                    help="the ONE gain mode to run now (run the script again for the next mode). Required, except "
                         "with --dry_run, which then shows all modes")
    ap.add_argument("--configs", default=",".join(CONFIGS),
                    help=f"comma list of the starting configurations to run, in this order (default all: "
                         f"{','.join(CONFIGS)})")
    ap.add_argument("--hold_steps", type=int, default=20, help="steps of ZERO command in the configuration first")
    ap.add_argument("--random_steps", type=int, default=50,
                    help="steps of movement after the hold (xy noise + constant z, see --xy_noise / --z_speed)")
    ap.add_argument("--z_speed", type=float, default=-0.01,
                    help="constant z velocity of the movement phase, m/s in the chassis frame (negative = down)")
    ap.add_argument("--xy_noise", type=float, default=1.0,
                    help="amplitude of the uniform x / y noise as a fraction of the env's max action (1 = full range)")
    ap.add_argument("--yaw_noise", type=float, default=0.0, help="amplitude of uniform yaw noise (0 = no yaw)")
    ap.add_argument("--end_hold_steps", type=int, default=0, help="extra zero-command steps at the very end")
    ap.add_argument("--seed", type=int, default=1,
                    help="seed of the first configuration's random sequence (+ the configuration's index)")
    ap.add_argument("--start_tol", type=float, default=0.005,
                    help="warn when a configuration's start tip position (jig frame) is farther than this (m) from "
                         "the same configuration in an earlier mode")
    ap.add_argument("--tag", default=None, help="run id (default: replay_<timestamp>)")
    ap.add_argument("--gain_json", nargs="*", default=[str(f) for f in DEFAULT_GAIN_FILES],
                    help="gain JSON file(s) to show and check (default: common/zzk_api_server.json, the file the ZZK API reads)")
    ap.add_argument("--reset_base_first", action="store_true")
    ap.add_argument("--log_mode", choices=["auto", "manual", "off"], default="auto")
    ap.add_argument("--log_settle_seconds", type=float, default=1.0)
    ap.add_argument("--log_tail_seconds", type=float, default=1.0)
    ap.add_argument("--visualize_reward", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--dry_run", action="store_true", help="print the plan, no robot")
    args = ap.parse_args()
    args.task = TASK    # cgr.load_env / resolve_robot_params read it

    if args.mode is None and not args.dry_run:
        raise SystemExit(f"--mode is required (one of {list(GAIN_MODES)}): run the script once per mode")
    names = [n for n in args.configs.split(",") if n]
    bad = [n for n in names if n not in CONFIGS]
    if bad or not names:
        raise SystemExit(f"--configs: unknown {bad or 'empty list'}; known: {list(CONFIGS)}")
    if args.hold_steps < 0 or args.random_steps < 1:
        raise SystemExit("--hold_steps must be >= 0 and --random_steps >= 1")
    order = [args.mode] if args.mode else list(GAIN_MODES)
    check_zeta(order)

    mod = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{TASK}_env")
    if not (0.0 <= args.xy_noise <= 1.0 and 0.0 <= args.yaw_noise <= 1.0) or abs(args.z_speed) > mod.MAX_SPEED:
        raise SystemExit(f"--xy_noise / --yaw_noise must be in [0, 1] and |--z_speed| <= {mod.MAX_SPEED} m/s")
    trials = make_trials(names, args.seed, args.hold_steps, args.random_steps, mod.MAX_SPEED, args.z_speed,
                         args.xy_noise, args.yaw_noise)
    tag = args.tag or f"replay_{datetime.now():%Y%m%d_%H%M%S}"
    info(f"task '{TASK}', modes in order {order} -> {DATA_ROOT}/<mode>/")
    print(f"  every mode: {len(trials)} configurations x ({args.hold_steps} hold + {args.random_steps} movement"
          f"{f' + {args.end_hold_steps} end-hold' if args.end_hold_steps else ''}) steps; movement = uniform x / y noise "
          f"+-{1000 * args.xy_noise * mod.MAX_SPEED:.0f} mm/s, constant z {1000 * args.z_speed:g} mm/s "
          f"(normalized {args.z_speed / mod.MAX_SPEED:.2f}), "
          f"{'yaw noise +-%.3f rad/s' % (args.yaw_noise * mod.MAX_ANGULAR_SPEED) if args.yaw_noise > 0 else 'no yaw'}")
    for t in trials:
        mv = t.actions[t.hold_steps:]
        print(f"      {t.name:6s} {t.description}   seed {t.seed}, {len(t.actions)} steps; movement x,y max|a| "
              f"{np.abs(mv[:, :2]).max():.2f}, z = {mv[0, 2]:.2f}")
    n_steps = sum(len(t.actions) + args.end_hold_steps for t in trials) * len(order)
    print(f"  episodes: {len(trials) * len(order)}  (~{n_steps / 5 / 60:.1f} min of robot motion at 5 Hz, plus "
          f"your teleop into each configuration)")
    if args.dry_run:
        return 0

    check_robot(args)
    env, arm = cgr.load_env(args)
    env = cgr.NoTerminationWrapper(env)
    replayer = Replayer(args, env, arm, tag, mod)
    try:
        replayer.run(order, trials, [Path(p).expanduser() for p in args.gain_json])
        return 0
    except KeyboardInterrupt:
        fail("interrupted -- the manifests keep the completed episodes")
        return 130
    except Exception as e:   # noqa: BLE001
        fail(str(e))
        traceback.print_exc()
        return 1
    finally:
        for mode in replayer.manifests:
            replayer.save_manifest(mode)
        env.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)   # KeyboardInterrupt, so the manifests are saved
    sys.exit(main())
