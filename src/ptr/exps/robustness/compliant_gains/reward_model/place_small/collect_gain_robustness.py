#!/usr/bin/env python3
"""
COLLECT step of the reward-model robustness experiment under compliant-controller
gains (impedance level + damping) -- place_small.

Question. Does the trained StatefulGRU success classifier
(rewards/place/place_success_classifier_state.py) keep working when the admittance
controller's gains change what the arm DOES in contact (force/twist signals it reads)?

How the comparison is made fair. The policy is NOT used. Every config runs the SAME
scripted approach (default ``--approach bangbang``: the pipeline's constant-speed per-axis attractor,
-sign(error) toward the jig frame, which chatters at the target; ``straight`` is a continuous
straight line that stops. Either way the commanded twist is a function of the tip pose only). EVERY trial has the same length: --run_steps steps
(default 100 = 20 s) of that command, then a --hold_seconds hold (default 2 s = 10 steps) with zero command. Nothing
ends a trial early: not reaching the target (inside --stop_radius the command is simply zero), and not the live
classifier considering the task a success. The robot, the classifier and the logging run throughout. Only
the controller gains differ between configs, so any change in the classifier's
inputs/outputs comes from the gains, not from different policy behaviour.

What this script does NOT record. Ground-truth labels and the classifier's training-format
inputs come from the mmt_zebase logger (visualizer Logger window: tick "keyboard_labeling",
HOLD SPACE while the part is seated), ripped with the existing pipeline
(src/ptr/utils/assembly_reward_demo_preprocessing.sh stages 1-3). EACH TRIAL IS ONE ROBOT LOG:
with ``--log_mode auto`` (default) this script starts the log right before the first step and
stops it right after the last one, through the ZZK logging command (the same logger the
visualizer's Logger window controls), with a description naming run/episode/config/trial
type. ``--log_mode manual`` asks you to start/stop it in the visualizer instead. This script
also writes a MANIFEST that says which robot-clock time window of the log is which
(config, trial type, episode, log description); score_gain_robustness.py joins the ripped
steps to it.
It also saves a per-step Python-side record (force, pose-in-jig-frame, safety reasons, ...) for the
force/contact analysis. The env's live success classifier keeps running and is shown in the reward viewer
(``--no-visualize_reward`` to turn the display off). ITS PREDICTION IS SAVED PER LOG: <task>/<setup>/online_pre/
<log name>.npz (named like the robot log, e.g. log_2026-10-06-16-27-56.npz; step, robot_ts, p_online,
classifier_trip). Run this on the robot PC so the log name can be found in --robot_log_dir; the rip script then
rsyncs these files to your PC. The labels are yours: the SPACE holds (in the robot log) and the y/n answer.

Gains. The robot has no gain field in its API: the operator edits the admittance gains
(wrench / pose / velocity gain matrices, per-arm) in the mmt_zebase config and restarts
the module, then confirms here. ``--gain_json`` (repeatable) lets this script re-read
those JSON files and verify the diagonal entries match the config before each block.
It verifies THE FILES YOU POINT IT AT, not the live robot. The experiment uses no teleop,
so mmt_zebase config/<robot>/zzk_api_server.json is the only file that matters: the server
reads its wrench gain, passivity (tank) and notch settings from it
(zzk_api_server_utils.cc::ApplyComplianceParameters). Point --gain_json at the copy that
the robot you run on actually uses (config/common/ vs a per-robot variant).

Trial plan: blocks are N, then the other configs in random order, then N again (a drift
check: if the two N blocks differ, the F/T bias or hardware moved). ALL trials of one gain
config run back to back (one block), then you switch gains for the next block. Trials differ
in their INITIAL STATE, and the initial states are FIXED, NOT RANDOM: ``--init_states`` is an
explicit list (default: a deterministic pattern around the nominal reset, spacing
``--init_step_x`` / ``--init_step_y`` / ``--init_yaw_deg``), trial i uses entry i, and EVERY block replays the same list, so the blocks
differ only in the gains. Each state is passed as env.reset(options={"target_bias": ...}); the
env's own random bias is never sampled. After each reset the measured start pose is compared
with the first block's start pose for the same trial (``--init_tol``) and a warning is printed
if the reset landed somewhere else. Each block runs ``--trials`` episodes, the LAST
``--jam_trials`` of which target an offset point so the tip lands
on the jig edge (contact WITHOUT seating: the hard negative for a force-based
classifier). The ``seat`` trials aim at the jig-frame origin, the recorded successful-insertion pose
(place_small_config RESET_DEFAULT.demonstrated_chassis_t_eef_target). The ``jam`` trials aim at
``--jam_offset`` (default 0.01,0,0) in the jig frame.

Output folder: reward_model/<task>/<setup>/runs/<run_id>/ (manifest.json + one episode_NNN.npz per
episode; score_gain_robustness.py adds score/ there). <task> is --task; <setup> is derived from the
configs run (nominal, soft, stiff: the folder has the config's name) or given with --setup (required for a run that mixes
configs); <run_id> is --tag. The robot logs and ripped npz of the same task/setup live next to it in
logs/ and merged/ (see rip_gain_robustness_logs.sh). A run folder is never overwritten. The manifest is only a
record of what was run (settings, initial states, your y/n answers): the rip and score steps do NOT need it,
they work from the robot logs alone.

Usage:
    uv run python src/ptr/exps/robustness/compliant_gains/reward_model/collect_gain_robustness.py \\
        --robot tzkm0004 --trials 5 --jam_trials 2 --speed 0.01 \\
        --gain_json ~/Documents/mmt_zebase/mmt/zebase/config/common/zzk_api_server.json
"""
import argparse
import importlib
import json
import random
import signal
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[6]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.tests._common import _c, fail, info, ok

_REWARD_MODEL_DIR = Path(__file__).resolve().parent


def planned_config_names(only: list[str] | None) -> list[str]:
    """The distinct gain-config names a run will use (all of them unless ``--only`` narrows it)."""
    names = [NOMINAL.name] + [c.name for c in TEST_CONFIGS]
    if only:
        names = [n for n in names if n in only]
        if not names:
            raise SystemExit(f"--only {only} matches no config ({NOMINAL.name}, {', '.join(c.name for c in TEST_CONFIGS)})")
    return names


def derive_setup(setup_arg: str | None, config_names: list[str]) -> str:
    """Name of the gain-setup folder. Same rule as place_small/.../rip_gain_robustness_logs.sh: ``--setup`` if
    given; else a run with ONE gain config uses it (nominal -> 'nominal', soft -> 'soft', stiff -> 'stiff'); a run
    that mixes several configs needs ``--setup``."""
    if setup_arg:
        return setup_arg
    if len(config_names) == 1:
        return config_names[0]
    raise SystemExit(f"this run mixes several gain configs ({', '.join(config_names)}): pass --setup NAME "
                     f"(the folder reward_model/<task>/<setup>/ its data goes to)")


# ======================================================================================
# Gain configs
# ======================================================================================
@dataclass(frozen=True)
class NominalGains:
    """The gains the policy/classifier were developed under, per arm. Defaults are the values
    in mmt_zebase config/common/zzk_api_server.json: wrench 0.05 m/s^2/N linear, 2.0
    rad/s^2/(N*m) rotational, pose 16, velocity 16. Per-robot variants (e.g.
    tzkmc/common/zzk_api_server.json) can differ -- override on the command line if the
    robot's live values do."""
    wrench_lin: float = 0.05
    wrench_rot: float = 2.0
    pose: float = 16.0
    velocity: float = 16.0 


@dataclass(frozen=True)
class GainConfig:
    """One test config = scale factors on the nominal gains.

    The controller is a mass-spring-damper in the pose error e (see
    mmt_behavior/.../behavior_action_control_utils.cc:342-380):
        e'' + G_v e' + G_p e = G_w F      ->  M = 1/G_w, K = G_p/G_w, D = G_v/G_w
    In THIS experiment the wrench gain is never changed (``wrench_scale`` must stay 1) and the plan sweeps
    the POSE gain only (``pose_scale``: K = G_p/G_w scales with it, and w_n = sqrt(G_p), zeta = G_v/(2 sqrt(G_p))
    move), with the velocity gain held at nominal. Every config must stay over- or critically damped
    (zeta >= 1; with G_v = 16 that holds for G_p <= 64, i.e. pose_scale <= 4): check_gain_plan() enforces it.
    ``velocity_scale`` is kept only so a config can raise G_v if a stiffer pose gain is ever needed."""
    name: str
    wrench_scale: float = 1.0
    velocity_scale: float = 1.0
    pose_scale: float = 1.0

    def gains(self, nominal: NominalGains) -> dict:
        return {
            "wrench_lin": nominal.wrench_lin * self.wrench_scale,
            "wrench_rot": nominal.wrench_rot * self.wrench_scale,
            "pose": nominal.pose * self.pose_scale,
            "velocity": nominal.velocity * self.velocity_scale,
        }

    def impedance(self, nominal: NominalGains) -> dict:
        """Derived physical quantities for the linear axes (what the report should list)."""
        g = self.gains(nominal)
        gw, gp, gv = g["wrench_lin"], g["pose"], g["velocity"]
        return {
            "M_kg": 1.0 / gw, "K_N_per_m": gp / gw, "D_Ns_per_m": gv / gw,
            "omega_n_rad_s": gp ** 0.5, "zeta_free": gv / (2.0 * gp ** 0.5),
            "creep_tau_s": gv / gp,    # slow-pole time constant when overdamped (~ D/K)
        }


# Order matters only for the nominal-first/last blocks; the rest are shuffled per run.
NOMINAL = GainConfig("nominal")
TEST_CONFIGS = (                              # pose gain: soft / stiff; wrench gain and velocity gain fixed at nominal
    GainConfig("soft", pose_scale=0.5),       # 0.5x pose gain: G_p 8,  K 160 N/m, zeta 2.83 (over-damped)
    GainConfig("stiff", pose_scale=1.5),      # 1.5x pose gain: G_p 24, K 480 N/m, zeta 1.63 (over-damped); not 2x, to keep the contact force small
)


def check_gain_plan(config_names: list[str], nominal: "NominalGains") -> None:
    """Refuse a plan that changes the wrench gain or is under-damped (zeta < 1) in free space."""
    for cfg in (NOMINAL,) + TEST_CONFIGS:
        if cfg.name not in config_names:
            continue
        if cfg.wrench_scale != 1.0:
            raise SystemExit(f"config {cfg.name}: the wrench gain is held fixed in this experiment (wrench_scale != 1)")
        zeta = cfg.impedance(nominal)["zeta_free"]
        if zeta < 1.0 - 1e-9:
            raise SystemExit(f"config {cfg.name} is UNDER-damped (zeta = {zeta:.2f} < 1) with the nominal gains "
                             f"{nominal}: oscillation expected. Keep G_v >= 2*sqrt(G_p).")


# ======================================================================================
# Gain verification (files only; not the live robot)
# ======================================================================================
class GainChecker:
    """Re-reads the admittance gain JSONs and checks the diagonal entries of the grasp
    arm's wrench/pose/velocity gain matrices against a GainConfig."""

    def __init__(self, json_paths: list[str], arm: str):
        self.paths = [Path(p).expanduser() for p in json_paths]
        self.part_name = f"{arm}_arm"

    @staticmethod
    def _find_parts(node, part_name, out):
        """Collect every dict {"part_name": part_name, "hybrid_cartesian_controller_parameters": ...}."""
        if isinstance(node, dict):
            if (node.get("part_name") == part_name
                    and "hybrid_cartesian_controller_parameters" in node):
                out.append(node["hybrid_cartesian_controller_parameters"])
            for v in node.values():
                GainChecker._find_parts(v, part_name, out)
        elif isinstance(node, list):
            for v in node:
                GainChecker._find_parts(v, part_name, out)

    def read(self, path: Path) -> dict | None:
        """The grasp arm's diagonal gains in ``path``: {wrench_lin, wrench_rot, pose, velocity}
        (lin = mean of diag[0:3], rot = mean of diag[3:6]), or None if not found."""
        data = json.loads(path.read_text())
        found: list = []
        self._find_parts(data, self.part_name, found)
        if not found and isinstance(data, dict) and "hybrid_cartesian_controller_parameters" in data:
            # zzk_api_server.json layout: ONE top-level block shared by both arms.
            found.append(data["hybrid_cartesian_controller_parameters"])
        if not found:
            return None
        params = found[0]
        try:
            diag = {k: np.diag(np.array(params[f"{k}_gain_matrix"]["data"], float))
                    for k in ("wrench", "pose", "velocity")}
        except KeyError:
            return None
        return {"wrench_lin": float(diag["wrench"][:3].mean()), "wrench_rot": float(diag["wrench"][3:].mean()),
                "pose": float(diag["pose"].mean()), "velocity": float(diag["velocity"].mean())}

    def mismatches(self, expected: dict) -> list[str]:
        problems = []
        for path in self.paths:
            try:
                live = self.read(path)
            except Exception as e:   # noqa: BLE001 -- a bad file must not crash the run
                problems.append(f"{path}: unreadable ({e})")
                continue
            if live is None:
                problems.append(f"{path}: no gain matrices for part '{self.part_name}'")
                continue
            for key, want in expected.items():
                if abs(live[key] - want) > 1e-6 * max(1.0, abs(want)):
                    problems.append(f"{path.name}: {key} = {live[key]:.6g}, expected {want:.6g}")
        return problems

    def snapshot(self) -> dict:
        out = {}
        for path in self.paths:
            try:
                out[str(path)] = self.read(path)
            except Exception:   # noqa: BLE001
                out[str(path)] = None
        return out


def confirm_gains(cfg: GainConfig, nominal: NominalGains, checker: GainChecker | None) -> dict:
    """Print what to set, wait until the files match (when checked) and the operator confirms.
    Returns the gain snapshot to store in the manifest."""
    want = cfg.gains(nominal)
    imp = cfg.impedance(nominal)
    bar = "=" * 76
    print(f"\n{bar}\n  SET GAINS for config '{cfg.name}' "
          f"(wrench x{cfg.wrench_scale}, velocity x{cfg.velocity_scale}, pose x{cfg.pose_scale})\n"
          f"    wrench gain : lin {want['wrench_lin']:.4g}   rot {want['wrench_rot']:.4g}\n"
          f"    pose gain   : {want['pose']:.4g}\n"
          f"    velocity    : {want['velocity']:.4g}\n"
          f"  => M={imp['M_kg']:.3g} kg  K={imp['K_N_per_m']:.4g} N/m  D={imp['D_Ns_per_m']:.4g} N*s/m  "
          f"w_n={imp['omega_n_rad_s']:.3g} rad/s  zeta={imp['zeta_free']:.3g}  creep tau={imp['creep_tau_s']:.3g} s\n"
          f"  Edit the config, restart the module that owns the velocity send_command path.\n{bar}",
          flush=True)
    while True:
        if checker is not None:
            problems = checker.mismatches(want)
            if problems:
                print(_c("  gain files do NOT match this config:", "91"))
                for p in problems:
                    print(f"    {p}")
                ans = input("  fix the files and press Enter to re-check "
                            "(type 'skip' to continue anyway): ").strip().lower()
                if ans != "skip":
                    continue
            else:
                ok("gain files match this config")
        if input("  gains applied and module restarted? type 'yes': ").strip().lower() == "yes":
            break
    return {"expected": want, "files": checker.snapshot() if checker is not None else {}}


# ======================================================================================
# Scripted approach
# ======================================================================================
class StraightLineApproach:
    """Scripted approach toward the jig (EEF-target) frame. ``mode="bangbang"`` (default) is the
    pipeline's own bang_bang_attractor_action (-sign(error) at a fixed speed per axis incl. yaw, no stop,
    chatters at the target) with an adjustable aim point; ``mode="straight"`` is the old version below.

    straight mode: constant-speed straight-line command toward the jig frame.

    v_jig = -speed * (p - offset) / |p - offset|, where p is the gripper-tip position in the
    jig frame; rotated into the chassis frame with the SAME live rotation
    bang_bang_attractor_action uses, then normalized by MAX_SPEED into the env's 4D action
    ([vx, vy, vz, yaw_rate]). Zero inside ``stop_radius``. Unlike the bang-bang attractor
    this is continuous in the state (no per-axis sign chatter) and the total speed is fixed.
    Yaw is held (yaw_gain=0) unless ``yaw_gain`` > 0 (rad/s per rad, capped at ``yaw_speed``).
    """

    def __init__(self, env, speed: float, stop_radius: float, yaw_gain: float = 0.0,
                 yaw_speed: float = 0.016, mode: str = "bangbang"):
        from scipy.spatial.transform import Rotation   # local: only needed here
        self._rotation_cls = Rotation
        mod = importlib.import_module("src.ptr.envs.mmt_online_rl_place_small_env")
        self._eef_target_T_chassis = mod._eef_target_T_chassis
        self.max_speed, self.max_ang_speed = mod.MAX_SPEED, mod.MAX_ANGULAR_SPEED
        if speed > self.max_speed:
            raise SystemExit(f"--speed {speed} exceeds the env's MAX_SPEED {self.max_speed} m/s")
        self.env, self.speed, self.stop_radius = env, speed, stop_radius
        self.yaw_gain, self.yaw_speed = yaw_gain, yaw_speed
        self.mode = mode
        self.offset = np.zeros(3)
        res = mod.place_config.RESIDUAL_DEFAULT    # same per-axis speeds as bang_bang_attractor_action
        self.bb_speeds = np.array([res.xy_speed, res.xy_speed, res.z_speed])
        self.bb_yaw_speed = res.yaw_speed

    def set_target_offset(self, offset_jig_xyz) -> None:
        self.offset = np.asarray(offset_jig_xyz, float)

    def tip_in_jig_frame(self) -> np.ndarray | None:
        return self.env.current_ee_pose_eef_target_frame()   # None if calibration invalid

    def distance(self) -> float | None:
        pose = self.tip_in_jig_frame()
        return None if pose is None else float(np.linalg.norm(np.asarray(pose[:3]) - self.offset))

    def action(self) -> np.ndarray | None:
        """Normalized 4D action, or None when the jig frame is unavailable."""
        pose = self.tip_in_jig_frame()
        eef_T_chassis = self._eef_target_T_chassis(self.env._status)
        if pose is None or eef_T_chassis is None:
            return None
        err = np.asarray(pose[:3], float) - self.offset
        dist = float(np.linalg.norm(err))
        if self.mode == "bangbang":
            # constant speed per axis toward the aim point, sign chatter at the target, never stops
            v_jig = -np.sign(err) * self.bb_speeds
            yaw_rate = -float(np.sign(pose[5])) * self.bb_yaw_speed
        else:
            v_jig = np.zeros(3) if dist < self.stop_radius else -self.speed * err / dist
            yaw_rate = -float(np.clip(self.yaw_gain * pose[5], -self.yaw_speed, self.yaw_speed))
        rot = self._rotation_cls.from_euler("xyz", eef_T_chassis[3:6]).inv()
        v_chassis = rot.apply(v_jig)
        w_chassis = rot.apply([0.0, 0.0, yaw_rate])
        action = np.array([v_chassis[0] / self.max_speed, v_chassis[1] / self.max_speed,
                           v_chassis[2] / self.max_speed, w_chassis[2] / self.max_ang_speed],
                          np.float32)
        return np.clip(action, -1.0, 1.0)


# ======================================================================================
# Env helpers
# ======================================================================================
class NoTerminationWrapper(gym.Wrapper):
    """Never lets the classifier end an episode (same idea as
    training/mmt_online_rl_reward_labeling.py::NoClassifierTerminationWrapper, re-declared
    here so this script needs no absl flags): a false positive must not cut the data off."""

    def step(self, action):
        obs, reward, terminated, truncated, info_ = self.env.step(action)
        if terminated:
            info_["classifier_terminated"] = True      # the live classifier's sustained-success decision
        return obs, reward, False, truncated, info_


def load_env(args):
    """Build the task env the same way tests/_common.py::build_env does, but resolving the
    class name per word ('place_small' -> PlaceSmallEnv), which load_task() does not."""
    p = resolve_robot_params(args)
    info(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={p['arm']}")
    module = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{args.task}_env")
    cls = getattr(module, "".join(w.capitalize() for w in args.task.split("_")) + "Env")
    env = cls(arm=p["arm"], fake_env=False, zzk_api_client_path=p["zzk_api_client_path"],
              robot_hostname=p["robot_hostname"], robot_port=p["robot_port"],
              enable_compliance=True, render_reward=args.visualize_reward)
    return env, p["arm"]


def force_torque_peaks(status: dict, arm: str) -> tuple[float, float]:
    """Max |F| (N) and |T| (N*m) norms over the 200 Hz wrench buffer of the last step
    (sensor frame; norms are frame-invariant)."""
    buf = status.get(f"{arm}_arm_wrench_buffer")
    if buf is None or np.asarray(buf).size == 0:
        return float("nan"), float("nan")
    b = np.asarray(buf, float).reshape(-1, 6)
    return float(np.linalg.norm(b[:, :3], axis=1).max()), float(np.linalg.norm(b[:, 3:], axis=1).max())


def default_init_states(n: int, step_x: float, step_y: float, yaw_deg: float, z: float = 0.0) -> list[tuple]:
    """Deterministic initial states (target biases [x, y, z, roll, pitch, yaw]; chassis-frame xyz offsets in m,
    yaw in rad) for ``n`` trials, in this order: the nominal reset; +x and -x (``step_x`` m); +yaw and -yaw
    (``yaw_deg`` degrees); +y and -y (``step_y`` m); then the four x/y diagonals. The last two of the default 7
    are the y offsets because the LAST ``--jam_trials`` trials are the jam ones. No randomness. Every state also carries the same chassis-frame
    z offset ``z`` (positive = above the target)."""
    yaw = np.radians(yaw_deg)
    pattern = [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0),
               (1, 1, 0), (-1, -1, 0), (1, -1, 0), (-1, 1, 0)]
    if n > len(pattern):
        raise SystemExit(f"--trials {n} exceeds the {len(pattern)} built-in initial states; "
                         f"pass --init_states with {n} entries")
    return [(dx * step_x, dy * step_y, z, 0.0, 0.0, float(dyaw * yaw)) for dx, dy, dyaw in pattern[:n]]


def find_logset_stem(description: str, log_dir: Path, timeout_s: float = 10.0) -> str | None:
    """Name of the robot log made for ``description``, e.g. 'log_2026-10-06-16-27-56': the logset file
    <log_dir>/<name>.mmt.logset whose FIRST LINE is '# <description>' (that is how the logger records the
    description we passed to the logging command). Waits up to ``timeout_s`` for the file to appear after the
    log is stopped. None if not found (e.g. this script does not run on the robot PC)."""
    deadline = time.time() + timeout_s
    suffix = ".mmt.logset"
    while True:
        files = sorted(log_dir.glob("log_*.logset"), key=lambda f: f.stat().st_mtime, reverse=True)
        for f in files[:30]:
            try:
                first = f.read_text().splitlines()[0].strip()
            except (OSError, IndexError):
                continue
            if first == f"# {description}":
                return f.name[:-len(suffix)] if f.name.endswith(suffix) else f.stem
        if time.time() >= deadline:
            return None
        time.sleep(0.5)


class RobotLogger:
    """One robot-side log per trial.

    'auto'   : start/stop through the ZZK logging command (zzk_api_server forwards it to the
               same kLoggerCommand channel the visualizer's Logger window publishes on).
    'manual' : ask the operator to START/STOP the log in the visualizer's Logger window.
    'off'    : do nothing (no robot log; the score step cannot run without one).
    ``settle_s`` after start lets the log begin before the arm moves; ``tail_s`` before stop
    lets the last behavior-status / image frames land in the log.
    """

    def __init__(self, mode: str, client, settle_s: float, tail_s: float):
        self.mode, self.client = mode, client
        self.settle_s, self.tail_s = settle_s, tail_s
        self.active = False

    def start(self, description: str) -> None:
        if self.mode == "auto":
            self.client.send_logging_command(True, description)
            time.sleep(self.settle_s)
        elif self.mode == "manual":
            input(f"  START the robot log now in the Logger window (name/description: {description}), "
                  f"then press Enter: ")
        self.active = self.mode != "off"

    def stop(self, description: str) -> None:
        if not self.active:
            return
        if self.mode == "auto":
            time.sleep(self.tail_s)
            self.client.send_logging_command(False, description)
        elif self.mode == "manual":
            input("  STOP the robot log now in the Logger window, then press Enter: ")
        self.active = False


# ======================================================================================
# Collection
# ======================================================================================
@dataclass
class Trial:
    block: int
    config: GainConfig
    trial_type: str            # "seat" | "jam"
    index_in_block: int
    init_bias: tuple = (0.0,) * 6   # env.reset target_bias: x, y, z, roll, pitch, yaw


class Collector:
    """Runs the block plan, one scripted episode per trial, and writes the manifest."""

    STEP_FIELDS = ("step", "robot_ts", "wall_time", "at_target", "on_hold", "action", "tip_in_jig", "dist",
                   "force_max_n", "torque_max_nm",
                   "expert_control", "state_range_triggered")

    def __init__(self, args, env, arm, approach: StraightLineApproach, checker, nominal,
                 run_dir: Path, setup: str):
        self.args, self.env, self.arm, self.approach = args, env, arm, approach
        self.checker, self.nominal = checker, nominal
        self.base = env.unwrapped
        self.hz = self.base.cfg.control_hz
        self.run_dir = run_dir                     # <reward_model>/<task>/<setup>/runs/<run_id>
        self.run_id = run_dir.name
        self.run_dir.mkdir(parents=True, exist_ok=True)
        # the live classifier's prediction of every log, named like the log: <task>/<setup>/online_pre/<log>.npz
        self.online_dir = run_dir.parent.parent / "online_pre"
        self.online_dir.mkdir(parents=True, exist_ok=True)
        self.manifest = {
            "run_id": self.run_id, "started_wall_time": time.time(), "task": args.task, "setup": setup,
            "arm": arm, "control_hz": self.hz, "nominal_gains": asdict(nominal),
            "approach": {"mode": args.approach, "speed": args.speed, "stop_radius": args.stop_radius,
                         "run_steps": args.run_steps, "hold_seconds": args.hold_seconds,
                         "jam_offset_jig": args.jam_offset},
            "initial_states": {"same_in_every_block": True, "tolerance_m": args.init_tol,
                               "states": [list(s) for _, s in self._templates()]},
            "log_mode": args.log_mode,
            "blocks": [], "episodes": [],
        }
        self._ref_start: dict[int, np.ndarray] = {}   # trial index -> start tip pose of its FIRST run
        self.robot_logger = RobotLogger(args.log_mode, getattr(self.base, "zzk_client", None),
                                        args.log_settle_seconds, args.log_tail_seconds)
        if args.log_mode == "auto" and self.robot_logger.client is None:
            raise SystemExit("--log_mode auto needs env.zzk_client (not found); use --log_mode manual")
        max_steps = args.run_steps + int(round(args.hold_seconds * self.hz)) + 2
        if max_steps > self.base.cfg.max_traj_length:
            # The env's own truncation horizon (100 steps for place_small) is a policy-training setting.
            # This script ends each episode itself (after the run and the hold), so raise the horizon to fit.
            info(f"--run_steps {args.run_steps} + --hold_seconds {args.hold_seconds:g} need {max_steps} steps; raising the env's "
                 f"max_traj_length from {self.base.cfg.max_traj_length} to {max_steps} for this run")
            self.base.cfg.max_traj_length = max_steps

    # -- plan ------------------------------------------------------------------------
    def build_plan(self, only: list[str] | None) -> list[list[Trial]]:
        rng = random.Random(self.args.seed)
        configs = list(TEST_CONFIGS)
        rng.shuffle(configs)
        order = [NOMINAL] + configs + [NOMINAL]
        if only:
            order = [c for c in order if c.name in only]
            if not order:
                raise SystemExit(f"--only {only} matches no config "
                                 f"({[NOMINAL.name] + [c.name for c in TEST_CONFIGS]})")
            if len(set(only)) == 1:
                order = order[:1]   # a single config (e.g. the pilot --only nominal): ONE block, no nominal-at-both-ends
        templates = self._templates()   # the SAME list in every block: only the gains differ
        blocks = []
        for b, cfg in enumerate(order):
            blocks.append([Trial(b, cfg, t, i, bias) for i, (t, bias) in enumerate(templates)])
        return blocks

    def _templates(self) -> list[tuple[str, tuple]]:
        """One block's trials as (trial_type, init_bias), in run order -- fully deterministic.
        The bias is the env's demonstration-move target bias [x, y, z, roll, pitch, yaw] (xyz =
        chassis-frame offset of where the reset lands, m; yaw = tip-local rotation, rad); roll/pitch
        stay 0 (the 4D action space holds tilt). Trial i uses init state i; the last ``--jam_trials``
        trials are the 'jam' ones."""
        states = self.args.init_states
        if states is None:
            states = default_init_states(self.args.trials, self.args.init_step_x, self.args.init_step_y,
                                         self.args.init_yaw_deg, self.args.init_z)
        if len(states) != self.args.trials:
            raise SystemExit(f"--init_states has {len(states)} entries but --trials is {self.args.trials}")
        n_seat = self.args.trials - self.args.jam_trials
        return [("seat" if i < n_seat else "jam", tuple(states[i])) for i in range(self.args.trials)]

    def _run_steps(self, rec, run_steps, hold_steps, safety_reasons, online):
        """The 5 Hz loop of one episode: ``run_steps`` steps of the straight-line command, then ``hold_steps`` steps
        of zero command (the hold); always run_steps + hold_steps steps, no matter what happens (reaching the target
        or the online success decision does not end it; inside --stop_radius the straight-line command is just
        zero). Appends one row per step to ``rec``, the live classifier's prediction to ``online`` and the safety
        reasons seen to ``safety_reasons``. Returns (robot timestamp, wall time) taken just before the first step."""
        args, env, base, approach = self.args, self.env, self.base, self.approach
        t_start_ts = base._status.get("timestamp")
        wall_start = time.time()
        for step in range(run_steps + hold_steps):
            dist = approach.distance()
            on_hold = step >= run_steps
            action = np.zeros(4, np.float32) if on_hold else approach.action()
            if action is None:
                raise RuntimeError("jig frame lost mid-episode")
            _, _, _, truncated, step_info = env.step(action)
            status = base._status
            try:
                p_online = float(base.reward_fn.success_probability(status))   # memoized per timestamp
            except Exception:   # noqa: BLE001 -- the live classifier is optional
                p_online = float("nan")
            online["step"].append(step)
            online["robot_ts"].append(status.get("timestamp", 0))
            online["p_online"].append(p_online)
            online["classifier_trip"].append(bool(step_info.get("classifier_terminated", False)))
            online["on_hold"].append(on_hold)
            f_max, t_max = force_torque_peaks(status, self.arm)
            tip = approach.tip_in_jig_frame()
            rec["step"].append(step)
            rec["robot_ts"].append(status.get("timestamp", 0))
            rec["wall_time"].append(time.time())
            rec["at_target"].append(bool(dist is not None and dist < args.stop_radius))
            rec["on_hold"].append(on_hold)
            rec["action"].append(action)
            rec["tip_in_jig"].append(np.full(6, np.nan) if tip is None else np.asarray(tip, float))
            rec["dist"].append(np.nan if dist is None else dist)
            rec["force_max_n"].append(f_max)
            rec["torque_max_nm"].append(t_max)
            rec["expert_control"].append(bool(step_info.get("expert_control", False)))
            rec["state_range_triggered"].append(bool(step_info.get("state_range_triggered", False)))
            if step_info.get("safety_reason"):
                safety_reasons.append(str(step_info["safety_reason"]))
            if truncated:
                break
        return t_start_ts, wall_start

    def _save_online(self, online: dict, description: str, trial: "Trial") -> Path | None:
        """Save the live classifier's per-step prediction of this trial as <online_dir>/<log name>.npz, named
        like the robot log (found from the log's description). Without a matching log (this script is not on
        the robot PC, or a manual log without the description) it is saved as <description>.npz and a warning
        says so: rename it to the log's name before syncing."""
        if not online["step"]:
            return None
        log_dir = Path(self.args.robot_log_dir).expanduser()
        stem = find_logset_stem(description, log_dir)
        name = stem if stem else description
        path = self.online_dir / f"{name}.npz"
        reward = getattr(self.base.reward_fn, "inner", self.base.reward_fn)
        np.savez_compressed(
            path, step=np.asarray(online["step"], np.int32), robot_ts=np.asarray(online["robot_ts"], np.int64),
            p_online=np.asarray(online["p_online"], np.float64),
            classifier_trip=np.asarray(online["classifier_trip"], bool),
            on_hold=np.asarray(online["on_hold"], bool),
            description=description, logset=stem or "", config=trial.config.name, trial_type=trial.trial_type,
            threshold=float(getattr(reward, "success_prob_threshold", np.nan)),
            window=int(getattr(reward, "success_window", 0)))
        if stem is None:
            print(_c(f"  [warn] no robot log with description '{description}' found in {log_dir}: the online "
                     f"prediction was saved as {path.name}. Rename it to the log's name (log_<date-time>.npz) "
                     f"before syncing, or pass --robot_log_dir.", "93"))
        return path

    # -- one episode ----------------------------------------------------------------
    def run_episode(self, trial: Trial, episode_idx: int) -> dict:
        args, env, base, approach = self.args, self.env, self.base, self.approach
        offset = np.zeros(3)
        if trial.trial_type == "jam":
            offset = np.asarray(args.jam_offset, float)
        approach.set_target_offset(offset)

        # The initial state of this trial: the reset's demonstration-move target bias.
        _, reset_info = env.reset(options={"target_bias": tuple(trial.init_bias)})
        used_bias = reset_info.get("target_bias")
        status = base._status
        if status is None or approach.action() is None:
            raise RuntimeError("no valid mobile-base calibration after reset (jig frame unavailable)")
        start_tip = approach.tip_in_jig_frame()
        # The initial state must be the same for every gain config: compare this trial's measured
        # start position with the first block's start for the same trial index.
        start_dev = None
        if start_tip is not None:
            ref = self._ref_start.setdefault(trial.index_in_block, np.asarray(start_tip[:3], float))
            start_dev = float(np.linalg.norm(np.asarray(start_tip[:3], float) - ref))
            if start_dev > args.init_tol:
                print(_c(f"  [warn] start pose differs by {start_dev * 1000:.1f} mm from the first block's "
                         f"trial {trial.index_in_block} (tolerance {args.init_tol * 1000:.1f} mm): the "
                         f"initial state is NOT the same across gains for this trial.", "93"))
        log_description = (f"{self.run_id}__ep{episode_idx:03d}__{trial.config.name.replace('.', 'p')}"
                           f"__{trial.trial_type}")
        print(_c(f"\n--- episode {episode_idx} | block {trial.block} '{trial.config.name}' | "
                 f"{trial.trial_type} | init bias xyz={np.round(trial.init_bias[:3], 4).tolist()} m "
                 f"yaw={np.degrees(trial.init_bias[5]):.1f} deg | HOLD SPACE only while the part is "
                 f"seated ---", "96"))
        input("  press Enter to start the log and the trial (Ctrl+C aborts): ")

        rec = {k: [] for k in self.STEP_FIELDS}
        run_steps = args.run_steps
        hold_steps = int(round(args.hold_seconds * self.hz))
        safety_reasons: list[str] = []
        online = {k: [] for k in ("step", "robot_ts", "p_online", "classifier_trip", "on_hold")}
        self.robot_logger.start(log_description)       # ONE robot log per trial
        try:
            t_start_ts, wall_start = self._run_steps(
                rec, run_steps, hold_steps, safety_reasons, online)
            t_end_ts = base._status.get("timestamp")
        finally:
            self.robot_logger.stop(log_description)    # also on Ctrl+C / error
        status = base._status
        online_path = self._save_online(online, log_description, trial)

        npz_path = self.run_dir / f"episode_{episode_idx:03d}.npz"
        np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in rec.items()})
        summary = {
            "episode": episode_idx, "block": trial.block, "config": trial.config.name,
            "trial_type": trial.trial_type, "target_offset_jig": offset.tolist(),
            "robot_ts_start": int(t_start_ts) if t_start_ts is not None else None,
            "robot_ts_end": int(t_end_ts) if t_end_ts is not None else None,
            "wall_start": wall_start, "wall_end": time.time(), "num_steps": len(rec["step"]),
            "final_dist": float(rec["dist"][-1]),
            "peak_force_n": float(np.nanmax(rec["force_max_n"])),
            "peak_torque_nm": float(np.nanmax(rec["torque_max_nm"])),
            "safety_reasons": sorted(set(safety_reasons)),
            "state_range_trigger_steps": int(sum(rec["state_range_triggered"])),
            "expert_control_steps": int(sum(rec["expert_control"])),
            "npz": npz_path.name,
            "online_file": online_path.name if online_path is not None else None,
            "online_p_max": float(np.nanmax(online["p_online"])) if len(online["p_online"]) else None,
            "online_trip": bool(any(online["classifier_trip"])),
            "init_bias_requested": [float(v) for v in trial.init_bias],
            "init_bias_used": None if used_bias is None else [float(v) for v in used_bias],
            "start_tip_in_jig": None if start_tip is None else [float(v) for v in start_tip],
            "start_dev_from_first_block_m": start_dev,
            "start_matches_first_block": None if start_dev is None else bool(start_dev <= args.init_tol),
            "log_mode": args.log_mode, "log_description": log_description,
        }
        ans = ""
        while ans not in ("y", "n", "s"):
            ans = input("  was the part SEATED at the end of this episode? [y/n/s=skip]: ").strip().lower()
        summary["operator_seated"] = {"y": True, "n": False, "s": None}[ans]
        return summary

    # -- run -------------------------------------------------------------------------
    def save_manifest(self) -> None:
        (self.run_dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2))

    def run(self, only: list[str] | None) -> None:
        plan = self.build_plan(only)
        n_eps = sum(len(b) for b in plan)
        info(f"{len(plan)} blocks, {n_eps} episodes -> {self.run_dir}")
        self.save_manifest()
        bar = "=" * 76
        log_note = {
            "auto": "    1. Do NOT start logging yourself: this script starts/stops ONE log per trial.\n",
            "manual": "    1. You start/stop ONE log per trial in the Logger window (prompted each trial).\n",
            "off": "    1. --log_mode off: no robot log is made (the score step needs one).\n",
        }[self.args.log_mode]
        print(f"\n{bar}\n  BEFORE THE FIRST EPISODE, in the mmt_zebase visualizer:\n"
              f"{log_note}"
              f"    2. Logger window: tick \"keyboard_labeling\"  (HOLD SPACE = part seated)\n"
              f"  Keep the visualizer window focused while labeling. Keep the e-stop in reach.\n{bar}")
        input("  keyboard_labeling ticked? press Enter: ")
        if self.args.reset_base_first:
            base_fn = getattr(self.base, "reset_base_to_start", None)
            if base_fn is None:
                raise SystemExit("--reset_base_first: env has no reset_base_to_start()")
            base_fn()
        episode_idx = 0
        for block in plan:
            cfg = block[0].config
            gain_info = confirm_gains(cfg, self.nominal, self.checker)
            self.manifest["blocks"].append({
                "block": block[0].block, "config": cfg.name, "wrench_scale": cfg.wrench_scale,
                "velocity_scale": cfg.velocity_scale, "pose_scale": cfg.pose_scale,
                "impedance": cfg.impedance(self.nominal), "gains": gain_info,
                "wall_time": time.time()})
            self.save_manifest()
            for trial in block:
                summary = self.run_episode(trial, episode_idx)
                self.manifest["episodes"].append(summary)
                self.save_manifest()   # after EVERY episode: Ctrl+C keeps what is done
                ok(f"episode {episode_idx}: {trial.config.name}/{trial.trial_type}  "
                   f"final_dist={summary['final_dist'] * 1000:.1f} mm  peak F={summary['peak_force_n']:.1f} N  "
                   f"online P max={summary['online_p_max'] if summary['online_p_max'] is not None else float('nan'):.2f} "
                   f"trip={summary['online_trip']}  "
                   f"safety={summary['safety_reasons'] or '-'}")
                episode_idx += 1
        ok(f"done. manifest -> {self.run_dir / 'manifest.json'}")
        print("  Next: stop the logger, download + rip the log (assembly_reward_demo_preprocessing.sh "
              "stages 1-3), then run score_gain_robustness.py with --manifest and --rip_dir.")


# ======================================================================================
# CLI
# ======================================================================================
def _xyz(text: str) -> list[float]:
    vals = [float(v) for v in text.split(",")]
    if len(vals) != 3:
        raise argparse.ArgumentTypeError("expected x,y,z (jig frame, metres)")
    return vals


def _states(text: str) -> list[tuple]:
    """Parse ';'-separated 'x,y,z[,yaw_deg]' initial states into target biases
    (x, y, z, 0, 0, yaw_rad)."""
    out = []
    for item in text.split(";"):
        vals = [float(v) for v in item.split(",")]
        if len(vals) not in (3, 4):
            raise argparse.ArgumentTypeError(f"initial state '{item}': expected x,y,z[,yaw_deg]")
        yaw = np.radians(vals[3]) if len(vals) == 4 else 0.0
        out.append((vals[0], vals[1], vals[2], 0.0, 0.0, float(yaw)))
    return out


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(parser)
    parser.add_argument("--task", default="place_small")
    parser.add_argument("--tag", default=None, help="run id = output folder name (default: gain_robustness_<timestamp>)")
    parser.add_argument("--setup", default=None,
                        help="gain-setup folder name. Default: the config's name (nominal, soft, stiff) "
                             "when the run has ONE config; REQUIRED when the run mixes several configs. Output goes to "
                             "reward_model/<task>/<setup>/runs/<run id>/")
    parser.add_argument("--data-root", dest="data_root", default=None,
                        help="replaces reward_model/<task>/<setup> as the parent of runs/<run id>/ (e.g. a NAS path)")
    parser.add_argument("--seed", type=int, default=0, help="block/trial-type shuffling")
    parser.add_argument("--trials", type=int, default=7,
                        help="episodes per config block: 7 = nominal reset, +-x, +-yaw, +-y (the last --jam_trials are jam)")
    parser.add_argument("--jam_trials", type=int, default=2,
                        help="of --trials, how many target the offset (contact-without-seating) point")
    parser.add_argument("--only", default=None,
                        help="comma list of config names to run (default all: nominal,soft,stiff; "
                             "N is run at the start and the end)")
    parser.add_argument("--approach", choices=("bangbang", "straight"), default="bangbang",
                        help="bangbang: the pipeline's constant-speed per-axis attractor (chatters at the target, "
                             "richer contact signal; speeds from RESIDUAL_DEFAULT, --speed unused); "
                             "straight: continuous straight line at --speed that stops inside --stop_radius")
    parser.add_argument("--speed", type=float, default=0.01, help="approach speed, m/s (<= env MAX_SPEED)")
    parser.add_argument("--stop_radius", type=float, default=0.002, help="stop commanding inside this, m")
    parser.add_argument("--run_steps", type=int, default=100,
                        help="steps (5 per second) of the straight-line command in EVERY trial, whatever happens: "
                             "reaching the target or the online success decision does not end it (100 = 20 s)")
    parser.add_argument("--hold_seconds", type=float, default=2.0,
                        help="zero-command hold after the run steps (2 s = 10 steps); the trial then ends")
    parser.add_argument("--jam_offset", type=_xyz, default=[0.01, 0.0, 0.0],
                        help="jig-frame x,y,z (m) of the point the 'jam' trials aim at ('seat' trials aim at 0,0,0)")
    parser.add_argument("--yaw_gain", type=float, default=0.0, help="rad/s per rad of jig-frame yaw (0 = hold)")
    parser.add_argument("--gain_json", nargs="*", default=[],
                        help="admittance gain JSON file(s) to verify against each config (files only)")
    parser.add_argument("--nominal_wrench_lin", type=float, default=NominalGains.wrench_lin)
    parser.add_argument("--nominal_wrench_rot", type=float, default=NominalGains.wrench_rot)
    parser.add_argument("--nominal_pose", type=float, default=NominalGains.pose)
    parser.add_argument("--nominal_velocity", type=float, default=NominalGains.velocity)
    parser.add_argument("--reset_base_first", action="store_true",
                        help="call env.reset_base_to_start() once before the first episode")
    parser.add_argument("--robot_log_dir", default="~/mmt_logs/logs",
                        help="folder of the robot's logs on THIS machine (the robot PC): used to find each trial's log "
                             "name, which names its online-prediction file")
    parser.add_argument("--init_states", type=_states, default=None,
                        help="explicit initial states, one per trial, ';'-separated 'x,y,z[,yaw_deg]' "
                             "(chassis-frame target-bias offsets, metres). Example for 3 trials: "
                             "'0,0,0;0.01,0,0;0,0.01,0'. Default: a fixed pattern (nominal, +x, -x, +y, -y, "
                             "diagonals; see default_init_states) with spacing --init_step_x / --init_step_y / --init_yaw_deg. The SAME "
                             "list is used in every block.")
    parser.add_argument("--init_yaw_deg", type=float, default=3.0,
                        help="yaw offset (deg) of the two default yaw trials (+ and -). The straight-line approach holds "
                             "yaw (--yaw_gain 0), so this offset stays during the insertion")
    parser.add_argument("--init_step_x", type=float, default=0.008,
                        help="x spacing (m) of the default initial-state pattern (8 mm)")
    parser.add_argument("--init_z", type=float, default=0.01,
                        help="chassis-frame z offset (m) added to EVERY default initial state (+ = above the "
                             "target, 1 cm); --init_states entries set their own z")
    parser.add_argument("--init_step_y", type=float, default=0.01,
                        help="y spacing (m) of the default initial-state pattern (1 cm)")
    parser.add_argument("--init_tol", type=float, default=0.003,
                        help="warn when a trial's measured start position differs from the first block's "
                             "same trial by more than this (m)")
    parser.add_argument("--log_mode", choices=["auto", "manual", "off"], default="auto",
                        help="auto: start/stop one robot log per trial via the ZZK logging command; "
                             "manual: you do it in the visualizer's Logger window; off: no log")
    parser.add_argument("--log_settle_seconds", type=float, default=1.0,
                        help="auto log: wait this long after START before the arm moves")
    parser.add_argument("--log_tail_seconds", type=float, default=1.0,
                        help="auto log: wait this long after the last step before STOP")
    parser.add_argument("--visualize_reward", action=argparse.BooleanOptionalAction, default=True,
                        help="show the live classifier reward in the reward viewer (display only: its values are "
                             "NOT saved). Use --no-visualize_reward to switch the display off.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    nominal = NominalGains(args.nominal_wrench_lin, args.nominal_wrench_rot,
                           args.nominal_pose, args.nominal_velocity)
    if args.jam_trials > args.trials:
        raise SystemExit("--jam_trials cannot exceed --trials")
    only = args.only.split(",") if args.only else None
    check_gain_plan(planned_config_names(only), nominal)
    setup = derive_setup(args.setup, planned_config_names(only))
    run_id = args.tag or f"gain_robustness_{datetime.now():%Y%m%d_%H%M%S}"
    data_root = Path(args.data_root).expanduser() if args.data_root else _REWARD_MODEL_DIR / args.task / setup
    run_dir = data_root / "runs" / run_id
    if (run_dir / "manifest.json").exists():
        raise SystemExit(f"{run_dir / 'manifest.json'} already exists: pick a new --tag (a run is never overwritten)")
    info(f"task '{args.task}', gain setup '{setup}' -> {run_dir}")
    env, arm = load_env(args)
    env = NoTerminationWrapper(env)
    approach = StraightLineApproach(env.unwrapped, args.speed, args.stop_radius, yaw_gain=args.yaw_gain,
                                 mode=args.approach)
    checker = GainChecker(args.gain_json, arm) if args.gain_json else None
    collector = Collector(args, env, arm, approach, checker, nominal, run_dir, setup)
    try:
        collector.run(only)
        return 0
    except KeyboardInterrupt:
        fail("interrupted -- manifest keeps the completed episodes")
        return 130
    except Exception as e:   # noqa: BLE001
        fail(str(e))
        traceback.print_exc()
        return 1
    finally:
        collector.save_manifest()
        env.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.default_int_handler)   # KeyboardInterrupt, so the manifest is saved
    sys.exit(main())
