#!/usr/bin/env python3
"""
COLLECT step of the reward-model robustness experiment under compliant-controller gains -- place_middle_cam
(tzkmc0003, cameras on the robot). NOTE: src/ptr/envs/ has no mmt_online_rl_place_middle_cam_env.py yet,
so this script cannot collect until that env exists (--dry_run works).. Scored offline by score_gain_models.py in this folder.

Question. Do the three reward models (F/T only, vision only, vision + F/T) keep working when the controller
gains change what the arm DOES in contact (the force / twist / pose they read)?

Three gain modes, in this order, each with its own replayed action type (see GAIN_MODES):
    same     the gains of the demonstration training data (recorded 2026-10-21, after mmt_zebase 4dc4c56a)  RL actions
    half     'same' with every pose-gain entry x0.5                                                    teleop actions
    double   'same' with every pose-gain entry x2                                                      teleop actions
(Gain and action type change together for half / double, so a difference to 'same' is not purely the gain.)
'half' and 'double' change only the pose gain. There is no 'actual' mode: no RL-training gain is defined for
place_middle_cam (mmt_zebase only has the tag ptr-place_large_cam-gains); add GAIN_MODES["actual"] with its
diagonals when they are known. All modes stay over-damped (zeta = G_v / (2 sqrt(G_p)) >= 1, checked at start).

Actions. Recorded raw episodes (--rl, --teleop; two each) are replayed OPEN-LOOP, the same sequences in the
modes that share an action type. The replayed command is the recorded measured chassis-frame TCP twist
(arm_action_without_compliance: [vx, vy, vz, ., ., wz]; the logged arm_action / arm_action_tcp are all zeros in
these logs), normalized by the env's 4D action scales and clipped to [-1, 1]. The measured twist leads the real
motion by 1-2 ticks, and speeds above the env's MAX_SPEED (0.0125 m/s) are clipped: --dry_run prints the clipped
fraction of each source. Tilt hold is the env's own. Every trial starts from the env's normal reset
(target_bias 0), runs the whole sequence, then --hold_seconds of zero command; nothing ends it early. The
measured start pose is compared with the source episode's start (--start_tol); a warning is printed when the
reset landed elsewhere.

Labels. No SPACE labeling here. After the trials: rip the logs with the camera pipeline into
<this folder>/<mode>/{raw,dataset}, label the holes with the per-hole labeling tool (as for
an earlier camera-task set such as data/place_large_cam/episodes/robustness_gain_actual), then run score_gain_models.py. One trial = one robot log
(``--log_mode auto`` starts / stops it through the ZZK logging command). This script appends the trial order to
<this folder>/<mode>/episode_kinds.json ({"episode_000": "rl_1", ...}); that file assumes the ripped episodes of
a mode come out in trial order (one log each) -- check it after ripping.

Gains are edited by you in the mmt_zebase config (the zzk_api_server.json / teleop.json the robot uses) and the
module restarted; the --gain_json files are re-read and compared with the full diagonals before each mode
(files only, not the live robot).

Usage (robot PC; --robot defaults to tzkmc0003):
    uv run python src/ptr/exps/robustness/compliant_gains/reward_model/place_middle_cam/replay_gain_robustness.py \\
        --rl <rl_a.npz> <rl_b.npz> \\
        --teleop data/place_middle_cam/episodes/training/raw/episode_000.npz <teleop_b.npz> \\
        --gain_json ~/Documents/mmt_zebase/mmt/zebase/config/tzkmc/common/teleop.json
    add --dry_run to print the plan and the action statistics without touching the robot.
"""
import argparse
import importlib
import json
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
from src.ptr.config.robot_config import resolve_robot_params   # noqa: E402
from src.ptr.tests._common import _c, fail, info, ok   # noqa: E402

TASK = "place_middle_cam"
ROBOT = "tzkmc0003"     # the robot of this experiment (the default of --robot)
DATA_ROOT = Path(__file__).resolve().parent     # <this folder>/<mode>/runs/<tag>/, <mode>/episode_kinds.json

# Controller gain diagonals (x, y, z, rx, ry, rz) of the grasp arm. DEMO = the gains of the place_middle_cam
# demonstration data: recorded 2026-10-21, and 4dc4c56a (2026-10-20) is the last gain commit before that date
# (inferred from the git history, not recorded in the logs).
DEMO = {"wrench": [0.05, 0.05, 0.05, 4.0, 4.0, 4.0],
        "pose": [16.0, 16.0, 16.0, 4.0, 4.0, 4.0],
        "velocity": [16.0, 16.0, 16.0, 8.0, 8.0, 8.0]}


def _scaled_pose(scale: float) -> dict:
    return {**DEMO, "pose": [g * scale for g in DEMO["pose"]]}


# mode -> (gain diagonals, replayed action type), in run order (no 'actual': see the docstring)
GAIN_MODES = {"same": (DEMO, "rl"),
              "half": (_scaled_pose(0.5), "teleop"), "double": (_scaled_pose(2.0), "teleop")}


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


def confirm_gain_mode(name: str, paths: list[Path], arm: str) -> dict:
    want, kind = GAIN_MODES[name]
    bar = "=" * 76
    print(f"\n{bar}\n  SET GAINS for '{name}' ({kind} actions):\n    wrench   : {want['wrench']}\n"
          f"    pose     : {want['pose']}\n    velocity : {want['velocity']}\n"
          f"  Edit the config, restart the module.\n{bar}", flush=True)
    while True:
        if paths:
            problems = diag_mismatches(paths, arm, want)
            if problems:
                print(_c("  gain files do NOT match this mode:", "91"))
                for p in problems:
                    print(f"    {p}")
                if input("  fix the files and press Enter to re-check (type 'skip' to continue anyway): "
                         ).strip().lower() != "skip":
                    continue
            else:
                ok("gain files match this mode")
        if input("  gains applied and module restarted? type 'yes': ").strip().lower() == "yes":
            break
    return {"expected": want, "files": {str(p): read_diags(p, arm) for p in paths}}


# ======================================================================================
# Action sources
# ======================================================================================
@dataclass
class ActionSource:
    name: str            # rl_1, teleop_2, ...
    kind: str            # rl | teleop
    path: Path
    actions: np.ndarray  # (T, 4) normalized [vx, vy, vz, wz], clipped to [-1, 1]
    clipped_frac: float  # fraction of steps with any component clipped
    start_xyz: np.ndarray  # chassis-frame tip position at the source's first frame


def load_source(kind: str, index: int, path: Path, scales: np.ndarray) -> ActionSource:
    z = np.load(path, allow_pickle=True)
    twist = np.nan_to_num(z["arm_action_without_compliance"].astype(np.float64))[:, [0, 1, 2, 5]]
    raw = twist / scales
    active = np.where(np.abs(raw).max(axis=1) > 1e-6)[0]
    if len(active) == 0:
        raise SystemExit(f"{path}: the recorded twist is all zero, nothing to replay")
    lo, hi = max(0, active[0] - 2), min(len(raw), active[-1] + 3)   # drop the idle lead-in / tail, keep 2 ticks
    raw = raw[lo:hi]
    return ActionSource(f"{kind}_{index}", kind, path, np.clip(raw, -1.0, 1.0).astype(np.float32),
                        float((np.abs(raw).max(axis=1) > 1.0).mean()),
                        np.asarray(z["chassis_T_tcp"][lo, :3], float))


# ======================================================================================
# Collection
# ======================================================================================
class Replayer:
    STEP_FIELDS = ("step", "robot_ts", "wall_time", "on_hold", "action", "tip_chassis", "force_max_n",
                   "torque_max_nm")

    def __init__(self, args, env, arm, tag: str):
        self.args, self.env, self.arm, self.tag = args, env, arm, tag
        self.base = env.unwrapped
        self.hz = self.base.cfg.control_hz
        self.robot_logger = cgr.RobotLogger(args.log_mode, getattr(self.base, "zzk_client", None),
                                            args.log_settle_seconds, args.log_tail_seconds)
        if args.log_mode == "auto" and self.robot_logger.client is None:
            raise SystemExit("--log_mode auto needs env.zzk_client (not found); use --log_mode manual")
        self.manifests: dict[str, dict] = {}

    def ensure_horizon(self, sources: list[ActionSource]) -> None:
        need = max(len(s.actions) for s in sources) + int(round(self.args.hold_seconds * self.hz)) + 2
        if need > self.base.cfg.max_traj_length:
            info(f"longest source + hold need {need} steps; raising the env's max_traj_length from "
                 f"{self.base.cfg.max_traj_length} to {need} for this run")
            self.base.cfg.max_traj_length = need

    def manifest(self, mode: str) -> dict:
        if mode not in self.manifests:
            self.manifests[mode] = {"tag": self.tag, "mode": mode, "task": TASK, "action_type": GAIN_MODES[mode][1],
                                    "gain_diagonals": GAIN_MODES[mode][0], "started_wall_time": time.time(),
                                    "hold_seconds": self.args.hold_seconds, "gains": None, "episodes": []}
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

    def run_trial(self, mode: str, src: ActionSource) -> dict:
        args, env, base = self.args, self.env, self.base
        episode_idx = self.next_episode_index(mode)
        env.reset(options={"target_bias": (0.0,) * 6})
        start_dev = float(np.linalg.norm(np.asarray(base.current_ee_pose()[:3], float) - src.start_xyz))
        if start_dev > args.start_tol:
            print(_c(f"  [warn] reset start is {start_dev * 1000:.0f} mm from the source's start "
                     f"(tolerance {args.start_tol * 1000:.0f} mm): the replay will not retrace the demo.", "93"))
        description = f"{self.tag}__{mode}__ep{episode_idx:03d}__{src.name}"
        print(_c(f"\n--- {mode} | episode {episode_idx} | {src.name} ({len(src.actions)} steps, "
                 f"{100 * src.clipped_frac:.0f}% clipped) ---", "96"))
        input("  press Enter to start the log and the replay (Ctrl+C aborts): ")
        rec = {k: [] for k in self.STEP_FIELDS}
        safety: list[str] = []
        hold = int(round(args.hold_seconds * self.hz))
        self.robot_logger.start(description)
        try:
            for step in range(len(src.actions) + hold):
                on_hold = step >= len(src.actions)
                action = np.zeros(4, np.float32) if on_hold else src.actions[step]
                _, _, _, truncated, step_info = env.step(action)
                status = base._status
                f_max, t_max = cgr.force_torque_peaks(status, self.arm)
                rec["step"].append(step)
                rec["robot_ts"].append(status.get("timestamp", 0))
                rec["wall_time"].append(time.time())
                rec["on_hold"].append(on_hold)
                rec["action"].append(action)
                rec["tip_chassis"].append(np.asarray(base.current_ee_pose(), float))
                rec["force_max_n"].append(f_max)
                rec["torque_max_nm"].append(t_max)
                if step_info.get("safety_reason"):
                    safety.append(str(step_info["safety_reason"]))
                if truncated:
                    break
        finally:
            self.robot_logger.stop(description)    # also on Ctrl+C / error
        d = DATA_ROOT / mode / "runs" / self.tag
        np.savez_compressed(d / f"episode_{episode_idx:03d}.npz", **{k: np.asarray(v) for k, v in rec.items()})
        self.record_kind(mode, episode_idx, src.name)
        return {"episode": episode_idx, "source": src.name, "kind": src.kind, "source_npz": str(src.path),
                "num_steps": len(rec["step"]), "clipped_frac": src.clipped_frac, "start_dev_m": start_dev,
                "peak_force_n": float(np.nanmax(rec["force_max_n"])), "safety_reasons": sorted(set(safety)),
                "log_description": description}

    def run(self, order: list[str], sources: dict[str, list[ActionSource]], gain_paths: list[Path]) -> None:
        self.ensure_horizon([s for mode in order for s in sources[mode]])
        print(f"\n{'=' * 76}\n  Replay only: no SPACE labeling now (labels come after ripping). Do NOT start "
              f"logging yourself (auto mode).\n  Keep the e-stop in reach.\n{'=' * 76}")
        if self.args.reset_base_first:
            self.base.reset_base_to_start()
        for mode in order:
            m = self.manifest(mode)
            m["gains"] = confirm_gain_mode(mode, gain_paths, self.arm)
            self.save_manifest(mode)
            for src in sources[mode]:
                summary = self.run_trial(mode, src)
                m["episodes"].append(summary)
                self.save_manifest(mode)   # after EVERY episode: Ctrl+C keeps what is done
                ok(f"{mode} episode {summary['episode']}: {src.name}  peak F={summary['peak_force_n']:.1f} N  "
                   f"start dev {summary['start_dev_m'] * 1000:.0f} mm  safety={summary['safety_reasons'] or '-'}")
        ok(f"done. Next: rip the logs of each mode folder under {DATA_ROOT}, label the holes, "
           f"then score_gain_models.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cgr.add_robot_args(ap)
    ap.set_defaults(robot=ROBOT)    # robots.yaml's default_robot is another robot
    ap.add_argument("--rl", nargs="+", type=Path, required=True,
                    help="raw episode npz of RL-training episodes, replayed in same")
    ap.add_argument("--teleop", nargs="+", type=Path, required=True,
                    help="raw episode npz of teleop demos, replayed in half and double")
    ap.add_argument("--only", default=None, help=f"comma list of modes (default all: {','.join(GAIN_MODES)})")
    ap.add_argument("--tag", default=None, help="run id (default: replay_<timestamp>)")
    ap.add_argument("--hold_seconds", type=float, default=2.0, help="zero-command hold after the sequence")
    ap.add_argument("--start_tol", type=float, default=0.01, help="warn above this start-pose deviation (m)")
    ap.add_argument("--gain_json", nargs="*", default=[], help="gain JSON file(s) to verify before each mode")
    ap.add_argument("--reset_base_first", action="store_true")
    ap.add_argument("--log_mode", choices=["auto", "manual", "off"], default="auto")
    ap.add_argument("--log_settle_seconds", type=float, default=1.0)
    ap.add_argument("--log_tail_seconds", type=float, default=1.0)
    ap.add_argument("--visualize_reward", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--dry_run", action="store_true", help="print the plan and action statistics, no robot")
    args = ap.parse_args()
    args.task = TASK    # cgr.load_env / resolve_robot_params read it

    order = args.only.split(",") if args.only else list(GAIN_MODES)
    bad = [m for m in order if m not in GAIN_MODES]
    if bad:
        raise SystemExit(f"unknown mode(s) {bad}; known: {list(GAIN_MODES)}")
    order = [m for m in GAIN_MODES if m in order]      # always the fixed order: same, half, double
    check_zeta(order)

    try:
        mod = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{TASK}_env")
    except ModuleNotFoundError:
        if not args.dry_run:
            raise SystemExit(f"no env module src/ptr/envs/mmt_online_rl_{TASK}_env.py: {TASK} cannot be collected yet")
        mod = importlib.import_module("src.ptr.envs.mmt_online_rl_place_large_cam_env")   # --dry_run: its 4D action scales
    scales = np.asarray(mod._ACTION_SCALES["4D"], np.float64)
    pool = {"rl": [load_source("rl", i + 1, p, scales) for i, p in enumerate(args.rl)],
            "teleop": [load_source("teleop", i + 1, p, scales) for i, p in enumerate(args.teleop)]}
    sources = {mode: pool[GAIN_MODES[mode][1]] for mode in order}
    tag = args.tag or f"replay_{datetime.now():%Y%m%d_%H%M%S}"
    info(f"task '{TASK}', modes in order {order} -> {DATA_ROOT}/<mode>/")
    for mode in order:
        print(f"  {mode:7s} ({GAIN_MODES[mode][1]} actions)")
        for s in sources[mode]:
            print(f"      {s.name:9s} {len(s.actions):4d} steps  {100 * s.clipped_frac:5.1f}% clipped  "
                  f"max|a|={np.abs(s.actions).max(0).round(2).tolist()}  {s.path}")
    n_eps = sum(len(sources[m]) for m in order)
    minutes = sum(len(s.actions) for m in order for s in sources[m]) / 5 / 60
    print(f"  episodes: {n_eps}  (~{minutes:.0f} min of motion at 5 Hz, plus resets)")
    if args.dry_run:
        return 0

    check_robot(args)
    env, arm = cgr.load_env(args)
    env = cgr.NoTerminationWrapper(env)
    replayer = Replayer(args, env, arm, tag)
    try:
        replayer.run(order, sources, [Path(p).expanduser() for p in args.gain_json])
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
