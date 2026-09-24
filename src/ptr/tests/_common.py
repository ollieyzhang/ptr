#!/usr/bin/env python3
"""Shared helpers for the ``src/ptr/tests/`` robot-facing scripts.

Extracted from code that was duplicated (near-identically) across
``test_command_sending.py``, ``test_success_reward.py``, and the former
``test_onlinerl_training_loopback.py`` (now split into ``test_onlinerl_loop.py`` /
``test_command_sending.py`` / ``test_crash_resume.py`` / ``test_action_attribution.py``).
Not a test itself — imported by the scripts above.
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when a sibling script is run directly.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import format_floats

# ZzkApiStatus v5 active_command_source / executed_parts_reference_motions[i]["source"].
SOURCE_NAMES = {0: "unknown", 1: "policy", 2: "teleop"}
SOURCE_POLICY = 1
SOURCE_TELEOP = 2


# --- console helpers ---------------------------------------------------------
def _c(msg, color="92"):  # 92=green 91=red 93=yellow 96=cyan
    return f"\033[{color}m{msg}\033[00m"


def ok(msg):
    print(_c("  [PASS] " + msg, "92"))


def fail(msg):
    print(_c("  [FAIL] " + msg, "91"))


def info(msg):
    print(_c("  " + msg, "96"))


def fmt(a):
    return format_floats(a)


# --- saved-dataset output location ---------------------------------------------
OUTPUT_SUBDIR = "outputs"


def output_path(filename: str) -> Path:
    """Path for a saved-dataset file (CSV/.meta.json), inside THIS SAME tests/
    folder's ``outputs/`` subfolder (created on demand, no path to configure).
    Shared so every test script's saved files land in one place regardless of
    which script produced them -- keeps ``src/ptr/tests/`` itself free of
    generated data, with only the ``outputs/`` subfolder needing a .gitignore
    entry."""
    out_dir = Path(__file__).resolve().parent / OUTPUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / filename


# --- task / env construction ---------------------------------------------------
def load_task(name):
    """Dynamic import of ``src/ptr/envs/mmt_online_rl_<name>_env.py``'s ``<Name>Env``
    class (e.g. "reach" -> ``ReachEnv``). Each task env is self-contained (env
    config + reward + state/action assembly all built internally by its
    ``__init__``) -- see ``MmtOnlineRlEnv``'s class docstring ("task extension
    interface")."""
    module = importlib.import_module(f"src.ptr.envs.mmt_online_rl_{name}_env")
    cls_name = f"{name.capitalize()}Env"
    if not hasattr(module, cls_name):
        raise AttributeError(f"envs/mmt_online_rl_{name}_env.py must define `{cls_name}`")
    return getattr(module, cls_name)


def build_env(task, args, *, with_reward):
    """Connect a task's env class (e.g. ``ReachEnv``, from :func:`load_task`) to the
    (loopback or real) robot over ZZK.

    ``with_reward`` must be True -- kept only for call-site compatibility; every
    task env now always builds its own reward internally, so there is no "no
    reward" mode to opt out of anymore.
    """
    if not with_reward:
        raise ValueError("build_env(with_reward=False) is no longer supported -- "
                         "every task env now always builds its own reward.")
    p = resolve_robot_params(args)
    info(f"robot='{p['robot']}'  {p['robot_hostname']}:{p['robot_port']}  arm={p['arm']}")
    info(f"zzk_api_client_path={p['zzk_api_client_path']}")
    kwargs = dict(
        arm=p["arm"], fake_env=False,
        zzk_api_client_path=p["zzk_api_client_path"],
        robot_hostname=p["robot_hostname"], robot_port=p["robot_port"],
        enable_compliance=getattr(args, "enable_compliance", True),
        render_reward=getattr(args, "visualize_reward", True))
    if getattr(args, "resume_signal", None):   # let the operator clear the safety latch
        kwargs["resume_signal_path"] = args.resume_signal
    try:
        env = task(**kwargs)
    except Exception as e:
        fail(f"could not connect to the robot/loopback ({e}). Is the loopback running and "
             f"`zzk_api_server` started (Processes panel)? See the module docstring.")
        raise
    ok(f"connected: obs['state']={env.observation_space['state'].shape}  "
       f"action={env.action_space.shape}")
    return env


def print_env_setup(env, task):
    """Print the task's environment setup once, right after reset() -- so it's easy to
    sanity-check before a (possibly long) training/eval run: is the workspace box big
    enough to contain the goal, what speed limit is the policy working under, and where
    the goal actually landed this episode (it moves with the reset pose, see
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


def collect_reset_poses(env, iterations: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Call ``env._reset_robot()`` ``iterations`` times in a row and, after each
    call, read back ``env.current_ee_pose()`` (``[x,y,z,rx,ry,rz]``, chassis
    frame, meters/radians) -- the ACTUALLY-ACHIEVED gripper-tip pose, as opposed
    to whatever random bias a task's own reset (e.g.
    envs/mmt_online_rl_place_env.py::PlaceEnv._sample_target_bias) merely
    COMMANDED -- compliant control may not track it exactly.

    Also reads back ``env.current_ee_pose_eef_target_frame()`` (PlaceEnv-only
    today -- the pose relative to the demonstrated/"jig" target frame, same
    frame pose_action_viewer_while_learning.py's live viewer displays) when the
    env defines it, so the same random-region check can be judged in whichever
    frame is more meaningful: raw chassis frame (does the arm/base geometry
    make sense) vs. jig frame (does the randomized approach still look like a
    reasonable insertion attempt, invariant to base-docking error).

    Returns ``(chassis_frame_poses, jig_frame_poses)``, each ``(iterations, 6)``
    -- ``jig_frame_poses`` is ``None`` for a task/env with no such method (or if
    it returns ``None`` every time, e.g. no valid mobile-base calibration yet).

    Used (e.g. by reset_robot.py's ``--iterations``) to empirically sanity-check
    a task's random-initial-configuration range over several real resets before
    committing to it for an actual training run -- see
    src/ptr/tests/util.py::plot_initial_configuration_spread to visualize the
    result."""
    chassis_poses, jig_poses = [], []
    jig_pose_fn = getattr(env, "current_ee_pose_eef_target_frame", None)
    for i in range(iterations):
        info(f"reset {i + 1}/{iterations} ...")
        env._reset_robot()
        chassis_poses.append(env.current_ee_pose().astype(np.float64))
        jig_poses.append(jig_pose_fn() if jig_pose_fn is not None else None)
    if any(p is None for p in jig_poses):
        if jig_pose_fn is not None:
            fail("current_ee_pose_eef_target_frame() returned None for at least one "
                "reset (no valid mobile-base calibration yet?) -- omitting the jig-"
                "frame plot/columns for this run.")
        jig_poses = None
    else:
        jig_poses = np.stack(jig_poses).astype(np.float64)
    return np.stack(chassis_poses), jig_poses


# --- executed-reference-motion echo polling ------------------------------------
def latest_reference_motion(env, part_name, timeout=1.0, poll=0.05, settle=0.0, source=None):
    """Poll ``executed_parts_reference_motions`` for the newest ring sample that
    includes ``part_name`` and, if ``source`` is given (e.g. ``SOURCE_POLICY``),
    matches that command source; return ``(sample, part_motion)``, or
    ``(None, None)`` on timeout. ``settle`` is slept first so the per-tick ring has
    time to pick up a command just sent.

    The ``source`` filter matters on any robot/loopback with an active teleop
    channel on this part (e.g. loopback's SpaceMouse teleops the left arm, per
    ``src/ptr/config/robots.yaml``): a teleop-sourced sample for the SAME part can land
    in the ring AFTER the one echoing your own command, and taking the literal
    newest entry (ignoring who sent it) would silently return the teleop's sample
    instead of yours -- a real bug this function used to have. Pass
    ``source=SOURCE_POLICY`` when checking the echo of a command YOU sent over the
    API (never attributed as teleop)."""
    time.sleep(settle)
    start = time.time()
    while time.time() - start < timeout:
        status = env.zzk_client.receive_status()
        motions = status.get("executed_parts_reference_motions") or []
        for sample in reversed(motions):          # ring is oldest-first -> scan newest-first
            if source is not None and sample.get("source") != source:
                continue
            motion = sample["part_motions"].get(part_name)
            if motion is not None:
                return sample, motion
        time.sleep(poll)
    return None, None


def wait_position_idle(env, timeout, poll=0.05):
    """Poll ZZK status until ``parts_position_command_running`` clears, or timeout.
    Returns True if it went idle in time, False (and prints a FAIL) otherwise."""
    start = time.time()
    while time.time() - start < timeout:
        if not env.zzk_client.receive_status().get("parts_position_command_running"):
            return True
        time.sleep(poll)
    fail(f"position command did not report idle within {timeout:.1f}s.")
    return False
