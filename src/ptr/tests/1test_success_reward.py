#!/usr/bin/env python3
"""
Real-robot-only tool: success reward diagnostics (READ-ONLY, no commands sent).

Teleoperate the mmt_zebase robot by hand; this connects to the ZZK status stream
and runs either task's success reward (--task pick|place). It never sends an
action, so it is safe to run while a human drives the arm. Two modes, --mode
{live,log}:

  live (default) -- on-screen camera overlay: the chosen camera feed with the
      reward's prediction (border colour + label + probability bar) and a
      force/torque bar drawn on top, for diagnosing and presentation. Optional
      --record PATH.mp4 to also save a video (off by default). With
      --vision-run-dir, shows THREE per-camera windows (left/head/right) with
      the pure-vision per-hole classifier's predictions (each camera's own
      single-camera prediction + the fused all-3-camera one) next to the
      --task reward's own F/T-based prediction, instead of the single
      --camera window -- see image_head.py for training that classifier.
  log -- numeric CSV logging + a printed table (fz/twist/wrench/probability
      etc., no camera), then automatically renders the offline plot (see
      plot_success_reward.py's PICK_PLOT_SPEC/PLACE_PLOT_SPEC, declared in THIS
      file below) once the run ends -- one command produces both the CSV and
      the PNG, no separate plotting step needed. plot_success_reward.py also
      still works standalone, to re-plot an old CSV.

--robot loopback is allowed for either mode (a structural smoke test -- does it
load/run without crashing, do shapes line up) but the reward itself reads ~0 the
whole time: loopback is a kinematic sim with no contact physics, and both tasks'
rewards are force/motion-based. Use a real --robot profile to see the actual
signal move.

Reward tuning (force thresholds, gripper type, checkpoint path, force/torque bar
scale, ...) lives in src/ptr/config/{pick,place}_config.py, NOT as CLI flags here
-- edit those files to change behavior. PickEnv/PlaceSmallEnv build their own
reward_fn from these SAME dataclasses, so a reading here always matches what's
actually used in training, and adding a new task never means a pile of new flags
in this script.

pick (PickSuccessClassifier): baseline-then-instantaneous. At startup (either
mode) it blocks on an interactive prompt asking you to hardware-TARE the F/T
sensor (gripper unloaded, no contact) -- confirm 'yes' only once that's done --
then captures the software vertical-force baseline from the next observation,
so START WITH THE GRIPPER EMPTY / NOT HOLDING ANYTHING. Then grasp an object
and watch `grasped` flip.

place (PlaceSuccessClassifier): stateful StatefulGRU model (see
docs/reward_classifier_*.md), self-contained via rewards/place/insertion_gru.py
-- no libs/insertion_detection dependency at runtime. Also blocks on the same
F/T tare prompt as pick (see above): the trained checkpoint saw episodes with a
freshly-tared sensor. Beyond that, no baseline/empty-gripper requirement, but
reset() clears its pose-history + GRU hidden state, so start each run/episode
from a consistent gripper-tip pose. Needs the mmt_zebase F/T-sensor-pose
exposure change (branch "yan") built/deployed -- gripper_tip_T_{arm}_arm_force_sensor
must be present in the status, or the reward will just read 0.0 the whole time.

Also prints ZzkApiStatus's command-source attribution (`active_command_source`)
and whether the grasp arm's part appears in the executed-reference-motion ring
(`executed_parts_reference_motions`, ZzkApiStatus v5) -- while you teleoperate by
hand this should read `src=teleop, ref=yes`; anything else means the status/command
alignment for this arm/part_name is off.

Usage (on the robot):
    # Live overlay (default) -- press 'q' or Esc in the window to quit.
    uv run python src/ptr/tests/1test_success_reward.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right --task place \
        --camera right_wrist --wrench-frame gripper_tip
    # ... add --record outputs/place_demo.mp4 to also save it.

    # Pure-vision per-hole classifier: 3 windows (left/head/right), vision + F/T side by
    # side. --task place_middle_cam's own VisionRewardConfig.VISION_DEFAULT.run_dir is
    # picked up automatically -- no --vision-run-dir needed (pass it, or --no-vision, to
    # override).
    uv run python src/ptr/tests/1test_success_reward.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right --task place_middle_cam

    # place_large_cam: the live pose + vision + F/T reward its env trains with (FUSION_REWARD_DEFAULT).
    # 3 camera windows with hole A / B, success = min(A, B) held, reward = mean(A, B), the reward
    # compute time per step against the 5 Hz budget, and the camera frame sizes at startup. Add
    # --no-fusion for the F/T-only reward. Needs torchvision (`uv sync --group perception`) and the
    # ImageNet ResNet18 weights in ~/.cache/torch/hub/checkpoints (copy them if the robot is offline).
    uv run python src/ptr/tests/1test_success_reward.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right --task place_large_cam

    # CSV log + auto-plot.
    uv run python src/ptr/tests/1test_success_reward.py \
        --zzk_api_client_path /path/to/zzk_api_client_dir --arm right --task pick --mode log

Saving readings (log mode): by default every printed row is ALSO appended to a
CSV file (plus a .meta.json sidecar with the run's config AND which script
produced it), so you can plot the readings later and line them up with a
separately-recorded video. Each row carries a wall-clock ``wall_time`` (unix
epoch seconds) -- sync it against your recording's own start time. Rows are
flushed to disk immediately (Ctrl+C kills this process abruptly, without a
graceful shutdown -- see ``_connect_zzk``), so nothing up to the last printed
line is lost. Always saved into THIS SAME ``src/ptr/tests/`` folder's
``outputs/`` subfolder (no path to configure; shared across every test script,
see ``_common.output_path``): ``success_reward_<robot>_<task>_<arm>_<timestamp>.csv``;
turn saving (and the auto-plot, which needs the CSV) off with ``--no_save``.
"""
import argparse
import csv
from collections import deque
import dataclasses
import json
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# Make ``src.ptr...`` importable when run as a script.
_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config import pick_config
from src.ptr.config import (
    place_large_cam_config, place_large_config, place_middle_cam_config, place_middle_config,
    place_small_cam_config, place_small_config,
)
from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import CAMERA_KEYS, MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.envs.mmt_online_rl_place_large_cam_env import (
    _eef_target_T_chassis as _place_large_cam_eef_target_T_chassis)
from src.ptr.envs.mmt_online_rl_place_large_env import (
    _eef_target_T_chassis as _place_large_eef_target_T_chassis)
from src.ptr.envs.mmt_online_rl_place_middle_env import (
    _eef_target_T_chassis as _place_middle_eef_target_T_chassis)
from src.ptr.envs.mmt_online_rl_place_small_env import (
    _eef_target_T_chassis as _place_small_eef_target_T_chassis)
from src.ptr.rewards.pick.pick_success_classifier_state import PickSuccessClassifier
from src.ptr.rewards.place.image_head import ImageSuccessPredictor
from src.ptr.rewards.place.place_fusion_success_classifier import PlaceFusionSuccessClassifier
from src.ptr.rewards.place.place_success_classifier_state import PlaceSuccessClassifier
from src.ptr.rewards.reward_render import (
    render_frame, render_fusion_dashboard, render_holes_frame)
from src.ptr.tests._common import SOURCE_NAMES, output_path

# CAMERA_KEYS is {raw_status_key: friendly_name}; we want the inverse for CLI lookup.
CAMERA_NAME_TO_KEY = {name: key for key, name in CAMERA_KEYS.items()}
WRENCH_ARM_ROW = {"left": 0, "right": 1}

# Each place task's own _eef_target_T_chassis (duplicated per env file, not
# shared -- see those files' own convention), passed to PlaceSuccessClassifier
# as target_pose_fn when that task's checkpoint has use_pose=True (see
# PlaceRewardConfig.use_pose).
PLACE_TARGET_POSE_FNS = {
    "place_small": _place_small_eef_target_T_chassis,
    "place_middle": _place_middle_eef_target_T_chassis,
    # place_middle_cam is the same physical task/object as place_middle (just a
    # separate reward-model-comparison config, see place_middle_cam_config.py)
    # -- no dedicated env module, reuse place_middle's own target pose fn.
    "place_middle_cam": _place_middle_eef_target_T_chassis,
    "place_large": _place_large_eef_target_T_chassis,
    # *_cam: same physical objects as place_large/place_small (3-camera tzkmc0003 variants).
    # place_large_cam has its own env (reads place_large_cam_config's target); place_small_cam
    # has no dedicated env yet, so it reuses the base env's target pose fn.
    "place_large_cam": _place_large_cam_eef_target_T_chassis,
    "place_small_cam": _place_small_eef_target_T_chassis,
}

RATE_HZ = 5.0   # live mode's fixed render rate -- matches the ZZK control rate
                # everywhere else in ptr. log mode keeps its own --rate (below).

PICK_FIELDNAMES = ["wall_time", "t", "zzk_timestamp", "fz", "fz_net", "force_mag",
                   "gripper_position", "gripper_closed", "success_prob", "grasped",
                   "command_source", "has_ref", "wrench_buffer_n"]

PLACE_FIELDNAMES = ["wall_time", "t", "zzk_timestamp", "vx", "vy", "vz",
                    "fz_tip_last", "force_mag_tip_last", "twist_ready", "wrench_ready",
                    "success_prob", "placed", "command_source", "has_ref"]

# Declares HOW to plot each task's CSV (log mode's auto-plot, and
# plot_success_reward.py standalone) -- the single source of truth, imported
# from there rather than duplicated. Panel "kind"s the generic renderer
# understands:
#   "lines": each name in spec["lines"] as its own line on one axis; spec["shade"]
#            (optional) is a boolean column, shaded wherever it's True.
#   "twin":  spec["left"] (optional) on the primary y-axis, spec["right"] (optional)
#            on a dashed twin axis, spec["shade"] (optional) shades the primary axis.
PICK_PLOT_SPEC = [
    {"panel": "Gripper position", "kind": "lines", "lines": ["gripper_position"],
     "shade": "gripper_closed", "ylabel": "gripper position (rad)"},
    {"panel": "F/T trajectory", "kind": "lines", "lines": ["fz", "force_mag"],
     "ylabel": "force (N)"},
    {"panel": "Grasp decision", "kind": "twin", "left": "fz_net", "right": "success_prob",
     "shade": "grasped", "ylabel_left": "fz_net (N)", "ylabel_right": "success_prob"},
]

PLACE_PLOT_SPEC = [
    {"panel": "Twist (gripper-tip frame)", "kind": "lines", "lines": ["vx", "vy", "vz"],
     "shade": "twist_ready", "ylabel": "m/s"},
    {"panel": "Wrench (gripper-tip, last sample)", "kind": "lines",
     "lines": ["fz_tip_last", "force_mag_tip_last"], "shade": "wrench_ready",
     "ylabel": "N"},
    {"panel": "Place decision", "kind": "twin", "right": "success_prob",
     "shade": "placed", "ylabel_right": "success_prob"},
]

# Which columns are booleans (need csv "true"/"false" string parsing, not float) --
# derived from the specs above rather than declared separately, since every
# boolean column in these specs is used as a "shade" target.
PICK_BOOL_FIELDNAMES = {s["shade"] for s in PICK_PLOT_SPEC if s.get("shade")}
PLACE_BOOL_FIELDNAMES = {s["shade"] for s in PLACE_PLOT_SPEC if s.get("shade")}


# One reward config per place object (each has its own classifier checkpoint).
PLACE_CONFIGS = {
    "place_small": place_small_config,
    "place_middle": place_middle_config,
    "place_middle_cam": place_middle_cam_config,
    "place_large": place_large_config,
    "place_large_cam": place_large_cam_config,
    "place_small_cam": place_small_cam_config,
}


# TEST-ONLY model overrides for the fusion reward: {task: run_dir} this script loads instead of the task
# config's FUSION_REWARD_DEFAULT.run_dir. place_middle_cam's config already points at the new-jig vision + F/T
# model (2026-11-18). place_large_cam (2026-11-21): the large_newjig model retrained with the hole A labels
# trimmed (first and last 5 frames of each success run set to false), under test before it goes into the config
# (the policy run still uses the config's model). `--fusion-run-dir config` loads the config's model instead.
# 2026-11-24: place_large_cam = large_box2, retrained with the bigger hole B head box (1020, 597, 1260, 790) + the 2026-11-24 demos; under test, the config (and the policy eval) still use large_newjig_relabel
# (hole B box 1060, 657, 1260, 790). Previous test model: data/vision_color_cue/deploy_resnet/large_newjig_relabel.
TEST_FUSION_RUN_DIR: dict[str, str] = {"place_large_cam": "data/vision_color_cue/deploy_resnet/large_box2"}


def build_reward(task: str, arm: str, use_fusion: bool = True, fusion_run_dir: str | None = None):
    """Construct this task's reward from src/ptr/config/{pick,place}_config.py --
    the SAME dataclass PickEnv/PlaceSmallEnv build their own reward_fn from. Returns
    (reward, cfg): cfg carries display-only settings too (force_max/torque_max
    for live mode's bars), so those don't need their own CLI flags.

    A place task whose config has FUSION_REWARD_DEFAULT with a run_dir (place_large_cam) gets the
    live pose + vision + F/T reward -- what its env trains with -- unless ``use_fusion`` is False
    (--no-fusion: the F/T-only StatefulGRU of PlaceRewardConfig).

    ``fusion_run_dir`` (test-only, see TEST_FUSION_RUN_DIR / --fusion-run-dir) replaces the config's
    fusion model folder; the returned cfg then carries the folder actually loaded."""
    if task == "pick":
        cfg = pick_config.DEFAULT
        reward = PickSuccessClassifier(
            arm=arm, frame=cfg.frame,
            gripper_detector=pick_config.build_gripper_detector(cfg),
            force_threshold=cfg.force_threshold, force_scale=cfg.force_scale,
            success_prob_threshold=cfg.success_prob_threshold,
            success_window=cfg.success_window,
        )
        return reward, cfg
    fusion_cfg = getattr(PLACE_CONFIGS[task], "FUSION_REWARD_DEFAULT", None)
    if use_fusion and fusion_cfg is not None and fusion_cfg.run_dir is not None:
        if fusion_run_dir is not None:
            fusion_cfg = dataclasses.replace(fusion_cfg, run_dir=fusion_run_dir)
        reward = PlaceFusionSuccessClassifier(
            run_dir=fusion_cfg.run_dir, arm=arm, device=fusion_cfg.device,
            num_threads=fusion_cfg.num_threads,
            success_prob_threshold=fusion_cfg.success_prob_threshold,
            success_window=fusion_cfg.success_window,
            grace_period_seconds=fusion_cfg.grace_period_seconds,
            reward_mode=fusion_cfg.reward_mode, target_pose_fn=PLACE_TARGET_POSE_FNS[task],
            policy_vision_run_dir=getattr(fusion_cfg, "policy_vision_run_dir", None))
        return reward, fusion_cfg
    cfg = PLACE_CONFIGS[task].DEFAULT
    reward = PlaceSuccessClassifier(
        arm=arm, checkpoint_path=cfg.checkpoint_path, device=cfg.device,
        success_prob_threshold=cfg.success_prob_threshold,
        success_window=cfg.success_window,
        grace_period_seconds=cfg.grace_period_seconds,
        # See PlaceRewardConfig.use_pose -- only this task's checkpoint
        # decides whether pose is actually fed in, same as each place env's
        # own PlaceSuccessClassifier construction site.
        target_pose_fn=PLACE_TARGET_POSE_FNS[task] if cfg.use_pose else None,
    )
    return reward, cfg


def _command_source_and_ref(status: dict, part_name: str):
    """(active_command_source name, whether part_name has an executed-reference
    -motion sample this tick) -- the teleop-alignment diagnostic, shared by both
    tasks' rows."""
    source = SOURCE_NAMES.get(status.get("active_command_source"), "?")
    motions = status.get("executed_parts_reference_motions") or []
    has_ref = bool(motions) and part_name in motions[-1].get("part_motions", {})
    return source, has_ref


def get_wrench_for_display(task: str, reward, status: dict, arm: str,
                           frame: str) -> np.ndarray | None:
    """(6,) [fx,fy,fz,tx,ty,tz] in the requested display frame, or None if not
    available this tick. Used by live mode's force/torque bar.

    "chassis" is the SAME raw status field regardless of task
    (wrench_at_gripper_tip_in_chassis -- gravity-aligned, already computed
    server-side). "gripper_tip" differs per task: pick reads the raw
    wrench_at_gripper_tip field directly; place reuses reward._last_wrench_buf
    (already computed as a side effect of success_probability() this tick --
    NOT re-derived here, since re-calling reward.gripper_tip_wrench_buffer()
    would be redundant work, and calling reward.gripper_tip_twist() again would
    corrupt its pose history -- see place_row()'s identical caution below).
    """
    if frame == "chassis":
        arr = status.get("wrench_at_gripper_tip_in_chassis")
        if arr is None:
            return None
        return np.asarray(arr, np.float32)[WRENCH_ARM_ROW[arm]]

    # frame == "gripper_tip"
    if task == "pick":
        arr = status.get("wrench_at_gripper_tip")
        if arr is None:
            return None
        return np.asarray(arr, np.float32)[WRENCH_ARM_ROW[arm]]
    buf = reward._last_wrench_buf
    if buf is None or len(buf) == 0:
        return None
    return np.asarray(buf[-1], np.float32)   # last row == current single-sample wrench


def pick_row(reward: PickSuccessClassifier, status: dict, t: float, arm: str,
            part_name: str) -> dict:
    """One row for --mode log --task pick. Column set/order is UNCHANGED from
    before this script supported --task, since plot_success_reward.py parses
    these exact names. Reads reward.frame (set from pick_config in main())
    rather than taking it as a parameter -- the reward already remembers its
    own configured frame."""
    frame_key = {
        "sensor": "wrench",
        "gripper_tip": "wrench_at_gripper_tip",
        "gripper_tip_in_chassis": "wrench_at_gripper_tip_in_chassis",
    }.get(reward.frame, reward.frame)
    arm_row = WRENCH_ARM_ROW[arm]
    w = status.get(frame_key)
    row_arr = np.asarray(w, np.float32)[arm_row] if w is not None else None
    fz = float(row_arr[2]) if row_arr is not None else float("nan")
    fmag = float(np.linalg.norm(row_arr[:3])) if row_arr is not None else float("nan")
    fz_net = fz - (reward._baseline or 0.0)
    grip = status.get(f"{arm}_gripper_position")
    det = reward.gripper_detector
    closed = det.is_closed(status, arm) if det is not None else True
    p = reward.success_probability(status)
    grasped = p >= 0.5
    source, has_ref = _command_source_and_ref(status, part_name)
    buf_n = status.get("num_wrench_measurements")
    return {
        "wall_time": f"{time.time():.3f}", "t": f"{t:.3f}",
        "zzk_timestamp": status.get("timestamp", ""),
        "fz": fz, "fz_net": fz_net, "force_mag": fmag,
        "gripper_position": grip if grip is not None else "",
        "gripper_closed": closed, "success_prob": p, "grasped": grasped,
        "command_source": source, "has_ref": has_ref, "wrench_buffer_n": buf_n,
    }


def place_row(reward: PlaceSuccessClassifier, status: dict, t: float, arm: str,
             part_name: str) -> dict:
    """One row for --mode log --task place. Calls success_probability() then
    is_success() -- safe (not a double GRU step) because PlaceSuccessClassifier
    memoizes success_probability() per obs["timestamp"], and is_success() calls
    it again internally with the SAME status/timestamp -> cache hit. Reads the
    twist/wrench actually fed to the model off reward._last_twist/
    _last_wrench_buf rather than calling gripper_tip_twist() again, which would
    corrupt its pose history.
    """
    p = reward.success_probability(status)
    placed = reward.is_success(status)
    twist = reward._last_twist
    wrench_buf = reward._last_wrench_buf
    vx, vy, vz = (twist[:3].tolist() if twist is not None else ("", "", ""))
    if wrench_buf is not None and len(wrench_buf) > 0:
        last = wrench_buf[-1]      # last row == the current single-sample wrench
        fz_tip = float(last[2])
        fmag_tip = float(np.linalg.norm(last[:3]))
    else:
        fz_tip = float("nan")
        fmag_tip = float("nan")
    source, has_ref = _command_source_and_ref(status, part_name)
    return {
        "wall_time": f"{time.time():.3f}", "t": f"{t:.3f}",
        "zzk_timestamp": status.get("timestamp", ""),
        "vx": vx, "vy": vy, "vz": vz,
        "fz_tip_last": fz_tip, "force_mag_tip_last": fmag_tip,
        "twist_ready": twist is not None, "wrench_ready": wrench_buf is not None,
        "success_prob": p, "placed": placed,
        "command_source": source, "has_ref": has_ref,
    }


def _fmt(v) -> str:
    return f"{v:.4f}" if isinstance(v, float) else str(v)


# render_frame (+ its _draw_text/_draw_bar helpers) now lives in
# src/ptr/rewards/reward_render.py (imported above) -- shared with the online-RL
# live reward viewer, so both tools draw the exact same overlay.


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--task", default="place_small", choices=["pick", *PLACE_CONFIGS],
                   help="Which reward to test/visualize (place_<size> = that object's own "
                        "classifier). Tuning lives in "
                        "src/ptr/config/{pick_config,place_small_config,place_middle_config,"
                        "place_large_config}.py.")
    p.add_argument("--mode", default="live", choices=["live", "log"],
                   help="'live' (default): on-screen camera overlay. "
                        "'log': CSV + printed table, auto-plotted at the end.")
    # --- live mode ---
    p.add_argument("--camera", default="head", choices=sorted(CAMERA_NAME_TO_KEY),
                   help="[live] Which camera feed to overlay onto.")
    p.add_argument("--wrench-frame", default="chassis", choices=["gripper_tip", "chassis"],
                   help="[live] Frame for the displayed force/torque bars.")
    p.add_argument("--record", default=None,
                   help="[live] Path to also save an MP4 (default: off -- on-screen only). "
                        "Ignored when --vision-run-dir is set (3 windows -- no single video "
                        "to record).")
    p.add_argument("--fourcc", default="mp4v", help="[live] VideoWriter FourCC codec.")
    p.add_argument("--vision-run-dir", default=None,
                   help="[live] Path to an image_head.py `train-final` run dir "
                        "(data/image_head_runs/final_.../), overriding --task's own "
                        "VisionRewardConfig.VISION_DEFAULT.run_dir if it has one (e.g. "
                        "place_middle_cam_config.py) -- usually left unset. When resolved "
                        "(from here or the task config), shows THREE per-camera windows "
                        "(left/head/right) with the pure-vision per-hole classifier's "
                        "predictions -- each window's own single-camera prediction plus the "
                        "fused all-3-camera one -- next to the --task reward's own F/T-based "
                        "prediction, instead of the single --camera window.")
    p.add_argument("--no-vision", action="store_true",
                   help="[live] Disable the vision window even if --task's own "
                        "VisionRewardConfig.VISION_DEFAULT.run_dir is set.")
    p.add_argument("--no-display", action="store_true",
                   help="[live] No camera windows (for a headless ssh session): the reward still runs "
                        "every tick and the timing / status-gap summary is printed every 5 s and at the end.")
    p.add_argument("--no-fusion", action="store_true",
                   help="Use the F/T-only StatefulGRU reward (PlaceRewardConfig) even if --task's "
                        "config has a FUSION_REWARD_DEFAULT (pose + vision + F/T, the reward its env "
                        "trains with, shown as 3 camera windows with hole A/B, the min/mean values, "
                        "the held-success flag and the per-step reward time).")
    p.add_argument("--fusion-run-dir", default=None,
                   help="Folder of the fusion (vision + F/T) reward model to load. Default: this script's "
                        "TEST_FUSION_RUN_DIR entry for --task if there is one (place_middle_cam: the new-jig "
                        "model), else the task config's FUSION_REWARD_DEFAULT.run_dir. Pass 'config' to use "
                        "the config's model (e.g. to compare with the previous one). The config file is "
                        "never changed by this flag.")
    p.add_argument("--vision-solo-view", action="store_true",
                   help="[live] Also compute each window's own single-camera-only "
                        "prediction (diagnostic ablation), on top of the fused one shown by "
                        "default. Off by default: it DOUBLES the per-tick ResNet18 forward "
                        "passes (6/tick at 5Hz = 30/s instead of 3/tick = 15/s) -- real CPU "
                        "load when run on the robot's own CPU (--robot_hostname localhost), "
                        "which was observed to starve zzk_api_server's wrist-camera "
                        "stereo-depth sync (its 1s liveness timeout) enough to make both "
                        "wrist images disappear from status entirely. Turn this on only when "
                        "you actually need the per-camera diagnostic.")
    # --- log mode ---
    p.add_argument("--rate", type=float, default=5.0, help="[log] Print rate (Hz).")
    p.add_argument("--no_save", action="store_true",
                   help="[log] Don't save readings to disk / auto-plot -- print only.")
    # --- shared ---
    p.add_argument("--duration", type=float, default=0.0,
                   help="Seconds to run; 0 = until Ctrl+C / window close.")
    return p.parse_args()


def _print_status_sanity_check(task: str, reward_cfg, raw_status: dict, arm: str) -> None:
    """Confirms the raw ZZK status actually carries what this task's reward needs
    (must read the RAW status here -- env.get_observation() returns the
    STRUCTURED obs, nested differently)."""
    if task == "pick":
        frame_key = {
            "sensor": "wrench",
            "gripper_tip": "wrench_at_gripper_tip",
            "gripper_tip_in_chassis": "wrench_at_gripper_tip_in_chassis",
        }.get(reward_cfg.frame, reward_cfg.frame)
        wrench = raw_status.get(frame_key)
        wrench_shape = np.asarray(wrench).shape if wrench is not None else "n/a"
        print(f"[status] raw '{frame_key}' shape = {wrench_shape}")
    else:
        pose_key = f"gripper_tip_T_{arm}_arm_force_sensor"
        pose = raw_status.get(pose_key)
        if pose is None:
            print(f"[status] raw '{pose_key}' MISSING -- needs the mmt_zebase "
                  "F/T-sensor-pose exposure change (branch \"yan\") built and "
                  "deployed; gripper_tip_wrench_buffer() will read None and "
                  "success_probability() will stay 0.0 the whole run.")
        else:
            print(f"[status] raw '{pose_key}' = {np.asarray(pose).tolist()}")

    # 200 Hz sensor-frame F/T ring buffer accumulated server-side BETWEEN ZZK API
    # status ticks (camera-framerate-gated, here ~5 Hz) -- capped at
    # kMaxWrenchMeasurements=40, so ~(200/tick_rate) samples/tick is expected.
    buf = raw_status.get(f"{arm}_arm_wrench_buffer")
    n = raw_status.get("num_wrench_measurements")
    buf_shape = np.asarray(buf).shape if buf is not None else "n/a"
    print(f"[status] '{arm}_arm_wrench_buffer' shape = {buf_shape}  "
          f"num_wrench_measurements = {n!r} (cap=40)")


# Frame sizes the fusion models were trained on (data/place_large_cam raw episodes): the crop boxes
# are in these pixels, so a different live size would silently crop the wrong region.
EXPECTED_FRAME_SHAPES = {"rgb": (1024, 1280, 3), "rgb_left_wrist": (512, 640, 3),
                         "rgb_right_wrist": (512, 640, 3)}


def _print_camera_sanity_check(reward: PlaceFusionSuccessClassifier, raw_status: dict) -> None:
    """The fusion reward's three cameras: present, the size the crop boxes were chosen on, and the
    boxes inside the frame."""
    predictor = reward._predictor
    for cam in predictor.cameras:
        frame = raw_status.get(cam)
        if frame is None or getattr(frame, "size", 0) == 0:
            print(f"[camera] '{cam}' MISSING in the status -- the reward stays 0.0 until it appears.")
            continue
        shape = tuple(np.asarray(frame).shape)
        expected = EXPECTED_FRAME_SHAPES.get(cam)
        x0, y0, x1, y1 = predictor.rois[cam]
        ok = shape == expected and x1 <= shape[1] and y1 <= shape[0]
        print(f"[camera] '{cam}' shape = {shape} (trained on {expected}), crop box = "
              f"{(x0, y0, x1, y1)}  {'ok' if ok else 'MISMATCH -- the crop box would not match the training frames'}")


def _print_timing_summary(reward_ms: list, timestamps: list, period: float) -> None:
    """Reward compute time per step against the control budget, and how the status stream was read."""
    if not reward_ms:
        return
    ms = np.asarray(reward_ms)
    budget = 1e3 * period
    gaps = np.diff(np.asarray(timestamps, np.float64)) * 1e-9
    print(f"[timing] reward step over {len(ms)} ticks: mean {ms.mean():.0f} ms, p95 {np.percentile(ms, 95):.0f} ms, "
          f"max {ms.max():.0f} ms (budget {budget:.0f} ms at {RATE_HZ:g} Hz); "
          f"{100 * (ms > budget).mean():.0f}% of ticks over the budget")
    if len(gaps):
        print(f"[status] gap between the statuses read: mean {gaps.mean():.2f} s, max {gaps.max():.2f} s; "
              f"same status read twice {int((gaps == 0).sum())}x, statuses skipped (gap > 1.5 periods) "
              f"{int((gaps > 1.5 * period).sum())}x")


DASHBOARD_WINDOW_S = 30.0   # seconds of history in the fusion dashboard's plots


def run_live(args, cfg: dict, reward, reward_cfg, env) -> None:
    """--mode live: on-screen camera + prediction + force/torque overlay.

    With the fusion reward (the default for place_large_cam): ONE window -- left wrist, head, right
    wrist side by side (the crop boxes drawn), a rolling plot of hole A / B with the success threshold,
    and the raw per-step success status as a step trace; --record writes that window.

    With --vision-run-dir: THREE per-camera windows (left/head/right) instead of
    the single --camera one. Each shows that camera's OWN single-camera
    prediction (the other two cameras' blocks zeroed -- an ablation view, using
    ImageSuccessPredictor's existing missing-camera robustness), plus the fused
    all-3-camera prediction and the --task reward's own F/T-based prediction as
    extra rows, so all three information sources are visible side by side.
    --record is not supported in this mode (no single frame to write)."""
    arm = cfg["arm"]
    period = 1.0 / RATE_HZ
    t0 = time.time()

    # The fusion reward (pose + vision + F/T) takes over the 3-camera windows from the pure-vision
    # classifier: same layout, but it shows the reward the env actually uses.
    fusion = reward if isinstance(reward, PlaceFusionSuccessClassifier) else None
    vision = (None if fusion is not None else
              ImageSuccessPredictor(args.vision_run_dir) if args.vision_run_dir else None)
    view = fusion._predictor if fusion is not None else vision   # has .cameras / .rois / .hole_names
    writer = None   # lazily opened once we know the frame size (single-camera mode only)
    def show(window: str, image) -> None:
        if not args.no_display:
            cv2.imshow(window, image)

    reward_ms: list = []     # per-tick reward compute time
    timestamps: list = []    # zzk timestamp of every status read

    if view is None:
        camera_key = CAMERA_NAME_TO_KEY[args.camera]
        window = "live_success_reward"
        if not args.no_display:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    else:
        prefix = "fusion" if fusion is not None else "vision"
        print(f"[{prefix}] loaded {fusion and 'the fusion reward' or args.vision_run_dir}  "
              f"cameras={view.cameras}  holes={view.hole_names}")
        if fusion is not None:
            # One window: left wrist | head | right wrist (whichever of them the model uses).
            dash_window = "fusion_reward"
            dash_order = [c for c in ("rgb_left_wrist", "rgb", "rgb_right_wrist") if c in view.cameras]
            dash_order += [c for c in view.cameras if c not in dash_order]
            if not args.no_display:
                cv2.namedWindow(dash_window, cv2.WINDOW_NORMAL)
            history_len = int(DASHBOARD_WINDOW_S * RATE_HZ)
            hist_t, hist_probs, hist_success = (deque(maxlen=history_len) for _ in range(3))
        else:
            windows = {cam: f"{prefix}_{CAMERA_KEYS[cam]}" for cam in view.cameras}
            for w in windows.values():
                if not args.no_display:
                    cv2.namedWindow(w, cv2.WINDOW_NORMAL)
            if args.record is not None:
                print("[vision] --record is ignored in 3-window vision mode.")

    try:
        while True:
            tick_start = time.time()
            status = env.zzk_client.receive_status()
            timestamps.append(status.get("timestamp", 0))
            t_reward = time.perf_counter()
            prob = reward.success_probability(status)
            decided = reward.is_success(status)
            reward_ms.append(1e3 * (time.perf_counter() - t_reward))
            if len(reward_ms) % int(5 * RATE_HZ) == 0:
                _print_timing_summary(reward_ms[-int(5 * RATE_HZ):], timestamps[-int(5 * RATE_HZ):], period)

            if view is None:
                rgb = status.get(camera_key)
                wrench6 = get_wrench_for_display(args.task, reward, status, arm, args.wrench_frame)

                if rgb is not None and getattr(rgb, "size", 0) > 0:
                    frame = render_frame(np.asarray(rgb), prob, decided, wrench6,
                                         args.wrench_frame, reward_cfg.force_max, reward_cfg.torque_max,
                                         threshold=reward_cfg.success_prob_threshold)
                    show(window, frame)

                    if args.record is not None and writer is None:
                        out_path = Path(args.record)
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        h, w = frame.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*args.fourcc)
                        writer = cv2.VideoWriter(str(out_path), fourcc, RATE_HZ, (w, h))
                        print(f"[record] -> {out_path}")
                    if writer is not None:
                        writer.write(frame)
                else:
                    print(f"[WARNING] no frame for camera '{args.camera}' this tick "
                          "(rows/cols invalid or camera disabled).")
            elif fusion is not None:
                holes = np.asarray(reward.hole_probabilities(status), np.float64)
                hist_t.append(time.time())
                hist_probs.append(holes)
                hist_success.append(bool(decided))
                header = ("SUCCESS HELD" if decided else "success not held") + "   " + "   ".join(
                    f"{n}={p:.2f}" for n, p in zip(fusion.hole_names, holes))
                footer = (f"min {prob:.2f}  mean {reward.reward(status):.2f}  "
                          f"(success: min >= {reward_cfg.success_prob_threshold:.2f} for "
                          f"{reward.success_window} steps)   reward step {reward_ms[-1]:.0f} ms")
                missing = [c for c in dash_order if status.get(c) is None]
                if missing:
                    print(f"[WARNING] no frame for camera(s) {missing} this tick.")
                dash = render_fusion_dashboard(
                    [(CAMERA_KEYS[c], status.get(c), view.rois.get(c)) for c in dash_order],
                    hist_t, hist_probs, hist_success, list(fusion.hole_names),
                    reward_cfg.success_prob_threshold, window_s=DASHBOARD_WINDOW_S,
                    header=header, footer=footer)
                show(dash_window, dash)
                if args.record is not None and writer is None:
                    out_path = Path(args.record)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    h, w = dash.shape[:2]
                    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*args.fourcc),
                                             RATE_HZ, (w, h))
                    print(f"[record] -> {out_path}")
                if writer is not None:
                    writer.write(dash)
            else:
                frames = {cam: np.asarray(status[cam]) for cam in vision.cameras
                         if status.get(cam) is not None and getattr(status[cam], "size", 0) > 0}
                print(f"[vision] {len(frames)}/{len(vision.cameras)} camera(s) present this "
                      f"tick: {sorted(frames.keys())}")
                fused = vision.predict(frames) if frames else {n: 0.0 for n in vision.hole_names}
                for cam, window in windows.items():
                    rgb = frames.get(cam)
                    if rgb is None:
                        print(f"[WARNING] no frame for camera '{cam}' this tick.")
                        continue
                    if args.vision_solo_view:
                        shown = vision.predict({cam: rgb})
                        title = CAMERA_KEYS[cam]
                        extra = ([("fused (3 cam)", None)] + list(fused.items())
                                + [("F/T reward", prob)])
                    else:
                        shown = fused
                        title = f"{CAMERA_KEYS[cam]} (fused)"
                        extra = [("F/T reward", prob)]
                    out = render_holes_frame(rgb, shown, roi=vision.rois.get(cam),
                                             title=title, extra_lines=extra)
                    show(window, out)

            key = 0 if args.no_display else cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.duration and (time.time() - t0) >= args.duration:
                break
            time.sleep(max(0.0, period - (time.time() - tick_start)))   # a fixed 5 Hz loop, like training
    finally:
        _print_timing_summary(reward_ms, timestamps, period)
        if writer is not None:
            writer.release()
            print(f"[record] saved -> {args.record}")
        cv2.destroyAllWindows()


def run_log(args, cfg: dict, reward, reward_cfg, env) -> None:
    """--mode log: numeric CSV + printed table, auto-plotted at the end.
    --vision-run-dir is NOT supported here yet (live mode only, for now)."""
    if args.vision_run_dir:
        print("[vision] --vision-run-dir is only supported in --mode live for now; ignoring it.")
    arm = cfg["arm"]
    part_name = f"{arm}_arm"
    fieldnames, row_fn = ((PICK_FIELDNAMES, pick_row) if args.task == "pick"
                          else (PLACE_FIELDNAMES, place_row))

    if args.task == "pick":
        print(f"\n[baseline] capturing tared fz baseline for arm='{arm}' — "
              f"ENSURE THE GRIPPER IS EMPTY NOW.")
    else:
        print(f"\n[reset] clearing PlaceSuccessClassifier state "
              f"(pose history + StatefulGRU hidden state) for arm='{arm}'...")
    status = env.zzk_client.receive_status()   # RAW status = reward input
    reward.reset(status)
    if args.task == "pick":
        print(f"[baseline] fz0 = {reward._baseline!r}  frame={reward_cfg.frame}  "
              f"gripper={reward_cfg.gripper}\n")
    time.sleep(2)

    period = 1.0 / args.rate
    t0 = time.time()

    csv_file = writer = save_path = None
    if not args.no_save:
        # Always this same tests/ folder's outputs/ subfolder — no path to configure.
        save_path = output_path(f"success_reward_{cfg['robot']}_{args.task}_{arm}_"
                                f"{datetime.now():%Y%m%d_%H%M%S}.csv")
        csv_file = open(save_path, "w", newline="")
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        csv_file.flush()
        meta_path = save_path.with_suffix(".meta.json")
        with open(meta_path, "w") as f:
            json.dump({
                "source_script": Path(__file__).name,   # which script produced this dataset
                "task": args.task,
                "robot": cfg["robot"], "robot_hostname": cfg["robot_hostname"],
                "robot_port": cfg["robot_port"], "arm": arm,
                "started_wall_time": t0,   # unix epoch at t=0 -- sync point for a video
                "reward_config": dataclasses.asdict(reward_cfg),
            }, f, indent=2)
        print(f"[save] readings -> {save_path}")
        print(f"[save] metadata -> {meta_path}\n")

    header_printed = False
    while True:
        status = env.zzk_client.receive_status()
        t = time.time() - t0
        row = row_fn(reward, status, t, arm, part_name)

        if writer is not None:
            writer.writerow(row)
            csv_file.flush()   # Ctrl+C kills abruptly (SIG_DFL) -- flush every row, not on close

        if not header_printed:
            print("\n" + "  ".join(f"{k:>16s}" for k in fieldnames))
            header_printed = True
        print("  ".join(f"{_fmt(row[k]):>16s}" for k in fieldnames))

        if args.duration and t >= args.duration:
            break
        time.sleep(period)

    if csv_file is not None:
        csv_file.close()

    if save_path is not None:
        # Lazy import: only needed here, and plot_success_reward.py itself loads
        # THIS file by path (its filename starts with a digit, not a valid module
        # name for a normal `import`) to reuse PICK_FIELDNAMES/PICK_PLOT_SPEC/etc.
        # -- doing this import at module level here would load this file twice.
        from plot_success_reward import plot_csv
        png_path = plot_csv(save_path, task=args.task)
        print(f"\n[plot] {save_path} -> {png_path}")


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)  # CLI > env > src/ptr/config/robots.yaml > default
    if cfg["robot"] == "loopback":
        print("[WARNING] --robot loopback is a KINEMATIC sim (no contact physics) -- "
              "the force/wrench-based reward signal will read ~0 the whole time. "
              "Useful only as a structural smoke test (loads/runs without crashing, "
              "shapes line up), not for validating the actual grasp/place signal. "
              "Pass a real --robot profile to see it move.")

    arm = cfg["arm"]
    print(f"[robot] {cfg['robot']} @ {cfg['robot_hostname']}:{cfg['robot_port']} "
          f"arm={arm} task={args.task} mode={args.mode}")

    fusion_run_dir = (None if args.fusion_run_dir == "config"
                      else args.fusion_run_dir or TEST_FUSION_RUN_DIR.get(args.task))
    reward, reward_cfg = build_reward(args.task, arm, use_fusion=not args.no_fusion,
                                      fusion_run_dir=fusion_run_dir)
    print(f"[config] {type(reward_cfg).__name__} = {reward_cfg}")
    if isinstance(reward, PlaceFusionSuccessClassifier):
        print(f"[fusion] model folder loaded: {reward_cfg.run_dir}"
              + ("  (test override; the task config is unchanged)" if fusion_run_dir else "  (the task config's model)"))

    # Auto-resolve the vision classifier from the task's own config (no
    # --vision-run-dir needed for e.g. --task place_middle_cam) unless the CLI
    # flag explicitly overrides it, or --no-vision disables it outright.
    if args.vision_run_dir is None and not args.no_vision:
        vision_cfg = getattr(PLACE_CONFIGS.get(args.task), "VISION_DEFAULT", None)
        if vision_cfg is not None and vision_cfg.run_dir is not None:
            args.vision_run_dir = vision_cfg.run_dir
            print(f"[vision] task '{args.task}' VISION_DEFAULT.run_dir -> {args.vision_run_dir}")
    elif args.no_vision:
        args.vision_run_dir = None
    env = MmtOnlineRlEnv(
        MmtEnvConfig(arm=arm), fake_env=False, reward_fn=reward,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
    )

    raw_status = env.zzk_client.receive_status()
    _print_status_sanity_check(args.task, reward_cfg, raw_status, arm)
    if isinstance(reward, PlaceFusionSuccessClassifier):
        _print_camera_sanity_check(reward, raw_status)
    time.sleep(2)

    # Both rewards read the F/T sensor: PickSuccessClassifier thresholds a
    # SOFTWARE baseline (fz captured at reset()) against force_threshold=1N --
    # a tight logistic, and a stale hardware offset defeats it outright (the
    # gripper-close gate is a magnetic gripper's commanded-state proxy, not a
    # true contact signal, so force alone must be trustworthy or "success"
    # fires as soon as you close on nothing). PlaceSuccessClassifier's causal
    # wrench high-pass is more forgiving of a stale offset (it walks its own
    # EMA baseline from the first sample), but the trained checkpoint saw
    # episodes where mmt_zebase's own task state machine tares the F/T sensor
    # at the start of each attempt -- an untared sensor is still off-distribution
    # from what it was trained on. Block here exactly like MmtOnlineRlPickEnv
    # does, for either task.
    print(
        "\n" + "=" * 72 +
        "\n  Please TARE the force/torque sensor now (gripper unloaded, no "
        "contact)."
        "\n" + "=" * 72)
    while input("F/T sensor tared? type 'yes' to continue: ").strip().lower() != "yes":
        pass

    if args.mode == "live":
        status = env.zzk_client.receive_status()
        reward.reset(status)
        if args.task == "pick":
            print(f"[baseline] fz0 = {reward._baseline!r}  frame={reward_cfg.frame}  "
                  f"gripper={reward_cfg.gripper}\n")
        run_live(args, cfg, reward, reward_cfg, env)
    else:
        run_log(args, cfg, reward, reward_cfg, env)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
