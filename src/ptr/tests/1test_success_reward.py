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
      --record PATH.mp4 to also save a video (off by default).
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
-- edit those files to change behavior. PickEnv/PlaceEnv build their own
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

from src.ptr.config import pick_config, place_config
from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import CAMERA_KEYS, MmtEnvConfig, MmtOnlineRlEnv
from src.ptr.rewards.pick.pick_success_classifier_state import PickSuccessClassifier
from src.ptr.rewards.place.place_success_classifier_state import PlaceSuccessClassifier
from src.ptr.tests._common import SOURCE_NAMES, output_path

# CAMERA_KEYS is {raw_status_key: friendly_name}; we want the inverse for CLI lookup.
CAMERA_NAME_TO_KEY = {name: key for key, name in CAMERA_KEYS.items()}
WRENCH_ARM_ROW = {"left": 0, "right": 1}

RATE_HZ = 5.0   # live mode's fixed render rate -- matches the ZZK control rate
                # everywhere else in ptr. log mode keeps its own --rate (below).

GREEN_BGR = (0, 200, 0)
RED_BGR = (0, 0, 220)
WHITE_BGR = (255, 255, 255)
BLACK_BGR = (0, 0, 0)
BAR_BG = (60, 60, 60)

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


def build_reward(task: str, arm: str):
    """Construct this task's reward from src/ptr/config/{pick,place}_config.py --
    the SAME dataclass PickEnv/PlaceEnv build their own reward_fn from. Returns
    (reward, cfg): cfg carries display-only settings too (force_max/torque_max
    for live mode's bars), so those don't need their own CLI flags."""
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
    cfg = place_config.DEFAULT
    reward = PlaceSuccessClassifier(
        arm=arm, checkpoint_path=cfg.checkpoint_path, device=cfg.device,
        success_prob_threshold=cfg.success_prob_threshold,
        success_window=cfg.success_window,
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


def _draw_text(canvas, text, org, scale, colour, thickness):
    """Text with a dark outline for readability over any background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, org, font, scale, BLACK_BGR, thickness + 3, cv2.LINE_AA)
    cv2.putText(canvas, text, org, font, scale, colour, thickness, cv2.LINE_AA)


def _draw_bar(canvas, x0, x1, y0, y1, fill_frac, fill_colour, tick_frac=None):
    cv2.rectangle(canvas, (x0, y0), (x1, y1), BAR_BG, -1)
    fill_w = int((x1 - x0) * np.clip(fill_frac, 0.0, 1.0))
    if fill_w > 0:
        cv2.rectangle(canvas, (x0, y0), (x0 + fill_w, y1), fill_colour, -1)
    if tick_frac is not None:
        tx = x0 + int((x1 - x0) * np.clip(tick_frac, 0.0, 1.0))
        cv2.line(canvas, (tx, y0 - 2), (tx, y1 + 2), WHITE_BGR, 2)


def render_frame(rgb: np.ndarray, prob: float, decided: bool,
                 wrench6: np.ndarray | None, wrench_frame: str,
                 force_max: float, torque_max: float, side_border: int = 6) -> np.ndarray:
    """One annotated live-mode frame (BGR): the camera image with a thin coloured
    side/bottom border (green once ``decided``), plus a dedicated TOP INFO PANEL
    (its own rows, sized to what's actually drawn in it -- NOT squeezed into a
    thin decorative border like
    libs/insertion_detection/scripts/generate_inference_video.py's single bottom
    bar, which is too short to also hold force/torque bars) containing the
    label, probability text + bar, and (if ``wrench6`` is available this tick)
    force and torque bars.
    """
    H, W, _ = rgb.shape
    sb = side_border
    scale = max(0.5, W / 640)
    thick = max(1, int(W / 400))
    row_h = int(30 * scale)
    bar_h = max(10, int(14 * scale))
    pad = max(4, int(8 * scale))

    # top_h MUST equal the sum of every increment the drawing loop below adds to `y`
    # -- computed here from the same (pad, row_h, bar_h) terms, not a separately
    # hand-derived number, so the two can't drift apart and clip the last row.
    top_h = 3 * pad + row_h + bar_h                    # gap + label/prob row + gap + prob bar (+ trailing gap)
    if wrench6 is not None:
        top_h += 3 * pad + row_h + 2 * bar_h           # + FT text row + gap + force bar + gap + torque bar (+ gap)

    border_colour = GREEN_BGR if decided else RED_BGR
    canvas_w = W + 2 * sb
    canvas = np.full((top_h + H + sb, canvas_w, 3), border_colour, dtype=np.uint8)
    canvas[:top_h, :] = (40, 40, 40)   # top panel background (distinct from the side/bottom accent)
    canvas[top_h:top_h + H, sb:sb + W] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    x0, x1 = pad, canvas_w - pad
    y = pad

    # Row 1: label (left) + P=... (right), sharing one text row.
    label_text = "SUCCESS" if decided else "..."
    _draw_text(canvas, label_text, (x0, y + row_h - pad), scale, border_colour, thick)
    prob_text = f"P={prob:.2f}"
    (tw, _), _ = cv2.getTextSize(prob_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    _draw_text(canvas, prob_text, (x1 - tw, y + row_h - pad), scale, WHITE_BGR, thick)
    y += row_h + pad

    # Row 2: probability bar.
    _draw_bar(canvas, x0, x1, y, y + bar_h, prob, GREEN_BGR if prob >= 0.5 else RED_BGR,
             tick_frac=0.5)
    y += bar_h + pad

    # Rows 3-4: force/torque bars -- only drawn (and only counted into top_h above)
    # when this tick actually has a wrench reading.
    if wrench6 is not None:
        force_mag = float(np.linalg.norm(wrench6[:3]))
        torque_mag = float(np.linalg.norm(wrench6[3:]))
        ft_text = f"|F|={force_mag:5.1f}N  |T|={torque_mag:5.2f}Nm  ({wrench_frame})"
        _draw_text(canvas, ft_text, (x0, y + row_h - pad), scale * 0.85, WHITE_BGR, thick)
        y += row_h + pad
        _draw_bar(canvas, x0, x1, y, y + bar_h, force_mag / max(force_max, 1e-6), WHITE_BGR)
        y += bar_h + pad
        _draw_bar(canvas, x0, x1, y, y + bar_h, torque_mag / max(torque_max, 1e-6), WHITE_BGR)
        y += bar_h + pad

    assert y <= top_h, f"render_frame layout overflow: y={y} > top_h={top_h}"
    return canvas


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--task", default="place", choices=["pick", "place"],
                   help="Which reward to test/visualize. Tuning lives in "
                        "src/ptr/config/{pick,place}_config.py.")
    p.add_argument("--mode", default="live", choices=["live", "log"],
                   help="'live' (default): on-screen camera overlay. "
                        "'log': CSV + printed table, auto-plotted at the end.")
    # --- live mode ---
    p.add_argument("--camera", default="head", choices=sorted(CAMERA_NAME_TO_KEY),
                   help="[live] Which camera feed to overlay onto.")
    p.add_argument("--wrench-frame", default="chassis", choices=["gripper_tip", "chassis"],
                   help="[live] Frame for the displayed force/torque bars.")
    p.add_argument("--record", default=None,
                   help="[live] Path to also save an MP4 (default: off -- on-screen only).")
    p.add_argument("--fourcc", default="mp4v", help="[live] VideoWriter FourCC codec.")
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


def run_live(args, cfg: dict, reward, reward_cfg, env) -> None:
    """--mode live: on-screen camera + prediction + force/torque overlay."""
    arm = cfg["arm"]
    camera_key = CAMERA_NAME_TO_KEY[args.camera]
    window = "live_success_reward"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    writer = None   # lazily opened once we know the frame size
    period = 1.0 / RATE_HZ
    t0 = time.time()

    try:
        while True:
            status = env.zzk_client.receive_status()
            rgb = status.get(camera_key)
            prob = reward.success_probability(status)
            decided = reward.is_success(status)
            wrench6 = get_wrench_for_display(args.task, reward, status, arm, args.wrench_frame)

            if rgb is not None and getattr(rgb, "size", 0) > 0:
                frame = render_frame(np.asarray(rgb), prob, decided, wrench6,
                                     args.wrench_frame, reward_cfg.force_max, reward_cfg.torque_max)
                cv2.imshow(window, frame)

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

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if args.duration and (time.time() - t0) >= args.duration:
                break
            time.sleep(period)
    finally:
        if writer is not None:
            writer.release()
            print(f"[record] saved -> {args.record}")
        cv2.destroyAllWindows()


def run_log(args, cfg: dict, reward, reward_cfg, env) -> None:
    """--mode log: numeric CSV + printed table, auto-plotted at the end."""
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

    reward, reward_cfg = build_reward(args.task, arm)
    print(f"[config] {type(reward_cfg).__name__} = {reward_cfg}")
    env = MmtOnlineRlEnv(
        MmtEnvConfig(arm=arm), fake_env=False, reward_fn=reward,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
    )

    raw_status = env.zzk_client.receive_status()
    _print_status_sanity_check(args.task, reward_cfg, raw_status, arm)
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
