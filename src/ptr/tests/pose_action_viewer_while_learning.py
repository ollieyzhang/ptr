#!/usr/bin/env python3
"""
Live pose/action debug viewer for ONLINE RL TRAINING (place task), running in
its OWN process.

Companion to reward_viewer_while_learning.py (same design AND same drawing
toolkit -- OpenCV, not matplotlib: this used to be a matplotlib/TkAgg viewer,
but TkAgg needs the system `python3-tk` package, which isn't installed here
and isn't a dependency this project otherwise needs -- see cv2, which every
other live viewer in this file's family (reward_viewer_while_learning.py,
tests/1test_success_reward.py's --mode live) already uses, so switching to it
adds nothing new). This has NO robot/ZZK connection of its own and NEVER
recomputes anything -- it only draws whatever PlaceEnv already computed and
published this tick, see
envs/mmt_online_rl_place_env.py::_maybe_publish_pose_action_frame. That is
what keeps the training process's 5 Hz control loop unaffected by rendering,
no matter how slow, absent, or crashed this viewer is.

Reuses reward_ipc's RewardVizPublisher/RewardVizSubscriber directly (a
DIFFERENT socket address than the reward stream, see
envs/mmt_online_rl_place_env.py::POSE_ACTION_VIZ_ADDRESS) -- those classes are
already fully generic (any picklable dict payload), not reward-specific in
behavior, only in name.

Enabled by default (PlaceEnv(visualize_pose_action=True), the default) -- no
config change needed on the training side to turn this viewer on. This viewer
can be started before, during, or after the training process -- it blocks/
retries the connection either way (see RewardVizSubscriber.recv()).

Shows (same XyYawPanel as tests/7test_teleop_within_state_range.py -- that
script's live, no-policy pre-check viewer for this SAME safety box):
  - Top-down (x, y) trail of the gripper-tip pose in EEF-TARGET frame (see
    PlaceEnv.assemble_state's docstring for what that frame is and why), with
    a reference RECTANGLE for x/y marking the position half of
    _within_state_range()'s safety box (per-axis lo/hi, so it can be
    asymmetric), relative to the eef-target frame's own origin
    (DEMONSTRATED_CHASSIS_T_EEF_TARGET, the recorded successful-insertion pose).
  - A yaw needle + a reference wedge (the task's orientation_range) -- the
    orientation half of that same box.
  - A narrow side panel for z: the box's z lo..hi around the eef-target frame's
    z=0 origin, with a horizontal line marking the CURRENT z -- same vertical
    meters-per-pixel scale as the XY panel.

The box and wedge are read from ``--task``'s config (src/ptr/config/
place_<size>_config.py::STATE_RANGE_DEFAULT) -- the SAME single definition the
task's env enforces -- via a plain import of that (light, dataclass-only) config
module, so this viewer still never imports the env/jax. --state_range /
--orientation_range remain as optional overrides. Restart the viewer after editing
the config (it reads it once at startup).
  - z, roll/pitch/yaw (degrees) of that same pose.
  - The twist actually sent this tick (chassis frame, post safety-zeroing).
  - state_in_range / expert_control / mobile_base_calibration_valid flags,
    color-coded green (OK) / red (tripped or invalid) -- the SAME
    state_in_range bool also colours the square/wedge/needle/trail-dot in the
    XY panel (this viewer only ever receives that one combined flag from the
    training process, not separate position/orientation flags).

Usage:
    uv run python src/ptr/tests/pose_action_viewer_while_learning.py --task place_large
    uv run python src/ptr/tests/pose_action_viewer_while_learning.py --task place_large \
        --address /tmp/my_run_pose_action.sock --trail 200
    # --state_range R (symmetric +-R cube) / --orientation_range RAD override the config.
"""
import argparse
import importlib
import signal
import sys
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.reward_ipc import RewardVizSubscriber
from src.ptr.tests._common import info, ok

# Matches envs/mmt_online_rl_place_env.py::POSE_ACTION_VIZ_ADDRESS's default --
# duplicated here (a plain string constant, not imported) so this viewer never
# needs to import the task module itself: that would pull in flax/jax/torch,
# heavy dependencies a lightweight viewer process has no other reason to need.
DEFAULT_ADDRESS = "/tmp/ptr_place_pose_action_viz.sock"

# BGR (OpenCV convention), matching rewards/reward_render.py's palette.
BLACK_BGR = (0, 0, 0)
WHITE_BGR = (255, 255, 255)
GREY_BGR = (96, 96, 96)
GRID_BGR = (55, 55, 55)
GREEN_BGR = (0, 176, 0)
RED_BGR = (0, 0, 208)
TRAIL_BGR = (196, 114, 68)   # matplotlib's old "#4472c4", swapped to BGR

PLOT_SIZE = 520     # px, square XY panel
Z_PANEL_WIDTH = 160  # px, narrow side panel for z
INFO_WIDTH = 420    # px, right-hand text panel
MARGIN = 24         # px, XY panel border kept clear of the plotted range


def _draw_text(canvas, text, org, scale, colour, thickness=1):
    """Text with a dark outline for readability over any background -- same
    approach as rewards/reward_render.py's helper of the same name."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, org, font, scale, BLACK_BGR, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, font, scale, colour, thickness, cv2.LINE_AA)


def _flag_line(canvas, x, y, label, value_ok):
    text = f"{label}: {'OK' if value_ok else 'TRIPPED'}"
    _draw_text(canvas, text, (x, y), 0.55, GREEN_BGR if value_ok else RED_BGR)


def resolve_state_range(task, state_range=None, orientation_range=None):
    """(lo[3], hi[3], orientation_range) of the safety box to draw: read from the task
    config's STATE_RANGE_DEFAULT (what the env enforces); an explicit ``state_range``
    (symmetric +-R cube) or ``orientation_range`` overrides the config value."""
    cfg = importlib.import_module(f"src.ptr.config.{task}_config").STATE_RANGE_DEFAULT
    lo = np.asarray(cfg.position_lo, np.float64)
    hi = np.asarray(cfg.position_hi, np.float64)
    if state_range is not None:
        lo, hi = np.full(3, -float(state_range)), np.full(3, float(state_range))
    orient = cfg.orientation_range if orientation_range is None else float(orientation_range)
    return lo, hi, orient


def plot_half_range(lo, hi):
    """Half-range (m) of the XY/Z panels: 2.5x the box's farthest edge from the origin
    (never below 0.05) -- ONE value shared by both panels so they keep the same scale."""
    return max(float(np.max(np.abs(np.concatenate([lo, hi])))) * 2.5, 0.05)


class XyYawPanel:
    """Top-down (x, y) trail + yaw needle, drawn on a fixed PLOT_SIZE square
    canvas. SAME panel as tests/7test_teleop_within_state_range.py's own
    XyYawPanel (that script's live, no-policy pre-check viewer for this SAME
    safety box) -- world (x, y) in meters, +x right/+y up (image rows increase
    downward, so y is negated on the way to pixel space) -> pixel (px, py),
    origin at the canvas center = DEMONSTRATED_CHASSIS_T_EEF_TARGET's own
    origin (identity orientation). Redrawn from scratch each tick
    (state_range/orientation_range/trail length are fixed for the life of the
    process) -- cheap at this canvas size and 5 Hz-ish publish rate.

    Unlike that script (which recomputes position and orientation separately
    from raw status and so has two independent in-range flags), this viewer
    only ever receives ONE combined state_in_range flag from the training
    process (see _maybe_publish_pose_action_frame) -- so a single ``in_range``
    bool colours the square/wedge/needle/trail-dot here."""

    def __init__(self, lo, hi, orientation_range: float, trail_len: int, lim: float):
        self.lim = lim
        self.trail: deque = deque(maxlen=trail_len)
        self.half = PLOT_SIZE // 2
        self.scale = (self.half - MARGIN) / self.lim   # px per meter
        self.lo = np.asarray(lo, np.float64)
        self.hi = np.asarray(hi, np.float64)
        self.orientation_range = orientation_range
        self.needle_len_px = self.half - MARGIN

    def _to_px(self, x: float, y: float) -> tuple[int, int]:
        return (int(round(self.half + x * self.scale)),
                int(round(self.half - y * self.scale)))

    def render(self, x: float, y: float, yaw: float, in_range: bool) -> np.ndarray:
        self.trail.append((x, y))
        canvas = np.full((PLOT_SIZE, PLOT_SIZE, 3), 30, dtype=np.uint8)

        # Light grid at +/-25%/50%/75% of the plotted range.
        for frac in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            gx, _ = self._to_px(frac * self.lim, 0.0)
            _, gy = self._to_px(0.0, frac * self.lim)
            cv2.line(canvas, (gx, 0), (gx, PLOT_SIZE), GRID_BGR, 1)
            cv2.line(canvas, (0, gy), (PLOT_SIZE, gy), GRID_BGR, 1)

        # Axes through the origin.
        cv2.line(canvas, (self.half, 0), (self.half, PLOT_SIZE), GREY_BGR, 1)
        cv2.line(canvas, (0, self.half), (PLOT_SIZE, self.half), GREY_BGR, 1)

        # Position half of the safety box: the x/y RECTANGLE lo..hi (position is boxed
        # per-axis in _within_state_range(), not a radius; may be asymmetric about
        # the origin). +y is up, so the top edge is hi_y.
        top_left = self._to_px(self.lo[0], self.hi[1])
        bottom_right = self._to_px(self.hi[0], self.lo[1])
        if bottom_right[0] > top_left[0] and bottom_right[1] > top_left[1]:
            cv2.rectangle(canvas, top_left, bottom_right, GREY_BGR, 1, cv2.LINE_AA)

        # Origin crosshair (DEMONSTRATED_CHASSIS_T_EEF_TARGET's own origin).
        cv2.drawMarker(canvas, (self.half, self.half), WHITE_BGR,
                       cv2.MARKER_CROSS, 14, 2)

        # Orientation half of the safety box: a wedge at +/-ORIENTATION_RANGE
        # around the eef-target frame's own (identity) yaw reference.
        deg = np.degrees(self.orientation_range)
        wedge_colour = GREEN_BGR if in_range else RED_BGR
        cv2.ellipse(canvas, (self.half, self.half),
                   (self.needle_len_px, self.needle_len_px), 0, -deg, deg,
                   wedge_colour, 1, cv2.LINE_AA)

        # Yaw needle.
        tip = (int(round(self.half + self.needle_len_px * np.cos(yaw))),
               int(round(self.half - self.needle_len_px * np.sin(yaw))))
        needle_colour = GREEN_BGR if in_range else RED_BGR
        cv2.line(canvas, (self.half, self.half), tip, needle_colour, 2, cv2.LINE_AA)

        # Trail, oldest-first, then the current point on top.
        pts = [self._to_px(px, py) for px, py in self.trail]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], TRAIL_BGR, 1, cv2.LINE_AA)
        if pts:
            pos_colour = GREEN_BGR if in_range else RED_BGR
            cv2.circle(canvas, pts[-1], 5, pos_colour, -1, cv2.LINE_AA)

        _draw_text(canvas, "gripper-tip [x, y, yaw], top-down (eef-target frame)",
                  (8, 20), 0.5, WHITE_BGR)
        _draw_text(canvas, f"x[{self.lo[0]:+.3f},{self.hi[0]:+.3f}] y[{self.lo[1]:+.3f},"
                          f"{self.hi[1]:+.3f}] m  wedge +/-{deg:.1f} deg",
                   (8, PLOT_SIZE - 10), 0.42, GREY_BGR)
        return canvas


class ZPanel:
    """Narrow side panel for z: the safety box's z lo..hi reference box relative to
    the eef-target frame's z=0 origin, with a horizontal line marking the CURRENT
    z. SAME panel as tests/7test_teleop_within_state_range.py's own ZPanel --
    uses the SAME vertical meters-per-pixel scale as XyYawPanel (same
    PLOT_SIZE/MARGIN, same plot_half_range()), so this box's height
    is directly comparable to that panel's own reference square -- +z is up
    (pixel rows decrease), matching the XY panel's +y-up convention. Redrawn
    from scratch each tick, same as XyYawPanel."""

    def __init__(self, z_lo: float, z_hi: float, lim: float, width: int = Z_PANEL_WIDTH):
        self.lim = lim
        self.width = width
        self.half = PLOT_SIZE // 2
        self.scale = (self.half - MARGIN) / self.lim   # px per meter, matches XyYawPanel
        self.z_lo = float(z_lo)
        self.z_hi = float(z_hi)

    def _to_py(self, z: float) -> int:
        return int(round(self.half - z * self.scale))

    def render(self, z: float, in_range: bool) -> np.ndarray:
        canvas = np.full((PLOT_SIZE, self.width, 3), 30, dtype=np.uint8)
        cx = self.width // 2

        # Light grid at +/-25%/50%/75% of the plotted range (matches XyYawPanel).
        for frac in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            gy = self._to_py(frac * self.lim)
            cv2.line(canvas, (0, gy), (self.width, gy), GRID_BGR, 1)

        # Vertical axis through the origin.
        cv2.line(canvas, (cx, 0), (cx, PLOT_SIZE), GREY_BGR, 1)

        # Position half of the safety box: the z lo..hi box (same GREY_BGR reference
        # as XyYawPanel's rectangle/wedge). +z is up, so the top edge is z_hi.
        top_py = self._to_py(self.z_hi)
        bottom_py = self._to_py(self.z_lo)
        half_box_w = self.width // 2 - MARGIN // 2
        cv2.rectangle(canvas, (cx - half_box_w, top_py), (cx + half_box_w, bottom_py),
                     GREY_BGR, 1, cv2.LINE_AA)

        # Origin tick (DEMONSTRATED_CHASSIS_T_EEF_TARGET's own origin, z=0).
        cv2.drawMarker(canvas, (cx, self._to_py(0.0)), WHITE_BGR,
                       cv2.MARKER_CROSS, 14, 2)

        # Current z line -- colour-coded like XyYawPanel's trail dot (this
        # viewer only ever receives ONE combined state_in_range flag, see that
        # class's own docstring, so the SAME bool colours this line too).
        colour = GREEN_BGR if in_range else RED_BGR
        z_py = self._to_py(z)
        cv2.line(canvas, (4, z_py), (self.width - 4, z_py), colour, 2, cv2.LINE_AA)

        _draw_text(canvas, "z", (8, 20), 0.5, WHITE_BGR)
        _draw_text(canvas, f"[{self.z_lo:+.3f},{self.z_hi:+.3f}]", (4, PLOT_SIZE - 10), 0.4, GREY_BGR)
        return canvas


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--address", default=DEFAULT_ADDRESS,
                   help="Unix socket the training process's pose/action publisher "
                        "is listening on -- must match the running PlaceEnv's "
                        "POSE_ACTION_VIZ_ADDRESS (default matches it).")
    p.add_argument("--task", default="place_small",
                   choices=["place_small", "place_middle", "place_large", "place_large_cam"],
                   help="Which task's config to read the safety box (position lo/hi per "
                        "axis, orientation range) from: "
                        "src/ptr/config/<task>_config.py::STATE_RANGE_DEFAULT -- must "
                        "match whichever task is actually training and publishing.")
    p.add_argument("--state_range", type=float, default=None,
                   help="Optional override: draw a symmetric +-R (m) cube instead of "
                        "the task config's box.")
    p.add_argument("--orientation_range", type=float, default=None,
                   help="Optional override (rad) of the config's orientation wedge "
                        "half-width.")
    p.add_argument("--trail", type=int, default=200,
                   help="Number of recent (x, y) points to keep in the trail.")
    return p.parse_args()


def main():
    args = parse_args()
    lo, hi, orientation_range = resolve_state_range(
        args.task, args.state_range, args.orientation_range)
    lim = plot_half_range(lo, hi)
    info(f"task={args.task}: safety box lo={np.round(lo, 3).tolist()} hi={np.round(hi, 3).tolist()} m, "
         f"orientation +/-{np.degrees(orientation_range):.1f} deg "
         f"({'config' if args.state_range is None and args.orientation_range is None else 'config + CLI override'})")
    info(f"Connecting to pose/action viz publisher at {args.address} ...")
    info("(blocks/retries until PlaceEnv(visualize_pose_action=True) is up -- "
         "start this viewer anytime.)")
    sub = RewardVizSubscriber(args.address)

    # Same split as reward_viewer_while_learning.py: recv() blocks for however
    # long the training process takes between published ticks (many seconds
    # during a reset), so it runs on a background thread while the main thread
    # keeps cv2.waitKey/imshow pumping at a steady cadence.
    stats_lock = threading.Lock()
    latest = {"payload": None, "n_received": 0}

    def _receiver():
        while True:
            payload = sub.recv()
            with stats_lock:
                latest["payload"] = payload
                latest["n_received"] += 1

    threading.Thread(target=_receiver, daemon=True).start()

    window = "pose_action_viewer_while_learning"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    xy_panel = XyYawPanel(lo, hi, orientation_range, args.trail, lim)
    z_panel = ZPanel(lo[2], hi[2], lim)

    n_drawn = 0
    last_timestamp = None
    try:
        while True:
            with stats_lock:
                payload = latest["payload"]

            if payload is not None and payload.get("timestamp") != last_timestamp:
                last_timestamp = payload.get("timestamp")
                n_drawn += 1

                pose = np.asarray(
                    payload.get("eef_target_T_gripper_tip", np.zeros(6)), np.float64)
                x, y, z = pose[:3]
                yaw_rad = float(pose[5])
                roll, pitch, yaw = np.degrees(pose[3:6])
                twist = np.asarray(payload.get("twist_sent", np.zeros(6)), np.float64)
                state_in_range = bool(payload.get("state_in_range", True))

                xy_frame = xy_panel.render(x, y, yaw_rad, state_in_range)
                z_frame = z_panel.render(z, state_in_range)

                info_panel = np.full((PLOT_SIZE, INFO_WIDTH, 3), 30, dtype=np.uint8)
                lines = [
                    "pose (eef-target frame):",
                    f"  x={x:+.4f}  y={y:+.4f}  z={z:+.4f}  m",
                    f"  roll={roll:+6.1f}  pitch={pitch:+6.1f}  yaw={yaw:+6.1f}  deg",
                    "",
                    "twist sent (chassis frame):",
                    f"  v=[{twist[0]:+.3f}, {twist[1]:+.3f}, {twist[2]:+.3f}] m/s",
                    f"  w=[{twist[3]:+.3f}, {twist[4]:+.3f}, {twist[5]:+.3f}] rad/s",
                    "",
                    f"action_mode: {payload.get('action_mode', '?')}",
                ]
                text_y = 28
                for line in lines:
                    _draw_text(info_panel, line, (14, text_y), 0.5, WHITE_BGR)
                    text_y += 24
                text_y += 12
                _flag_line(info_panel, 14, text_y, "state_in_range", state_in_range)
                text_y += 26
                _flag_line(info_panel, 14, text_y, "not expert_control",
                          not bool(payload.get("expert_control", False)))
                text_y += 26
                _flag_line(info_panel, 14, text_y, "mobile_base_calibration_valid",
                          bool(payload.get("mobile_base_calibration_valid", False)))

                cv2.imshow(window, np.hstack([xy_frame, z_frame, info_panel]))

            # Paces this loop AND pumps the window's event loop -- called every
            # iteration regardless of whether a new frame arrived, same as
            # reward_viewer_while_learning.py.
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()
        sub.close()
        with stats_lock:
            n_received = latest["n_received"]
        ok(f"viewer stopped -- received {n_received} payloads, drew {n_drawn} frames")


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
