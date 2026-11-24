#!/usr/bin/env python3
"""
Real-robot-only tool: live teleop pre-check for place's per-step safety box
(PlaceSmallEnv._within_state_range's +/-STATE_RANGE / +/-ORIENTATION_RANGE, defined
in the "jig" == EEF-TARGET frame -- see mmt_online_rl_place_small_env.py's
DEMONSTRATED_CHASSIS_T_EEF_TARGET/assemble_state docstrings).

Why this exists: PlaceSmallEnv._within_state_range() zeroes the policy's twist the
instant the predicted next-step pose leaves this box. If the arm's reset/
teleop-confirmed starting pose is ALREADY outside it, every policy step gets
silently zeroed from step 1 -- which just looks like "the policy isn't moving
the robot," with no obvious cause from the actor's own terminal alone. This
script lets you teleoperate by hand (no policy/training process running) and
watch [x, y, yaw] live, in the SAME jig frame the safety box is defined in,
so you can nudge the pose into the box BEFORE starting a training/eval run.

No gym env stepped, no policy, no commands ever sent -- read-only, safe to
run while a human drives the arm (SpaceMouse teleop) or alongside
1test_success_reward.py. Connects via MmtOnlineRlEnv (same receive_status()
path as 1test_success_reward.py / print_target_jig_pose.py -- not a
hand-rolled ZzkApiClient), then computes, every tick:
    eef_target_T_gripper_tip = eef_target_T_chassis * chassis_T_gripper_tip
reusing mmt_online_rl_place_small_env.py's own _eef_target_T_chassis/
_compose_rpy_poses directly (never re-derived), exactly PlaceSmallEnv.assemble_
state's own composition.

Shows (OpenCV, matching pose_action_viewer_while_learning.py's toolkit/style):
  - Top-down (x, y) trail, jig/EEF-TARGET frame, with a reference square at
    +/-STATE_RANGE (the position half of the safety box, all 3 axes checked
    numerically -- the panel only PLOTS x/y, per the requested [x, y, yaw]).
  - A yaw needle + a +/-ORIENTATION_RANGE reference wedge (orientation check
    itself covers all 3 axes of the relative rotation vector -- see the
    "orientation" flag -- only yaw is plotted, again per [x, y, yaw]).
  - A narrow side panel for z: a +/-STATE_RANGE reference box around the jig
    frame's z=0 origin, with a horizontal line marking the CURRENT z -- same
    vertical meters-per-pixel scale as the XY panel's own square, so box sizes
    are visually comparable across the two panels.
  - z, roll/pitch/yaw (degrees) and position/orientation/overall in-range
    flags, colour-coded green (OK) / red (out of range or unavailable).

Usage:
    uv run python src/ptr/tests/7test_teleop_within_state_range.py --robot tzkm0004
"""
import argparse
import signal
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.config.robot_config import add_robot_args, resolve_robot_params
from src.ptr.envs.mmt_online_rl_env import (
    STATE_POSE_ROWS, ZZK_STATE_COLS, ZZK_STATE_ROWS, MmtEnvConfig, MmtOnlineRlEnv,
    _compose_rpy_poses)
from src.ptr.envs.mmt_online_rl_place_small_env import (
    ORIENTATION_RANGE, STATE_RANGE, _eef_target_T_chassis)
from src.ptr.tests._common import info, ok

# BGR (OpenCV convention), matching pose_action_viewer_while_learning.py's palette.
BLACK_BGR = (0, 0, 0)
WHITE_BGR = (255, 255, 255)
GREY_BGR = (96, 96, 96)
GRID_BGR = (55, 55, 55)
GREEN_BGR = (0, 176, 0)
RED_BGR = (0, 0, 208)
TRAIL_BGR = (196, 114, 68)

PLOT_SIZE = 520     # px, square XY panel
Z_PANEL_WIDTH = 160  # px, narrow side panel for z
INFO_WIDTH = 400    # px, right-hand text panel
MARGIN = 24         # px, XY panel border kept clear of the plotted range


def _draw_text(canvas, text, org, scale, colour, thickness=1):
    """Text with a dark outline for readability over any background -- same
    approach as rewards/reward_render.py's / pose_action_viewer_while_
    learning.py's helper of the same name."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, org, font, scale, BLACK_BGR, thickness + 2, cv2.LINE_AA)
    cv2.putText(canvas, text, org, font, scale, colour, thickness, cv2.LINE_AA)


def _flag_line(canvas, x, y, label, value_ok):
    text = f"{label}: {'OK' if value_ok else 'TRIPPED'}"
    _draw_text(canvas, text, (x, y), 0.55, GREEN_BGR if value_ok else RED_BGR)


class XyYawPanel:
    """Top-down (x, y) trail + yaw needle, gripper-tip pose in the jig/
    EEF-TARGET frame. Same drawing convention as pose_action_viewer_while_
    learning.py::XyPanel (world +x right/+y up, image rows increase downward
    so y is negated -> pixel space; origin at canvas center =
    DEMONSTRATED_CHASSIS_T_EEF_TARGET's own origin, identity orientation),
    plus a needle showing yaw and a wedge showing +/-ORIENTATION_RANGE.
    Redrawn from scratch each tick -- cheap at this canvas size/rate."""

    def __init__(self, state_range: float, orientation_range: float, trail_len: int):
        self.lim = max(state_range * 2.5, 0.05)
        self.trail: deque = deque(maxlen=trail_len)
        self.half = PLOT_SIZE // 2
        self.scale = (self.half - MARGIN) / self.lim   # px per meter
        self.state_range = state_range
        self.orientation_range = orientation_range
        self.needle_len_px = self.half - MARGIN

    def _to_px(self, x: float, y: float) -> tuple[int, int]:
        return (int(round(self.half + x * self.scale)),
                int(round(self.half - y * self.scale)))

    def render(self, x: float, y: float, yaw: float, pos_in_range: bool,
              yaw_in_range: bool) -> np.ndarray:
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

        # Position half of the safety box: a +/-STATE_RANGE SQUARE (position is
        # boxed per-axis in _within_state_range(), not a radius).
        half_px = int(round(self.state_range * self.scale))
        if half_px > 0:
            cv2.rectangle(canvas, (self.half - half_px, self.half - half_px),
                         (self.half + half_px, self.half + half_px), GREY_BGR, 1,
                         cv2.LINE_AA)

        # Origin crosshair (DEMONSTRATED_CHASSIS_T_EEF_TARGET's own origin).
        cv2.drawMarker(canvas, (self.half, self.half), WHITE_BGR,
                       cv2.MARKER_CROSS, 14, 2)

        # Orientation half of the safety box: a wedge at +/-ORIENTATION_RANGE
        # around the jig frame's own (identity) yaw reference. cv2.ellipse's
        # angle convention already matches the needle's below (0=+x/right,
        # positive=counter-clockwise in this y-flipped-to-pixel-rows setup).
        deg = np.degrees(self.orientation_range)
        wedge_colour = GREEN_BGR if yaw_in_range else RED_BGR
        cv2.ellipse(canvas, (self.half, self.half),
                   (self.needle_len_px, self.needle_len_px), 0, -deg, deg,
                   wedge_colour, 1, cv2.LINE_AA)

        # Yaw needle.
        tip = (int(round(self.half + self.needle_len_px * np.cos(yaw))),
               int(round(self.half - self.needle_len_px * np.sin(yaw))))
        needle_colour = GREEN_BGR if yaw_in_range else RED_BGR
        cv2.line(canvas, (self.half, self.half), tip, needle_colour, 2, cv2.LINE_AA)

        # Trail, oldest-first, then the current point on top (coloured by
        # position-in-range, independent of the needle's yaw colouring).
        pts = [self._to_px(px, py) for px, py in self.trail]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], TRAIL_BGR, 1, cv2.LINE_AA)
        if pts:
            pos_colour = GREEN_BGR if pos_in_range else RED_BGR
            cv2.circle(canvas, pts[-1], 5, pos_colour, -1, cv2.LINE_AA)

        _draw_text(canvas, "gripper-tip [x, y, yaw], jig / EEF-TARGET frame",
                  (8, 20), 0.5, WHITE_BGR)
        _draw_text(canvas, f"square=+/-{self.state_range:.3f} m   "
                          f"wedge=+/-{deg:.1f} deg", (8, PLOT_SIZE - 10), 0.45, GREY_BGR)
        return canvas


class ZPanel:
    """Narrow side panel for z: a +/-STATE_RANGE reference box around the jig/
    EEF-TARGET frame's z=0 origin, with a horizontal line marking the CURRENT
    z. Uses the SAME vertical meters-per-pixel scale as XyYawPanel (same
    PLOT_SIZE/MARGIN, same state_range*2.5 half-range), so this box's height
    is directly comparable to that panel's own reference square -- +z is up
    (pixel rows decrease), matching the XY panel's +y-up convention. Redrawn
    from scratch each tick, same as XyYawPanel."""

    def __init__(self, state_range: float, width: int = Z_PANEL_WIDTH):
        self.lim = max(state_range * 2.5, 0.05)
        self.width = width
        self.half = PLOT_SIZE // 2
        self.scale = (self.half - MARGIN) / self.lim   # px per meter, matches XyYawPanel
        self.state_range = state_range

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

        # Position half of the safety box: a +/-STATE_RANGE box (same GREY_BGR
        # reference as XyYawPanel's square/wedge).
        top_py = self._to_py(self.state_range)
        bottom_py = self._to_py(-self.state_range)
        half_box_w = self.width // 2 - MARGIN // 2
        cv2.rectangle(canvas, (cx - half_box_w, top_py), (cx + half_box_w, bottom_py),
                     GREY_BGR, 1, cv2.LINE_AA)

        # Origin tick (DEMONSTRATED_CHASSIS_T_EEF_TARGET's own origin, z=0).
        cv2.drawMarker(canvas, (cx, self._to_py(0.0)), WHITE_BGR,
                       cv2.MARKER_CROSS, 14, 2)

        # Current z line -- colour-coded like XyYawPanel's trail dot (green =
        # in +/-STATE_RANGE, using the SAME all-3-axes position flag, since z
        # is one of the axes that flag already checks).
        colour = GREEN_BGR if in_range else RED_BGR
        z_py = self._to_py(z)
        cv2.line(canvas, (4, z_py), (self.width - 4, z_py), colour, 2, cv2.LINE_AA)

        _draw_text(canvas, "z", (8, 20), 0.5, WHITE_BGR)
        _draw_text(canvas, f"+/-{self.state_range:.3f} m", (4, PLOT_SIZE - 10), 0.4, GREY_BGR)
        return canvas


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_robot_args(p)  # --robot/--config/--zzk_api_client_path/--robot_hostname/--robot_port/--arm
    p.add_argument("--trail", type=int, default=200,
                   help="Number of recent (x, y) points to keep in the XY trail.")
    return p.parse_args()


def _parse_state(status: dict) -> np.ndarray | None:
    """Same reshape MmtOnlineRlEnv._parse_state does -- duplicated here (not
    imported, same reasoning as print_target_jig_pose.py's copy) since that's
    a bound method reading self, and this script has no env instance to hang
    it off of."""
    state = status.get("state")
    if state is None or getattr(state, "size", 0) == 0:
        return None
    state = np.asarray(state, np.float64)
    if state.size != ZZK_STATE_ROWS * ZZK_STATE_COLS:
        return None
    return state.reshape(ZZK_STATE_ROWS, ZZK_STATE_COLS)


def main():
    args = parse_args()
    cfg = resolve_robot_params(args)
    arm = cfg["arm"]
    info(f"Connecting to robot='{cfg['robot']}' arm='{arm}' at "
         f"{cfg['robot_hostname']}:{cfg['robot_port']} ...")

    # Same receive_status() path as 1test_success_reward.py / print_target_jig_
    # pose.py (MmtOnlineRlEnv._connect_zzk) -- not a standalone ZzkApiClient
    # built by hand. enable_compliance=False: read-only, never sends a command,
    # so the compliance-gains confirmation prompt doesn't apply.
    env = MmtOnlineRlEnv(
        MmtEnvConfig(arm=arm), fake_env=False,
        zzk_api_client_path=cfg["zzk_api_client_path"],
        robot_hostname=cfg["robot_hostname"], robot_port=cfg["robot_port"],
        enable_compliance=False)
    ok("Connected.")

    window = "teleop_within_state_range"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    panel = XyYawPanel(STATE_RANGE, ORIENTATION_RANGE, args.trail)
    z_panel = ZPanel(STATE_RANGE)

    try:
        while True:
            status = env.zzk_client.receive_status()
            state = _parse_state(status)
            calibration_valid = bool(status.get("mobile_base_calibration_valid", False))
            eef_target_T_chassis = _eef_target_T_chassis(status)

            info_panel = np.full((PLOT_SIZE, INFO_WIDTH, 3), 30, dtype=np.uint8)
            text_y = 28

            if state is None:
                _draw_text(info_panel, "No/invalid state in this status.",
                          (14, text_y), 0.55, RED_BGR)
                xy_frame = panel.render(0.0, 0.0, 0.0, False, False)
                z_frame = z_panel.render(0.0, False)
            elif eef_target_T_chassis is None:
                _draw_text(info_panel,
                          "mobile_base_calibration_valid is False -- jig frame",
                          (14, text_y), 0.5, RED_BGR)
                text_y += 22
                _draw_text(info_panel, "unavailable. Run a calibrating reset first.",
                          (14, text_y), 0.5, RED_BGR)
                xy_frame = panel.render(0.0, 0.0, 0.0, False, False)
                z_frame = z_panel.render(0.0, False)
            else:
                chassis_T_gripper_tip = state[STATE_POSE_ROWS[f"chassis_T_{arm}_gripper_tip"]]
                pose = _compose_rpy_poses(eef_target_T_chassis, chassis_T_gripper_tip)
                x, y, z = pose[:3]
                roll, pitch, yaw = pose[3:6]

                # Same checks as PlaceSmallEnv._within_state_range(), on the CURRENT
                # (not one-step-ahead predicted) pose -- there's no policy twist
                # here, just a live teleop reading.
                pos_in_range = bool(np.all(np.abs(pose[:3]) <= STATE_RANGE))
                rel_rotvec = Rotation.from_euler("xyz", pose[3:6]).as_rotvec()
                orientation_in_range = bool(np.all(np.abs(rel_rotvec) <= ORIENTATION_RANGE))

                xy_frame = panel.render(x, y, yaw, pos_in_range, orientation_in_range)
                z_frame = z_panel.render(z, pos_in_range)

                for line in (
                    "gripper-tip pose (jig / EEF-TARGET frame):",
                    f"  x={x:+.4f}  y={y:+.4f}  z={z:+.4f}  m",
                    f"  roll={np.degrees(roll):+6.1f}  pitch={np.degrees(pitch):+6.1f}  "
                    f"yaw={np.degrees(yaw):+6.1f}  deg",
                ):
                    _draw_text(info_panel, line, (14, text_y), 0.5, WHITE_BGR)
                    text_y += 24
                text_y += 12
                _flag_line(info_panel, 14, text_y,
                          "position in +/-STATE_RANGE (x,y,z)", pos_in_range)
                text_y += 26
                _flag_line(info_panel, 14, text_y,
                          "orientation in +/-ORIENTATION_RANGE (r,p,y)",
                          orientation_in_range)
                text_y += 26
                _flag_line(info_panel, 14, text_y, "state_in_range (overall)",
                          pos_in_range and orientation_in_range)
                text_y += 34
                _flag_line(info_panel, 14, text_y, "mobile_base_calibration_valid",
                          calibration_valid)

            cv2.imshow(window, np.hstack([xy_frame, z_frame, info_panel]))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()
