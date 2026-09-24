#!/usr/bin/env python3
"""Shared OpenCV drawing helpers for live reward visualization.

Factored out of tests/1test_success_reward.py's --mode live overlay so a
SEPARATE consumer (the online-RL live reward viewer, run as its own process --
see mmt_online_rl_env.py's render publisher) can draw the exact same overlay
without duplicating the drawing code. 1test_success_reward.py imports from here
too, unchanged in behavior -- this module holds no CLI/robot-connection logic,
only pure drawing functions.
"""
import cv2
import numpy as np

BLACK_BGR = (0, 0, 0)
WHITE_BGR = (255, 255, 255)
BAR_BG = (60, 60, 60)
GREEN_BGR = (0, 200, 0)
RED_BGR = (0, 0, 220)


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
                 force_max: float, torque_max: float, side_border: int = 6,
                 threshold: float = 0.5) -> np.ndarray:
    """One annotated live-mode frame (BGR): the camera image with a thin coloured
    side/bottom border (green once ``decided``), plus a dedicated TOP INFO PANEL
    (its own rows, sized to what's actually drawn in it -- NOT squeezed into a
    thin decorative border like
    libs/insertion_detection/scripts/generate_inference_video.py's single bottom
    bar, which is too short to also hold force/torque bars) containing the
    label, probability text + bar, and (if ``wrench6`` is available this tick)
    force and torque bars.

    ``threshold``: the probability bar's own green/red split point AND tick
    mark -- must match the CALLING task's own success_prob_threshold (e.g.
    PlaceRewardConfig.success_prob_threshold=0.8, PickRewardConfig's own 0.6),
    NOT a fixed 0.5, so the bar visually agrees with is_success()'s actual
    per-task decision boundary. Defaults to 0.5 only for a caller that has no
    task config to pass (there should be none left -- see call sites).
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
    _draw_bar(canvas, x0, x1, y, y + bar_h, prob, GREEN_BGR if prob >= threshold else RED_BGR,
             tick_frac=threshold)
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
