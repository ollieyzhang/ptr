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


def render_holes_frame(rgb: np.ndarray, hole_probs: dict, threshold: float = 0.5,
                       roi: tuple | None = None, extra_lines: list | None = None,
                       side_border: int = 6, title: str | None = None) -> np.ndarray:
    """Per-hole image classifier overlay (see image_head.py's ImageSuccessPredictor):
    one labeled probability bar per hole in ``hole_probs`` (e.g. ``{"A": 0.92, "B":
    0.08}``), border green once EVERY hole is >= ``threshold``. Sibling to
    ``render_frame`` (single combined prob + optional wrench bars) -- this one is
    for a classifier with several independent outputs instead of one.

    ``roi``, if given (``x0,y0,x1,y1`` in THIS frame's own source pixels), is
    drawn as a rectangle on the camera image so it's visible exactly what crop
    the model looked at -- useful since the crop is usually a small fraction of
    the full frame (see rewards/place/image_features.py's ROI cropping).

    ``extra_lines``: additional ``(label, value)`` rows below the hole bars, no
    bar of their own -- ``value=None`` prints the label alone (a section
    header), a float prints ``"label: 0.XX"``. Meant for a fused multi-camera
    prediction and/or a different reward's own probability, so they can be
    compared side by side on the same window.

    ``title``, if given, is the first row (e.g. this camera's friendly name)."""
    H, W = rgb.shape[:2]
    sb = side_border
    scale = max(0.5, W / 640)
    thick = max(1, int(W / 400))
    row_h = int(30 * scale)
    bar_h = max(10, int(14 * scale))
    pad = max(4, int(8 * scale))

    decided = bool(hole_probs) and all(p >= threshold for p in hole_probs.values())

    # top_h MUST equal the sum of every increment the drawing loop below adds to
    # `y` -- see render_frame's identical convention/assert.
    top_h = 2 * pad
    if title is not None:
        top_h += row_h + pad
    top_h += len(hole_probs) * (row_h + pad + bar_h + pad)
    top_h += len(extra_lines or []) * (row_h + pad)

    border_colour = GREEN_BGR if decided else RED_BGR
    canvas_w = W + 2 * sb
    canvas = np.full((top_h + H + sb, canvas_w, 3), border_colour, dtype=np.uint8)
    canvas[:top_h, :] = (40, 40, 40)
    frame_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if roi is not None:
        x0, y0, x1, y1 = roi
        cv2.rectangle(frame_bgr, (x0, y0), (x1, y1), WHITE_BGR, 2)
    canvas[top_h:top_h + H, sb:sb + W] = frame_bgr

    x0, x1 = pad, canvas_w - pad
    y = pad

    if title is not None:
        _draw_text(canvas, title, (x0, y + row_h - pad), scale, WHITE_BGR, thick)
        y += row_h + pad

    for name, p in hole_probs.items():
        placed = p >= threshold
        colour = GREEN_BGR if placed else RED_BGR
        _draw_text(canvas, f"{name}: {'PLACED' if placed else '...'}",
                  (x0, y + row_h - pad), scale, colour, thick)
        prob_text = f"P={p:.2f}"
        (tw, _), _ = cv2.getTextSize(prob_text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        _draw_text(canvas, prob_text, (x1 - tw, y + row_h - pad), scale, WHITE_BGR, thick)
        y += row_h + pad
        _draw_bar(canvas, x0, x1, y, y + bar_h, p, colour, tick_frac=threshold)
        y += bar_h + pad

    for label, val in (extra_lines or []):
        text = label if val is None else f"{label}: {val:.2f}"
        _draw_text(canvas, text, (x0, y + row_h - pad), scale * 0.85, WHITE_BGR, thick)
        y += row_h + pad

    assert y <= top_h, f"render_holes_frame layout overflow: y={y} > top_h={top_h}"
    return canvas


HOLE_COLOURS_BGR = [(0, 165, 255), (255, 200, 0), (200, 120, 255), (120, 255, 120)]   # A, B, ...


def render_fusion_dashboard(cams: list, hist_t, hist_probs, hist_success, hole_names: list,
                            threshold: float, window_s: float = 30.0, header: str = "",
                            footer: str = "", panel_h: int = 300, plot_h: int = 220,
                            strip_h: int = 70) -> np.ndarray:
    """ONE window for the fusion reward: the camera views side by side on top (in the order of
    ``cams``), then a rolling plot of the per-hole probabilities (with the success threshold),
    then the success status drawn as it is -- the raw per-step 0/1 ``is_success`` as a step trace,
    no smoothing.

    ``cams``: ``[(title, rgb | None, roi | None), ...]`` -- ``rgb`` is the full frame (RGB), ``roi``
    the ``x0,y0,x1,y1`` crop the model reads, in that frame's own pixels (drawn as a rectangle).
    ``hist_t`` (seconds), ``hist_probs`` (``(n, K)`` per-hole P) and ``hist_success`` (``n`` bools)
    are the last ``window_s`` seconds, oldest first. ``header`` / ``footer`` are one text line each.
    """
    title_h, head_h, foot_h, gap = 30, 40, 34, 6
    panels = []
    for title, rgb, roi in cams:
        if rgb is None or getattr(rgb, "size", 0) == 0:
            panel = np.full((panel_h, int(panel_h * 0.8), 3), 70, np.uint8)
            _draw_text(panel, "no frame", (10, panel_h // 2), 0.7, WHITE_BGR, 2)
        else:
            H, W = rgb.shape[:2]
            s = panel_h / H
            panel = cv2.resize(cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2BGR),
                               (max(1, int(W * s)), panel_h), interpolation=cv2.INTER_AREA)
            if roi is not None:
                cv2.rectangle(panel, (int(roi[0] * s), int(roi[1] * s)),
                              (int(roi[2] * s), int(roi[3] * s)), WHITE_BGR, 2)
        titled = np.full((title_h + panel_h, panel.shape[1], 3), 40, np.uint8)
        _draw_text(titled, title, (8, title_h - 9), 0.6, WHITE_BGR, 1)
        titled[title_h:] = panel
        panels.append(titled)
    total_w = sum(p.shape[1] for p in panels) + gap * (len(panels) - 1)
    total_w = max(total_w, 700)

    canvas = np.full((head_h + title_h + panel_h + plot_h + strip_h + foot_h + 3 * gap, total_w, 3),
                     30, np.uint8)
    y = 0
    _draw_text(canvas, header, (10, head_h - 12), 0.8, WHITE_BGR, 2)
    y = head_h
    x = 0
    for p in panels:
        canvas[y:y + p.shape[0], x:x + p.shape[1]] = p
        x += p.shape[1] + gap
    y += title_h + panel_h + gap

    # Shared time axis: [now - window_s, now].
    left, right = 52, 12
    pw = total_w - left - right
    t = np.asarray(hist_t, np.float64)
    t_now = t[-1] if len(t) else 0.0

    def to_x(tt):
        return left + int(np.clip((tt - (t_now - window_s)) / window_s, 0.0, 1.0) * pw)

    # Probability plot.
    top, bottom = y + 8, y + plot_h - 22
    cv2.rectangle(canvas, (left, top), (left + pw, bottom), (50, 50, 50), -1)

    def to_y(p):
        return bottom - int(np.clip(p, 0.0, 1.0) * (bottom - top))

    for tick in (0.0, 0.5, 1.0):
        cv2.line(canvas, (left, to_y(tick)), (left + pw, to_y(tick)), (80, 80, 80), 1)
        _draw_text(canvas, f"{tick:.1f}", (6, to_y(tick) + 5), 0.45, WHITE_BGR, 1)
    for k in range(0, int(window_s) + 1, 5):
        xx = to_x(t_now - window_s + k)
        cv2.line(canvas, (xx, bottom), (xx, bottom + 4), WHITE_BGR, 1)
        _draw_text(canvas, f"{k - int(window_s)}s" if k < window_s else "now", (xx - 14, bottom + 18),
                   0.42, WHITE_BGR, 1)
    ty = to_y(threshold)
    for xx in range(left, left + pw, 12):   # dashed threshold line
        cv2.line(canvas, (xx, ty), (min(xx + 6, left + pw), ty), (200, 200, 200), 1)
    _draw_text(canvas, f"thr {threshold:.2f}", (left + pw - 90, ty - 6), 0.45, (200, 200, 200), 1)
    probs = np.asarray(hist_probs, np.float64).reshape(len(t), -1) if len(t) else np.zeros((0, 0))
    for k, name in enumerate(hole_names):
        colour = HOLE_COLOURS_BGR[k % len(HOLE_COLOURS_BGR)]
        if len(t) >= 2:
            pts = np.array([[to_x(tt), to_y(pp)] for tt, pp in zip(t, probs[:, k])], np.int32)
            cv2.polylines(canvas, [pts], False, colour, 2, cv2.LINE_AA)
        _draw_text(canvas, f"{name}", (left + 8 + 40 * k, top + 20), 0.6, colour, 2)
    y += plot_h + gap

    # Success status, as is: the raw per-step 0/1 as a step trace (filled while True).
    top, bottom = y + 4, y + strip_h - 4
    cv2.rectangle(canvas, (left, top), (left + pw, bottom), (50, 50, 50), -1)
    _draw_text(canvas, "1", (30, top + 12), 0.45, WHITE_BGR, 1)
    _draw_text(canvas, "0", (30, bottom), 0.45, WHITE_BGR, 1)
    _draw_text(canvas, "success", (2, (top + bottom) // 2 + 4), 0.4, WHITE_BGR, 1)
    if len(t) >= 1:
        succ = np.asarray(hist_success, bool)
        edge = list(t) + [t_now + (t[-1] - t[-2] if len(t) >= 2 else 0.2)]
        pts = []
        for i, s in enumerate(succ):
            level = top + 6 if s else bottom - 2
            pts += [(to_x(edge[i]), level), (to_x(edge[i + 1]), level)]
            if s:
                cv2.rectangle(canvas, (to_x(edge[i]), top + 6), (to_x(edge[i + 1]), bottom - 2),
                              (0, 110, 0), -1)
        cv2.polylines(canvas, [np.array(pts, np.int32)], False, GREEN_BGR, 2)
    y += strip_h + gap
    _draw_text(canvas, footer, (10, y + foot_h - 12), 0.6, WHITE_BGR, 1)
    return canvas
