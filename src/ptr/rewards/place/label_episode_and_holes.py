#!/usr/bin/env python3
"""
Combined interactive tool: label F/T success AND per-hole placement in ONE
window. Two ways to set a hole's state, both written to the SAME per-hole
array so they can be mixed freely across an episode:

  - Click-drag a region + s/f: mark it success/failure for EVERY hole at once
    (the fast path when holes are placed together in one insertion).
  - Number keys 1..9 / Shift+1..9 at the camera cursor: mark just THAT hole
    placed / not-placed from this frame onward (for episodes where holes are
    NOT correlated -- one seats before the other, or only one ends up placed).

On save, "all holes placed" at a frame IS that frame's F/T `success` value
(there's one task-success signal; see save()), written to BOTH the raw
episode's holes_<episode>.npz sidecar AND back into the clip's `success`
field (*_seg*_clean_contact.npz from stage 5) -- replacing the old two
separate passes (label_episodes.py + label_holes.py) with one that can't
drift out of sync. For a task where every hole really is always placed
together and no manual review is needed at all, see the non-interactive
label_holes_from_ft_success.py instead.

The timeline is the RAW episode's full frame range (not just the clip's
contact window), same as label_holes.py, so a hole can be marked placed
through the post-contact hold/retreat the clip's force-based trim would cut.
The camera panels (left wrist, head, right wrist) are shown alongside the
plots so you can see each hole while picking a region or scrubbing frames.

Usage (from the repo root):
    python src/ptr/rewards/place/label_episode_and_holes.py \
        data/place_middle/episodes/2026-10-21/raw/episode_*.npz \
        --dataset-dir data/place_middle/episodes/2026-10-21/dataset
    python src/ptr/rewards/place/label_episode_and_holes.py <episodes...> \
        --dataset-dir <dir> --holes 3 --hole-names A B C

Each hole's success-classifier crop box is drawn on its camera image (default: the boxes in the
place_large_cam FUSION_REWARD_DEFAULT.run_dir config.json; --task place_middle_cam to use that task's
classifier boxes (assembly_reward_demo_preprocessing.sh passes it from the data folder name); --crop-dir <classifier folder> to use another
classifier, --no-crop-boxes to hide them, --crop-roi B=x0,y0,x1,y1 to preview another box).
Without --crop-dir and with the default task (place_large_cam), hole B is drawn with DEFAULT_CROP_ROI_OVERRIDES (the planned, larger retraining box), not the box in the classifier's config.json; other tasks have no override.
Cameras with a crop box show only the area around the box (--full-image for the whole image); for a task other than
place_large_cam (e.g. place_middle_cam) they show exactly the cropped image the classifier sees, with no margin.

Controls:
    (Buttons along the bottom mirror Success/Failure/Clear/Undo/Prev/Next/Save/Quit
    for mouse-only use -- e.g. no camera feed to look at, or unreliable keyboard
    focus over VNC. Per-hole number-key labeling has no button.)
    Click and drag on a plot   select a frame region
    s / f                      mark selected region SUCCESS / FAILURE for
                               EVERY hole (all placed / all not placed)
    1 .. 9                     hole 1..9 PLACED from the camera-cursor frame onward
    ! @ # $ % ^ & * (          (Shift+1..9) hole 1..9 NOT placed from there onward
    Left / Right               move the camera cursor one frame
    Shift+Left / Right         move the camera cursor 10 frames
    Home / End                 first / last frame
    Space                      play / pause the camera cursor (5 fps)
    c   clear all labels        u   undo
    n / p   next / previous episode (auto-saves)   q   save and quit
    h   show this help
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from glob import glob
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, SpanSelector

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.utils import CLEAN_TAG, CONTACT_TAG

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# (npz key, title, static camera?) -- same panels as label_holes.py.
PANELS = [("rgb_left_wrist", "left wrist", True),
          ("rgb", "head", True),
          ("rgb_right_wrist", "right wrist", False)]
DISPLAY_SCALE_ABOVE = 700  # downsample frames wider than this (the 1280-px head image)
SHIFTED_DIGITS = "!@#$%^&*("


CROP_BOX_COLORS = ["#ff9f1c", "#2ec4ff", "#7bd389", "#e86af0"]   # one colour per hole


def load_crop_boxes(classifier_dir: Optional[Path]) -> dict[str, list[tuple[str, tuple[float, float, float, float]]]]:
    """{camera key: [(hole name, (x0, y0, x1, y1) in SOURCE pixels), ...]} from a success classifier's config.json
    (its ``holes`` entries: camera + roi). Empty when there is no directory or no per-hole boxes."""
    if classifier_dir is None:
        return {}
    cfg_path = Path(classifier_dir) / "config.json"
    if not cfg_path.exists():
        logger.warning(f"crop boxes: {cfg_path} not found -- no boxes drawn")
        return {}
    boxes: dict[str, list] = {}
    for name, hole in (json.loads(cfg_path.read_text()).get("holes") or {}).items():
        if "camera" in hole and "roi" in hole:
            boxes.setdefault(hole["camera"], []).append((name, tuple(float(v) for v in hole["roi"])))
    return boxes


# Boxes (source pixels) the labeler draws instead of the default classifier's own, for the planned retraining; used only when
# --crop-dir is not given. Hole B (head camera): the old box (1060, 657, 1260, 790) with the top edge 60 px higher and the left edge 40 px further left.
DEFAULT_CROP_ROI_OVERRIDES = {"B": (1020.0, 597.0, 1260.0, 790.0)}
ZOOM_PAD_X, ZOOM_PAD_Y = 0.75, 1.0   # view window = the crop box plus this many box widths / heights on every side


def view_window(boxes: list, width: int, height: int, tight: bool = False) -> tuple[int, int, int, int]:
    """Source-pixel window (x0, y0, x1, y1) around a camera's crop boxes, clipped to the image: what the labeler shows
    for a camera that has crop boxes, so the area around the boxes is large on screen."""
    x0 = min(b[0] for _, b in boxes); y0 = min(b[1] for _, b in boxes)
    x1 = max(b[2] for _, b in boxes); y1 = max(b[3] for _, b in boxes)
    pw, ph = (0.0, 0.0) if tight else (ZOOM_PAD_X * (x1 - x0), ZOOM_PAD_Y * (y1 - y0))   # tight = exactly the crop box
    return (int(max(0, x0 - pw)), int(max(0, y0 - ph)), int(min(width, x1 + pw)), int(min(height, y1 + ph)))


def _display(frames: np.ndarray) -> np.ndarray:
    import cv2
    w = frames.shape[2]
    if w <= DISPLAY_SCALE_ABOVE:
        return frames
    s = DISPLAY_SCALE_ABOVE / w
    size = (round(w * s), round(frames.shape[1] * s))
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])


def holes_sidecar_path(episode: Path, output_dir: Optional[Path]) -> Path:
    """Same naming/schema as label_holes.py's sidecar_path."""
    return (output_dir or episode.parent) / f"holes_{episode.stem}.npz"


class EpisodeHoleLabeler:
    """Interactive labeling tool: a per-hole (T, K) placed/not-placed array,
    settable either all-at-once (region + s/f) or one hole at a time (number
    keys), written to both the clip(s)' `success` and holes_<episode>.npz."""

    def __init__(self, episode_paths: list[Path], dataset_dir: Path, n_holes: int,
                 hole_names: list[str], output_dir: Optional[Path] = None,
                 crop_boxes: Optional[dict] = None, zoom: bool = True, tight: bool = False):
        if len(hole_names) != n_holes or n_holes > 9:
            raise ValueError("need 1..9 holes and one name per hole")
        self.paths = episode_paths
        self.dataset_dir = dataset_dir
        self.K, self.names, self.output_dir = n_holes, hole_names, output_dir
        self.crop_boxes = crop_boxes or {}   # see load_crop_boxes; drawn on the camera panels
        self.tight = tight                           # show exactly the crop box (no margin around it)
        self.zoom = zoom                             # show only the area around the crop boxes
        self.display_scale: dict[str, float] = {}   # displayed width / (cropped) source width, per camera
        self.view_origin: dict[str, tuple[int, int]] = {}   # source pixel at the top-left of the shown image
        self.idx, self.t, self.playing = 0, 0, False
        self.history: list[np.ndarray] = []
        self.fig = None
        self.load_episode(0)

    def _draw_crop_boxes(self, ax, key: str) -> None:
        """Outline each hole's classifier crop (the part of the image the success model sees) on this camera panel."""
        s = self.display_scale.get(key, 1.0)
        ox, oy = self.view_origin.get(key, (0, 0))
        for i, (name, (x0, y0, x1, y1)) in enumerate(self.crop_boxes.get(key, [])):
            color = CROP_BOX_COLORS[(self.names.index(name) if name in self.names else i) % len(CROP_BOX_COLORS)]
            ax.add_patch(Rectangle(((x0 - ox) * s, (y0 - oy) * s), (x1 - x0) * s, (y1 - y0) * s,
                                   fill=False, edgecolor=color, linewidth=1.6))
        ax.set_xlim(0, self.frames[key].shape[2]); ax.set_ylim(self.frames[key].shape[1], 0)   # keep the shown image extent

    # -- data --------------------------------------------------------------
    def load_episode(self, idx: int) -> None:
        self.idx, self.t = idx, 0
        path = self.paths[idx]
        t_start = time.perf_counter()
        logger.info(f"\nLoading episode {idx + 1}/{len(self.paths)}: {path.name} "
                   f"(this reads the camera arrays -- can take a while for a large episode)")
        d = np.load(path, allow_pickle=True)
        self.T = len(d["timestamp"])
        raw_ts = d["timestamp"].reshape(-1)
        self.frame_x = np.arange(1, self.T + 1, dtype=np.float64)   # 1-based, for display/selection
        index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}

        # camera panels
        t0 = time.perf_counter()
        self.frames = {}
        for key, title, _ in PANELS:
            if key not in d.files:
                continue
            t_key = time.perf_counter()
            raw = d[key]
            ox = oy = 0
            if self.zoom and self.crop_boxes.get(key):
                x0, y0, x1, y1 = view_window(self.crop_boxes[key], raw.shape[2], raw.shape[1], self.tight)
                raw, ox, oy = raw[:, y0:y1, x0:x1], x0, y0
            self.frames[key] = _display(raw)
            self.display_scale[key] = self.frames[key].shape[2] / raw.shape[2]
            self.view_origin[key] = (ox, oy)
            logger.info(f"  loaded '{title}' camera ({self.frames[key].shape[0]} frames) "
                       f"in {time.perf_counter() - t_key:.1f}s")
        missing = [t for k, t, _ in PANELS if k not in self.frames]
        if missing:
            logger.warning(f"  no frames for: {', '.join(missing)}")
        logger.info(f"  all camera panels loaded in {time.perf_counter() - t0:.1f}s")
        self.stable = {k: d[f"cam_stable_{k}"].astype(bool) for k, _, st in PANELS
                       if st and f"cam_stable_{k}" in d.files}
        self.shift = {k: d[f"cam_shift_px_{k}"].astype(np.float32) for k, _, st in PANELS
                      if st and f"cam_shift_px_{k}" in d.files}
        self.moved = {k: ~self.stable[k] & np.isfinite(self.shift[k]) for k in self.stable if k in self.shift}

        # clip(s) for this episode -- used to seed/write back the F/T `success` field,
        # and to supply already-despiked wrench (see below) without recomputing it.
        t0 = time.perf_counter()
        self.clips = sorted(self.dataset_dir.glob(f"{path.stem}_seg*{CLEAN_TAG}{CONTACT_TAG}.npz"))
        if not self.clips:
            logger.warning(f"  no *_seg*{CLEAN_TAG}{CONTACT_TAG}.npz clip found in "
                           f"{self.dataset_dir} -- labels will only be written to the "
                           f"holes sidecar, not to a clip's 'success' (run stage 5 first).")
        self.raw_idx_of_clip = []    # one array per clip: raw index for each clip-local frame (or -1)
        clip_wrench_data = []        # that clip's own (already-despiked) wrench_at_TCP
        for clip_path in self.clips:
            clip_npz = np.load(clip_path, allow_pickle=True)
            clip_ts = clip_npz["timestamp"].reshape(-1)
            mapped = np.array([index_of_ts.get(int(t), -1) for t in clip_ts], dtype=np.int64)
            n_missing = int((mapped < 0).sum())
            if n_missing:
                logger.warning(f"  {clip_path.name}: {n_missing}/{len(clip_ts)} timestamp(s) "
                               f"not found in {path.name} (unexpected -- a clip should be an "
                               f"exact slice of its raw episode)")
            self.raw_idx_of_clip.append(mapped)
            clip_wrench_data.append(clip_npz["wrench_at_TCP"].astype(np.float32))
        logger.info(f"  matched {len(self.clips)} clip(s) in {time.perf_counter() - t0:.1f}s")

        # F/T + velocity + position signals, over the FULL raw range. Despiking the raw
        # wrench here (clean_wrench) is a slow per-sample Python loop meant for a one-time
        # offline pass (stage 5), not a live reload on every episode -- so splice in each
        # clip's OWN already-despiked wrench (computed once, at preprocess time) over the
        # frames it covers, and leave the raw (undespiked) signal everywhere else
        # (approach/retreat, outside any contact clip -- not the region being labeled).
        t0 = time.perf_counter()
        wrench = d["wrench_at_TCP"].astype(np.float32)
        for raw_idx, clip_wrench in zip(self.raw_idx_of_clip, clip_wrench_data):
            valid = raw_idx >= 0
            wrench[raw_idx[valid]] = clip_wrench[valid]
        wrench_mean = wrench.mean(axis=1) if wrench.ndim == 3 else wrench
        self.force = wrench_mean[:, :3]
        self.force_mag = np.linalg.norm(self.force, axis=1)
        logger.info(f"  computed wrench/force in {time.perf_counter() - t0:.1f}s")
        if "arm_action_tcp" in d.files:
            self.v_cmd = d["arm_action_tcp"][:, :3]
            self.v_meas = d["arm_action_without_compliance_tcp"][:, :3]
            self.vel_label = " (TCP frame)"
        else:
            self.v_cmd = d["arm_action"][:, :3]
            self.v_meas = d["arm_action_without_compliance"][:, :3]
            self.vel_label = " (chassis frame)"
        self.v_cmd_mag = np.linalg.norm(self.v_cmd, axis=1)
        self.v_meas_mag = np.linalg.norm(self.v_meas, axis=1)
        self.vel_ratio = self.v_meas_mag / (self.v_cmd_mag + 1e-6)
        self.pose = d["chassis_T_tcp"]

        # existing labels: holes sidecar (per-hole, if shape matches) first,
        # else derive all holes identically from the clip(s)' F/T success, else empty
        sidecar = holes_sidecar_path(path, self.output_dir)
        self.hole_state = None
        if sidecar.exists():
            hole_filled = np.load(sidecar)["hole_filled"].astype(bool)
            if hole_filled.shape == (self.T, self.K):
                self.hole_state = hole_filled
                logger.info(f"  loaded labels from {sidecar.name}")
            else:
                logger.warning(f"  {sidecar.name} has shape {hole_filled.shape}, expected "
                               f"{(self.T, self.K)} -- ignoring, starting from clip/empty instead")
        if self.hole_state is None and "hole_filled" in d.files:
            # per-hole keys (1/2) held while logging, ripped with --num_holes
            raw_holes = np.asarray(d["hole_filled"]).astype(bool)
            if raw_holes.shape == (self.T, self.K) and raw_holes.any():
                self.hole_state = raw_holes
                logger.info("  loaded labels from the raw episode's hole_filled (keys 1/2)")
        if self.hole_state is None:
            self.hole_state = self._hole_state_from_clips()

        self.original_hole_state = self.hole_state.copy()
        self.selection_start: Optional[float] = None
        self.selection_end: Optional[float] = None
        self.history = []
        self.labels_dirty = True   # force a shading redraw on the first refresh()
        logger.info(f"  load_episode total: {time.perf_counter() - t_start:.1f}s")

    def _hole_state_from_clips(self) -> np.ndarray:
        """(T, K) bool, every column identical -- the clip's F/T success is the
        only signal available until a hole is labeled independently."""
        ft_success = np.zeros(self.T, dtype=bool)
        for clip_path, raw_idx in zip(self.clips, self.raw_idx_of_clip):
            clip_success = np.load(clip_path, allow_pickle=True)["success"].reshape(-1).astype(bool)
            valid = raw_idx >= 0
            ft_success[raw_idx[valid]] = clip_success[valid]
        return np.tile(ft_success[:, None], (1, self.K))

    def modified(self) -> bool:
        return not np.array_equal(self.hole_state, self.original_hole_state)

    def save(self) -> None:
        path = self.paths[self.idx]
        sidecar = holes_sidecar_path(path, self.output_dir)
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        all_placed = self.hole_state.all(axis=1)
        np.savez(sidecar, hole_filled=self.hole_state, success_all_holes=all_placed[:, None],
                 hole_names=np.array(self.names))
        for clip_path, raw_idx in zip(self.clips, self.raw_idx_of_clip):
            data = dict(np.load(clip_path, allow_pickle=True))
            clip_success = data["success"].reshape(-1).astype(bool).copy()
            valid = raw_idx >= 0
            clip_success[valid] = all_placed[raw_idx[valid]]
            data["success"] = clip_success[:, np.newaxis]
            np.savez(clip_path, **data)
        self.original_hole_state = self.hole_state.copy()
        logger.info(f"Saved {sidecar.name} + {len(self.clips)} clip(s): " +
                    ", ".join(f"{nm}={int(self.hole_state[:, k].sum())}"
                              for k, nm in enumerate(self.names)) +
                    f" placed frames; all placed={int(all_placed.sum())}/{self.T}")

    # -- labeling ------------------------------------------------------------
    def _mark_region(self, value: bool) -> None:
        if self.selection_start is None or self.selection_end is None:
            logger.warning("No region selected. Click and drag on a plot to select one first.")
            return
        self.history.append(self.hole_state.copy())
        mask = (self.frame_x >= self.selection_start) & (self.frame_x <= self.selection_end)
        n = int(mask.sum())
        self.hole_state[mask, :] = value
        self.labels_dirty = True
        logger.info(f"Marked {n} frames (frames {self.selection_start:.0f}-{self.selection_end:.0f}) "
                    f"as {'SUCCESS' if value else 'FAILURE'} (all {self.K} hole(s))")
        self.selection_start = self.selection_end = None
        self.refresh()

    def set_from_here(self, hole: int, placed: bool) -> None:
        if not 0 <= hole < self.K:
            return
        self.history.append(self.hole_state.copy())
        self.hole_state[self.t:, hole] = placed
        self.labels_dirty = True
        logger.info(f"hole {self.names[hole]}: {'PLACED' if placed else 'NOT placed'} "
                    f"from frame {self.t + 1} onward")
        self.refresh()

    def undo(self) -> None:
        if self.history:
            self.hole_state = self.history.pop()
            self.labels_dirty = True
            self.refresh()
        else:
            logger.info("Nothing to undo")

    def clear(self) -> None:
        self.history.append(self.hole_state.copy())
        self.hole_state[:] = False
        self.labels_dirty = True
        self.refresh()

    # -- navigation ------------------------------------------------------------
    def goto(self, t: int) -> None:
        self.t = int(np.clip(t, 0, self.T - 1))
        self.refresh()

    def change_episode(self, idx: int) -> None:
        if not 0 <= idx < len(self.paths):
            logger.info("No more episodes in that direction")
            return
        if self.modified():
            self.save()
        self.load_episode(idx)
        self.setup_figure()

    # -- events ------------------------------------------------------------
    def on_select(self, xmin, xmax) -> None:
        self.selection_start, self.selection_end = xmin, xmax
        logger.info(f"Selected frames {xmin:.0f}-{xmax:.0f} "
                    f"(press s for success, f for failure -- all holes)")

    def on_key(self, event) -> None:
        k = event.key
        if k == "s": self._mark_region(True)
        elif k == "f": self._mark_region(False)
        elif k is not None and len(k) == 1 and k in "123456789":
            self.set_from_here(int(k) - 1, True)
        elif k is not None and len(k) == 1 and k in SHIFTED_DIGITS:
            self.set_from_here(SHIFTED_DIGITS.index(k), False)
        elif k == "right": self.goto(self.t + 1)
        elif k == "left": self.goto(self.t - 1)
        elif k == "shift+right": self.goto(self.t + 10)
        elif k == "shift+left": self.goto(self.t - 10)
        elif k == "home": self.goto(0)
        elif k == "end": self.goto(self.T - 1)
        elif k == " ": self.toggle_play()
        elif k == "c": self.clear()
        elif k == "u": self.undo()
        elif k == "n": self.change_episode(self.idx + 1)
        elif k == "p": self.change_episode(self.idx - 1)
        elif k == "q": self.quit()
        elif k == "h": logger.info(__doc__)

    def on_click(self, event) -> None:
        if event.inaxes is self.ax_strip and event.xdata is not None:
            self.goto(round(event.xdata) - 1)

    def toggle_play(self) -> None:
        self.playing = not self.playing
        (self.timer.start if self.playing else self.timer.stop)()

    def _tick(self) -> None:
        if self.t >= self.T - 1:
            self.playing = False
            self.timer.stop()
        else:
            self.goto(self.t + 1)

    def quit(self) -> None:
        if self.modified():
            self.save()
        logger.info("\nLabeling complete!")
        plt.close("all")

    # -- drawing ------------------------------------------------------------
    def setup_figure(self) -> None:
        """Build (or rebuild) the figure's contents for the current episode.

        IMPORTANT: this reuses the SAME figure/window/canvas across episodes
        (fig.clf() + rebuild) rather than closing and creating a new one each
        time. Closing the one figure passed to the top-level, blocking
        plt.show() and immediately opening a replacement is fragile -- some
        backends/timings can fail to (re)register the new window with the
        already-running event loop, so the new episode's window silently never
        appears even though loading itself succeeded. Reusing the figure
        sidesteps that entirely: the window is created once and never closed
        until quit(), only its contents change.
        """
        first_time = self.fig is None
        for name in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[name] = []
        if first_time:
            self.fig = plt.figure(figsize=(17, 12))
            self.fig.canvas.manager.set_window_title("Episode + hole labeler")
            self.fig.canvas.mpl_connect("key_press_event", self.on_key)
            self.fig.canvas.mpl_connect("button_press_event", self.on_click)
            self.timer = self.fig.canvas.new_timer(interval=200)
            self.timer.add_callback(self._tick)
        else:
            self.fig.clf()   # drop this episode's axes/artists, keep the window open
        gs = GridSpec(6, 3, height_ratios=[4.8, 1.0, 1.0, 1.0, 1.0, 0.5 + 0.3 * self.K],
                      hspace=0.45, left=0.06, right=0.985, top=0.94, bottom=0.11)

        self.im, self.panel_ax, self.panel_title = {}, {}, {}
        for col, (key, title, static) in enumerate(PANELS):
            ax = self.fig.add_subplot(gs[0, col])
            ax.set_xticks([]); ax.set_yticks([])
            frames = self.frames.get(key)
            if frames is None:
                ax.text(0.5, 0.5, f"{title}\n(no frames)", ha="center", va="center", transform=ax.transAxes)
            else:
                self.im[key] = ax.imshow(frames[0])
                self._draw_crop_boxes(ax, key)
            self.panel_ax[key] = ax
            self.panel_title[key] = ax.set_title(title, fontsize=11)

        self.ax_force = self.fig.add_subplot(gs[1, :])
        self.ax_vel = self.fig.add_subplot(gs[2, :], sharex=self.ax_force)
        self.ax_ratio = self.fig.add_subplot(gs[3, :], sharex=self.ax_force)
        self.ax_pos = self.fig.add_subplot(gs[4, :], sharex=self.ax_force)
        self.ax_strip = self.fig.add_subplot(gs[5, :], sharex=self.ax_force)
        self.signal_axes = [self.ax_force, self.ax_vel, self.ax_ratio, self.ax_pos]

        self.ax_force.plot(self.frame_x, self.force[:, 0], "r-", lw=1, alpha=0.7, label="Fx")
        self.ax_force.plot(self.frame_x, self.force[:, 1], "g-", lw=1, alpha=0.7, label="Fy")
        self.ax_force.plot(self.frame_x, self.force[:, 2], "b-", lw=1.5, label="Fz")
        self.ax_force.plot(self.frame_x, self.force_mag, "k--", lw=1, alpha=0.5, label="|F|")
        self.ax_force.set_ylabel("Force (N)"); self.ax_force.legend(loc="upper right", ncol=4, fontsize=8)
        self.ax_force.grid(alpha=0.3); self.ax_force.set_title("Force at TCP (Fz = insertion axis)")

        self.ax_vel.plot(self.frame_x, self.v_cmd[:, 2] * 100, "b-", lw=1.5, label="Vz cmd")
        self.ax_vel.plot(self.frame_x, self.v_meas[:, 2] * 100, "r-", lw=1.5, label="Vz meas")
        self.ax_vel.plot(self.frame_x, self.v_meas_mag * 100, "k--", lw=1, alpha=0.6, label="|V meas|")
        self.ax_vel.set_ylabel("Velocity (cm/s)"); self.ax_vel.legend(loc="upper right", ncol=3, fontsize=8)
        self.ax_vel.grid(alpha=0.3); self.ax_vel.set_title(f"Z-axis Velocity{self.vel_label}")

        self.ax_ratio.plot(self.frame_x, self.vel_ratio, "purple", lw=1.5)
        self.ax_ratio.axhline(1.0, color="gray", ls="--", alpha=0.5)
        self.ax_ratio.axhline(0.5, color="orange", ls="--", alpha=0.5)
        self.ax_ratio.set_ylabel("|Vmeas|/|Vcmd|"); self.ax_ratio.set_ylim(0, 1.5)
        self.ax_ratio.grid(alpha=0.3); self.ax_ratio.set_title("Velocity Ratio (low = constrained)")

        self.ax_pos.plot(self.frame_x, self.pose[:, 2] * 100, "b-", lw=1.5)
        self.ax_pos.set_ylabel("Z Position (cm)"); self.ax_pos.grid(alpha=0.3)
        self.ax_pos.set_title("TCP Z Position")

        self.strip = self.ax_strip.imshow(self._strip_image(), aspect="auto", interpolation="nearest",
                                          extent=(0.5, self.T + 0.5, self.K + 0.5, 0.5))
        self.ax_strip.set_yticks(range(1, self.K + 1))
        self.ax_strip.set_yticklabels([f"hole {n}" for n in self.names])
        self.ax_strip.set_xlim(0.5, self.T + 0.5)
        self.ax_strip.set_xlabel("frame")
        for key, bad in self.moved.items():
            if bad.any():
                title = next(t for k, t, _ in PANELS if k == key)
                self.ax_strip.fill_between(self.frame_x, self.K + 0.5, self.K + 0.5 + 0.3 * bad,
                                           step="mid", color="red", alpha=0.8, lw=0, label=f"{title} moved")
        if any(bad.any() for bad in self.moved.values()):
            self.ax_strip.legend(loc="upper right", fontsize=7, frameon=True)

        self.success_spans: list = []
        self.cursors = []
        for ax in self.signal_axes:
            self.cursors.append(ax.axvline(self.t + 1, color="black", lw=1.5))
        self.cursor_strip = self.ax_strip.axvline(self.t + 1, color="black", lw=1.5)

        self.span_selectors = [
            SpanSelector(ax, self.on_select, "horizontal", useblit=True,
                        props=dict(alpha=0.3, facecolor="yellow"), interactive=True,
                        drag_from_anywhere=True)
            for ax in self.signal_axes
        ]

        self.suptitle = self.fig.suptitle("", fontsize=12)
        self.add_buttons()
        self.refresh()

    def add_buttons(self) -> None:
        """Button row at the bottom (same set as label_episodes.py) -- a mouse
        fallback for marking/navigating when there's no camera feed to look at
        (USE_WRIST_CAMERAS=0 / head-only episodes) or keyboard focus isn't
        reliable (e.g. over VNC). Success/Failure act on the current selection,
        same as pressing s/f; per-hole number-key labeling has no button."""
        btn_height, btn_width, btn_y = 0.04, 0.08, 0.02
        buttons = [
            ("Success (S)", 0.05, lambda: self._mark_region(True)),
            ("Failure (F)", 0.14, lambda: self._mark_region(False)),
            ("Clear (C)", 0.23, self.clear),
            ("Undo (U)", 0.32, self.undo),
            ("Prev (P)", 0.50, lambda: self.change_episode(self.idx - 1)),
            ("Next (N)", 0.59, lambda: self.change_episode(self.idx + 1)),
            ("Save", 0.75, self._save_and_refresh),
            ("Quit (Q)", 0.84, self.quit),
        ]
        self.buttons = []
        for label, x, callback in buttons:
            ax_btn = self.fig.add_axes([x, btn_y, btn_width, btn_height])
            btn = Button(ax_btn, label)
            btn.on_clicked(lambda event, cb=callback: cb())
            self.buttons.append(btn)

    def _save_and_refresh(self) -> None:
        self.save()
        self.refresh()   # updates the title's [UNSAVED] tag

    def _strip_image(self) -> np.ndarray:
        """(K, T, 3): grey = not placed, green = placed -- one row per hole,
        independent, so A and B can show different regions."""
        img = np.empty((self.K, self.T, 3), np.float32)
        img[:] = (0.86, 0.86, 0.86)
        img[self.hole_state.T] = (0.30, 0.72, 0.35)
        return img

    def _redraw_success_shading(self) -> None:
        """Shade frames where EVERY hole is placed -- the F/T `success` signal
        this episode will actually write back to the clip."""
        for span in self.success_spans:
            span.remove()
        self.success_spans = []
        all_placed = self.hole_state.all(axis=1)
        in_run = False
        start = 0
        for i, s in enumerate(all_placed):
            if s and not in_run:
                start, in_run = i, True
            elif not s and in_run:
                for ax in self.signal_axes:
                    self.success_spans.append(
                        ax.axvspan(self.frame_x[start], self.frame_x[i - 1], alpha=0.25,
                                  color="lightgreen", zorder=0))
                in_run = False
        if in_run:
            for ax in self.signal_axes:
                self.success_spans.append(
                    ax.axvspan(self.frame_x[start], self.frame_x[-1], alpha=0.25,
                              color="lightgreen", zorder=0))

    def refresh(self) -> None:
        if self.fig is None:
            return
        for key, im in self.im.items():
            im.set_data(self.frames[key][self.t])
        for key, title, static in PANELS:
            if key not in self.panel_title:
                continue
            txt, color = title, "black"
            if static and key in self.shift:
                sft = self.shift[key][self.t]
                ok = not bool(self.moved[key][self.t]) if key in self.moved else True
                txt = f"{title} (static)  shift {sft:.0f}px" if np.isfinite(sft) else f"{title} (static)"
                if not ok:
                    txt, color = f"{txt}  -- MOVED", "red"
            self.panel_title[key].set(text=txt, color=color)
            for sp in self.panel_ax[key].spines.values():
                sp.set_edgecolor("red" if color == "red" else "black")
                sp.set_linewidth(3 if color == "red" else 0.8)
        if self.labels_dirty:   # skip the (potentially many-patch) shading redraw on
            self._redraw_success_shading()   # plain cursor moves -- only labels changing
            self.strip.set_data(self._strip_image())   # need to rebuild it
            self.labels_dirty = False
        for cursor in self.cursors:
            cursor.set_xdata([self.t + 1, self.t + 1])
        self.cursor_strip.set_xdata([self.t + 1, self.t + 1])
        path = self.paths[self.idx]
        all_placed = self.hole_state.all(axis=1)
        states = "  ".join(f"{n}: {'PLACED' if self.hole_state[self.t, k] else 'not placed'}"
                           for k, n in enumerate(self.names))
        mod = "  [UNSAVED]" if self.modified() else ""
        self.suptitle.set_text(
            f"{path.name}  ({self.idx + 1}/{len(self.paths)})   frame {self.t + 1}/{self.T}   "
            f"{states}   |   all placed: {int(all_placed.sum())}/{self.T}{mod}")
        self.fig.canvas.draw_idle()

    def run(self) -> None:
        logger.info("=" * 60 + f"\nEpisode + hole labeler: {len(self.paths)} episode(s), "
                    f"holes: {', '.join(self.names)}\nPress 'h' for the controls\n" + "=" * 60)
        self.setup_figure()
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Combined F/T success + per-hole labeling tool (region+s/f for all holes, "
                    "or number keys per hole)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("episodes", nargs="+", help="raw episode npz file(s) (glob patterns ok)")
    ap.add_argument("--dataset-dir", type=Path, required=True,
                    help="directory with the *_seg*_clean_contact.npz clips (stage 5 output)")
    ap.add_argument("--holes", type=int, default=2, help="number of holes on the object (default 2)")
    ap.add_argument("--hole-names", nargs="*", default=None, help="names, default A B ...")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="where to write holes_<episode>.npz (default: next to the episode)")
    ap.add_argument("--start-from", type=int, default=0)
    ap.add_argument("--crop-dir", type=Path, default=None,
                    help="success-classifier folder whose config.json holds the per-hole crop boxes drawn on the images "
                         "(default: the place_large_cam FUSION_REWARD_DEFAULT.run_dir)")
    ap.add_argument("--task", default="place_large_cam",
                    help="task whose config (src/ptr/config/<task>_config.py FUSION_REWARD_DEFAULT) gives the classifier crop boxes "
                         "(default place_large_cam); a task with no such config draws no boxes")
    ap.add_argument("--no-crop-boxes", action="store_true", help="do not draw the classifier crop boxes")
    ap.add_argument("--full-image", action="store_true",
                    help="show the whole camera images (default: only the area around the crop boxes, for cameras that have one)")
    ap.add_argument("--crop-roi", nargs="*", default=[], metavar="HOLE=x0,y0,x1,y1",
                    help="preview only: replace one hole's drawn crop box (source pixels), e.g. B=1020,597,1260,790; "
                         "the classifier itself is not changed")
    args = ap.parse_args()

    paths = sorted({Path(p) for pat in args.episodes for p in (glob(pat) or [pat]) if Path(p).exists()})
    if not paths:
        logger.error("No episode files found!"); sys.exit(1)
    names = args.hole_names or [chr(ord("A") + i) for i in range(args.holes)]
    if len(names) != args.holes:
        raise SystemExit(f"need one name per hole: {args.holes} holes, {len(names)} names")

    crop_dir = None if args.no_crop_boxes else args.crop_dir
    if crop_dir is None and not args.no_crop_boxes:
        import importlib
        try:
            cfg_mod = importlib.import_module(f"src.ptr.config.{args.task}_config")
            crop_dir = cfg_mod.FUSION_REWARD_DEFAULT.run_dir and (_REPO_ROOT / cfg_mod.FUSION_REWARD_DEFAULT.run_dir)
            logger.info(f"crop boxes: task {args.task} -> {crop_dir}")
        except (ImportError, AttributeError) as e:
            logger.warning(f"crop boxes: no FUSION_REWARD_DEFAULT for task '{args.task}' ({e}) -- no boxes drawn")
    crop_boxes = load_crop_boxes(crop_dir)
    overrides = [] if (args.crop_dir is not None or args.no_crop_boxes or args.task != "place_large_cam") else \
        [(h, r) for h, r in DEFAULT_CROP_ROI_OVERRIDES.items()
         if any(n == h for lst in crop_boxes.values() for n, _ in lst)]   # skip a hole this classifier does not have
    for item in args.crop_roi:
        hole, _, vals = item.partition("=")
        roi = tuple(float(v) for v in vals.split(","))
        if len(roi) != 4:
            raise SystemExit(f"--crop-roi needs HOLE=x0,y0,x1,y1, got '{item}'")
        overrides.append((hole, roi))
    for hole, roi in overrides:
        hits = [(cam, i) for cam, lst in crop_boxes.items() for i, (n, _) in enumerate(lst) if n == hole]
        if not hits:
            raise SystemExit(f"--crop-roi: hole '{hole}' has no crop box (classifier dir: {crop_dir})")
        for cam, i in hits:
            crop_boxes[cam][i] = (hole, roi)
    labeler = EpisodeHoleLabeler(paths, args.dataset_dir, args.holes, names, args.output_dir,
                                 crop_boxes=crop_boxes, zoom=not args.full_image,
                                 tight=args.task != "place_large_cam")   # non-large tasks: show only the cropped image the classifier sees
    if args.start_from:
        labeler.load_episode(min(args.start_from, len(paths) - 1))
    labeler.run()


if __name__ == "__main__":
    main()
