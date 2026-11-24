#!/usr/bin/env python3
"""
Interactive per-hole labeling tool for the image-based success classifier.

Shows the left-wrist, head and right-wrist cameras of an episode side by side, with a
timeline underneath (one strip per hole, plus the |F| trace and a marker where a camera
that should be static moved). Scrub to a frame and say whether each hole is placed
correctly (seated) from there on. The task counts as successful when ALL holes are placed.

Run on the merged episodes written by sync_cameras.py (raw/episode_NNN.npz), NOT on the
contact-trimmed clips: the image classifier needs the approach (empty holes) and the end
state (filled holes) that the contact filter removes.

Usage (from the repo root):
    python src/ptr/rewards/place/label_holes.py data/place_small/episodes/2026-10-20/raw/episode_*.npz
    python src/ptr/rewards/place/label_holes.py <episodes...> --holes 3 --hole-names A B C

Labels are saved NEXT TO each episode as ``holes_<episode>.npz`` (the episode file itself,
often >1 GB, is never rewritten, and its own ``success`` -- the F/T label -- is never touched):
    hole_filled        (T, K) bool   hole k is placed correctly at frame t
    success_all_holes  (T, 1) bool   all holes placed (a SEPARATE key from the F/T ``success``)
    hole_names         (K,)   str

Controls:
    Left / Right            previous / next frame
    Shift+Left / Right      -10 / +10 frames          Home / End   first / last frame
    Space                   play / pause (5 fps)       click the timeline to jump
    1 .. 9                  hole 1..9 PLACED from this frame onward
    ! @ # $ % ^ & * (       (Shift+1..9) hole 1..9 NOT placed from this frame onward
    u  undo                 c  clear all labels of this episode
    s  save                 n / p  next / previous episode (auto-saves)
    q  save and quit        h  show this help

"From this frame onward" matches how insertion works (a hole stays filled): press the number
at the first frame where the peg is fully seated. Use Shift+number only for a hole that
becomes unseated later (failed insertion, peg pulled out).
"""
from __future__ import annotations

import argparse
import logging
import sys
from glob import glob
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# (npz key, title, static camera?) -- left wrist, head, right wrist, as in the plan
PANELS = [("rgb_left_wrist", "left wrist", True),
          ("rgb", "head", True),
          ("rgb_right_wrist", "right wrist", False)]
SHIFTED_DIGITS = "!@#$%^&*("
DISPLAY_SCALE_ABOVE = 700     # downsample frames wider than this (the 1280-px head image)


def sidecar_path(episode: Path, output_dir: Optional[Path]) -> Path:
    """Label file for ``episode``. The name starts with ``holes_`` on purpose: it must NOT match
    the ``episode_*.npz`` globs that stage 5 (assembly_demo_npz_preprocess.py) and the training
    scripts use to find episodes, or the labels would be mistaken for an episode."""
    return (output_dir or episode.parent) / f"holes_{episode.stem}.npz"


def _display(frames: np.ndarray) -> np.ndarray:
    """Downsample wide frames (head) so the figure stays responsive; wrist frames pass through."""
    import cv2
    w = frames.shape[2]
    if w <= DISPLAY_SCALE_ABOVE:
        return frames
    s = DISPLAY_SCALE_ABOVE / w
    size = (round(w * s), round(frames.shape[1] * s))
    return np.stack([cv2.resize(f, size, interpolation=cv2.INTER_AREA) for f in frames])


class HoleLabeler:
    """Interactive labeling tool for per-hole 'placed correctly' state."""

    def __init__(self, episode_paths: list[Path], n_holes: int, hole_names: list[str],
                 output_dir: Optional[Path] = None):
        if len(hole_names) != n_holes or n_holes > 9:
            raise ValueError("need 1..9 holes and one name per hole")
        self.paths, self.K, self.names, self.output_dir = episode_paths, n_holes, hole_names, output_dir
        self.idx, self.t, self.playing = 0, 0, False
        self.history: list[np.ndarray] = []
        self.fig = None
        self.load_episode(0)

    # -- data ------------------------------------------------------------------
    def load_episode(self, idx: int) -> None:
        self.idx, self.t = idx, 0
        path = self.paths[idx]
        logger.info(f"\nLoading episode {idx + 1}/{len(self.paths)}: {path.name} (this reads the camera arrays)")
        d = np.load(path, allow_pickle=True)
        self.T = len(d["timestamp"])
        self.time_s = (d["timestamp"].reshape(-1).astype(np.float64)
                       - float(d["timestamp"].reshape(-1)[0])) * 1e-9
        self.frames = {key: _display(d[key]) for key, _, _ in PANELS if key in d.files}
        missing = [t for k, t, _ in PANELS if k not in self.frames]
        if missing:
            logger.warning(f"  no frames for: {', '.join(missing)}")
        self.stable = {k: d[f"cam_stable_{k}"].astype(bool) for k, _, st in PANELS
                       if st and f"cam_stable_{k}" in d.files}
        self.shift = {k: d[f"cam_shift_px_{k}"].astype(np.float32) for k, _, st in PANELS
                      if st and f"cam_shift_px_{k}" in d.files}
        # "moved" = measured AND beyond the threshold. Unmeasured steps (NaN shift: no frame, or
        # before the reference frame) are unknown, not moved.
        self.moved = {k: ~self.stable[k] & np.isfinite(self.shift[k]) for k in self.stable if k in self.shift}
        wr = d["wrench_at_TCP"].astype(np.float32) if "wrench_at_TCP" in d.files else None
        self.force = np.linalg.norm(wr.mean(axis=1)[:, :3], axis=1) if wr is not None else None
        # existing labels: sidecar first, then a hole_filled key inside the episode
        sc = sidecar_path(path, self.output_dir)
        if sc.exists():
            self.state = np.load(sc)["hole_filled"].astype(bool)
            logger.info(f"  loaded labels from {sc.name}")
        elif "hole_filled" in d.files:
            self.state = d["hole_filled"].astype(bool)
        else:
            self.state = np.zeros((self.T, self.K), bool)
        if self.state.shape != (self.T, self.K):
            raise ValueError(f"{path.name}: saved labels {self.state.shape} != ({self.T}, {self.K})")
        self.saved_state = self.state.copy()
        self.history = []

    def modified(self) -> bool:
        return not np.array_equal(self.state, self.saved_state)

    def save(self) -> None:
        sc = sidecar_path(self.paths[self.idx], self.output_dir)
        sc.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sc, hole_filled=self.state, success_all_holes=self.state.all(axis=1, keepdims=True),
                 hole_names=np.array(self.names))
        self.saved_state = self.state.copy()
        n = self.state.all(axis=1).sum()
        logger.info(f"Saved {sc.name}: " + ", ".join(f"{nm}={int(self.state[:, k].sum())}" for k, nm in
                                                      enumerate(self.names)) + f" placed frames; all placed={int(n)}/{self.T}")

    # -- labeling ----------------------------------------------------------------
    def set_from_here(self, hole: int, placed: bool) -> None:
        if not 0 <= hole < self.K:
            return
        self.history.append(self.state.copy())
        self.state[self.t:, hole] = placed
        logger.info(f"hole {self.names[hole]}: {'PLACED' if placed else 'NOT placed'} from frame {self.t} "
                    f"({self.time_s[self.t]:.1f} s) onward")
        self.refresh()

    def undo(self) -> None:
        if self.history:
            self.state = self.history.pop()
            self.refresh()
        else:
            logger.info("Nothing to undo")

    def clear(self) -> None:
        self.history.append(self.state.copy())
        self.state[:] = False
        self.refresh()

    # -- navigation ---------------------------------------------------------------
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

    # -- events -------------------------------------------------------------------
    def on_key(self, event) -> None:
        k = event.key
        if k == "right": self.goto(self.t + 1)
        elif k == "left": self.goto(self.t - 1)
        elif k == "shift+right": self.goto(self.t + 10)
        elif k == "shift+left": self.goto(self.t - 10)
        elif k == "home": self.goto(0)
        elif k == "end": self.goto(self.T - 1)
        elif k == " ": self.toggle_play()
        elif k is not None and len(k) == 1 and k in "123456789":
            self.set_from_here(int(k) - 1, True)
        elif k is not None and len(k) == 1 and k in SHIFTED_DIGITS:
            self.set_from_here(SHIFTED_DIGITS.index(k), False)
        elif k == "u": self.undo()
        elif k == "c": self.clear()
        elif k == "s": self.save()
        elif k == "n": self.change_episode(self.idx + 1)
        elif k == "p": self.change_episode(self.idx - 1)
        elif k == "q": self.quit()
        elif k == "h": logger.info(__doc__)

    def on_click(self, event) -> None:
        if event.inaxes in (self.ax_tl, self.ax_force) and event.xdata is not None:
            self.goto(round(event.xdata))

    def toggle_play(self) -> None:
        self.playing = not self.playing
        if self.playing:
            self.timer.start()
        else:
            self.timer.stop()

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

    # -- drawing -------------------------------------------------------------------
    def setup_figure(self) -> None:
        for name in [k for k in plt.rcParams if k.startswith("keymap.")]:
            plt.rcParams[name] = []                 # free s, q, p, h, c, o, f, arrows for our own keys
        plt.close("all")
        self.fig = plt.figure(figsize=(17, 9.5))
        self.fig.canvas.manager.set_window_title("Hole labeler")
        gs = GridSpec(3, 3, height_ratios=[5.2, 1.5 + 0.35 * self.K, 1.3], hspace=0.28,
                      left=0.065, right=0.985, top=0.93, bottom=0.05)
        self.im, self.panel_ax, self.panel_title = {}, {}, {}
        for col, (key, title, static) in enumerate(PANELS):
            ax = self.fig.add_subplot(gs[0, col])
            ax.set_xticks([]); ax.set_yticks([])
            frames = self.frames.get(key)
            if frames is None:
                ax.text(0.5, 0.5, f"{title}\n(no frames)", ha="center", va="center", transform=ax.transAxes)
            else:
                self.im[key] = ax.imshow(frames[0])
            self.panel_ax[key] = ax
            self.panel_title[key] = ax.set_title(title, fontsize=11)

        self.ax_tl = self.fig.add_subplot(gs[1, :])
        self.ax_force = self.fig.add_subplot(gs[2, :], sharex=self.ax_tl)
        self.strip = self.ax_tl.imshow(self._strip_image(), aspect="auto", interpolation="nearest",
                                       extent=(-0.5, self.T - 0.5, self.K + 0.5, 0.5))
        self.ax_tl.set_yticks(range(1, self.K + 1))
        self.ax_tl.set_yticklabels([f"hole {n}" for n in self.names])
        self.ax_tl.set_xlim(-0.5, self.T - 0.5)
        self.ax_tl.tick_params(labelbottom=False)
        # camera-moved markers: a bar over the top of the timeline where a static camera shifted
        for key, bad in self.moved.items():
            if bad.any():
                title = next(t for k, t, _ in PANELS if k == key)
                self.ax_tl.fill_between(np.arange(self.T), 0.5, 0.5 + 0.18 * bad, step="mid",
                                        color="red", alpha=0.8, linewidth=0, label=f"{title} moved")
        if any(bad.any() for bad in self.moved.values()):
            self.ax_tl.legend(loc="upper right", fontsize=8, frameon=True)
        self.cursor_tl = self.ax_tl.axvline(self.t, color="black", lw=1.5)
        if self.force is not None:
            self.ax_force.plot(np.arange(self.T), self.force, color="tab:blue", lw=1)
            self.ax_force.set_ylabel("|F| (N)")
        self.ax_force.set_xlabel("frame")
        self.ax_force.grid(alpha=0.3)
        self.cursor_f = self.ax_force.axvline(self.t, color="black", lw=1.5)
        self.suptitle = self.fig.suptitle("", fontsize=12)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.timer = self.fig.canvas.new_timer(interval=200)
        self.timer.add_callback(self._tick)
        self.refresh()

    def _strip_image(self) -> np.ndarray:
        """(K, T, 3): grey = not placed, green = placed correctly."""
        img = np.empty((self.K, self.T, 3), np.float32)
        img[:] = (0.86, 0.86, 0.86)
        img[self.state.T] = (0.30, 0.72, 0.35)
        return img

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
                s = self.shift[key][self.t]
                ok = not bool(self.moved[key][self.t]) if key in self.moved else True
                txt = f"{title} (static)  shift {s:.0f}px" if np.isfinite(s) else f"{title} (static)"
                if not ok:
                    txt, color = f"{txt}  -- MOVED", "red"
            self.panel_title[key].set(text=txt, color=color)
            for sp in self.panel_ax[key].spines.values():
                sp.set_edgecolor("red" if color == "red" else "black")
                sp.set_linewidth(3 if color == "red" else 0.8)
        self.strip.set_data(self._strip_image())
        self.cursor_tl.set_xdata([self.t, self.t])
        self.cursor_f.set_xdata([self.t, self.t])
        states = "   ".join(f"{n}: {'PLACED' if self.state[self.t, k] else 'not placed'}"
                            for k, n in enumerate(self.names))
        ok = "TASK SUCCESS" if self.state[self.t].all() else "task not complete"
        mod = "  [UNSAVED]" if self.modified() else ""
        self.suptitle.set_text(f"{self.paths[self.idx].name}  ({self.idx + 1}/{len(self.paths)})   "
                               f"frame {self.t + 1}/{self.T}  t={self.time_s[self.t]:.1f}s   |   {states}   |   {ok}{mod}")
        self.fig.canvas.draw_idle()

    def run(self) -> None:
        logger.info("=" * 60 + f"\nHole labeling tool: {len(self.paths)} episode(s), holes: {', '.join(self.names)}\n"
                    "Press 'h' for the controls\n" + "=" * 60)
        self.setup_figure()
        plt.show()


def main() -> None:
    ap = argparse.ArgumentParser(description="Per-hole labeling tool", formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__)
    ap.add_argument("episodes", nargs="+", help="episode npz file(s) (glob patterns ok)")
    ap.add_argument("--holes", type=int, default=2, help="number of holes on the object (default 2)")
    ap.add_argument("--hole-names", nargs="*", default=None, help="names, default A B C ...")
    ap.add_argument("--output-dir", type=Path, default=None, help="where to write <episode>.holes.npz (default: next to the episode)")
    ap.add_argument("--start-from", type=int, default=0)
    args = ap.parse_args()

    paths = sorted({Path(p) for pat in args.episodes for p in (glob(pat) or [pat]) if Path(p).exists()})
    if not paths:
        logger.error("No episode files found!"); sys.exit(1)
    names = args.hole_names or [chr(ord("A") + i) for i in range(args.holes)]
    labeler = HoleLabeler(paths, args.holes, names, args.output_dir)
    if args.start_from:
        labeler.load_episode(min(args.start_from, len(paths) - 1))
    labeler.run()


if __name__ == "__main__":
    main()
