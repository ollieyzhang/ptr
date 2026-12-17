#!/usr/bin/env python3
"""
Interactive episode labeling tool for the place-task success classifier
(ported from libs/insertion_detection/scripts/label_episodes.py, verbatim --
this file has no dependency on that submodule to begin with).

Allows viewing episode data and labeling success regions interactively.

Usage:
    python src/ptr/rewards/place/label_episodes.py data/episodes/<date>/dataset/episode_001_seg00_clean_contact.npz
    python src/ptr/rewards/place/label_episodes.py data/episodes/<date>/dataset/*_clean_contact.npz --x-axis frame

Controls:
    - Click and drag to select a region
    - Press 's' to mark selected region as SUCCESS
    - Press 'f' to mark selected region as FAILURE
    - Press 'c' to clear all labels
    - Press 'u' to undo last label action
    - Press 'z' to zoom to selection
    - Press 'r' to reset zoom
    - Press 'n' to go to next episode (saves current)
    - Press 'p' to go to previous episode
    - Press 'q' to save and quit
    - Press 'h' to show help
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector, Button
from matplotlib.patches import Rectangle
import logging
from typing import List, Optional, Tuple
from glob import glob
import copy

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger(__name__)


class EpisodeLabeler:
    """Interactive labeling tool for episode data."""

    def __init__(self, episode_paths: List[Path], x_axis: str = "time"):
        """
        Args:
            episode_paths: List of paths to episode .npz files
            x_axis: "time" (plot vs timestamp) or "frame" (plot vs frame index,
                1-based, to line up with the video's "Frame N/T" counter).
        """
        self.episode_paths = episode_paths
        self.current_idx = 0
        self.n_episodes = len(episode_paths)
        self.x_axis = x_axis

        # Current episode data
        self.data = None
        self.success = None
        self.timestamps = None
        self.original_success = None  # Keep track of original labels
        self.label_history = []  # For undo functionality

        # Selection state
        self.selection_start = None
        self.selection_end = None

        # UI elements
        self.fig = None
        self.axes = None
        self.span_selectors = []
        self.selection_patches = []

        # Load first episode
        self.load_episode(0)

    def load_episode(self, idx: int):
        """Load episode at given index."""
        if idx < 0 or idx >= self.n_episodes:
            return

        self.current_idx = idx
        path = self.episode_paths[idx]

        logger.info(f"\nLoading episode {idx + 1}/{self.n_episodes}: {path.name}")

        self.data = dict(np.load(path, allow_pickle=True))

        # Get timestamps
        self.timestamps = self.data['timestamp'].astype(np.float64)
        if self.timestamps.ndim == 2:
            self.timestamps = self.timestamps.squeeze()

        # Optionally use a 1-based FRAME index as the x-axis so the plots line up
        # with the video's "Frame N/T" counter. The real timestamps stay in
        # self.data['timestamp'] (untouched on save); this only affects display
        # and span selection.
        self.n_frames = len(self.timestamps)
        if self.x_axis == "frame":
            self.timestamps = np.arange(1, self.n_frames + 1, dtype=np.float64)

        # Get or create success labels
        if 'success' in self.data:
            self.success = self.data['success'].astype(bool)
            if self.success.ndim == 2:
                self.success = self.success.squeeze()
            self.original_success = self.success.copy()
            n_labeled = self.success.sum()
            logger.info(f"  Existing labels: {n_labeled}/{len(self.success)} frames marked as success")
        else:
            T = len(self.timestamps)
            self.success = np.zeros(T, dtype=bool)
            self.original_success = None
            logger.info(f"  No existing labels, created empty success array ({T} frames)")

        self.label_history = []

    def save_episode(self):
        """Save current episode with updated labels."""
        path = self.episode_paths[self.current_idx]

        # Update success in data dict
        # Save as (T, 1) to match expected format
        self.data['success'] = self.success[:, np.newaxis]

        # Save to file
        np.savez(path, **self.data)

        n_success = self.success.sum()
        logger.info(f"Saved {path.name}: {n_success}/{len(self.success)} frames marked as success")

    def setup_figure(self):
        """Create the matplotlib figure with plots."""
        plt.close('all')

        self.fig, self.axes = plt.subplots(5, 1, figsize=(14, 10), sharex=True)
        self.fig.canvas.manager.set_window_title('Episode Labeler')

        # Connect keyboard events
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)

        self.update_plots()

        # Setup span selectors for each axis
        self.span_selectors = []
        for ax in self.axes:
            span = SpanSelector(
                ax, self.on_select, 'horizontal',
                useblit=True,
                props=dict(alpha=0.3, facecolor='yellow'),
                interactive=True,
                drag_from_anywhere=True
            )
            self.span_selectors.append(span)

        # Add buttons
        self.add_buttons()

        plt.tight_layout()
        plt.subplots_adjust(bottom=0.12, top=0.92)

    def update_plots(self):
        """Update all plots with current data."""
        path = self.episode_paths[self.current_idx]
        T = len(self.timestamps)

        # Extract signals
        wrench = self.data['wrench_at_TCP'].astype(np.float32)
        if wrench.ndim == 3:
            wrench_mean = wrench.mean(axis=1)
        else:
            wrench_mean = wrench
        force = wrench_mean[:, :3]
        torque = wrench_mean[:, 3:]
        fz = force[:, 2]
        force_mag = np.linalg.norm(force, axis=1)

        # Use TCP-frame velocities if available
        if 'arm_action_tcp' in self.data:
            v_cmd = self.data['arm_action_tcp'][:, :3]
            v_meas = self.data['arm_action_without_compliance_tcp'][:, :3]
            vel_label = " (TCP frame)"
        else:
            v_cmd = self.data['arm_action'][:, :3]
            v_meas = self.data['arm_action_without_compliance'][:, :3]
            vel_label = " (chassis frame)"

        v_cmd_mag = np.linalg.norm(v_cmd, axis=1)
        v_meas_mag = np.linalg.norm(v_meas, axis=1)
        vel_ratio = v_meas_mag / (v_cmd_mag + 1e-6)

        pose = self.data['chassis_T_tcp']

        # Clear axes
        for ax in self.axes:
            ax.clear()

        # Helper to shade success regions
        def shade_success(ax):
            # Patches are already removed by ax.clear() above,
            # so just reset the list without calling .remove()
            ax._success_patches = []

            in_success = False
            start_idx = 0
            for i, s in enumerate(self.success):
                if s and not in_success:
                    start_idx = i
                    in_success = True
                elif not s and in_success:
                    rect = ax.axvspan(
                        self.timestamps[start_idx], self.timestamps[i-1],
                        alpha=0.3, color='lightgreen', zorder=0
                    )
                    ax._success_patches.append(rect)
                    in_success = False
            if in_success:
                rect = ax.axvspan(
                    self.timestamps[start_idx], self.timestamps[-1],
                    alpha=0.3, color='lightgreen', zorder=0
                )
                ax._success_patches.append(rect)

        # Plot 1: Force
        ax = self.axes[0]
        shade_success(ax)
        ax.plot(self.timestamps, force[:, 0], 'r-', label='Fx', linewidth=1, alpha=0.7)
        ax.plot(self.timestamps, force[:, 1], 'g-', label='Fy', linewidth=1, alpha=0.7)
        ax.plot(self.timestamps, fz, 'b-', label='Fz', linewidth=1.5)
        ax.plot(self.timestamps, force_mag, 'k--', label='|F|', linewidth=1, alpha=0.5)
        ax.set_ylabel('Force (N)')
        ax.legend(loc='upper right', ncol=4, fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title('Force at TCP (Fz = insertion axis)')

        # Plot 2: Velocity Z + actual velocity norm
        ax = self.axes[1]
        shade_success(ax)
        ax.plot(self.timestamps, v_cmd[:, 2] * 100, 'b-', label='Vz cmd', linewidth=1.5)
        ax.plot(self.timestamps, v_meas[:, 2] * 100, 'r-', label='Vz meas', linewidth=1.5)
        ax.plot(self.timestamps, v_meas_mag * 100, 'k--', label='|V meas|', linewidth=1, alpha=0.6)
        ax.set_ylabel('Velocity (cm/s)')
        ax.legend(loc='upper right', ncol=3, fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_title(f'Z-axis Velocity & Measured Speed{vel_label}')

        # Plot 3: Velocity ratio
        ax = self.axes[2]
        shade_success(ax)
        ax.plot(self.timestamps, vel_ratio, 'purple', linewidth=1.5)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
        ax.axhline(y=0.5, color='orange', linestyle='--', alpha=0.5)
        ax.set_ylabel('|V_meas|/|V_cmd|')
        ax.set_ylim(0, 1.5)
        ax.grid(True, alpha=0.3)
        ax.set_title('Velocity Ratio (low = constrained)')

        # Plot 4: Position Z
        ax = self.axes[3]
        shade_success(ax)
        ax.plot(self.timestamps, pose[:, 2] * 100, 'b-', linewidth=1.5)
        ax.set_ylabel('Z Position (cm)')
        ax.grid(True, alpha=0.3)
        ax.set_title('TCP Z Position')

        # Plot 5: Success label visualization
        ax = self.axes[4]
        ax.fill_between(self.timestamps, 0, self.success.astype(float),
                       step='mid', alpha=0.5, color='green', label='Success')
        ax.set_ylabel('Success')
        ax.set_xlabel('Frame' if self.x_axis == 'frame' else 'Time (s)')
        ax.set_ylim(-0.1, 1.1)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(['No', 'Yes'])
        ax.grid(True, alpha=0.3)
        ax.set_title('Success Labels (click+drag to select, S=success, F=failure)')

        # Update title
        n_success = self.success.sum()
        modified = "" if self.original_success is None else (
            " [MODIFIED]" if not np.array_equal(self.success, self.original_success) else ""
        )
        span_str = (f'{T} frames' if self.x_axis == 'frame'
                    else f'{T} frames, {float(self.timestamps[-1]):.1f}s')
        self.fig.suptitle(
            f'Episode {self.current_idx + 1}/{self.n_episodes}: {path.name}\n'
            f'{span_str}, {n_success} success frames{modified}',
            fontsize=12
        )

        self.fig.canvas.draw_idle()

    def add_buttons(self):
        """Add control buttons to the figure."""
        # Button positions: [left, bottom, width, height]
        btn_height = 0.04
        btn_width = 0.08
        btn_y = 0.02

        buttons = [
            ('Success (S)', 0.05, self.mark_success),
            ('Failure (F)', 0.14, self.mark_failure),
            ('Clear (C)', 0.23, self.clear_labels),
            ('Undo (U)', 0.32, self.undo),
            ('Prev (P)', 0.50, self.prev_episode),
            ('Next (N)', 0.59, self.next_episode),
            ('Save', 0.75, self.save_current),
            ('Quit (Q)', 0.84, self.quit_app),
        ]

        self.buttons = []
        for label, x, callback in buttons:
            ax_btn = self.fig.add_axes([x, btn_y, btn_width, btn_height])
            btn = Button(ax_btn, label)
            btn.on_clicked(lambda event, cb=callback: cb())
            self.buttons.append(btn)

    def on_select(self, xmin, xmax):
        """Handle span selection."""
        self.selection_start = xmin
        self.selection_end = xmax
        if self.x_axis == 'frame':
            logger.info(f"Selected frames {xmin:.0f}-{xmax:.0f} (Press S for success, F for failure)")
        else:
            logger.info(f"Selected: {xmin:.2f}s - {xmax:.2f}s (Press S for success, F for failure)")

    def on_key_press(self, event):
        """Handle keyboard events."""
        if event.key == 's':
            self.mark_success()
        elif event.key == 'f':
            self.mark_failure()
        elif event.key == 'c':
            self.clear_labels()
        elif event.key == 'u':
            self.undo()
        elif event.key == 'n':
            self.next_episode()
        elif event.key == 'p':
            self.prev_episode()
        elif event.key == 'q':
            self.quit_app()
        elif event.key == 'h':
            self.show_help()
        elif event.key == 'r':
            # Reset zoom
            for ax in self.axes:
                ax.autoscale()
            self.fig.canvas.draw_idle()

    def mark_success(self):
        """Mark selected region as success."""
        if self.selection_start is None or self.selection_end is None:
            logger.warning("No region selected. Click and drag to select a region first.")
            return

        self._mark_region(True)

    def mark_failure(self):
        """Mark selected region as failure."""
        if self.selection_start is None or self.selection_end is None:
            logger.warning("No region selected. Click and drag to select a region first.")
            return

        self._mark_region(False)

    def _mark_region(self, value: bool):
        """Mark region with given value."""
        # Save for undo
        self.label_history.append(self.success.copy())

        # Find indices in the selected time range
        mask = (self.timestamps >= self.selection_start) & (self.timestamps <= self.selection_end)
        n_frames = mask.sum()

        self.success[mask] = value

        label_str = "SUCCESS" if value else "FAILURE"
        if self.x_axis == 'frame':
            span = f"frames {self.selection_start:.0f}-{self.selection_end:.0f}"
        else:
            span = f"{self.selection_start:.2f}s - {self.selection_end:.2f}s"
        logger.info(f"Marked {n_frames} frames ({span}) as {label_str}")

        # Clear selection
        self.selection_start = None
        self.selection_end = None

        self.update_plots()

    def clear_labels(self):
        """Clear all labels."""
        self.label_history.append(self.success.copy())
        self.success[:] = False
        logger.info("Cleared all labels")
        self.update_plots()

    def undo(self):
        """Undo last label action."""
        if self.label_history:
            self.success = self.label_history.pop()
            logger.info("Undid last action")
            self.update_plots()
        else:
            logger.info("Nothing to undo")

    def save_current(self):
        """Save current episode."""
        self.save_episode()
        self.original_success = self.success.copy()
        self.update_plots()  # Update title to remove [MODIFIED]

    def next_episode(self):
        """Go to next episode (auto-saves current if modified)."""
        if self.original_success is not None and not np.array_equal(self.success, self.original_success):
            self.save_episode()
        elif self.original_success is None and self.success.sum() > 0:
            self.save_episode()

        if self.current_idx < self.n_episodes - 1:
            self.load_episode(self.current_idx + 1)
            self.update_plots()
        else:
            logger.info("Already at last episode")

    def prev_episode(self):
        """Go to previous episode (auto-saves current if modified)."""
        if self.original_success is not None and not np.array_equal(self.success, self.original_success):
            self.save_episode()
        elif self.original_success is None and self.success.sum() > 0:
            self.save_episode()

        if self.current_idx > 0:
            self.load_episode(self.current_idx - 1)
            self.update_plots()
        else:
            logger.info("Already at first episode")

    def quit_app(self):
        """Save and quit."""
        if self.original_success is not None and not np.array_equal(self.success, self.original_success):
            self.save_episode()
        elif self.original_success is None and self.success.sum() > 0:
            self.save_episode()

        logger.info("\nLabeling complete!")
        plt.close('all')

    def show_help(self):
        """Show help dialog."""
        help_text = """
Episode Labeling Controls:
─────────────────────────
Mouse:
  • Click and drag on any plot to select a time region

Keyboard:
  S - Mark selected region as SUCCESS
  F - Mark selected region as FAILURE
  C - Clear all labels
  U - Undo last action
  N - Next episode (auto-saves)
  P - Previous episode (auto-saves)
  R - Reset zoom
  Q - Save and quit
  H - Show this help

Tips:
  • Green shaded regions indicate SUCCESS labels
  • Look for force drop + velocity constraint as insertion indicators
  • Labels are auto-saved when navigating between episodes
        """
        logger.info(help_text)

    def run(self):
        """Start the labeling interface."""
        logger.info("\n" + "="*60)
        logger.info("Episode Labeling Tool")
        logger.info("="*60)
        logger.info(f"Loaded {self.n_episodes} episode(s)")
        logger.info("Press 'H' for help")
        logger.info("="*60)

        self.setup_figure()
        plt.show()


def main():
    parser = argparse.ArgumentParser(
        description='Interactive episode labeling tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument(
        'episodes',
        nargs='+',
        help='Episode file(s) to label (supports glob patterns)'
    )
    parser.add_argument(
        '--start-from',
        type=int,
        default=0,
        help='Index to start from (0-based)'
    )
    parser.add_argument(
        '--x-axis',
        choices=['time', 'frame'],
        default='time',
        help="Plot x-axis: 'time' (timestamp, default) or 'frame' (1-based frame "
             "index, to align with the video's 'Frame N/T' counter)"
    )

    args = parser.parse_args()

    # Expand glob patterns
    episode_paths = []
    for pattern in args.episodes:
        matches = glob(pattern)
        if matches:
            episode_paths.extend(matches)
        else:
            # Try as direct path
            if Path(pattern).exists():
                episode_paths.append(pattern)
            else:
                logger.warning(f"No files found matching: {pattern}")

    episode_paths = sorted(set(episode_paths))
    episode_paths = [Path(p) for p in episode_paths]

    if not episode_paths:
        logger.error("No episode files found!")
        sys.exit(1)

    logger.info(f"Found {len(episode_paths)} episode(s) to label")

    # Create and run labeler
    labeler = EpisodeLabeler(episode_paths, x_axis=args.x_axis)

    if args.start_from > 0:
        labeler.load_episode(min(args.start_from, len(episode_paths) - 1))

    labeler.run()


if __name__ == '__main__':
    main()
