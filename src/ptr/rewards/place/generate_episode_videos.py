#!/usr/bin/env python3
"""
Generate MP4 videos from episode RGB data with a success-label border + info panel
(ported from libs/insertion_detection/scripts/generate_episode_videos.py, verbatim
-- this file has no dependency on that submodule to begin with).

Combines two overlays:
  * a thick coloured BORDER (outline) around the whole frame, whose colour
    encodes the ground-truth ``success`` label, mirroring
    ``generate_inference_video.py``:
        success == 1        -> GREEN  border + "SUCCESS"
        success == 0        -> RED    border + "FAILURE"
        no 'success' field  -> WHITE  border + "UNLABELED"
  * the original info PANEL (timestamp, frame counter, force / Fz bar, velocity)
    drawn in the dark strip above the image.

No checkpoint is needed — the border comes from the labels stored in the episode.

Usage:
    python src/ptr/rewards/place/generate_episode_videos.py data/episodes/<date>/dataset/episode_001_seg00_clean_contact.npz
    python src/ptr/rewards/place/generate_episode_videos.py data/episodes/<date>/dataset/*_clean_contact.npz --output-dir videos/
    python src/ptr/rewards/place/generate_episode_videos.py data/episodes/<date>/dataset/*_clean_contact.npz --fps 10 --border-width 24
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import logging
from glob import glob

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.ptr.rewards.video_utils import open_video_writer
from typing import Optional

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(levelname)s | %(message)s')
logger = logging.getLogger(__name__)


# Camera tiles, left to right (same order as clip_episode_video.py's PANELS). A key the
# episode doesn't have is skipped, so a head-only episode keeps its single-camera video.
CAMERA_PANELS = [("rgb_left_wrist", "left wrist"), ("rgb", "head"), ("rgb_right_wrist", "right wrist")]
PANEL_H = 360


def _camera_strip(data, t: int, cameras: list, cv2) -> np.ndarray:
    """The cameras of step ``t`` side by side (BGR), each scaled to PANEL_H tall and titled."""
    tiles = []
    for key, title in cameras:
        bgr = cv2.cvtColor(data[key][t], cv2.COLOR_RGB2BGR)
        scale = PANEL_H / bgr.shape[0]
        tile = cv2.resize(bgr, (round(bgr.shape[1] * scale), PANEL_H))
        cv2.putText(tile, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 2, cv2.LINE_AA)
        tiles.append(tile)
    return np.hstack(tiles)


def generate_video(
    episode_path: Path,
    output_dir: Path,
    fps: float = 5.0,
    show_forces: bool = True,
    show_velocity: bool = True,
    border_width: int = 16,
    codec: str = 'mp4v',
    head_only: bool = False
) -> Optional[Path]:
    """
    Generate MP4 video from episode RGB data.

    The image sits under an info panel (timestamp / force / velocity) and the
    whole frame is wrapped in a coloured border encoding the ground-truth
    ``success`` label (green=1, red=0, white=no label).

    Args:
        episode_path: Path to episode .npz file
        output_dir: Directory to save video
        fps: Frames per second
        show_forces: Overlay force data in the info panel
        show_velocity: Overlay velocity data in the info panel
        border_width: Thickness (px) of the success-label border
        codec: Fallback cv2 codec (mp4v, avc1, XVID), only used if ffmpeg is missing; videos are written as H.264 via ffmpeg
        head_only: Show only the head camera (``rgb``) even if the episode has wrist cameras

    Returns:
        Path to generated video or None if failed
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV not installed. Install with: pip install opencv-python")
        return None

    # Load episode data
    logger.info(f"Loading {episode_path.name}...")
    data = np.load(episode_path, allow_pickle=True)

    # Check for RGB data
    if 'rgb' not in data:
        logger.warning(f"No 'rgb' field in {episode_path.name}, skipping")
        return None

    rgb = data['rgb']
    T = rgb.shape[0]

    if rgb.size == 0 or rgb.max() == 0:
        logger.warning(f"RGB data is empty or all zeros in {episode_path.name}, skipping")
        return None

    logger.info(f"  RGB shape: {rgb.shape}, dtype: {rgb.dtype}")

    # Get timestamps
    timestamps = data['timestamp'].astype(np.float64)
    if timestamps.ndim == 2:
        timestamps = timestamps.squeeze()

    # Get force data if requested
    force_data = None
    if show_forces and 'wrench_at_TCP' in data:
        wrench = data['wrench_at_TCP'].astype(np.float32)
        if wrench.ndim == 3:
            force_data = wrench.mean(axis=1)[:, :3]  # (T, 3) - fx, fy, fz
        else:
            force_data = wrench[:, :3]

    # Get velocity data if requested
    velocity_data = None
    if show_velocity:
        if 'arm_action_tcp' in data:
            v_cmd = data['arm_action_tcp'][:, :3]
            v_meas = data['arm_action_without_compliance_tcp'][:, :3]
        elif 'arm_action' in data:
            v_cmd = data['arm_action'][:, :3]
            v_meas = data['arm_action_without_compliance'][:, :3]
        else:
            v_cmd = v_meas = None
        if v_cmd is not None:
            velocity_data = (v_cmd, v_meas)

    # Get success labels if available. `has_success` distinguishes "labeled 0"
    # (red) from "no label at all" (white border).
    has_success = 'success' in data
    success = None
    if has_success:
        success = data['success'].astype(bool)
        if success.ndim == 2:
            success = success.squeeze()

    # Prepare video writer
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{episode_path.stem}.mp4"

    # --- Geometry: [border] -> [info panel + RGB] -> [border] -----------------
    cameras = [] if head_only else [c for c in CAMERA_PANELS if c[0] in data]
    multi_camera = len(cameras) > 1
    if multi_camera:
        h, w = _camera_strip(data, 0, cameras, cv2).shape[:2]
    else:
        h, w = rgb.shape[1], rgb.shape[2]
    bw = border_width
    overlay_height = 120 if (show_forces or show_velocity) else 40
    content_height = h + overlay_height
    content_width = max(w, 400)             # min width so panel text fits
    frame_height = content_height + 2 * bw
    frame_width = content_width + 2 * bw

    # Initialize video writer
    video_writer = open_video_writer(
        output_path, fps, (frame_width, frame_height), fallback_codec=codec
    )

    if not video_writer.isOpened():
        logger.error(f"Failed to create video writer for {output_path}")
        return None

    logger.info(f"  Generating video: {frame_width}x{frame_height} @ {fps} fps")

    # Colour constants (BGR for OpenCV), matching generate_inference_video
    GREEN_BGR = (0, 200, 0)
    RED_BGR = (0, 0, 220)
    WHITE_BGR = (255, 255, 255)

    # Generate frames
    for t in range(T):
        # --- Success -> border colour + status text (the "outline" overlay) --
        if not has_success:
            border_colour, status, status_colour = WHITE_BGR, "UNLABELED", WHITE_BGR
        elif success[t]:
            border_colour, status, status_colour = GREEN_BGR, "SUCCESS", (0, 255, 0)
        else:
            border_colour, status, status_colour = RED_BGR, "FAILURE", (0, 0, 255)

        # Outer canvas filled with the border colour; content drawn into `frame`.
        canvas = np.full((frame_height, frame_width, 3), border_colour, dtype=np.uint8)
        frame = np.zeros((content_height, content_width, 3), dtype=np.uint8)

        # --- Info panel (the original "frame overlay") -----------------------
        # Copy RGB data (convert RGB to BGR for OpenCV), centred under the panel.
        if multi_camera:
            rgb_frame = _camera_strip(data, t, cameras, cv2)
        else:
            rgb_frame = rgb[t]
            if rgb_frame.shape[2] == 3:
                rgb_frame = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2BGR)
        x_offset = (content_width - w) // 2
        frame[overlay_height:overlay_height + h, x_offset:x_offset + w] = rgb_frame

        # Draw overlay background
        frame[:overlay_height, :] = (40, 40, 40)  # Dark gray

        # Draw timestamp
        time_str = f"t = {timestamps[t]:.2f}s"
        frame_str = f"Frame {t+1}/{T}"
        cv2.putText(frame, time_str, (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        cv2.putText(frame, frame_str, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (200, 200, 200), 1)

        # Draw episode name
        cv2.putText(frame, episode_path.stem, (content_width - 150, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Draw success status (mirrors the border colour)
        cv2.putText(frame, status, (content_width - 130, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_colour, 2)

        # Draw force data
        if force_data is not None:
            fx, fy, fz = force_data[t]
            force_str = f"F: [{fx:6.1f}, {fy:6.1f}, {fz:6.1f}] N"
            fmag = np.linalg.norm(force_data[t])
            force_mag_str = f"|F| = {fmag:.1f} N"

            cv2.putText(frame, force_str, (10, 75), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (100, 200, 255), 1)
            cv2.putText(frame, force_mag_str, (10, 95), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (100, 200, 255), 1)

            # Draw force bar
            bar_x = 250
            bar_width = 100
            bar_height = 15

            # Fz bar (insertion axis)
            fz_normalized = np.clip(fz / 50.0, -1, 1)  # Normalize to [-50, 50] N
            fz_bar_width = int(abs(fz_normalized) * bar_width / 2)
            bar_y = 68

            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                          (100, 100, 100), 1)
            if fz_normalized >= 0:
                cv2.rectangle(frame, (bar_x + bar_width//2, bar_y),
                              (bar_x + bar_width//2 + fz_bar_width, bar_y + bar_height),
                              (0, 150, 255), -1)
            else:
                cv2.rectangle(frame, (bar_x + bar_width//2 - fz_bar_width, bar_y),
                              (bar_x + bar_width//2, bar_y + bar_height),
                              (255, 150, 0), -1)
            cv2.putText(frame, "Fz", (bar_x + bar_width + 5, bar_y + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        # Draw velocity data
        if velocity_data is not None:
            v_cmd, v_meas = velocity_data
            vz_cmd = v_cmd[t, 2] * 100  # cm/s
            vz_meas = v_meas[t, 2] * 100

            v_cmd_mag = np.linalg.norm(v_cmd[t]) * 100
            v_meas_mag = np.linalg.norm(v_meas[t]) * 100
            vel_ratio = v_meas_mag / (v_cmd_mag + 1e-6)

            vel_str = f"Vz: cmd={vz_cmd:5.1f}, meas={vz_meas:5.1f} cm/s"
            ratio_str = f"Vel ratio: {vel_ratio:.2f}"

            cv2.putText(frame, vel_str, (10, 115), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (150, 255, 150), 1)

            # Color ratio based on constraint level
            ratio_color = (0, 255, 0) if vel_ratio > 0.7 else (0, 255, 255) if vel_ratio > 0.3 else (0, 0, 255)
            cv2.putText(frame, ratio_str, (250, 95), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, ratio_color, 1)

        # --- Paste the content frame inside the coloured border --------------
        canvas[bw:bw + content_height, bw:bw + content_width] = frame

        # Write frame
        video_writer.write(canvas)

        # Progress
        if (t + 1) % 100 == 0 or t == T - 1:
            logger.info(f"  Progress: {t+1}/{T} frames")

    video_writer.release()

    # Get file size
    file_size = output_path.stat().st_size / (1024 * 1024)
    logger.info(f"  Saved: {output_path} ({file_size:.1f} MB)")

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description='Generate MP4 videos from episode RGB data with a success-label border + info panel',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        'episodes',
        nargs='+',
        help='Episode file(s) to process (supports glob patterns)'
    )
    parser.add_argument(
        '--output-dir', '-o',
        type=str,
        default='videos',
        help='Output directory for videos (default: videos/)'
    )
    parser.add_argument(
        '--fps',
        type=float,
        default=5.0,
        help='Frames per second (default: 5.0, matching data rate)'
    )
    parser.add_argument(
        '--border-width',
        type=int,
        default=16,
        help='Thickness (px) of the success-label border (default: 16)'
    )
    parser.add_argument(
        '--no-forces',
        action='store_true',
        help='Disable force overlay'
    )
    parser.add_argument(
        '--no-velocity',
        action='store_true',
        help='Disable velocity overlay'
    )
    parser.add_argument(
        '--head-only',
        action='store_true',
        help='Show only the head camera even if the episodes have wrist cameras'
    )
    parser.add_argument(
        '--codec',
        type=str,
        default='mp4v',
        choices=['mp4v', 'avc1', 'XVID', 'MJPG'],
        help='Fallback cv2 codec if ffmpeg is missing (default: mp4v); otherwise H.264'
    )

    args = parser.parse_args()

    # Expand glob patterns
    episode_paths = []
    for pattern in args.episodes:
        matches = glob(pattern)
        if matches:
            episode_paths.extend(matches)
        elif Path(pattern).exists():
            episode_paths.append(pattern)
        else:
            logger.warning(f"No files found matching: {pattern}")

    episode_paths = sorted(set(episode_paths))
    episode_paths = [Path(p) for p in episode_paths]

    if not episode_paths:
        logger.error("No episode files found!")
        sys.exit(1)

    logger.info(f"Processing {len(episode_paths)} episode(s)")

    output_dir = Path(args.output_dir)

    # Process each episode
    successful = 0
    for path in episode_paths:
        result = generate_video(
            path,
            output_dir,
            fps=args.fps,
            show_forces=not args.no_forces,
            show_velocity=not args.no_velocity,
            border_width=args.border_width,
            codec=args.codec,
            head_only=args.head_only
        )
        if result:
            successful += 1

    logger.info(f"\nComplete! Generated {successful}/{len(episode_paths)} videos")
    logger.info(f"Videos saved to: {output_dir.absolute()}")


if __name__ == '__main__':
    main()
