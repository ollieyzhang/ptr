#!/usr/bin/env python3
"""
Generate an MP4 video with inference results overlaid on the episode RGB data
(ported from libs/insertion_detection/scripts/generate_inference_video.py). The
rendering code (``compute_success_segments``, ``generate_inference_video``) is
unchanged -- it never depended on the submodule to begin with. Only ``main()``
is rewritten: it now loads the checkpoint through
``insertion_gru.InsertionGruPredictor`` (the self-contained, dependency-free
port of the converged StatefulGRU+WrenchEncoder recipe) instead of
``libs/insertion_detection/infer.py``'s general ``StreamingPredictor``.

The video shows:
- The original RGB frame with a thick coloured border
  (green when the model predicts *inserted*, red otherwise).
- Real-time classification probability bar and numeric value.
- "Inserted" / "Not Inserted" text overlay.

Usage (stand-alone, from a saved checkpoint):
    python src/ptr/rewards/place/generate_inference_video.py \
        --checkpoint data/<task>/runs/<exp>_<timestamp>/model_final.pt \
        --input data/<task>/episodes/<date>/dataset/episode_001_seg00_clean_contact.npz \
        -o results/episode_001_inference.mp4

    # Only save short clips around each predicted-success run:
    python src/ptr/rewards/place/generate_inference_video.py \
        -c data/<task>/runs/<exp>_<timestamp>/model_final.pt \
        -i data/episodes/<date>/dataset/episode_001_seg00_clean_contact.npz \
        -o results/ep001.mp4 --mode clips --clip-padding 10 --min-clip-len 3

The rendering function can also be called programmatically (e.g. from a
training loop) via ``generate_inference_video()``.
"""

import argparse
import sys
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
from src.ptr.rewards.video_utils import open_video_writer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    """Container for inference results at a single timestep -- duck-type
    compatible with the field names ``generate_inference_video()`` reads
    (``probability``, ``stable_prediction``)."""
    timestamp: float
    probability: float
    prediction: bool
    stable_prediction: bool  # after debouncing


def compute_success_segments(flags, padding: int = 5, min_len: int = 1):
    """Find frame intervals covering each contiguous run of ``flag == True``.

    Each run is expanded by ``padding`` frames on both sides (to keep a little
    lead-in / lead-out context around the transition), clamped to the episode,
    and overlapping / adjacent intervals are merged. Runs shorter than
    ``min_len`` frames are dropped.

    Args:
        flags: (T,) boolean-ish per-frame flags (e.g. the model's
            ``stable_prediction`` for each timestep).
        padding: Frames of context to keep before/after each True run.
        min_len: Ignore True runs shorter than this many frames.

    Returns:
        List of ``(start, end)`` inclusive frame indices, one per clip.
    """
    flags = [bool(x) for x in flags]
    T = len(flags)

    # Raw contiguous True runs
    runs = []
    i = 0
    while i < T:
        if flags[i]:
            j = i
            while j + 1 < T and flags[j + 1]:
                j += 1
            if (j - i + 1) >= min_len:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1

    # Expand + clamp
    expanded = [(max(0, s - padding), min(T - 1, e + padding)) for s, e in runs]

    # Merge overlapping / adjacent intervals
    merged = []
    for iv in expanded:
        if merged and iv[0] <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], iv[1])
        else:
            merged.append([iv[0], iv[1]])

    return [(int(s), int(e)) for s, e in merged]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_inference_video(
    episode_path: Path,
    results: "List",
    threshold: float = 0.5,
    output_path: Optional[Path] = None,
    fps: float = 5.0,
    border_width: int = 16,
    codec: str = "mp4v",
    zoom: float = 1.0,
    zoom_center: Optional[tuple] = None,
    mode: str = "full",
    clip_padding: int = 5,
    min_clip_len: int = 1,
) -> Optional[Path]:
    """
    Render an MP4 video with inference overlay.

    Args:
        episode_path: Path to the ``.npz`` episode file (must contain ``rgb``).
        results: List of ``InferenceResult`` (one per timestep).
        threshold: Probability threshold used for the inserted/not-inserted
            decision.  Only used for display – the ``stable_prediction`` field
            inside each ``InferenceResult`` carries the actual label.
        output_path: Where to write the video.  Defaults to
            ``results/<episode_id>_inference.mp4``.
        fps: Frames per second.
        border_width: Thickness (px) of the coloured border.
        codec: fallback cv2 FourCC, used only if ffmpeg is missing (else H.264).
        zoom: Zoom ratio (1.0 = no zoom, 2.0 = 2× zoom, etc.).
        zoom_center: ``(cx, cy)`` normalised centre of the zoom window,
            each in [0, 1].  ``(0.5, 0.5)`` = image centre.  Defaults to
            the image centre when *None*.

    Returns:
        The path to the written video, or *None* on failure.
    """
    try:
        import cv2
    except ImportError:
        logger.error("OpenCV is required.  Install with: pip install opencv-python")
        return None

    # ------------------------------------------------------------------
    # Load RGB & timestamps
    # ------------------------------------------------------------------
    episode_path = Path(episode_path)
    data = np.load(episode_path, allow_pickle=True)

    if "rgb" not in data:
        logger.warning(f"No 'rgb' field in {episode_path.name} – skipping video")
        return None

    rgb_raw = data["rgb"]  # (T, H_orig, W_orig, 3)  uint8, RGB order
    T, H_orig, W_orig, _ = rgb_raw.shape

    # --- Apply zoom crop (before any rendering) ----------------------
    zoom = max(1.0, zoom)
    crop_h = int(H_orig / zoom)
    crop_w = int(W_orig / zoom)
    cx, cy = zoom_center if zoom_center is not None else (0.5, 0.5)
    cx = np.clip(cx, 0.0, 1.0)
    cy = np.clip(cy, 0.0, 1.0)
    # Compute top-left corner, clamped so the crop stays inside the image
    y0 = int(cy * H_orig - crop_h / 2)
    x0 = int(cx * W_orig - crop_w / 2)
    y0 = max(0, min(y0, H_orig - crop_h))
    x0 = max(0, min(x0, W_orig - crop_w))
    rgb = rgb_raw[:, y0:y0 + crop_h, x0:x0 + crop_w, :]
    T, H, W, _ = rgb.shape
    if zoom > 1.0:
        logger.info(f"Zoom {zoom:.1f}× centre=({cx:.2f},{cy:.2f}) → "
                    f"crop [{y0}:{y0+crop_h}, {x0}:{x0+crop_w}] of {H_orig}×{W_orig}")

    timestamps_raw = data["timestamp"].astype(np.float64)
    if timestamps_raw.ndim == 2:
        timestamps_raw = timestamps_raw.squeeze()

    if len(results) != T:
        logger.warning(
            f"Result length ({len(results)}) != RGB length ({T}); "
            "truncating to the shorter."
        )
        T = min(len(results), T)

    # Convert nanosecond timestamps to seconds relative to the first frame.
    t0 = timestamps_raw[0]
    timestamps_s = (timestamps_raw - t0) / 1e9

    # ------------------------------------------------------------------
    # Output path & frame geometry
    # ------------------------------------------------------------------
    # Naming rule: <stem stripped of _clean/_contact tags>_inference.mp4
    #   episode_006_seg00_clean_contact.npz -> episode_006_seg00_inference.mp4
    auto_name = (episode_path.stem
                 .replace("_clean_contact", "")
                 .replace("_clean", "")
                 .replace("_contact", "")) + "_inference.mp4"
    if output_path is None:
        output_path = Path("results") / auto_name
    else:
        output_path = Path(output_path)
        # If a directory (no file extension) was given, auto-name the file in it.
        if output_path.suffix == "":
            output_path = output_path / auto_name
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bw = border_width
    frame_h = H + 2 * bw
    frame_w = W + 2 * bw


    # ------------------------------------------------------------------
    # Colour constants (BGR for OpenCV)
    # ------------------------------------------------------------------
    GREEN_BGR = (0, 200, 0)
    RED_BGR = (0, 0, 220)
    WHITE_BGR = (255, 255, 255)
    BLACK_BGR = (0, 0, 0)
    BAR_BG = (60, 60, 60)

    # Font settings – scaled to image size
    font = cv2.FONT_HERSHEY_SIMPLEX
    label_scale = max(0.6, H / 800)
    label_thick = max(1, int(H / 400))
    prob_scale = max(0.5, H / 1000)
    prob_thick = max(1, int(H / 500))

    # Probability bar geometry (drawn inside the border area at the bottom)
    bar_h = max(24, int(H * 0.03))
    bar_margin = 8
    bar_y_top = H + bw + (bw - bar_h) // 2  # centre in bottom border
    bar_x_left = bw + bar_margin
    bar_x_right = bw + W - bar_margin

    def render_frame(t: int) -> np.ndarray:
        """Render a single annotated inference frame (BGR) for timestep t."""
        res = results[t]
        prob = res.probability
        inserted = res.stable_prediction

        border_colour = GREEN_BGR if inserted else RED_BGR

        # -- Build canvas with coloured border -------------------------
        canvas = np.full((frame_h, frame_w, 3), border_colour, dtype=np.uint8)

        # Paste the RGB frame (convert RGB → BGR)
        bgr = cv2.cvtColor(rgb[t], cv2.COLOR_RGB2BGR)
        canvas[bw : bw + H, bw : bw + W] = bgr

        # -- Status label (top-left, on the image) --------------------
        label_text = "Inserted" if inserted else "Not Inserted"
        label_colour = GREEN_BGR if inserted else RED_BGR

        # Draw with a dark outline for readability
        tx, ty = bw + 12, bw + int(40 * label_scale)
        cv2.putText(canvas, label_text, (tx, ty), font, label_scale,
                    BLACK_BGR, label_thick + 3, cv2.LINE_AA)
        cv2.putText(canvas, label_text, (tx, ty), font, label_scale,
                    label_colour, label_thick, cv2.LINE_AA)

        # -- Probability text (top-right, on the image) ---------------
        prob_text = f"P={prob:.2f}"
        (tw, _), _ = cv2.getTextSize(prob_text, font, prob_scale, prob_thick)
        px = bw + W - tw - 12
        py = bw + int(35 * prob_scale)
        cv2.putText(canvas, prob_text, (px, py), font, prob_scale,
                    BLACK_BGR, prob_thick + 3, cv2.LINE_AA)
        cv2.putText(canvas, prob_text, (px, py), font, prob_scale,
                    WHITE_BGR, prob_thick, cv2.LINE_AA)

        # -- Timestamp (bottom-left text, on the image) ---------------
        time_text = f"t = {timestamps_s[t]:.2f}s"
        ttx = bw + 12
        tty = bw + H - 12
        cv2.putText(canvas, time_text, (ttx, tty), font, prob_scale,
                    BLACK_BGR, prob_thick + 3, cv2.LINE_AA)
        cv2.putText(canvas, time_text, (ttx, tty), font, prob_scale,
                    WHITE_BGR, prob_thick, cv2.LINE_AA)

        # -- Probability bar (inside the bottom border region) ---------
        # Background
        cv2.rectangle(
            canvas,
            (bar_x_left, bar_y_top),
            (bar_x_right, bar_y_top + bar_h),
            BAR_BG, -1,
        )
        # Filled portion
        fill_w = int((bar_x_right - bar_x_left) * np.clip(prob, 0, 1))
        bar_fill_colour = GREEN_BGR if prob >= threshold else RED_BGR
        if fill_w > 0:
            cv2.rectangle(
                canvas,
                (bar_x_left, bar_y_top),
                (bar_x_left + fill_w, bar_y_top + bar_h),
                bar_fill_colour, -1,
            )
        # Threshold tick mark
        thresh_x = bar_x_left + int((bar_x_right - bar_x_left) * threshold)
        cv2.line(
            canvas,
            (thresh_x, bar_y_top - 2),
            (thresh_x, bar_y_top + bar_h + 2),
            WHITE_BGR, 2,
        )

        return canvas

    def write_video(path: Path, frame_indices, label: str) -> Optional[Path]:
        """Render the given frame indices into an MP4 at `path`."""
        writer = open_video_writer(path, fps, (frame_w, frame_h), fallback_codec=codec)
        if not writer.isOpened():
            logger.error(f"Failed to open video writer for {path}")
            return None
        n = 0
        for t in frame_indices:
            writer.write(render_frame(t))
            n += 1
            if n % 50 == 0:
                logger.info(f"    {label}: {n} frames written")
        writer.release()
        size_mb = path.stat().st_size / (1024 * 1024)
        logger.info(f"  Saved {label}: {path.name} ({n} frames, {size_mb:.1f} MB)")
        return path

    outputs = []

    # Full inference video
    if mode in ("full", "both"):
        logger.info(
            f"Rendering full video: {T} frames ({frame_w}×{frame_h} @ {fps} fps)"
        )
        p = write_video(output_path, range(T), "full video")
        if p:
            outputs.append(p)

    # Predicted-success key-segment clips (from stable_prediction)
    if mode in ("clips", "both"):
        flags = [bool(results[t].stable_prediction) for t in range(T)]
        segments = compute_success_segments(flags, clip_padding, min_clip_len)
        if not segments:
            logger.warning(
                f"No predicted-success runs >= {min_clip_len} frame(s); no clips written"
            )
        else:
            logger.info(
                f"Extracting {len(segments)} predicted-success clip(s) "
                f"(padding={clip_padding}, min_len={min_clip_len})"
            )
            for idx, (s, e) in enumerate(segments):
                clip_path = output_path.with_name(
                    f"{output_path.stem}_success{idx:02d}_t{s:04d}-{e:04d}{output_path.suffix}"
                )
                p = write_video(clip_path, range(s, e + 1), f"clip {idx} (t{s}-{e})")
                if p:
                    outputs.append(p)

    if not outputs:
        return None
    return outputs[0]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args():
    p = argparse.ArgumentParser(
        description="Generate inference overlay video from a checkpoint + episode",
    )
    p.add_argument("--checkpoint", "-c", required=True,
                   help="Path to model checkpoint (.pt) or experiment directory")
    p.add_argument("--input", "-i", required=True, nargs="+",
                   help="One or more episode .npz files, glob patterns, or a "
                        "directory (every *.npz inside is processed). The model "
                        "is loaded once and reused across all inputs.")
    p.add_argument("--output", "-o", "--output-dir", dest="output", required=True,
                   help="Output DIRECTORY to save the video into. The filename is "
                        "derived from the input: episode_006_seg00_clean_contact.npz "
                        "-> <dir>/episode_006_seg00_inference.mp4. "
                        "(A full .mp4 path is also accepted and used verbatim.)")
    p.add_argument("--threshold", "-t", type=float, default=0.5)
    p.add_argument("--fps", type=float, default=5.0)
    p.add_argument("--border-width", type=int, default=16)
    p.add_argument("--codec", default="mp4v")
    p.add_argument("--zoom", type=float, default=1.0,
                   help="Zoom ratio (1.0 = no zoom, 2.0 = 2× zoom, etc.)")
    p.add_argument("--zoom-center", type=float, nargs=2, default=None,
                   metavar=("CX", "CY"),
                   help="Normalised centre of zoom window, each in [0,1]. "
                        "E.g. 0.5 0.5 = image centre.")
    p.add_argument("--mode", choices=["full", "clips", "both"], default="full",
                   help="'full' = whole-episode video (default); "
                        "'clips' = only short clips around each predicted-success "
                        "run (stable_prediction); 'both' = full video plus clips")
    p.add_argument("--clip-padding", type=int, default=5,
                   help="Frames of context to keep before/after each predicted-success "
                        "run in clips (default: 5, ~1s at 5 fps)")
    p.add_argument("--min-clip-len", type=int, default=1,
                   help="Ignore predicted-success runs shorter than this many frames "
                        "(default: 1)")
    return p.parse_args()


def _load_episode_arrays(path: Path, predictor=None):
    """Minimal loader for offline replay: TCP-frame twist (built the way the
    checkpoint was trained: ``pose_diff`` or the logged field) + RAW wrench
    (the causal high-pass runs INSIDE InsertionGruPredictor, same as online) +
    timestamps + optional ground-truth success (for the log line only) + the
    EEF-target-frame pose iff the checkpoint uses it (else None)."""
    from src.ptr.rewards.place.classifier_common import (
        pose_diff_twist, pose_in_eef_target_frame)
    data = np.load(path, allow_pickle=True)
    if predictor is not None and predictor.twist_source == "pose_diff":
        twist = np.nan_to_num(pose_diff_twist(data["chassis_T_tcp"], data["timestamp"]))
    else:
        twist = np.nan_to_num(data["arm_action_without_compliance_tcp"].astype(np.float32))
    pose = None
    if predictor is not None and predictor.use_pose:
        pose = np.nan_to_num(pose_in_eef_target_frame(
            data, predictor.demonstrated_chassis_t_eef_target))
    wrench = np.nan_to_num(data["wrench_at_TCP"].astype(np.float32))
    timestamps = data["timestamp"].astype(np.float64)
    if timestamps.ndim == 2:
        timestamps = timestamps.squeeze(axis=1)
    success = None
    if "success" in data:
        success = data["success"].astype(bool)
        if success.ndim == 2:
            success = success.squeeze(axis=1)
    return twist, wrench, timestamps, success, pose


def run_offline_inference(
    predictor: "InsertionGruPredictor", episode_path: Path,
    threshold: float = 0.5, debounce_frames: int = 3,
) -> List[InferenceResult]:
    """Replay a recorded episode through the trained model exactly as it runs
    online: reset once, then step twist + raw wrench through
    ``InsertionGruPredictor.update()`` one timestep at a time. Debounces the
    threshold-crossing into ``stable_prediction`` (N consecutive frames above
    threshold), matching the original StreamingPredictor's semantics."""
    twist, wrench, timestamps, success, pose = _load_episode_arrays(episode_path, predictor)
    T = twist.shape[0]
    logger.info(f"Loaded episode: {episode_path.stem}, {T} timesteps")

    predictor.reset()
    results: List[InferenceResult] = []
    above = 0
    for t in range(T):
        prob = predictor.update(twist=twist[t], wrench=wrench[t],
                                pose=None if pose is None else pose[t])
        prediction = prob >= threshold
        above = above + 1 if prediction else 0
        stable = above >= debounce_frames
        results.append(InferenceResult(
            timestamp=float(timestamps[t]), probability=float(prob),
            prediction=bool(prediction), stable_prediction=bool(stable),
        ))
        if stable and (t == 0 or not results[t - 1].stable_prediction):
            logger.info(f"STABLE SUCCESS DETECTED at frame {t} (prob={prob:.3f})")

    if success is not None:
        n_pred = sum(r.stable_prediction for r in results)
        logger.info(f"  GT success frames: {int(success.sum())}/{T}  "
                    f"Predicted success frames: {n_pred}/{T}")
    return results


def main():
    args = _parse_args()

    import torch
    # Make ``src.ptr...`` importable when this file is run standalone (mirrors
    # the _REPO_ROOT bootstrap in insertion_gru.py / rewards/*/*.py).
    _repo_root = Path(__file__).resolve().parents[4]
    if str(_repo_root) not in sys.path:
        sys.path.insert(0, str(_repo_root))
    from src.ptr.rewards.place.insertion_gru import InsertionGruPredictor

    # This predictor is tiny -- CPU by default, matching insertion_gru.py's own
    # comment (GPU stays JAX's in the online-RL process; not relevant offline).
    predictor = InsertionGruPredictor(Path(args.checkpoint), device="cpu")

    # --- Expand inputs: files, glob patterns, or directories -> .npz list ---
    from glob import glob
    episodes, seen = [], set()
    for token in args.input:
        p_ = Path(token)
        if p_.is_dir():
            found = sorted(p_.glob("*.npz"))
        else:
            matches = sorted(Path(m) for m in glob(token))
            found = matches if matches else [p_]
        for e in found:
            if e.suffix == ".npz" and e not in seen:
                seen.add(e); episodes.append(e)
    if not episodes:
        sys.exit(f"No .npz inputs found for: {args.input}")

    # With multiple inputs the output must be a directory (each auto-named),
    # otherwise every video would overwrite the same file.
    out_arg = Path(args.output)
    if len(episodes) > 1 and out_arg.suffix != "":
        sys.exit(f"{len(episodes)} inputs given but -o is a file ({out_arg}); "
                 "pass a directory so each video is named separately.")

    logger.info(f"Batch inference over {len(episodes)} episode(s) -> {out_arg}")
    n_ok = 0
    for i, episode_path in enumerate(episodes, 1):
        logger.info(f"[{i}/{len(episodes)}] {episode_path.name}")
        try:
            results = run_offline_inference(predictor, episode_path,
                                             threshold=args.threshold)   # resets state per call
            generate_inference_video(
                episode_path=episode_path,
                results=results,
                threshold=args.threshold,
                output_path=out_arg,
                fps=args.fps,
                border_width=args.border_width,
                codec=args.codec,
                zoom=args.zoom,
                zoom_center=tuple(args.zoom_center) if args.zoom_center else None,
                mode=args.mode,
                clip_padding=args.clip_padding,
                min_clip_len=args.min_clip_len,
            )
            n_ok += 1
        except Exception as e:
            logger.error(f"  failed on {episode_path.name}: {e}")
    logger.info(f"Done: {n_ok}/{len(episodes)} video(s) written to {out_arg}")


if __name__ == "__main__":
    main()
