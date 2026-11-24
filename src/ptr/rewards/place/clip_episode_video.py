#!/usr/bin/env python3
"""Render an explicit frame range of a raw episode's cameras to an MP4 clip.

Pure mechanism, no judgment calls baked in: every frame range, hole, and output
name is passed explicitly on the command line. Reuses this repo's existing
video-writer convention (video_utils.open_video_writer -- H.264 via ffmpeg,
falls back to cv2 mp4v).

Plain clip (just the cameras, no overlay):
    python src/ptr/rewards/place/clip_episode_video.py \\
        --episode data/.../raw/episode_002.npz \\
        --clip 194 204 my_clip_name none \\
        --output-dir data/.../videos

Annotated clip (per-frame ground-truth + predicted P(hole), from a
holes_<episode>.npz sidecar + an image_head.py `score` vision_scores_*.npz):
one HOLE per --clip -- a hole name (must appear in both files' hole_names), or
"together" for the AND-of-all-holes ground truth / arithmetic-mean-of-probabilities
composite.
    python src/ptr/rewards/place/clip_episode_video.py \\
        --episode data/.../raw/episode_002.npz \\
        --holes data/.../raw/holes_episode_002.npz \\
        --scores data/.../raw/vision_scores_episode_002.npz \\
        --clip 194 204 episode_002_FP_A A \\
        --clip 4 7 episode_002_FP_B B \\
        --output-dir data/.../videos

HOLE = "any" is GROUND TRUTH ONLY (needs --holes, no --scores): the three cameras side by
side, a banner, and three time-series panels under them -- hole A, hole B, whole task (mean of
the holes) -- each showing the ground truth over the clip with a cursor at the current frame.
A hole that is inserted is drawn ORANGE (grey when not); the whole-task curve is grey at 0,
orange at 0.5 (one hole in) and green at 1 (both in). The frame border follows the same code:
grey = no hole inserted, orange = one hole inserted, GREEN = both inserted.
    python src/ptr/rewards/place/clip_episode_video.py \\
        --episode data/.../raw/episode_000.npz \\
        --holes data/.../raw/holes_episode_000.npz \\
        --clip 46 171 episode_000_gt any \\
        --output-dir data/.../videos

Multiple --clip ranges from the SAME episode share one load of its (large,
uncompressed) camera arrays -- each run reloads an episode exactly once no
matter how many clips are cut from it.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.video_utils import open_video_writer

PANELS = [("rgb_left_wrist", "left wrist"), ("rgb", "head"), ("rgb_right_wrist", "right wrist")]
PANEL_H = 360
GREEN_BGR = (0, 200, 0)
RED_BGR = (0, 0, 220)
WHITE_BGR = (255, 255, 255)
ORANGE_BGR = (0, 140, 255)     # one hole inserted (ground truth)
GREY_BGR = (150, 150, 150)     # nothing inserted
PLOT_H = 96                    # height of each time-series panel
PLOT_LEFT, PLOT_RIGHT = 150, 16


def _tile_row(data: dict, t: int, cameras: list[tuple[str, str]]) -> np.ndarray:
    tiles = []
    for key, title in cameras:
        bgr = cv2.cvtColor(data[key][t], cv2.COLOR_RGB2BGR)
        scale = PANEL_H / bgr.shape[0]
        resized = cv2.resize(bgr, (round(bgr.shape[1] * scale), PANEL_H))
        cv2.putText(resized, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                   (255, 255, 0), 2, cv2.LINE_AA)
        tiles.append(resized)
    return np.hstack(tiles)


def _gt_colour(v: float, whole_task: bool) -> tuple[int, int, int]:
    """Ground-truth colour. A single hole: grey = not inserted, orange = inserted. The whole
    task (mean of the holes): grey = none, orange = partly (some holes), green = all inserted."""
    if whole_task:
        return GREEN_BGR if v >= 1 else ORANGE_BGR if v > 0 else GREY_BGR
    return ORANGE_BGR if v >= 1 else GREY_BGR


def _series_panel(width: int, title: str, gt: np.ndarray, i_now: int, whole_task: bool) -> np.ndarray:
    """One ground-truth panel: step line coloured per segment (see _gt_colour), cursor at
    index `i_now`."""
    img = np.full((PLOT_H, width, 3), 30, dtype=np.uint8)
    top, bottom = 8, 8
    n = len(gt)

    def xy(i: int, v: float) -> tuple[int, int]:
        x = PLOT_LEFT + round(i * (width - PLOT_LEFT - PLOT_RIGHT) / max(n - 1, 1))
        return x, top + round((1 - float(v)) * (PLOT_H - top - bottom))

    for i in range(n - 1):
        colour = _gt_colour(gt[i], whole_task)
        cv2.line(img, xy(i, gt[i]), xy(i + 1, gt[i]), colour, 2, cv2.LINE_AA)
        cv2.line(img, xy(i + 1, gt[i]), xy(i + 1, gt[i + 1]), _gt_colour(gt[i + 1], whole_task), 2, cv2.LINE_AA)
    cv2.line(img, (xy(i_now, 0)[0], 0), (xy(i_now, 0)[0], PLOT_H - 1), WHITE_BGR, 1)
    cv2.putText(img, title, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(img, f"GT={gt[i_now]:.2f}", (8, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
               _gt_colour(gt[i_now], whole_task), 1, cv2.LINE_AA)
    return img


def render_frame_panels(data: dict, t: int, cameras: list[tuple[str, str]],
                        per_hole: list[tuple[str, np.ndarray]], start: int, end: int) -> np.ndarray:
    """Ground truth only. Cameras side by side (left wrist, head, right wrist), a
    banner with the frame index and one GT line per hole + the whole task (mean of
    the holes), and one time-series panel per hole + whole task underneath. Colours:
    see _gt_colour. Border = whole-task colour: grey (none inserted) / orange (some) / green (all).
    `per_hole`: [(name, gt (T,))]."""
    row = _tile_row(data, t, cameras)
    series = [(f"hole {name}", gt[start:end + 1].astype(np.float32)) for name, gt in per_hole]
    series.append(("whole task (mean)", np.mean([g for _, g in series], axis=0)))
    i_now = t - start

    border = _gt_colour(series[-1][1][i_now], True)   # whole-task GT at this frame: 0 grey / partly orange / 1 green
    bw, banner_h = 10, 32 + 24 * len(series)
    panels = np.vstack([_series_panel(row.shape[1], title, g, i_now, k == len(series) - 1)
                        for k, (title, g) in enumerate(series)])
    canvas = np.full((banner_h + row.shape[0] + panels.shape[0] + 2 * bw, row.shape[1] + 2 * bw, 3),
                     border, dtype=np.uint8)
    canvas[:banner_h, :] = (30, 30, 30)
    canvas[banner_h:banner_h + row.shape[0], bw:bw + row.shape[1]] = row
    canvas[banner_h + row.shape[0]:banner_h + row.shape[0] + panels.shape[0], bw:bw + row.shape[1]] = panels
    cv2.putText(canvas, f"frame {t}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    for i, (title, g) in enumerate(series):
        state = "inserted" if g[i_now] >= 1 else "not inserted" if g[i_now] <= 0 else "partly"
        cv2.putText(canvas, f"{title}: GT={g[i_now]:.2f} ({state})", (12, 48 + 24 * i),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, _gt_colour(g[i_now], i == len(series) - 1), 2, cv2.LINE_AA)
    return canvas


def render_frame(data: dict, t: int, cameras: list[tuple[str, str]],
                 overlays: list[tuple[str, bool, float]] | None) -> np.ndarray:
    """One composite frame: the requested camera panels side by side, a dark
    info strip on top with the frame index and (if given) one GT=/P= line per
    `overlays` entry (label, gt, pred). Bordered green only if EVERY overlay's
    gt/pred agree (>=0.5), red if any disagree -- white when `overlays` is
    None (a plain clip, nothing to compare)."""
    row = _tile_row(data, t, cameras)

    if not overlays:
        border_colour = WHITE_BGR
    else:
        border_colour = GREEN_BGR if all(gt == (pred >= 0.5) for _, gt, pred in overlays) else RED_BGR
    bw = 10
    banner_h = 32 + 24 * max(1, len(overlays or []))
    canvas = np.full((banner_h + row.shape[0] + 2 * bw, row.shape[1] + 2 * bw, 3),
                     border_colour, dtype=np.uint8)
    canvas[banner_h:banner_h + row.shape[0], bw:bw + row.shape[1]] = row
    canvas[:banner_h, :] = (30, 30, 30)
    cv2.putText(canvas, f"frame {t}", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
               (255, 255, 255), 2, cv2.LINE_AA)
    for i, (label, gt, pred) in enumerate(overlays or []):
        colour = GREEN_BGR if gt == (pred >= 0.5) else RED_BGR
        cv2.putText(canvas, f"{label}: GT={int(gt)}  P={pred:.2f}", (12, 48 + 24 * i),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.65, colour, 2, cv2.LINE_AA)
    return canvas


def gt_pred_for_hole(holes: dict, scores: dict, hole: str) -> tuple[np.ndarray, np.ndarray, str]:
    """(gt (T,) bool, pred (T,) float, display label) for `hole` -- a name in
    both files' hole_names, or "together" for the AND ground truth / arithmetic
    mean predicted-probability composite. Mean (not product) so that fully
    completing one hole already counts as real progress (~0.5) instead of
    being discounted toward 0 by the other hole's uncertainty."""
    hole_names = list(holes["hole_names"])
    assert hole_names == list(scores["hole_names"]), (
        f"hole_names disagree: holes={hole_names} scores={list(scores['hole_names'])}")
    y, p = holes["hole_filled"].astype(bool), scores["score"]
    if hole == "together":
        return y.all(axis=1), p.mean(axis=1), "together"
    k = hole_names.index(hole)
    return y[:, k], p[:, k], hole


def gt_all_holes(holes: dict) -> list[tuple[str, np.ndarray]]:
    """[(name, gt (T,) bool), ...] for every hole, in hole_names order -- ground truth only."""
    y = holes["hole_filled"].astype(bool)
    return [(str(name), y[:, k]) for k, name in enumerate(holes["hole_names"])]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-clips", nargs="+", default=None, metavar="CLIP",
                    help="assembly_reward_demo_preprocessing.sh stage 6 mode: *_clean_contact.npz clips "
                         "(stage 5). Each is rendered as a ground-truth 'any' video named after the clip, "
                         "over its own frame range of the raw episode (found by timestamp), using that "
                         "episode's holes_<episode>.npz from --raw-dir. Replaces --episode/--clip/--holes.")
    ap.add_argument("--raw-dir", default=None,
                    help="--dataset-clips only: folder of the raw episode_NNN.npz + holes_NNN.npz "
                         "(default: each clip's ../raw)")
    ap.add_argument("--episode", default=None, help="raw episode npz (not a *_clean_contact.npz clip)")
    ap.add_argument("--holes", default=None, help="holes_<episode>.npz sidecar (ground truth); omit for a plain clip")
    ap.add_argument("--scores", default=None, help="vision_scores_<episode>.npz (image_head.py `score`); omit for a plain clip")
    ap.add_argument("--cameras", nargs="+", default=[k for k, _ in PANELS],
                    help="which camera keys to show, left to right (default: all 3)")
    ap.add_argument("--fps", type=float, default=5.0, help="output frame rate (default: 5, matches data rate)")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--clip", nargs=4, action="append", metavar=("START", "END", "NAME", "HOLE"),
                    help="one clip: inclusive frame range START END, output file NAME (-> NAME.mp4), and "
                        "HOLE to overlay: a hole name ('A', ...), 'together' (AND of ground truth / "
                        "arithmetic mean of predicted probabilities, as one combined line), 'any' (GROUND "
                        "TRUTH ONLY, needs no --scores: per-hole + whole-task panels, border grey/orange/"
                        "green for 0/1/all holes inserted), "
                        "or 'none' for no overlay/plain clip. Repeat --clip to cut several ranges from "
                        "this one episode load.")
    args = ap.parse_args()
    if args.dataset_clips is None and (args.episode is None or not args.clip):
        ap.error("give --episode with at least one --clip, or --dataset-clips")

    cameras = [(k, dict(PANELS).get(k, k)) for k in args.cameras]
    for k, _ in cameras:
        if k not in dict(PANELS) and k not in ("rgb", "rgb_left_wrist", "rgb_right_wrist"):
            print(f"warning: unrecognized camera key {k!r} -- must exist in the episode npz")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # One job per raw episode: (raw episode, holes sidecar or None, [(start, end, name, hole)]), so
    # each episode's large camera arrays are read once however many clips are cut from it.
    jobs = (_dataset_clip_jobs(args.dataset_clips, args.raw_dir) if args.dataset_clips
            else [(Path(args.episode), Path(args.holes) if args.holes else None,
                   [(int(a), int(b), n, h) for a, b, n, h in args.clip])])
    scores = np.load(args.scores) if args.scores else None
    for episode_path, holes_path, clips in jobs:
        _render_episode_clips(episode_path, holes_path, scores, cameras, clips, out_dir, args.fps)


def _episode_name(clip_path: Path) -> str:
    """'episode_003_seg01_clean_contact.npz' -> 'episode_003' (classifier_common.py::group_key's
    rule, copied so this tool stays free of the torch import)."""
    return re.sub(r"_seg\d+", "", clip_path.stem).replace("_clean", "").replace("_contact", "")


def _dataset_clip_jobs(clip_paths: list[str], raw_dir: str | None) -> list:
    """Stage-6 jobs for *_clean_contact.npz clips: each clip is an unmodified index-slice of its
    raw episode (rewards/utils.py::clip_demo), so its first/last timestamp give its raw frame
    range exactly (same trick as classifier_common.py::load_per_hole_labels). Output name = clip
    stem; overlay = 'any' (ground truth, needs the episode's holes sidecar)."""
    by_episode: dict[Path, list] = {}
    for clip_path in sorted(Path(c) for c in clip_paths):
        raw = (Path(raw_dir) if raw_dir else clip_path.parent.parent / "raw") / f"{_episode_name(clip_path)}.npz"
        clip_ts = np.load(clip_path, allow_pickle=True)["timestamp"].reshape(-1)
        raw_ts = np.load(raw, allow_pickle=True)["timestamp"].reshape(-1)
        index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}
        start, end = index_of_ts.get(int(clip_ts[0])), index_of_ts.get(int(clip_ts[-1]))
        if start is None or end is None or end - start + 1 != len(clip_ts):
            raise SystemExit(f"{clip_path.name}: not an exact slice of {raw.name} (timestamps differ)")
        by_episode.setdefault(raw, []).append((start, end, clip_path.stem, "any"))
    return [(raw, raw.with_name(f"holes_{raw.name}"), clips) for raw, clips in by_episode.items()]


def _render_episode_clips(episode_path: Path, holes_path: Path | None, scores, cameras: list,
                          clips: list, out_dir: Path, fps: float) -> None:
    npz = np.load(episode_path, allow_pickle=True)
    # Only the cameras this episode has (e.g. a recording with no head image still renders), and
    # each camera array is read ONCE -- indexing an NpzFile re-reads the whole array every time.
    missing = [k for k, _ in cameras if k not in npz.files]
    if missing:
        print(f"warning: {missing} not in {episode_path.name} -- skipped")
    cameras = [(k, title) for k, title in cameras if k in npz.files]
    if not cameras:
        raise SystemExit("none of the requested cameras exist in the episode npz")
    data = {k: npz[k] for k, _ in cameras}
    holes = np.load(holes_path) if holes_path else None
    # "any" is ground truth only (--holes alone); every other overlay compares GT with --scores.
    needs_scores = any(h not in ("any", "none") for *_, h in clips)
    if holes is None and any(h != "none" for *_, h in clips):
        raise SystemExit("--holes is required for any HOLE other than 'none'")
    if needs_scores and scores is None:
        raise SystemExit("--scores is required for a HOLE other than 'any'/'none'")

    for start, end, name, hole in clips:
        per_hole = None       # list of (label, gt_array), hole == "any" (ground truth only)
        gt_all = pred_all = label = None   # single composite, any other hole value
        if hole == "any":
            per_hole = gt_all_holes(holes)
        elif holes is not None and hole != "none":
            gt_all, pred_all, label = gt_pred_for_hole(holes, scores, hole)
        out_path = out_dir / f"{name}.mp4"
        writer = None
        for t in range(start, end + 1):
            if per_hole is not None:
                frame = render_frame_panels(data, t, cameras, per_hole, start, end)
            else:
                overlays = [(label, bool(gt_all[t]), float(pred_all[t]))] if gt_all is not None else None
                frame = render_frame(data, t, cameras, overlays)
            if writer is None:
                h, w = frame.shape[:2]
                writer = open_video_writer(out_path, fps, (w, h))
            writer.write(frame)
        writer.release()
        print(f"{out_path}  frames [{start},{end}] ({end - start + 1} frames)")


if __name__ == "__main__":
    main()
