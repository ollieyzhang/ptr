#!/usr/bin/env python3
"""Attach the wrist cameras to ripped episodes, synchronized by timestamp, and
split an episode wherever a camera that should be static moves.

Why: ``insertion_detection_behavior_npz_ripper`` (stage 3 of
utils/assembly_reward_demo_preprocessing.sh) only reads the HEAD camera, so its
``rgb`` is head-only. The wrist cameras come from ``image_ripper`` (one run per
camera label). This script runs that ripper, joins every frame to the ripped npz
steps by timestamp, and writes ``episode_NNN.npz`` files (a drop-in replacement for
merge_timesteps_to_episode.py's output) with these extra keys, all with leading
dimension T:

    rgb                 (T,H,W,3)  head, from the ripped npz (pixel-identical to the
                                   image_ripper head frames: verified)
    rgb_left_wrist      (T,h,w,3)  image_ripper label ``left_arm``
    rgb_right_wrist     (T,h,w,3)  image_ripper label ``right_arm``
    cam_valid_<k>       (T,) bool  a frame within --tol-ms of the step exists
    cam_skew_ms_<k>     (T,) f32   matched-frame time minus step time
    cam_shift_px_<k>    (T,) f32   static camera's view shift vs. the FIRST frame of
                                   this (sub-)episode, native pixels (NaN = unknown)
    cam_stable_<k>      (T,) bool  valid and shift <= --max-shift-frac * image width
    cam_reg_<k>         (T,2,3)    similarity transform, reference-frame coords ->
                                   frame coords (apply to a ROI to re-register it)
    cam_inliers_<k>     (T,) int   RANSAC inliers (low = the estimate is unreliable)

``timestamp`` is zeroed per output episode like merge_timesteps_to_episode.py; the
absolute time stays in ``timestamp_ns_abs``.

Camera-motion split: ORB features + RANSAC similarity fit against the episode's first
frame (the moving gripper / hands are outliers; the metal table's hole pattern gives
plenty of features). If a static camera's shift exceeds the threshold for
``--break-min-steps`` consecutive steps, the episode is CUT at that step, a red
message is printed, ``--settle-steps`` steps (the camera in motion) are dropped, and
the rest becomes a new episode whose reference is its own first frame. Output
episodes are numbered sequentially (episode_000, episode_001, ...), so a split
shifts later numbers; ``camera_report.json`` maps every output file back to its
source episode and step range. ``--no-split`` only reports.

Pixels fixed to the camera (its own gripper body) would vote for "no shift", so the
bottom ``--exclude-bottom`` fraction of wrist images is masked out of keypoint
detection (default 0.3 -- check it for your robot).

Example (a log from each logset; the ripper replays the whole logset):
    python src/ptr/rewards/place/sync_cameras.py \\
        --log ~/nas-1/yan/tzkmc_logs/2026-10-20/log_2026-10-20-13-28-17.mmt \\
        --rip-dir ~/nas-1/yan/tzkmc_npzs/2026-10-20 \\
        --output data/place_small/episodes/2026-10-20/raw
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

# image_ripper stereo-pair label -> npz key
CAMERA_KEYS = {"head": "rgb", "left_arm": "rgb_left_wrist", "right_arm": "rgb_right_wrist"}
# fraction of the image (from the bottom) hidden from keypoint detection
DEFAULT_EXCLUDE_BOTTOM = {"head": 0.0, "left_arm": 0.3, "right_arm": 0.3}
_TS_RE = re.compile(r"\d{12,}")
_EYE = np.array([[1, 0, 0], [0, 1, 0]], np.float32)


def red(msg: str) -> str:
    """ANSI red (only when writing to a terminal, or FORCE_COLOR is set)."""
    if (sys.stdout.isatty() or os.environ.get("FORCE_COLOR")) and not os.environ.get("NO_COLOR"):
        return f"\033[1;31m{msg}\033[0m"
    return msg


# --- Ripping -----------------------------------------------------------------

def find_zebase_root() -> Path:
    for cand in (os.environ.get("ZEBASE_ROOT"), "~/dev/mmt/mmt_zebase",
                 "~/Documents/mmt_zebase", "~/mmt_zebase"):
        if cand and Path(cand).expanduser().is_dir():
            return Path(cand).expanduser()
    raise SystemExit("mmt_zebase workspace not found; set ZEBASE_ROOT")


def find_bazel() -> str:
    if os.environ.get("BAZEL"):
        return os.environ["BAZEL"]
    if shutil.which("bazelisk"):
        return "bazelisk"
    p = Path("~/bazelisk-linux-amd64").expanduser()
    return str(p) if p.exists() else "bazel"


def rip_camera(label: str, log: Path, out_dir: Path, zebase_root: Path, bazel: str,
               force: bool = False) -> None:
    """Run image_ripper for one stereo-pair label into ``out_dir`` (reused if it
    already holds frames, unless ``force``). Read-only on the log."""
    if out_dir.is_dir() and any(out_dir.iterdir()) and not force:
        print(f"[rip] {label}: reusing {len(list(out_dir.iterdir()))} frames in {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[rip] {label} <- {log.name}: image_ripper -> {out_dir}")
    subprocess.run([bazel, "run", "//mmt/zebase/rippers:image_ripper", "--", str(log.resolve()),
                    f"--stereo_pair_label={label}", f"--left={out_dir.resolve()}"],
                   cwd=zebase_root, check=True)


def list_frames(img_dir: Path) -> tuple[np.ndarray, list[Path]]:
    """Sorted (timestamps_ns, paths); the timestamp is the last long number in the
    filename (the left-image timestamp)."""
    paths = sorted(img_dir.iterdir(), key=lambda p: int(_TS_RE.findall(p.name)[-1]))
    ts = np.array([int(_TS_RE.findall(p.name)[-1]) for p in paths], np.int64)
    return ts, paths


def read_rgb(path: Path) -> np.ndarray:
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def match_nearest(step_ts: np.ndarray, frame_ts: np.ndarray, tol_ns: int
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each step time, the nearest frame: (index, skew_ns, valid). If two steps
    claim the same frame, only the closer one keeps it."""
    pos = np.clip(np.searchsorted(frame_ts, step_ts), 1, len(frame_ts) - 1)
    left, right = frame_ts[pos - 1], frame_ts[pos]
    idx = np.where(np.abs(step_ts - left) <= np.abs(step_ts - right), pos - 1, pos)
    skew = frame_ts[idx] - step_ts
    valid = np.abs(skew) <= tol_ns
    for j in np.unique(idx[valid]):
        claim = np.where(valid & (idx == j))[0]
        if len(claim) > 1:
            keep = claim[np.argmin(np.abs(skew[claim]))]
            valid[np.setdiff1d(claim, [keep])] = False
    return idx, skew, valid


# --- Camera-motion detection -------------------------------------------------

class ViewTracker:
    """View shift of one static camera between any two frames, from ORB matches +
    RANSAC similarity fit. Keypoints are computed once per frame and cached."""

    def __init__(self, frames: np.ndarray, valid: np.ndarray, scale: float,
                 exclude_bottom: float, n_features: int = 3000, min_inliers: int = 30):
        self.frames, self.valid = frames, valid
        self.scale, self.exclude_bottom, self.min_inliers = scale, exclude_bottom, min_inliers
        self.orb = cv2.ORB_create(n_features)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        h, w = frames.shape[1:3]
        self.width, self.center = w, np.array([[w / 2, h / 2]], np.float32)
        self._cache: dict[int, tuple] = {}

    def _features(self, t: int):
        if t not in self._cache:
            g = cv2.cvtColor(self.frames[t], cv2.COLOR_RGB2GRAY)
            g = cv2.resize(g, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)
            mask = None
            if self.exclude_bottom > 0:
                mask = np.full(g.shape, 255, np.uint8)
                mask[int(g.shape[0] * (1 - self.exclude_bottom)):] = 0
            self._cache[t] = self.orb.detectAndCompute(g, mask)
        return self._cache[t]

    def measure(self, ref: int, t: int) -> tuple[float, np.ndarray, int]:
        """-> (shift in native px or NaN, 2x3 transform ref->t in native px, inliers)."""
        kr, dr = self._features(ref)
        k, d = self._features(t)
        if dr is None or d is None or len(kr) < self.min_inliers or len(k) < self.min_inliers:
            return float("nan"), _EYE, 0
        m = self.bf.match(dr, d)
        if len(m) < self.min_inliers:
            return float("nan"), _EYE, 0
        a = np.float32([kr[x.queryIdx].pt for x in m]) / self.scale
        b = np.float32([k[x.trainIdx].pt for x in m]) / self.scale
        M, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC,
                                             ransacReprojThreshold=3.0 / self.scale)
        n = 0 if M is None else int(inl.sum())
        if M is None or n < self.min_inliers:
            return float("nan"), _EYE, n
        move = (M[:, :2] @ self.center.T).T + M[:, 2] - self.center
        return float(np.linalg.norm(move)), M.astype(np.float32), n


def segment_by_motion(trackers: dict[str, ViewTracker], T: int, thr_frac: float, min_steps: int,
                      settle: int, split: bool) -> tuple[list[tuple[int, int]], list[dict], dict]:
    """Walk the episode; cut where any tracked camera stays beyond the threshold for
    ``min_steps`` consecutive steps. Returns (segments [start, end), events, arrays).

    Per-step arrays (shift/reg/inliers/stable per camera) are measured against the
    reference frame of the segment the step belongs to. With ``split=False`` nothing
    is cut; only the first exceedance is recorded as an event."""
    thr = {c: thr_frac * tr.width for c, tr in trackers.items()}
    arr = {c: {"shift": np.full(T, np.nan, np.float32),
               "reg": np.tile(_EYE, (T, 1, 1)), "inliers": np.zeros(T, np.int32)} for c in trackers}
    segments: list[tuple[int, int]] = []
    events: list[dict] = []
    start = 0
    while start < T:
        ref = next((t for t in range(start, T) if all(tr.valid[t] for tr in trackers.values())), None)
        if ref is None:                       # no frame to anchor on: leave the rest unchecked
            segments.append((start, T)); break
        run, cand, brk = 0, None, None
        for t in range(ref, T):
            worst = None
            for c, tr in trackers.items():
                if not tr.valid[t]:
                    continue
                s, M, n = tr.measure(ref, t)
                arr[c]["shift"][t], arr[c]["reg"][t], arr[c]["inliers"][t] = s, M, n
                if np.isfinite(s) and s > thr[c] and (worst is None or s > worst[1]):
                    worst = (c, s)
            if worst is None:
                run = 0
                continue
            run += 1
            if run == 1:
                cand = (t, worst)
            if run >= min_steps:
                brk = cand
                break
        if brk is None:
            segments.append((start, T)); break
        b, (cam, s) = brk
        events.append({"camera": cam, "step": int(b), "shift_px": float(s), "threshold_px": float(thr[cam])})
        if not split:                         # report only: keep one segment, stop looking
            segments.append((start, T)); break
        segments.append((start, b))
        start = b + settle                    # drop the steps while the camera is moving
    stable = {c: trackers[c].valid & np.isfinite(a["shift"]) & (a["shift"] <= thr[c]) for c, a in arr.items()}
    for c in arr:
        arr[c]["stable"] = stable[c]
    return segments, events, arr


# --- Episodes ----------------------------------------------------------------

def episode_files(rip_dir: Path) -> dict[str, list[Path]]:
    eps: dict[str, list[tuple[int, Path]]] = {}
    for f in rip_dir.iterdir():
        m = re.match(r"ep(\d+)_t(\d+)\.npz$", f.name)
        if m:
            eps.setdefault(m.group(1), []).append((int(m.group(2)), f))
    return {e: [p for _, p in sorted(v)] for e, v in sorted(eps.items())}


def choose_log(step_ts: np.ndarray, frames_by_log: dict[str, dict], tol_ns: int) -> str:
    """The logset whose wrist frames cover this episode's steps best."""
    best, best_frac = None, -1.0
    for name, sets in frames_by_log.items():
        label = next(iter(sets))
        frac = float(match_nearest(step_ts, sets[label][0], tol_ns)[2].mean())
        if frac > best_frac:
            best, best_frac = name, frac
    if best_frac < 0.5:
        raise SystemExit(f"no logset's wrist frames cover this episode (best match {best_frac:.0%}); "
                         "pass the right --log for it")
    return best


def process_episode(ep_id: str, files: list[Path], frames_by_log: dict[str, dict], static: list[str],
                    args, exclude_bottom: dict[str, float]):
    """-> (list of output dicts, events, source info). Each output dict is one
    (sub-)episode ready to np.savez."""
    merged: dict[str, list] = {}
    for f in files:
        with np.load(f) as d:
            for k in d.files:
                merged.setdefault(k, []).append(d[k])
    out = {k: np.stack(v, 0) for k, v in merged.items()}
    step_ts = out["timestamp"].reshape(-1).astype(np.int64)
    T = len(step_ts)
    info: dict = {"source_episode": ep_id, "n_steps": T, "cameras": {}}

    valid_of = {"head": np.ones(T, bool)}    # head comes from the npz itself
    info["cameras"]["rgb"] = {"n_valid": T, "max_abs_skew_ms": 0.0}
    if frames_by_log:
        log_name = choose_log(step_ts, frames_by_log, int(args.tol_ms * 1e6))
        info["logset"] = log_name
        for label, (ts, paths) in frames_by_log[log_name].items():
            key = CAMERA_KEYS[label]
            idx, skew, valid = match_nearest(step_ts, ts, int(args.tol_ms * 1e6))
            sample = read_rgb(paths[0])
            frames = np.zeros((T, *sample.shape), np.uint8)
            for t in np.where(valid)[0]:
                frames[t] = read_rgb(paths[idx[t]])
            out[key], out[f"cam_valid_{key}"] = frames, valid
            out[f"cam_skew_ms_{key}"] = (skew * 1e-6).astype(np.float32)
            valid_of[label] = valid
            info["cameras"][key] = {"n_valid": int(valid.sum()),
                                    "max_abs_skew_ms": float(np.abs(skew[valid]).max() * 1e-6) if valid.any() else None}

    trackers = {}
    for label in static:
        if label not in valid_of:
            print(f"  [warn] static camera {label} has no frames; not checked")
            continue
        trackers[label] = ViewTracker(out[CAMERA_KEYS[label]], valid_of[label],
                                      0.5 if label == "head" else 1.0, exclude_bottom.get(label, 0.3))
    info["ignored_static"] = []
    if trackers:
        active = dict(trackers)
        while True:
            segments, events, arr = segment_by_motion(active, T, args.max_shift_frac, args.break_min_steps,
                                                      args.settle_steps, split=not args.no_split)
            counts: dict[str, int] = {}
            for ev in events:
                counts[ev["camera"]] = counts.get(ev["camera"], 0) + 1
            noisy = [c for c, n in counts.items() if n >= args.max_events_per_camera]
            if not noisy:
                break
            # A truly static camera does not "move" this often. This is almost always a camera that
            # moves BY DESIGN (e.g. on the arm being teleoperated): cutting on it chops the episode into
            # fragments and throws away the contact data. Stop treating it as static and re-segment.
            for c in noisy:
                print(red(f"[NOT STATIC?] source episode {ep_id}: {c} triggered {counts[c]} camera-motion events "
                          f"(>= {args.max_events_per_camera}); ignoring it for splitting. If it is on the arm you "
                          f"teleoperate, remove it from --static / STATIC_CAMERAS."))
                info["ignored_static"].append(c)
                active.pop(c)
            if not active:
                segments, events, arr = [(0, T)], [], {}
                break
        for c, a in arr.items():
            key = CAMERA_KEYS[c]
            out[f"cam_shift_px_{key}"], out[f"cam_reg_{key}"] = a["shift"], a["reg"]
            out[f"cam_inliers_{key}"], out[f"cam_stable_{key}"] = a["inliers"], a["stable"]
    else:
        segments, events = [(0, T)], []

    t_rel = (out["timestamp"] - out["timestamp"][0]).reshape(-1)
    for ev in events:
        ev["time_s"] = float(t_rel[ev["step"]] * 1e-9)
    out["timestamp_ns_abs"] = out["timestamp"].copy()

    pieces = []
    for s, e in segments:
        if e - s < args.min_segment_steps:
            print(f"  [warn] dropping short piece steps {s}-{e - 1} ({e - s} < {args.min_segment_steps})")
            continue
        piece = {k: v[s:e] for k, v in out.items()}
        piece["timestamp"] = piece["timestamp"] - piece["timestamp"][0]   # like merge_timesteps_to_episode.py
        pieces.append(((s, e), piece))
    return pieces, events, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, nargs="+", type=Path,
                    help="one log base (.mmt, no extension) per logset; the ripper replays the whole logset")
    ap.add_argument("--rip-dir", required=True, type=Path, help="stage-3 output dir with ep*_t*.npz")
    ap.add_argument("--output", required=True, type=Path, help="dir for episode_NNN.npz + camera_report.json")
    ap.add_argument("--image-dir", type=Path, default=None, help="where ripped frames go (default <output>.images)")
    ap.add_argument("--cameras", nargs="*", default=["left_arm", "right_arm"], choices=["left_arm", "right_arm"],
                    help="wrist cameras to rip and attach (head comes from the npz); empty = head only")
    ap.add_argument("--static", nargs="*", default=["head", "left_arm"], choices=list(CAMERA_KEYS),
                    help="cameras that should not move; each is checked per frame")
    ap.add_argument("--tol-ms", type=float, default=50.0, help="max |frame time - step time| to count as matched")
    ap.add_argument("--max-shift-frac", type=float, default=0.008, help="moved if shift > this * image width")
    ap.add_argument("--break-min-steps", type=int, default=3, help="consecutive moved steps that trigger a cut")
    ap.add_argument("--settle-steps", type=int, default=3, help="steps dropped after a cut (camera in motion)")
    ap.add_argument("--min-segment-steps", type=int, default=10, help="drop output pieces shorter than this")
    ap.add_argument("--max-events-per-camera", type=int, default=4,
                    help="a 'static' camera that triggers this many splits in one episode is treated as moving "
                         "and ignored for splitting (with a red warning)")
    ap.add_argument("--no-split", action="store_true", help="report camera motion but do not cut episodes")
    ap.add_argument("--exclude-bottom", nargs="*", default=[], metavar="CAM=FRAC",
                    help="override masked bottom fraction, e.g. left_arm=0.35")
    ap.add_argument("--skip-rip", action="store_true", help="do not run image_ripper (reuse --image-dir)")
    ap.add_argument("--force", action="store_true", help="re-run image_ripper even if frames exist")
    args = ap.parse_args()

    excl = dict(DEFAULT_EXCLUDE_BOTTOM)
    for it in args.exclude_bottom:
        c, v = it.split("=")
        excl[c] = float(v)
    image_dir = args.image_dir or args.output.with_name(args.output.name + ".images")
    eps = episode_files(args.rip_dir)
    if not eps:
        raise SystemExit(f"no ep*_t*.npz in {args.rip_dir}")

    frames_by_log: dict[str, dict] = {}
    if args.cameras:
        zebase = None if args.skip_rip else find_zebase_root()
        bazel = None if args.skip_rip else find_bazel()
        for log in args.log:
            for label in args.cameras:
                d = image_dir / log.name / label
                if not args.skip_rip:
                    rip_camera(label, log, d, zebase, bazel, args.force)
                if not d.is_dir() or not any(d.iterdir()):
                    raise SystemExit(f"no frames for {label} in {d}")
                frames_by_log.setdefault(log.name, {})[label] = list_frames(d)
                print(f"{log.name} {label}: {len(frames_by_log[log.name][label][1])} frames")

    args.output.mkdir(parents=True, exist_ok=True)
    report, counter = [], 0
    for ep_id, files in eps.items():
        print(f"episode {ep_id}: {len(files)} steps")
        pieces, events, info = process_episode(ep_id, files, frames_by_log, args.static, args, excl)
        names = []
        for (s, e), piece in pieces:
            name = f"episode_{counter:03d}.npz"
            np.savez(args.output / name, **piece)
            names.append({"file": name, "steps": [int(s), int(e) - 1]})
            counter += 1
        for ev in events:
            print(red(f"[CAMERA MOVED] source episode {ep_id}, step {ev['step']} ({ev['time_s']:.1f} s): "
                      f"{ev['camera']} view shifted {ev['shift_px']:.0f} px "
                      f"(threshold {ev['threshold_px']:.1f} px)"
                      + ("" if not args.no_split else " -- not split (--no-split)")))
        if events and not args.no_split:
            print(red(f"  -> split into {len(names)} episode(s): "
                      + ", ".join(f"{n['file']} (steps {n['steps'][0]}-{n['steps'][1]})" for n in names)))
        info.update({"outputs": names, "camera_events": events})
        report.append(info)

    (args.output / "camera_report.json").write_text(json.dumps(report, indent=1))
    print("\n=== camera report ===")
    for r in report:
        print(f"source episode {r['source_episode']}  steps={r['n_steps']}  logset={r.get('logset', '-')}")
        for key, c in r["cameras"].items():
            sk = "" if c.get("max_abs_skew_ms") is None else f"  max skew {c['max_abs_skew_ms']:.1f} ms"
            print(f"  {key:16s} matched {c['n_valid']}/{r['n_steps']}{sk}")
        for c in r.get("ignored_static", []):
            print(red(f"  NOT STATIC?: {c} was ignored for splitting (too many motion events)"))
        for ev in r["camera_events"]:
            print(red(f"  camera moved: {ev['camera']} at step {ev['step']} ({ev['time_s']:.1f} s)"))
        print("  wrote " + ", ".join(f"{o['file']}" for o in r["outputs"]))
    n_moves = sum(len(r["camera_events"]) for r in report)
    print(f"\n{len(report)} source episode(s) -> {counter} output episode(s); "
          + (red(f"{n_moves} camera movement(s) detected") if n_moves else "no camera movement detected"))
    print(f"report: {args.output / 'camera_report.json'}")


if __name__ == "__main__":
    main()
