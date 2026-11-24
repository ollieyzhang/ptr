#!/usr/bin/env python3
"""Sanity check of the new place_middle_cam episodes (data/place_middle_cam/episodes/2026-11-18) BEFORE any training. Reads only small arrays (no images), no model.
Per raw episode: label file length vs raw length, label timing (A, B, success_all_holes), flicker (number of 0/1 switches), whether B is ever filled before A,
clip timestamps inside the raw episode, clip `success` vs the raw label, camera validity / skew, timestamp spacing, wrench / twist scale, calibration validity.
Same numbers for the old training_all_conditions set, for comparison.
Usage (repo root, car_assembly env): PYTHONPATH=. python <this file>
"""
import glob
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[7]
NEW = REPO / "data/place_middle_cam/episodes/2026-11-18"
OLD = REPO / "data/place_middle_cam/episodes/training_all_conditions"


def switches(x):
    return int(np.abs(np.diff(x.astype(int))).sum())


def check(root, tag, verbose=True):
    rows, bad = [], []
    for hp in sorted((root / "raw").glob("holes_episode_*.npz")):
        ep = hp.stem.replace("holes_", "")
        h = np.load(hp)["hole_filled"]; sa = np.load(hp)["success_all_holes"].ravel()
        z = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)
        ts = z["timestamp"].reshape(-1); n = len(ts)
        r = dict(ep=ep, n=n, lab_n=len(h))
        if len(h) != n:
            bad.append(f"{tag} {ep}: label length {len(h)} != raw length {n}")
        r["A"], r["B"], r["succ"] = int(h[:, 0].sum()), int(h[:, 1].sum()), int(sa.sum())
        r["swA"], r["swB"] = switches(h[:, 0]), switches(h[:, 1])
        fa, fb = (np.flatnonzero(h[:, 0])[:1], np.flatnonzero(h[:, 1])[:1])
        r["onsetA"], r["onsetB"] = (int(fa[0]) if len(fa) else -1), (int(fb[0]) if len(fb) else -1)
        r["B_before_A"] = bool(len(fb) and (not len(fa) or fb[0] < fa[0]))
        r["succ_not_both"] = int((sa & ~h.all(1)).sum()); r["both_not_succ"] = int((h.all(1) & ~sa).sum())
        dt = np.diff(ts.astype(np.float64)); dt = dt[dt > 0] if len(dt) else dt
        med = np.median(dt) if len(dt) else 0
        r["dt_ms"] = med / 1e6 if med > 1e6 else med * 1e3
        r["dt_gap"] = int((np.diff(ts.astype(np.float64)) > 2.5 * med).sum()) if med else -1
        for cam in ("rgb_left_wrist", "rgb_right_wrist"):
            if f"cam_valid_{cam}" in z.files:
                r[f"valid_{cam[4:9]}"] = float(np.mean(z[f"cam_valid_{cam}"]))
                r[f"skew_{cam[4:9]}"] = float(np.max(np.abs(z[f"cam_skew_ms_{cam}"])))
        w = z["wrench_at_TCP"].reshape(n, -1, 6)
        r["f_abs"], r["t_abs"] = float(np.percentile(np.abs(w[..., :3]), 99)), float(np.percentile(np.abs(w[..., 3:]), 99))
        r["f_zero_frames"] = int((np.abs(w).reshape(n, -1).max(1) < 1e-9).sum())
        r["calib_valid"] = float(np.mean(z["mobile_base_calibration_valid"])) if "mobile_base_calibration_valid" in z.files else float("nan")
        idx_of = {int(t): i for i, t in enumerate(ts)}
        nclip, cov, mism = 0, np.zeros(n, bool), 0
        for clip in sorted((root / "dataset").glob(f"{ep}_seg*_clean_contact.npz")):
            c = np.load(clip, allow_pickle=True); cts = c["timestamp"].reshape(-1)
            try:
                ri = np.array([idx_of[int(t)] for t in cts])
            except KeyError:
                bad.append(f"{tag} {clip.name}: clip timestamp not in raw episode"); continue
            nclip += 1; cov[ri.min():ri.max() + 1] = True
            cs = c["success"].ravel().astype(bool)
            mism += int((cs != sa[ri]).sum())
            if not np.all(np.diff(ri) == 1):
                bad.append(f"{tag} {clip.name}: clip frames are not consecutive in the raw episode")
        r["clips"], r["clip_cov"], r["clip_succ_mismatch"] = nclip, int(cov.sum()), mism
        rows.append(r)
    if verbose:
        keys = ["ep", "n", "A", "B", "succ", "swA", "swB", "onsetA", "onsetB", "B_before_A", "succ_not_both", "clips", "clip_cov", "clip_succ_mismatch", "dt_ms",
                "dt_gap", "valid_left_", "valid_right", "skew_left_", "skew_right", "f_abs", "t_abs", "f_zero_frames", "calib_valid"]
        print(f"== {tag}")
        print(" ".join(f"{k:>9s}" for k in keys))
        for r in rows:
            print(" ".join(f"{(round(r[k], 2) if isinstance(r.get(k), float) else r.get(k, '')):>9}" for k in keys))
    return rows, bad


if __name__ == "__main__":
    rn, bn = check(NEW, "NEW")
    ro, bo = check(OLD, "OLD", verbose=False)
    print("\nPROBLEMS:", *(bn or ["none found by the checks"]), sep="\n  ")
    for name, rows in (("NEW", rn), ("OLD", ro)):
        print(f"\n{name}: {len(rows)} episodes, frames {sum(r['n'] for r in rows)}, A+ {sum(r['A'] for r in rows)}, B+ {sum(r['B'] for r in rows)}, success {sum(r['succ'] for r in rows)}, "
              f"flicker A/B max {max(r['swA'] for r in rows)}/{max(r['swB'] for r in rows)}, B-before-A episodes {sum(r['B_before_A'] for r in rows)}, "
              f"median dt {np.median([r['dt_ms'] for r in rows]):.1f} ms, force p99 median {np.median([r['f_abs'] for r in rows]):.1f} N, torque p99 median {np.median([r['t_abs'] for r in rows]):.2f} Nm")
    print("\nOLD problems:", *(bo or ["none"]), sep="\n  ")
