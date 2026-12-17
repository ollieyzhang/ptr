#!/usr/bin/env python3
"""
Auto-generate per-hole labels from the F/T contact-clip `success` label, for
objects where all holes are placed together in one insertion -- so the F/T
success signal already tells you every hole's state, and the interactive,
per-hole visual review in label_holes.py is redundant.

Finds each raw episode's *_seg*_clean_contact.npz clip(s) (written by stage 5,
assembly_demo_npz_preprocess.py --preprocess) in --dataset-dir, matches each
clip frame back to the raw episode by exact `timestamp` value (a clip is an
unmodified index-slice of its raw episode -- see rewards/utils.py::clip_demo --
so timestamps match exactly, no tolerance needed), and sets EVERY hole's
`hole_filled` to the clip's own (stage-7-reviewed) `success` label at that
frame. Raw frames outside any contact clip (approach/retreat, no contact force
ever registered) are left unplaced (False).

Writes the SAME holes_<episode>.npz sidecar schema as label_holes.py
(hole_filled (T,K) bool, success_all_holes (T,1) bool, hole_names (K,)), so
it's a drop-in substitute for interactively labeling -- and label_holes.py can
still be opened afterward to review/correct individual episodes.

Usage (from the repo root):
    python src/ptr/rewards/place/label_holes_from_ft_success.py \
        data/place_middle/episodes/2026-10-21/raw/episode_*.npz \
        --dataset-dir data/place_middle/episodes/2026-10-21/dataset
    python src/ptr/rewards/place/label_holes_from_ft_success.py <episodes...> \
        --dataset-dir <dir> --holes 3 --hole-names A B C
"""
from __future__ import annotations

import argparse
import logging
import sys
from glob import glob
from pathlib import Path
from typing import Optional

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.utils import CLEAN_TAG, CONTACT_TAG

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


def sidecar_path(episode: Path, output_dir: Optional[Path]) -> Path:
    """Same naming as label_holes.py's sidecar_path, so the interactive tool
    and training scripts find this file either way."""
    return (output_dir or episode.parent) / f"holes_{episode.stem}.npz"


def ft_success_for_episode(episode: Path, dataset_dir: Path) -> np.ndarray:
    """(T,) bool: the F/T `success` label at each raw-episode frame, taken
    from whichever *_seg*_clean_contact.npz clip covers it, else False (the
    frame was never part of a contact segment)."""
    raw = np.load(episode, allow_pickle=True)
    raw_ts = raw["timestamp"].reshape(-1)
    T = raw_ts.shape[0]
    index_of_ts = {int(t): i for i, t in enumerate(raw_ts)}

    clips = sorted(dataset_dir.glob(f"{episode.stem}_seg*{CLEAN_TAG}{CONTACT_TAG}.npz"))
    if not clips:
        raise ValueError(f"no *_seg*{CLEAN_TAG}{CONTACT_TAG}.npz clip found for "
                         f"{episode.name} in {dataset_dir} -- run stage 5 "
                         f"(--preprocess) first.")
    ft_success = np.zeros(T, dtype=bool)
    for clip_path in clips:
        clip = np.load(clip_path, allow_pickle=True)
        clip_ts = clip["timestamp"].reshape(-1)
        clip_success = clip["success"].astype(bool).reshape(-1)
        if clip_success.shape[0] != clip_ts.shape[0]:
            raise ValueError(f"{clip_path.name}: success/timestamp length mismatch")
        missing = 0
        for t, s in zip(clip_ts, clip_success):
            idx = index_of_ts.get(int(t))
            if idx is None:
                missing += 1
                continue
            ft_success[idx] = s
        if missing:
            logger.warning(f"  {clip_path.name}: {missing}/{len(clip_ts)} "
                           f"timestamp(s) not found in {episode.name} (unexpected "
                           f"-- a clip should be an exact slice of its raw episode)")
    return ft_success


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Derive per-hole labels from the F/T `success` clip label "
                    "(for tasks where all holes are placed together)",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("episodes", nargs="+", help="raw episode npz file(s) (glob patterns ok)")
    ap.add_argument("--dataset-dir", type=Path, required=True,
                    help="directory with the *_seg*_clean_contact.npz clips (stage 5 output)")
    ap.add_argument("--holes", type=int, default=2, help="number of holes on the object (default 2)")
    ap.add_argument("--hole-names", nargs="*", default=None, help="names, default A B ...")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="where to write holes_<episode>.npz (default: next to the episode)")
    args = ap.parse_args()

    paths = sorted({Path(p) for pat in args.episodes for p in (glob(pat) or [pat]) if Path(p).exists()})
    if not paths:
        logger.error("No episode files found!"); sys.exit(1)
    names = args.hole_names or [chr(ord("A") + i) for i in range(args.holes)]
    if len(names) != args.holes:
        raise SystemExit(f"need one name per hole: {args.holes} holes, {len(names)} names")

    for path in paths:
        ft_success = ft_success_for_episode(path, args.dataset_dir)
        T = ft_success.shape[0]
        hole_filled = np.tile(ft_success[:, None], (1, args.holes))
        success_all_holes = ft_success[:, None]
        sc = sidecar_path(path, args.output_dir)
        sc.parent.mkdir(parents=True, exist_ok=True)
        np.savez(sc, hole_filled=hole_filled, success_all_holes=success_all_holes,
                 hole_names=np.array(names))
        logger.info(f"{sc.name}: {int(ft_success.sum())}/{T} frames placed "
                    f"(all {args.holes} hole(s) correlated with F/T success)")


if __name__ == "__main__":
    main()
