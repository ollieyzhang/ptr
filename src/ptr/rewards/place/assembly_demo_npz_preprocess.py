import argparse
import os
import sys
from pathlib import Path

import numpy as np

# Make ``src.ptr...`` importable when this file is executed directly by the
# preprocessing bash driver from the repository root.
_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ptr.rewards.path_config import PROJECT_ROOT, DATA_DIR as BASE_DATA_DIR
from src.ptr.rewards.utils import (
    CLEAN_TAG,
    CONTACT_TAG,
    inspect_raw_episode,
    inspect_labeled_episode,
    preprocess_episodes,
)

# --- Directories --------------------------------------------------------------
# Place-task demonstrations live under <DATA_DIR>/episodes/<date>/, with DATA_DIR
# per object (data/place_small, data/place_large, ...); set it via the DATA_DIR env.
PROJECT_DIR = Path(PROJECT_ROOT)
PLACE_DATA_DIR = Path(os.environ.get("DATA_DIR", Path(BASE_DATA_DIR) / "place_small"))
EPISODES_DIR = PLACE_DATA_DIR / "episodes"


def list_labeled_episodes(folder: Path) -> list[Path]:
    """Raw labeled episodes in ``folder`` (episode_XXX.npz, no processing tag)."""
    return sorted(
        p for p in folder.glob("episode_*.npz")
        if CLEAN_TAG not in p.stem and CONTACT_TAG not in p.stem
    )


def available_folders() -> list[str]:
    """Sub-folders (usually collection dates) under <DATA_DIR>/episodes/."""
    if not EPISODES_DIR.is_dir():
        return []
    return sorted(p.name for p in EPISODES_DIR.iterdir() if p.is_dir())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a StatefulGRU success classifier on labeled demonstrations.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"available folders under {EPISODES_DIR}:\n  "
               + ("\n  ".join(available_folders()) or "(none found)"),
    )
    parser.add_argument(
        "folder",
        help="Folder under <DATA_DIR>/episodes/, normally the collection "
             "date (e.g. 2026-07-06).",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=None,
        help="Directory of raw episode_NNN.npz to read "
             "(default: <DATA_DIR>/episodes/<folder>/raw).",
    )
    parser.add_argument(
        "--dataset-dir", type=Path, default=None,
        help="Directory to write *_clean_contact.npz clips into "
             "(default: <DATA_DIR>/episodes/<folder>/dataset).",
    )
    parser.add_argument(
        "--preprocess", action="store_true",
        help="Run despike + trim/segment to contact phase on each raw episode "
             "(read from <folder>/raw/), writing *_seg{k}_clean_contact.npz "
             "clips into <folder>/dataset/.",
    )
    parser.add_argument(
        "--force-thr", type=float, default=3.0,
        help="Contact |F| threshold in N for --preprocess (default: 3.0).",
    )
    parser.add_argument(
        "--vel-thr", type=float, default=0.0005,
        help="Trim sustained still frames (|v| < vel-thr, in m/s) from each clip's "
             "ends (e.g. the resting hold-tail). Labeled-success frames are never "
             "trimmed. Default: 0.0005 m/s (0.05 cm/s). Set 0 to disable.",
    )
    parser.add_argument(
        "--min-still", type=int, default=25,
        help="Min length (frames) of a still run before it is trimmed (default: 25 "
             "~ 5s @ 5fps). Only used with --vel-thr.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    print("PROJECT_DIR:", PROJECT_DIR)
    print("DATA_DIR   :", EPISODES_DIR)
    print("available folders:", ", ".join(available_folders()) or "(none found)")

    args = parse_args()

    # Each collection date is split into raw/ (merged episode_NNN.npz, the input)
    # and dataset/ (the *_clean_contact.npz clips this step produces).
    episode_dir = EPISODES_DIR / args.folder
    raw_dir = args.raw_dir or episode_dir / "raw"
    dataset_dir = args.dataset_dir or episode_dir / "dataset"
    if not raw_dir.is_dir():
        raise SystemExit(
            f"raw folder not found: {raw_dir}\n"
            f"available: {', '.join(available_folders()) or '(none)'}"
        )

    paths = list_labeled_episodes(raw_dir)
    if not paths:
        raise SystemExit(f"no episode_*.npz found in {raw_dir}")

    print(f"\n{len(paths)} episode(s) in {raw_dir}\n")

    # --- Step 1: inspect raw arrays (shapes, wrench, rgb) ---------------------
    print("=== raw episode inspection ===")
    inspect_raw_episode(paths)

    # --- Step 2+3: despike + trim/segment to the contact phase ---------------
    if args.preprocess:
        print("\n=== preprocessing (despike + trim to contact) ===")
        dataset_dir.mkdir(parents=True, exist_ok=True)
        clips = preprocess_episodes(paths, dataset_dir, force_thr=args.force_thr,
                                    vel_thr=args.vel_thr, min_still=args.min_still)
        print(f"\n{len(clips)} contact clip(s) ready in {dataset_dir}")
        paths = clips

    # --- Inspect labels (both success/failure classes present?) --------------
    print("\n=== labeled episode inspection ===")
    inspect_labeled_episode(paths)
