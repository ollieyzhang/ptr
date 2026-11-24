#!/usr/bin/env python3
"""Pool the two all-conditions F/T training sets: place_middle_cam (31 eps) + place_large_cam (34 eps) = 65 episodes.

Makes data/pooled_large_middle_ft/episodes/training/{dataset,raw} as symlinks to the original files (the sets built by
../place_middle_cam/ft_all_conditions and ../place_large_cam/ft_all_conditions). Episodes are renumbered 000-030 (middle) and
031-064 (large). Nothing is moved or changed. Test sets (evaluation_teleop2 of middle, evaluation_teleop_training2 of large) are not included.
Usage (repo root): python <this file> [--apply]     default is a dry run.
"""
import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
SETS = [("middle", REPO / "data/place_middle_cam/episodes/training_all_conditions"),
        ("large", REPO / "data/place_large_cam/episodes/training_all_conditions")]
OUT = REPO / "data/pooled_large_middle_ft/episodes/training"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    links, n = [], 0
    for name, root in SETS:
        eps = sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz"))
        for ep in eps:
            new = f"episode_{n:03d}"
            links.append((root / "raw" / f"{ep}.npz", OUT / "raw" / f"{new}.npz"))
            links.append((root / "raw" / f"holes_{ep}.npz", OUT / "raw" / f"holes_{new}.npz"))
            for clip in sorted((root / "dataset").glob(f"{ep}_seg*_clean_contact.npz")):
                links.append((clip, OUT / "dataset" / clip.name.replace(ep, new, 1)))
            n += 1
        print(f"{name}: {len(eps)} episodes")
    print(f"{n} episodes, {sum(1 for s, d in links if d.parent.name == 'dataset')} clips")
    if not args.apply:
        print("dry run: nothing written (use --apply)")
        return
    for src, dst in links:
        assert src.exists(), src
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    print("->", OUT)


if __name__ == "__main__":
    main()
