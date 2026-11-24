#!/usr/bin/env python3
"""Mix of the previous place_middle_cam all-conditions training set (31 episodes) with the new-jig demos (data/place_middle_cam/episodes/2026-11-18, 14 training episodes;
004, 006, 013 are the held-out evaluation_newjig episodes) -> data/place_middle_cam/episodes/training_newjig_mix/{dataset,raw} as symlinks (same method as
pooled_large_middle_ft/build_training_set.py). Episodes are renumbered 000-030 (old) and 031-044 (new). Nothing is moved or changed.
Usage (repo root): python <this file> [--apply]     default is a dry run.
"""
import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[8]
E = REPO / "data/place_middle_cam/episodes"
SETS = [("old", E / "training_all_conditions"), ("new", E / "2026-11-18")]
OUT = E / "training_newjig_mix"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    links, n, table = [], 0, []
    for name, root in SETS:
        eps = sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz"))
        for ep in eps:
            new = f"episode_{n:03d}"
            links.append((root / "raw" / f"{ep}.npz", OUT / "raw" / f"{new}.npz"))
            links.append((root / "raw" / f"holes_{ep}.npz", OUT / "raw" / f"holes_{new}.npz"))
            for clip in sorted((root / "dataset").glob(f"{ep}_seg*_clean_contact.npz")):
                links.append((clip, OUT / "dataset" / clip.name.replace(ep, new, 1)))
            table.append(f"{name}:{ep}->{new}")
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
    (OUT / "episode_map.txt").write_text("\n".join(table) + "\n")
    print("->", OUT)


if __name__ == "__main__":
    main()
