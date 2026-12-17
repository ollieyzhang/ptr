#!/usr/bin/env python3
"""Build the F/T training folder for place_large_cam: base + compliant-gain demos + grasping-pose demos.

Makes data/place_large_cam/episodes/training_all_conditions/{dataset,raw} as symlinks (layout the F/T trainer reads:
dataset/episode_NNN_segSS_clean_contact.npz, raw/episode_NNN.npz, raw/holes_episode_NNN.npz). Sources are never moved or
changed. Episodes are renumbered 000.. in the order: base, gains, grasping pose.
Base = episodes/training3 (training2 + training2.1, the data of the current large models).
NOT included (kept for testing): episodes/evaluation_teleop_training2 (evaluation set), evaluation_teleop,
training_high_cam, robustness_gain_actual.
Usage (repo root): python <this file> [--apply]     default is a dry run that only prints the list.
"""
import argparse
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[8]
EP = REPO / "data/place_large_cam/episodes"
CG = REPO / "src/ptr/exps/robustness/compliant_gains/reward_model/place_large_cam"
GP = REPO / "src/ptr/exps/robustness/grasping_pose/reward_model/place_large_cam"
OUT = EP / "training_all_conditions"
SOURCES = [("base/training3", EP / "training3")] + \
    [(f"gain/{c}", CG / f"comparison_orientation_gains_{c}/demos") for c in ["wrench2", "pose16", "wrench2pose16", "trans4_8", "trans4_16", "trans16_32"]] + \
    [(f"pose/{c}", GP / c / "demos") for c in ["xy_shift", "y_shift", "z_orn_shift12", "z_orn_shift5"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    args = ap.parse_args()
    links, n = [], 0
    for name, root in SOURCES:
        eps = sorted({re.match(r"(episode_\d+)_seg", p.name).group(1) for p in (root / "dataset").glob("episode_*_seg*_clean_contact.npz")})
        assert eps, f"no clips in {root}"
        for ep in eps:
            for need in (root / "raw" / f"{ep}.npz", root / "raw" / f"holes_{ep}.npz"):
                assert need.exists(), f"missing {need}"
            new = f"episode_{n:03d}"
            links.append((root / "raw" / f"{ep}.npz", OUT / "raw" / f"{new}.npz"))
            links.append((root / "raw" / f"holes_{ep}.npz", OUT / "raw" / f"holes_{new}.npz"))
            for clip in sorted((root / "dataset").glob(f"{ep}_seg*_clean_contact.npz")):
                links.append((clip, OUT / "dataset" / clip.name.replace(ep, new, 1)))
            print(f"{new}  <- {name}/{ep}")
            n += 1
    print(f"{n} episodes, {sum(1 for s, d in links if d.parent.name == 'dataset')} clips")
    if not args.apply:
        print("dry run: nothing written (use --apply)")
        return
    for src, dst in links:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    print("->", OUT)


if __name__ == "__main__":
    main()
