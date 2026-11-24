#!/usr/bin/env python3
"""ResNet18 token caches for the NEW-JIG place_large_cam demos (data/place_large_cam/episodes/training_new_jig_no_marker), episode_002 left out (every frame labeled inserted, no negatives).
Same recipe, crop boxes, input sizes and augmentation as resnet_cache.py (hole A left wrist, hole B head); output goes to NEW folders data/vision_color_cue/<tag>/train_large_newjig/. No training.
Usage (repo root, car_assembly env): python <this file>
Bigger hole B box (HOLES["large_box2"]): add the tag resnet18_Bd2 -- it also caches the 34 old-jig training episodes and the old evaluation episodes for that tag (hole A caches are reused):
    python <this file> --tags resnet18_A resnet18_Bd2 --extra-demos train_large_20261124=data/place_large_cam/episodes/2026-11-24
--extra-demos NAME=PATH (NAME must start with "train"): more demo folders (raw/episode_???.npz); cached for every tag listed, existing files are skipped.
"""
import argparse
import sys
from pathlib import Path
import resnet_cache as rc
import siglip_cache as sc

NEW = sc.REPO / "data/place_large_cam/episodes/training_new_jig_no_marker"
EXCLUDE = {"episode_002"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tags", nargs="+", default=["resnet18_A", "resnet18_Bd"]); ap.add_argument("--extra-demos", nargs="*", default=[], metavar="NAME=PATH")
    a = ap.parse_args()
    eps = sorted(p.name[:-4] for p in (NEW / "raw").glob("episode_???.npz") if p.name[:-4] not in EXCLUDE)
    sc.SETS["train_large_newjig"] = (NEW, eps)
    extra = []
    for item in a.extra_demos:
        name, _, path = item.partition("=")
        if not name.startswith("train") or not path:
            sys.exit(f"--extra-demos needs NAME=PATH with NAME starting with 'train', got '{item}'")
        root = Path(path) if Path(path).is_absolute() else sc.REPO / path
        sc.SETS[name] = (root, None); extra.append(name)
    rc.SETS = sc.SETS
    for tag in a.tags:
        # a tag that has no caches yet for the old episodes (resnet18_Bd2) gets them too
        rc.SPECS[tag]["sets"] = (["train_large", "eval_large"] if tag == "resnet18_Bd2" else []) + ["train_large_newjig"] + extra
    sys.argv = [sys.argv[0], "--tags", *a.tags]
    rc.main()


if __name__ == "__main__":
    main()
