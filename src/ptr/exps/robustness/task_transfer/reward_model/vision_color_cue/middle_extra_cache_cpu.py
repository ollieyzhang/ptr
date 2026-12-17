#!/usr/bin/env python3
"""ResNet18 token caches (CPU by default, --device cuda for the GPU) for extra place_middle_cam demo folders (hole A left wrist, hole B right wrist).
Same recipe as resnet_cache.py / newjig_cache_cpu.py (same crop boxes, input sizes, augmentation, seeds per set/episode); default CPU (--device cuda uses the GPU).
Writes data/vision_color_cue/{resnet18_A,resnet18_Brw}/<NAME>/episode_NNN.npy (+ _aug{k}.npy for NAME starting with "train"); existing files are skipped.
Usage (repo root, car_assembly env): nice -n 19 python <this file> --extra-demos train_middle_20261127=data/place_middle_cam/episodes/2026-11-27 [--threads 8]
"""
import argparse
import sys
from pathlib import Path
import torch
import resnet_cache as rc
import siglip_cache as sc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extra-demos", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="cuda = the GPU (allowed for offline caching; default cpu)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rc.dev = a.device
    names = []
    for item in a.extra_demos:
        name, _, p = item.partition("=")
        if not p or not (name.startswith("train") or name.startswith("eval")):
            sys.exit(f"--extra-demos needs NAME=PATH with NAME starting with 'train' or 'eval', got '{item}'")
        sc.SETS[name] = (Path(p) if Path(p).is_absolute() else sc.REPO / p, None); names.append(name)
    rc.SETS = sc.SETS
    for tag in ("resnet18_A", "resnet18_Brw"):
        rc.SPECS[tag]["sets"] = names
    m = rc.load_encoder()
    sys.argv = [sys.argv[0], "--tags", "resnet18_A", "resnet18_Brw"]
    rc.load_encoder = lambda: m
    rc.main()


if __name__ == "__main__":
    main()
