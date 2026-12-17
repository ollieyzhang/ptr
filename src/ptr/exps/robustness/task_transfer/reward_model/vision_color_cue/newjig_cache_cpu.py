#!/usr/bin/env python3
"""CPU-only ResNet18 token caches for the NEW-JIG place_middle_cam episodes (data/place_middle_cam/episodes/2026-11-18).
Same recipe as resnet_cache.py (same crop boxes, input sizes, augmentation, seeds per set/episode); only the device is CPU, so the GPU that
trains the RL critics is not touched. No training. Output goes to NEW folders: data/vision_color_cue/<tag>/{train,eval}_middle_newjig/.
Held-out new episodes (eval): 004, 006, 013 in evaluation_newjig/. The 14 other new episodes (incl. the duplicate pair 000/001) are the training part.
Usage (repo root, car_assembly env, low priority): nice -n 19 python <this file> [--threads 24]
"""
import argparse
from pathlib import Path
import torch
import resnet_cache as rc
import siglip_cache as sc

NEW = sc.REPO / "data/place_middle_cam/episodes/2026-11-18"                 # 14 training episodes (004, 006, 013 were moved out)
NEW_EVAL = sc.REPO / "data/place_middle_cam/episodes/evaluation_newjig"     # held-out new episodes 004, 006, 013


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    rc.dev = "cpu"
    sc.SETS["train_middle_newjig"] = (NEW, None)
    sc.SETS["eval_middle_newjig"] = (NEW_EVAL, None)
    rc.SETS = sc.SETS
    for tag in ("resnet18_A", "resnet18_Brw"):
        rc.SPECS[tag]["sets"] = ["train_middle_newjig", "eval_middle_newjig"]
    m = rc.load_encoder()
    # reuse resnet_cache.main's loop with our specs: call it with the encoder already on CPU
    import sys
    sys.argv = [sys.argv[0], "--tags", "resnet18_A", "resnet18_Brw"]
    rc.load_encoder = lambda: m
    rc.main()


if __name__ == "__main__":
    main()
