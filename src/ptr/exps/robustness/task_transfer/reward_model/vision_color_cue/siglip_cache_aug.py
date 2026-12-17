#!/usr/bin/env python3
"""Augmented SigLIP2 token caches that break the link between where the hole sits in the crop and the label.
For every TRAINING episode and M copies, one random but fixed (for the whole episode) transform of the camera crop: window scale 0.8-1.3 of the ROI,
centre shift up to +-25% of the window in x and y, rotation up to +-8 degrees (like a differently mounted camera); out-of-image areas are edge-replicated;
the window is resampled to SIZE x SIZE and encoded by frozen SigLIP2. Evaluation sets are NOT augmented (siglip_cache.py).
Output: data/vision_color_cue/<tag>/train_<object>/episode_NNN_aug<m>.npy. No training. Usage: python <this file> [--aug 3]
"""
import argparse
import zlib
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModel
from siglip_cache import REPO_ID, SETS, REPO

HERE = Path(__file__).resolve().parent


@torch.no_grad()
def encode(model, imgs, size, bs=24):
    out = []
    for i in range(0, len(imgs), bs):
        px = torch.from_numpy(((np.stack(imgs[i:i + bs]).astype(np.float32) / 255. - .5) / .5)).permute(0, 3, 1, 2).cuda().half()
        out.append(model.vision_model(pixel_values=px, interpolate_pos_encoding=size != 224).last_hidden_state.cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", default="rgb_left_wrist"); ap.add_argument("--roi", nargs=4, type=int, default=[272, 134, 464, 326])
    ap.add_argument("--size", type=int, default=224); ap.add_argument("--tag", default="siglip2_A"); ap.add_argument("--aug", type=int, default=3)
    ap.add_argument("--sets", nargs="+", default=["train_middle", "train_large"])
    a = ap.parse_args()
    model = AutoModel.from_pretrained(REPO_ID, local_files_only=True, dtype=torch.float16).cuda().eval()
    x0, y0, x1, y1 = a.roi
    cx0, cy0, w0, h0 = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
    for name in [n for n in ("train_middle", "train_large") if n in a.sets]:
        root, _ = SETS[name]
        out = REPO / "data/vision_color_cue" / a.tag / name
        for ep in sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz")):
            if all((out / f"{ep}_aug{m}.npy").exists() for m in range(a.aug)):
                continue
            frames = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[a.cam]
            for m in range(a.aug):
                rng = np.random.RandomState(zlib.crc32(f"{name}{ep}{m}".encode()))
                s, dx, dy, th = rng.uniform(.8, 1.3), rng.uniform(-.25, .25), rng.uniform(-.25, .25), np.deg2rad(rng.uniform(-8, 8))
                hw, hh = s * w0 / 2, s * h0 / 2
                c = np.array([cx0 + dx * s * w0, cy0 + dy * s * h0])
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                src = np.float32([c + R @ [-hw, -hh], c + R @ [hw, -hh], c + R @ [-hw, hh]])
                M = cv2.getAffineTransform(src, np.float32([[0, 0], [a.size, 0], [0, a.size]]))
                imgs = [cv2.warpAffine(f, M, (a.size, a.size), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE) for f in frames]
                np.save(out / f"{ep}_aug{m}.npy", encode(model, imgs, a.size))
            print(name, ep, flush=True)


if __name__ == "__main__":
    main()
