#!/usr/bin/env python3
"""Cache frozen SigLIP2 (base, patch16) patch tokens of one camera crop for every frame of the training and evaluation episodes.
Crop = the current split-vision ROI (hole A: rgb_left_wrist 272,134,464,326), resized to SIZE x SIZE (224 -> 14x14 tokens; 448 -> 28x28 via interpolate_pos_encoding).
Training sets: place_middle_cam / place_large_cam episodes/training_all_conditions (31 / 34 episodes). Evaluation sets: evaluation_teleop2 (middle) and
evaluation_teleop_training2 (large), episodes 000, 001. Output: data/vision_color_cue/<tag>/<set>/episode_NNN.npy, float16, (frames, tokens, 768).
No training. Usage (repo root, car_assembly env): python <this file> [--cam rgb_left_wrist --roi 272 134 464 326 --size 224 --tag siglip2_A]
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import torch
from transformers import AutoModel

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
SETS = {"train_middle": (REPO / "data/place_middle_cam/episodes/training_all_conditions", None),
        "train_large": (REPO / "data/place_large_cam/episodes/training_all_conditions", None),
        "eval_middle": (REPO / "data/place_middle_cam/episodes/evaluation_teleop2", ["episode_000", "episode_001"]),
        "eval_large": (REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", ["episode_000", "episode_001"])}
REPO_ID = "google/siglip2-base-patch16-224"


def preprocess(crops, size):
    out = []
    for c in crops:
        interp = cv2.INTER_CUBIC if size > max(c.shape[:2]) else cv2.INTER_AREA
        out.append((cv2.resize(c, (size, size), interpolation=interp).astype(np.float32) / 255. - .5) / .5)
    return torch.from_numpy(np.stack(out)).permute(0, 3, 1, 2)


@torch.no_grad()
def tokens(model, crops, size, bs=24):
    res = []
    for i in range(0, len(crops), bs):
        px = preprocess(crops[i:i + bs], size).cuda().half()
        res.append(model.vision_model(pixel_values=px, interpolate_pos_encoding=size != 224).last_hidden_state.cpu())
    return torch.cat(res).numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", default="rgb_left_wrist")
    ap.add_argument("--roi", nargs=4, type=int, default=[272, 134, 464, 326])
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--tag", default="siglip2_A")
    ap.add_argument("--sets", nargs="+", default=list(SETS), help="which of train_middle train_large eval_middle eval_large to encode")
    a = ap.parse_args()
    model = AutoModel.from_pretrained(REPO_ID, local_files_only=True, dtype=torch.float16).cuda().eval()
    x0, y0, x1, y1 = a.roi
    for name, (root, only) in SETS.items():
        if name not in a.sets:
            continue
        out = REPO / "data/vision_color_cue" / a.tag / name
        out.mkdir(parents=True, exist_ok=True)
        eps = sorted(p.name[:-4] for p in (root / "raw").glob("episode_???.npz"))
        for ep in eps:
            if only and ep not in only:
                continue
            dst = out / f"{ep}.npy"
            if dst.exists():
                continue
            frames = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[a.cam]
            np.save(dst, tokens(model, [f[y0:y1, x0:x1] for f in frames], a.size))
            print(name, ep, frames.shape[0], flush=True)


if __name__ == "__main__":
    main()
