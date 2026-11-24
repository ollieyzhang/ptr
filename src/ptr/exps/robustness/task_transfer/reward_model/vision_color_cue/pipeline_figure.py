#!/usr/bin/env python3
"""Pipeline figure for the hole-A vision model (frozen SigLIP2 patch tokens + attention head + GRU), one example frame per object.
Columns: full left-wrist frame with the ROI | ROI crop | an example training augmentation of the crop | 224x224 model input | SigLIP2 patch tokens (PCA of the
196 tokens to RGB) | attention query 1 | attention query 2 | P(success) over the episode vs label. Heads: models trained on that same object (augmented run).
Also prints the parameter counts. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from attn_head import AttnGRU

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
EVAL = {"middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2", "large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2"}
ROI = (272, 134, 464, 326)


def main():
    x0, y0, x1, y1 = ROI
    n_head = sum(p.numel() for p in AttnGRU().parameters())
    print(f"attention head + GRU parameters: {n_head:,}  (SigLIP2 base vision tower, frozen: ~86M)")
    fig, ax = plt.subplots(2, 8, figsize=(25, 7.2))
    for r, obj in enumerate(("middle", "large")):
        d = np.load(REPO / f"data/vision_color_cue/runs/attn_siglip2_A_aug_holeA_train_{obj}_test_{obj}_episode_001.npz")
        p, att, y = d["p"], d["att"].astype(np.float32), d["y"]
        t = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 6
        frame = np.load(EVAL[obj] / "raw" / "episode_001.npz", allow_pickle=True)["rgb_left_wrist"][t]
        crop = frame[y0:y1, x0:x1]
        # example augmentation (scale 1.15, shift +15%/-10%, rotation 6 deg), same recipe as siglip_cache_aug.py
        w0, h0 = x1 - x0, y1 - y0; s, dx, dy, th = 1.15, .15, -.10, np.deg2rad(6)
        c = np.array([(x0 + x1) / 2 + dx * s * w0, (y0 + y1) / 2 + dy * s * h0]); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        src = np.float32([c + R @ [-s * w0 / 2, -s * h0 / 2], c + R @ [s * w0 / 2, -s * h0 / 2], c + R @ [-s * w0 / 2, s * h0 / 2]])
        aug = cv2.warpAffine(frame, cv2.getAffineTransform(src, np.float32([[0, 0], [224, 0], [0, 224]])), (224, 224), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        inp = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_CUBIC)
        tok = np.load(REPO / f"data/vision_color_cue/siglip2_A/eval_{obj}/episode_001.npy", mmap_mode="r")[t].astype(np.float32)
        u, sv, vt = np.linalg.svd(tok - tok.mean(0), full_matrices=False)
        pc = (tok - tok.mean(0)) @ vt[:3].T
        pc = (pc - pc.min(0)) / (pc.max(0) - pc.min(0) + 1e-9)
        full = frame.copy(); cv2.rectangle(full, (x0, y0), (x1, y1), (255, 255, 0), 2)
        panels = [(full, f"1. full left-wrist frame {frame.shape[1]}x{frame.shape[0]}\nROI box (yellow), {obj} f{t}"), (crop, f"2. ROI crop {w0}x{h0}"),
                  (aug, "3. training only: random shift / scale / rotation\n(example), resized to 224x224"), (inp, "4. model input 224x224 (test time: no augmentation)"),
                  (pc.reshape(14, 14, 3), "5. frozen SigLIP2: 196 patch tokens x 768\n(shown: first 3 PCA components as RGB, 14x14)")]
        for k in range(2):
            m = cv2.resize(att[t, k].reshape(14, 14), (192, 192), interpolation=cv2.INTER_CUBIC)
            panels.append(((crop, m), f"{6 + k}. attention query {k + 1} over the tokens\n(softmax over 196 tokens; weighted sum -> 128-d)"))
        for c_, (im, ttl) in enumerate(panels):
            a = ax[r, c_]
            if isinstance(im, tuple):
                a.imshow(im[0]); a.imshow(im[1], cmap="jet", alpha=.5)
            else:
                a.imshow(im, interpolation="nearest" if im.shape[0] == 14 else None)
            a.axis("off"); a.set_title(ttl, fontsize=8)
        a = ax[r, 7]; a.plot(p, label="P(hole A inserted)"); a.plot(y, "k--", alpha=.5, label="label"); a.axvline(t, color="r", lw=.8)
        a.set_title("8. GRU over time -> sigmoid\n(red line = frame shown)", fontsize=8); a.legend(fontsize=7)
    fig.suptitle("Hole A vision pipeline: frame -> ROI crop -> frozen SigLIP2 tokens -> 2 attention queries -> GRU -> P(inserted)   (rows: middle, large)", fontsize=11)
    fig.tight_layout(); out = HERE / "images" / "pipeline_holeA.png"; fig.savefig(out, dpi=55); print("wrote", out)


if __name__ == "__main__":
    main()
