#!/usr/bin/env python3
"""More attention pictures of the LARGE object's hole A (left wrist) for the vision-only models: ResNet18 (tight 120x120 crop) and SigLIP2 (192x192 ROI).
For each evaluation episode (000, 001): 6 frames from before the label turns 1 to after it turns 0 (t0-20, t0-5, t0+5, middle, t1-3, t1+10); rows per episode: the crop and the attention
(mean of the 2 queries), titles with the frame, label and the model's P(hole A). Writes images/attention_maps/<encoder>/vision_only/large_holeA_more.png.
Usage (repo root, car_assembly env): python <this file>
"""
import sys
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import EVAL

V = REPO / "data/vision_color_cue"
CFG = {"resnet18": dict(d_in=256, roi=[301, 177, 421, 297], tokens=V / "resnet18_Alarge_tight/eval_large", note="tight 120x120 crop"),
       "siglip2": dict(d_in=768, roi=[272, 134, 464, 326], tokens=V / "siglip2_A/eval_large", note="192x192 ROI")}
dev = "cuda"


def main():
    root, eps = EVAL["large"]
    for enc, c in CFG.items():
        model = VisionFtModel(d_in=c["d_in"], use_ft=False).to(dev).eval(); model.load_state_dict(torch.load(V / "vision_only" / enc / "large" / "holeA.pt"))
        x0, y0, x1, y1 = c["roi"]
        fig, ax = plt.subplots(4, 6, figsize=(21, 14))
        for e, ep in enumerate(eps):
            tok = torch.from_numpy(np.load(c["tokens"] / f"{ep}.npy")).to(dev).float()
            with torch.no_grad():
                lg, att = model(None, tok)
            p, att = torch.sigmoid(lg).cpu().numpy(), att.mean(1).cpu().numpy()
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, 0] >= 1
            d = np.diff(y.astype(int)); t0 = int(np.where(d == 1)[0][0]) + 1; t1 = int(np.where(d == -1)[0][0]) + 1
            fr = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)["rgb_left_wrist"]
            for j, t in enumerate([max(t0 - 20, 0), t0 - 5, t0 + 5, (t0 + t1) // 2, max(t1 - 3, t0 + 6), min(t1 + 10, len(y) - 1)]):
                crop = fr[t][y0:y1, x0:x1]; m = cv2.resize(att[t].reshape(14, 14), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                ax[2 * e, j].imshow(crop); ax[2 * e, j].axis("off")
                ax[2 * e, j].set_title(f"large {ep} hole A, frame {t}\nlabel {int(y[t])} ({'inserted' if y[t] else 'not inserted'}), P = {p[t]:.2f}", fontsize=9)
                ax[2 * e + 1, j].imshow(crop); ax[2 * e + 1, j].imshow(m, cmap="jet", alpha=.5); ax[2 * e + 1, j].axis("off")
                ax[2 * e + 1, j].set_title(f"attention, peak {att[t].max():.2f}", fontsize=9)
        fig.suptitle(f"Large object, hole A, {enc} vision-only ({c['note']})", fontsize=11)
        fig.tight_layout(); out = REPO / "images/attention_maps" / enc / "vision_only" / "large_holeA_more.png"; fig.savefig(out, dpi=60); plt.close(fig); print("wrote", out)


if __name__ == "__main__":
    main()
