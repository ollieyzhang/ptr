#!/usr/bin/env python3
"""More attention pictures for every object / hole of the vision-only models, both encoders (generalizes attention_more_largeA.py).
For each evaluation episode (000, 001): 6 frames from before the label of that hole turns 1 to after it turns 0 (t0-20, t0-5, t0+5, middle, t1-3, t1+10; first onset and the first offset after it);
rows per episode: the crop and the attention (mean of the 2 queries), with the frame, the label and the model's P(hole) in the titles.
Writes images/attention_maps/<encoder>/vision_only/<object>_hole<A|B>_more.png.  Crops: hole A left wrist (ResNet18 large A: tight 120x120 box), hole B right wrist (middle) / head crop (large).
Usage (repo root, car_assembly env): python <this file> [--cases large:A large:B middle:A middle:B]
"""
import argparse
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
D_IN = {"siglip2": 768, "resnet18": 256}
FULL_A, ROI_B_MID, ROI_B_LARGE = [272, 134, 464, 326], [420, 220, 640, 512], [1060, 657, 1260, 790]
# (encoder, object, hole) -> (camera, crop box, eval tokens folder, token grid (h, w), note)
SPEC = {("siglip2", "large", "A"): ("rgb_left_wrist", FULL_A, V / "siglip2_A/eval_large", (14, 14), "192x192 ROI"),
        ("siglip2", "large", "B"): ("rgb", ROI_B_LARGE, V / "siglip2_Bd/eval_large", (28, 28), "head crop 200x133"),
        ("siglip2", "middle", "A"): ("rgb_left_wrist", FULL_A, V / "siglip2_A/eval_middle", (14, 14), "192x192 ROI"),
        ("siglip2", "middle", "B"): ("rgb_right_wrist", ROI_B_MID, V / "siglip2_Brw/eval_middle", (14, 14), "right wrist crop"),
        ("resnet18", "large", "A"): ("rgb_left_wrist", [301, 177, 421, 297], V / "resnet18_Alarge_tight/eval_large", (14, 14), "tight 120x120 crop"),
        ("resnet18", "large", "B"): ("rgb", ROI_B_LARGE, V / "resnet18_Bd/eval_large", (14, 21), "head crop 200x133"),
        ("resnet18", "middle", "A"): ("rgb_left_wrist", FULL_A, V / "resnet18_A/eval_middle", (14, 14), "192x192 ROI"),
        ("resnet18", "middle", "B"): ("rgb_right_wrist", ROI_B_MID, V / "resnet18_Brw/eval_middle", (18, 14), "right wrist crop")}
dev = "cuda"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", nargs="+", default=["large:A", "large:B", "middle:A", "middle:B"]); a = ap.parse_args()
    for case in a.cases:
        obj, hole = case.split(":"); col = 0 if hole == "A" else 1
        root, eps = EVAL[obj]
        for enc in ("resnet18", "siglip2"):
            cam, roi, toks, (gh, gw), note = SPEC[(enc, obj, hole)]
            model = VisionFtModel(d_in=D_IN[enc], use_ft=False).to(dev).eval(); model.load_state_dict(torch.load(V / "vision_only" / enc / obj / f"hole{hole}.pt"))
            x0, y0, x1, y1 = roi
            fig, ax = plt.subplots(4, 6, figsize=(21, 14))
            for e, ep in enumerate(eps):
                tok = torch.from_numpy(np.load(toks / f"{ep}.npy")).to(dev).float()
                with torch.no_grad():
                    lg, att = model(None, tok)
                p, att = torch.sigmoid(lg).cpu().numpy(), att.mean(1).cpu().numpy()
                y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1
                d = np.diff(y.astype(int)); t0 = int(np.where(d == 1)[0][0]) + 1; t1 = int(t0 + np.where(d[t0:] == -1)[0][0]) + 1 if (d[t0:] == -1).any() else len(y) - 1
                fr = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)[cam]
                for j, t in enumerate([max(t0 - 20, 0), max(t0 - 5, 0), t0 + 5, (t0 + t1) // 2, max(t1 - 3, t0 + 6), min(t1 + 10, len(y) - 1)]):
                    crop = fr[t][y0:y1, x0:x1]; m = cv2.resize(att[t].reshape(gh, gw), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
                    ax[2 * e, j].imshow(crop); ax[2 * e, j].axis("off")
                    ax[2 * e, j].set_title(f"{obj} {ep} hole {hole}, frame {t}\nlabel {int(y[t])} ({'inserted' if y[t] else 'not inserted'}), P = {p[t]:.2f}", fontsize=9)
                    ax[2 * e + 1, j].imshow(crop); ax[2 * e + 1, j].imshow(m, cmap="jet", alpha=.5); ax[2 * e + 1, j].axis("off")
                    ax[2 * e + 1, j].set_title(f"attention, peak {att[t].max():.2f}", fontsize=9)
            fig.suptitle(f"{obj} object, hole {hole}, {enc} vision-only ({note})", fontsize=11)
            fig.tight_layout(); out = REPO / "images/attention_maps" / enc / "vision_only" / f"{obj}_hole{hole}_more.png"; fig.savefig(out, dpi=60); plt.close(fig); print("wrote", out.relative_to(REPO), flush=True)


if __name__ == "__main__":
    main()
