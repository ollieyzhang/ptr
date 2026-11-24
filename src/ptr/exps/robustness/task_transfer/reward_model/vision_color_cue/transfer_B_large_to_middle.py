#!/usr/bin/env python3
"""Hole B transfer: the large-object head-camera model (200x133 crop, attn_head.py --tag siglip2_Bd --suffix _crop133) applied to the MIDDLE object's head camera.
The middle red patch is about 50 px wide in the head frame (the large one about 120 px), so the box is scaled to match: 100x67 px centred on the middle patch
(x 1030-1130, y 540-607), resized to 448x448 like the training crop. Whole raw episodes 000+001 of the middle evaluation set, hole B labels. Cell: accuracy, FP, FN,
onset lag in frames at P >= 0.85 [AUC]. Also writes images/attention_holeB_transfer_large_to_middle.png (attention before / after the insertion).
Usage (repo root, car_assembly env): python <this file>   (tokens: siglip_cache.py --cam rgb --roi 1030 540 1130 607 --size 448 --tag siglip2_BmS --sets eval_middle)
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from attn_head import AttnGRU, auc, onset_lags, THRESH

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
M = REPO / "data/place_middle_cam/episodes/evaluation_teleop2"
ROI = (1030, 540, 1130, 607)


def main():
    model = AttnGRU(grid=28).cuda().eval()
    model.load_state_dict(torch.load(REPO / "data/vision_color_cue/runs/attn_siglip2_Bd_crop133_holeB_train_large.pt"))
    ps, ys, lags, miss, store = [], [], [], 0, {}
    for ep in ("episode_000", "episode_001"):
        x = torch.from_numpy(np.load(REPO / f"data/vision_color_cue/siglip2_BmS/eval_middle/{ep}.npy")).cuda().float()
        y = np.load(M / "raw" / f"holes_{ep}.npz")["hole_filled"][:, 1] >= 1
        with torch.no_grad():
            lg, att = model(x)
        p = torch.sigmoid(lg).cpu().numpy(); ps.append(p); ys.append(y); store[ep] = (p, att.cpu().numpy(), y)
        l, m = onset_lags(y, p >= THRESH); lags += l; miss += m
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    print(f"large head model -> middle head camera (scale-matched box): {100 * (pos == y).mean():.1f}%, FP {int((pos & ~y).sum())}, FN {int((~pos & y).sum())}, lag {lag} [AUC {auc(p, y):.2f}]; "
          f"label-1 frames {int(y.sum())} of {len(y)}; max P {p.max():.2f}")
    p1, att1, y1 = store["episode_001"]; t0 = int(np.where(np.diff(y1.astype(int)) == 1)[0][0]) + 1
    fr = np.load(M / "raw" / "episode_001.npz", allow_pickle=True)["rgb"]; x0, y0, x1, y1_ = ROI
    fig, ax = plt.subplots(2, 2, figsize=(9, 7.5))
    for c, (t, name) in enumerate([(t0 - 10, "NOT inserted"), (t0 + 10, "inserted")]):
        crop = fr[t][y0:y1_, x0:x1]; m = cv2.resize(att1[t].mean(0).reshape(28, 28), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        ax[0, c].imshow(crop); ax[0, c].axis("off"); ax[0, c].set_title(f"middle ep001 hole B (head), frame {t}: {name}\nlabel {int(y1[t])}, model P = {p1[t]:.2f}", fontsize=9)
        ax[1, c].imshow(crop); ax[1, c].imshow(m, cmap="jet", alpha=.5); ax[1, c].axis("off"); ax[1, c].set_title(f"attention (peak {att1[t].mean(0).max():.2f})", fontsize=9)
    fig.tight_layout(); fig.savefig(REPO / "images" / "attention_holeB_transfer_large_to_middle.png", dpi=70)


if __name__ == "__main__":
    main()
