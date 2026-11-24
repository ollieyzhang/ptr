#!/usr/bin/env python3
"""Attention-map gallery of the reward models, organized into images/attention_maps/:
    {siglip2,resnet18}/vision_ft/    deployed Vision + F/T per-hole models   (data/vision_color_cue/deploy[_resnet]/<object>)
    {siglip2,resnet18}/vision_only/  vision-only per-hole models             (data/vision_color_cue/vision_only/<encoder>/<object>)
    comparison/<object>_hole<A|B>.png   the crop and the attention of all four models side by side
For each encoder x model type x object (large, middle) x hole (A, B): evaluation episode 001, one frame 10 steps before the label of that hole turns 1 (NOT inserted) and one 10 steps
after (inserted); top row the camera crop, bottom row the attention (mean of the 2 queries) with the model's P(hole) and the label; plus composite_all.png per folder (4 rows: large A,
large B, middle A, middle B). Same crop boxes and frames everywhere. Usage (repo root, car_assembly env): python <this file>
"""
import json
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
from src.ptr.rewards.place.classifier_common import FeatureScaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import EVAL
from train_export_vision_ft import ft_features

V = REPO / "data/vision_color_cue"
OUT = REPO / "images/attention_maps"
EVT = {"siglip2": {("middle", "A"): V / "siglip2_A/eval_middle", ("middle", "B"): V / "siglip2_Brw/eval_middle", ("large", "A"): V / "siglip2_A/eval_large", ("large", "B"): V / "siglip2_Bd/eval_large"},
       "resnet18": {("middle", "A"): V / "resnet18_A/eval_middle", ("middle", "B"): V / "resnet18_Brw/eval_middle", ("large", "A"): V / "resnet18_A/eval_large", ("large", "B"): V / "resnet18_Bd/eval_large"}}
GRID = {"siglip2": {("middle", "A"): (14, 14), ("middle", "B"): (14, 14), ("large", "A"): (14, 14), ("large", "B"): (28, 28)},
        "resnet18": {("middle", "A"): (14, 14), ("middle", "B"): (18, 14), ("large", "A"): (14, 14), ("large", "B"): (14, 21)}}
D_IN = {"siglip2": 768, "resnet18": 256}
DEPLOY = {"siglip2": V / "deploy", "resnet18": V / "deploy_resnet"}
EP = "episode_001"
# ResNet18 vision-only large hole A uses a tight 120x120 crop (tokens from resnet_largeA_variants.py); its crop is shown as that tight box
OVERRIDE = {("resnet18", "vision_only", "large", "A"): dict(roi=[301, 177, 421, 297], tokens=V / "resnet18_Alarge_tight/eval_large")}
dev = "cuda"


def compute(enc, mtype, obj):
    """-> {hole: dict(crops, atts, ps, frames, y, camera)} for the two frames of one encoder / model type / object."""
    root, _ = EVAL[obj]
    cfg = json.loads((DEPLOY[enc] / obj / "config.json").read_text())      # crop boxes / cameras (identical for both model types)
    lab = np.load(root / "raw" / f"holes_{EP}.npz")["hole_filled"] >= 1
    z = np.load(root / "raw" / f"{EP}.npz", allow_pickle=True)
    if mtype == "vision_ft":
        scaler = FeatureScaler.load(DEPLOY[enc] / obj / "scaler.pkl")
        x_ft = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{EP}.npz")).astype(np.float32)).to(dev)
    res = {}
    for hi, hole in enumerate("AB"):
        spec = cfg["holes"][hole]
        ov = OVERRIDE.get((enc, mtype, obj, hole)); roi = ov["roi"] if ov else spec["roi"]
        model = VisionFtModel(d_in=D_IN[enc], use_ft=(mtype == "vision_ft")).to(dev).eval()
        model.load_state_dict(torch.load((DEPLOY[enc] / obj / spec["weights"]) if mtype == "vision_ft" else (V / "vision_only" / enc / obj / f"hole{hole}.pt")))
        tok = torch.from_numpy(np.load((ov["tokens"] if ov else EVT[enc][(obj, hole)]) / f"{EP}.npy")).to(dev).float()
        with torch.no_grad():
            lg, att = model(x_ft if mtype == "vision_ft" else None, tok)
        p, att = torch.sigmoid(lg).cpu().numpy(), att.cpu().numpy()
        y = lab[:, hi]; t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
        x0, y0, x1, y1 = roi; cam = z[spec["camera"]]; gh, gw = GRID[enc][(obj, hole)]
        frames = [(t0 - 10, "NOT inserted"), (t0 + 10, "inserted")]
        crops = [cam[t][y0:y1, x0:x1] for t, _ in frames]
        maps = [cv2.resize(att[t].mean(0).reshape(gh, gw), c.shape[1::-1], interpolation=cv2.INTER_CUBIC) for (t, _), c in zip(frames, crops)]
        res[hole] = dict(crops=crops, maps=maps, frames=frames, ps=[float(p[t]) for t, _ in frames], ys=[int(y[t]) for t, _ in frames], peaks=[float(att[t].mean(0).max()) for t, _ in frames], camera=spec["camera"] + (" (tight crop)" if ov else ""))
    return res


def main():
    store = {}
    for enc in ("siglip2", "resnet18"):
        for mtype in ("vision_ft", "vision_only"):
            d = OUT / enc / mtype; d.mkdir(parents=True, exist_ok=True)
            rows = []
            for obj in ("large", "middle"):
                r = compute(enc, mtype, obj)
                for hole in "AB":
                    store[(enc, mtype, obj, hole)] = r[hole]; rows.append((obj, hole, r[hole]))
                    fig, ax = plt.subplots(2, 2, figsize=(9.5, 8.5))
                    for c in range(2):
                        t, name = r[hole]["frames"][c]
                        ax[0, c].imshow(r[hole]["crops"][c]); ax[0, c].axis("off")
                        ax[0, c].set_title(f"{obj} hole {hole}, frame {t}: {name} (label {r[hole]['ys'][c]})\nP(hole {hole}) = {r[hole]['ps'][c]:.2f}   [{enc} {mtype}, {r[hole]['camera']}]", fontsize=8)
                        ax[1, c].imshow(r[hole]["crops"][c]); ax[1, c].imshow(r[hole]["maps"][c], cmap="jet", alpha=.5); ax[1, c].axis("off"); ax[1, c].set_title(f"attention, peak {r[hole]['peaks'][c]:.2f}", fontsize=8)
                    fig.tight_layout(); fig.savefig(d / f"{obj}_hole{hole}.png", dpi=75); plt.close(fig)
            fig, ax = plt.subplots(4, 4, figsize=(15, 16))
            for i, (obj, hole, r) in enumerate(rows):
                for c in range(2):
                    t, name = r["frames"][c]
                    ax[i, 2 * c].imshow(r["crops"][c]); ax[i, 2 * c].axis("off")
                    ax[i, 2 * c].set_title(f"{obj} hole {hole}, frame {t}: {name} (label {r['ys'][c]})\nP(hole {hole}) = {r['ps'][c]:.2f}   [{enc} {mtype}]", fontsize=7)
                    ax[i, 2 * c + 1].imshow(r["crops"][c]); ax[i, 2 * c + 1].imshow(r["maps"][c], cmap="jet", alpha=.5); ax[i, 2 * c + 1].axis("off"); ax[i, 2 * c + 1].set_title(f"attention, peak {r['peaks'][c]:.2f}", fontsize=7)
            fig.suptitle(f"Attention maps, {enc} {mtype} models (rows: large A, large B, middle A, middle B; columns: not inserted crop / attention, inserted crop / attention)", fontsize=10)
            fig.tight_layout(); fig.savefig(d / "composite_all.png", dpi=65); plt.close(fig)
            print("wrote", enc, mtype, flush=True)
    (OUT / "comparison").mkdir(exist_ok=True)
    order = [("siglip2", "vision_only"), ("siglip2", "vision_ft"), ("resnet18", "vision_only"), ("resnet18", "vision_ft")]
    for obj in ("large", "middle"):
        for hole in "AB":
            base = store[("siglip2", "vision_ft", obj, hole)]
            fig, ax = plt.subplots(5, 2, figsize=(8.5, 21))
            for c in range(2):
                t, name = base["frames"][c]
                ax[0, c].imshow(base["crops"][c]); ax[0, c].axis("off"); ax[0, c].set_title(f"{obj} hole {hole} crop, frame {t}: {name} (label {base['ys'][c]})", fontsize=9)
                for r, (enc, mtype) in enumerate(order, start=1):
                    s = store[(enc, mtype, obj, hole)]
                    ax[r, c].imshow(s["crops"][c]); ax[r, c].imshow(s["maps"][c], cmap="jet", alpha=.5); ax[r, c].axis("off")
                    ax[r, c].set_title(f"{enc} {mtype}{' (tight crop)' if 'tight' in s['camera'] else ''}: P = {s['ps'][c]:.2f}, peak {s['peaks'][c]:.2f}", fontsize=9)
            fig.tight_layout(); fig.savefig(OUT / "comparison" / f"{obj}_hole{hole}.png", dpi=60); plt.close(fig)
    print("wrote comparison")


if __name__ == "__main__":
    main()
