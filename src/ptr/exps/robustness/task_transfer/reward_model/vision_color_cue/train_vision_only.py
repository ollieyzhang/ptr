#!/usr/bin/env python3
"""Vision-only reward models (no F/T) with the SigLIP-style structure, for both encoders (SigLIP2 tokens 768-d, ResNet18 layer3 tokens 256-d), both objects, both holes:
frozen-encoder tokens -> attention pooler (2 queries, 128-d) -> GRU(128) -> sigmoid (VisionFtModel(use_ft=False)). Same data, augmentation (token caches with augmented copies, grid shift),
recipe (BCE on the hole label in the clean_contact clips, entropy penalty 0.01, 50 epochs, AdamW 1e-3 cosine, seed 42) as the fused models; the F/T branch is simply absent.
Per model: accuracy / FP / FN / onset lag at P >= 0.85 [AUC] on the object's evaluation episodes 000+001 (whole raw episodes), and the share of attention that lies on the painted patch
(mean of the 2 queries; every 3rd frame; red mask for hole B, blue for large hole A; middle hole A skipped: its dark paint is not reliably detected). The paint masks are used for measuring only.
Weights: data/vision_color_cue/vision_only/<encoder>/<object>/hole{A,B}.pt.  Results: ./results/vision_only.md.
Usage (repo root, car_assembly env): python <this file> [--encoders siglip2 resnet18]
"""
import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH
from train_export_vision_ft_resnet import shift2d

V = REPO / "data/vision_color_cue"
dev = "cuda"
ROI = {"A": ("rgb_left_wrist", [272, 134, 464, 326], 0, "blue"),
       ("middle", "B"): ("rgb_right_wrist", [420, 220, 640, 512], 1, "red"), ("large", "B"): ("rgb", [1060, 657, 1260, 790], 1, "red")}
ENC = {"siglip2": dict(d_in=768, tag={"A": "siglip2_A", ("middle", "B"): "siglip2_Brw", ("large", "B"): "siglip2_Bd"},
                       grid={"A": (14, 14), ("middle", "B"): (14, 14), ("large", "B"): (28, 28)}),
       "resnet18": dict(d_in=256, tag={"A": "resnet18_A", ("middle", "B"): "resnet18_Brw", ("large", "B"): "resnet18_Bd"},
                        grid={"A": (14, 14), ("middle", "B"): (18, 14), ("large", "B"): (14, 21)})}
NAUG = {"A": 3, "B": 2}
# ResNet18 large hole A uses a tight 120x120 box centred on the patch (x 361, y 237 in the left-wrist frame), tokens from resnet_largeA_variants.py:
# with the full ROI only ~46% of its attention lay on the blue paint, with the tight box 60% (median 94%) and the best accuracy.
OVERRIDE = {("resnet18", "large", "A"): dict(tag="resnet18_Alarge_tight", roi=[301, 177, 421, 297])}


def key(obj, hole):
    return "A" if hole == "A" else (obj, "B")


def paint_mask(crop, color):
    hsv = cv2.cvtColor(crop, cv2.COLOR_RGB2HSV); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = ((((h <= 10) | (h >= 170)) & (s >= 55) & (v >= 28)) if color == "red" else ((h >= 100) & (h <= 130) & (s >= 110) & (v >= 40))).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", nargs="+", default=["siglip2", "resnet18"]); ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    lines, paint_lines = [], []
    for enc in a.encoders:
        E = ENC[enc]
        for obj in ("middle", "large"):
            root = ROOTS[obj]; ev_root, ev_eps = EVAL[obj]
            res, P, Y = {}, {"A": [], "B": []}, {"A": [], "B": []}
            for hole in "AB":
                k = key(obj, hole); cam, roi, col, color = ROI[k]; cache = V / E["tag"][k]; gh, gw = E["grid"][k]
                ov = OVERRIDE.get((enc, obj, hole))
                if ov:
                    roi, cache = ov["roi"], V / ov["tag"]
                eps = sorted(p.stem for p in (cache / f"train_{obj}").glob("episode_???.npy"))
                data = []
                for ep in eps:
                    y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32)
                    paths = [cache / f"train_{obj}" / f"{ep}.npy"] + [cache / f"train_{obj}" / f"{ep}_aug{j}.npy" for j in range(NAUG[hole])]
                    data.append((paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
                torch.manual_seed(42); rng = np.random.RandomState(42)
                model = VisionFtModel(d_in=E["d_in"], use_ft=False).to(dev)
                opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
                for epoch in range(a.epochs):
                    model.train(); tot = 0.
                    for i in rng.permutation(len(data)):
                        paths, y, m = data[i]
                        tok = shift2d(torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)))
                        lg, att = model(None, tok)
                        loss = F.binary_cross_entropy_with_logits(lg[m], y[m]) + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
                    if epoch % 25 == 0 or epoch == a.epochs - 1:
                        print(f"{enc} {obj} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
                model.eval()
                out = V / "vision_only" / enc / obj; out.mkdir(parents=True, exist_ok=True); torch.save(model.state_dict(), out / f"hole{hole}.pt")
                tot_a, q1, q2, base = [], [], [], []
                for ep in ev_eps:
                    tok = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).to(dev).float()
                    with torch.no_grad():
                        lg, att = model(None, tok)
                    P[hole].append(torch.sigmoid(lg).cpu().numpy()); Y[hole].append(np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1)
                    if not (obj == "middle" and hole == "A"):
                        att = att.cpu().numpy(); frames = np.load(ev_root / "raw" / f"{ep}.npz", allow_pickle=True)[cam]; x0, y0, x1, y1 = roi
                        for t in range(0, len(frames), 3):
                            mk = paint_mask(frames[t][y0:y1, x0:x1], color).astype(np.float32)
                            rt = (cv2.resize(mk, (gw, gh), interpolation=cv2.INTER_AREA) >= 0.3).reshape(-1)
                            if rt.sum():
                                tot_a.append(att[t].mean(0)[rt].sum()); q1.append(att[t, 0][rt].sum()); q2.append(att[t, 1][rt].sum()); base.append(rt.mean())
                res[hole] = (100 * np.mean(tot_a), 100 * np.median(tot_a), 100 * np.mean(q1), 100 * np.mean(q2), 100 * np.mean(base)) if tot_a else None
            def fmt(ps, ys):
                p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
                for pp, yy in zip(ps, ys):
                    l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
                lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
                return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
            wp = [(x + y) / 2 for x, y in zip(P["A"], P["B"])]; wy = [x & y for x, y in zip(Y["A"], Y["B"])]
            lines.append(f"| {enc} | {obj} | {fmt(P['A'], Y['A'])} | {fmt(P['B'], Y['B'])} | {fmt(wp, wy)} |")
            for hole in "AB":
                r = res[hole]
                paint_lines.append(f"| {enc} | {obj} | {hole} | " + (f"{r[0]:.0f}% (median {r[1]:.0f}%) | {r[2]:.0f}% / {r[3]:.0f}% | {r[4]:.0f}%" if r else "not measured | | ") + " |")
            print(lines[-1], flush=True)
    md = ["Vision-only (no F/T) models, SigLIP-style structure. Evaluation episodes 000+001, whole raw episodes. Cell: accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC].", "",
          "| Encoder | Object | Hole A | Hole B | Whole task |", "|---|---|---|---|---|", *lines, "",
          "Attention on the painted patch (mean of the 2 queries; mask used for measuring only; middle hole A skipped). ResNet18 large hole A uses the tight 120x120 crop (x 301-421, y 177-297).", "",
          "| Encoder | Object | Hole | Attention on paint (mean, median) | Query 1 / query 2 | Paint tokens = share of crop |", "|---|---|---|---|---|---|", *paint_lines]
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / "vision_only.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
