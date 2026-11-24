#!/usr/bin/env python3
"""Vision + F/T reward models whose ATTENTION MODULE is the frozen one of the vision-only model (which attends the painted patch), instead of an attention trained jointly with F/T.
Per encoder (SigLIP2, ResNet18), object (middle, large) and hole (A, B): the vision-only model's pooler (LayerNorm, projection, key, 2 learned queries) is loaded from
data/vision_color_cue/vision_only/<enc>/<obj>/hole<h>.pt and frozen (kept in eval mode); its 256-d output is concatenated with the F/T branch (wrench encoder -> LayerNorm -> Linear 64), and a NEW
GRU(128) + Linear is trained on top (BCE only; the F/T branch and the head are the trainable parts). Same data, token caches (incl. augmented copies), grid shift, 50 epochs, AdamW 1e-3
cosine, seed 42 as the jointly trained models. ResNet18 large hole A uses the tight 120x120 crop of the vision-only model.
Compared with: vision-only (results/vision_only.md) and the original jointly trained Vision + F/T (results/deploy[_resnet]_<object>.md). The attention share on the paint equals the vision-only
model's by construction (frozen). Weights: data/vision_color_cue/fused_frozen_attn/<enc>/<object>/hole{A,B}.pt (+ scaler.pkl). Results: ./results/fused_frozen_attention.md.
Usage (repo root, car_assembly env): python <this file> [--encoders siglip2 resnet18]
"""
import argparse
import re
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, fit_scaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH
from train_export_vision_ft import ft_features
from train_export_vision_ft_resnet import shift2d
from train_vision_only import ENC, ROI, OVERRIDE, NAUG, key

V = REPO / "data/vision_color_cue"
R = HERE / "results"
dev = "cuda"


def fmt(ps, ys):
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
    for pp, yy in zip(ps, ys):
        l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"


def reference_rows():
    """vision-only and jointly trained Vision + F/T numbers from the earlier result files."""
    vo, joint = {}, {}
    for line in (R / "vision_only.md").read_text().splitlines():
        c = [x.strip() for x in line.strip("|").split("|")]
        if len(c) == 5 and c[0] in ("siglip2", "resnet18"):
            vo[(c[0], c[1])] = c[2:]
    for enc, pat in (("siglip2", "deploy_{o}.md"), ("resnet18", "deploy_resnet_{o}.md")):
        for obj in ("middle", "large"):
            txt = (R / pat.format(o=obj)).read_text()
            m = re.search(r"hole A (.*?) \| hole B (.*?) \| whole task (.*)", txt)
            joint[(enc, obj)] = [m.group(1).strip(), m.group(2).strip(), m.group(3).strip()]
    return vo, joint


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoders", nargs="+", default=["siglip2", "resnet18"]); ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    new = {}
    for enc in a.encoders:
        E = ENC[enc]
        for obj in ("middle", "large"):
            root = ROOTS[obj]; ev_root, ev_eps = EVAL[obj]
            eps_all = sorted(p.stem for p in (V / E["tag"]["A"] / f"train_{obj}").glob("episode_???.npy")) if obj == "middle" or enc == "siglip2" else sorted(p.stem for p in (V / "resnet18_Alarge_tight" / "train_large").glob("episode_???.npy"))
            feats = {ep: ft_features(root / "raw" / f"{ep}.npz") for ep in eps_all}
            scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
            tr_ft = {ep: torch.from_numpy(scaler.transform(f).astype(np.float32)).to(dev) for ep, f in feats.items()}
            out = V / "fused_frozen_attn" / enc / obj; out.mkdir(parents=True, exist_ok=True); scaler.save(out / "scaler.pkl")
            ev_ft = {ep: torch.from_numpy(scaler.transform(ft_features(ev_root / "raw" / f"{ep}.npz")).astype(np.float32)).to(dev) for ep in ev_eps}
            P, Y = {"A": [], "B": []}, {"A": [], "B": []}
            for hole in "AB":
                k = key(obj, hole); cam, roi, col, color = ROI[k]; cache = V / E["tag"][k]; gh, gw = E["grid"][k]
                ov = OVERRIDE.get((enc, obj, hole))
                if ov:
                    cache = V / ov["tag"]
                data = []
                for ep in eps_all:
                    y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32)
                    paths = [cache / f"train_{obj}" / f"{ep}.npy"] + [cache / f"train_{obj}" / f"{ep}_aug{j}.npy" for j in range(NAUG[hole])]
                    data.append((ep, paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
                model = VisionFtModel(d_in=E["d_in"], use_ft=True).to(dev)
                sd = torch.load(V / "vision_only" / enc / obj / f"hole{hole}.pt")
                model.pool.load_state_dict({k_[5:]: v for k_, v in sd.items() if k_.startswith("pool.")})
                for p in model.pool.parameters():
                    p.requires_grad_(False)
                torch.manual_seed(42); rng = np.random.RandomState(42)
                opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
                for epoch in range(a.epochs):
                    model.train(); model.pool.eval(); tot = 0.
                    for i in rng.permutation(len(data)):
                        ep, paths, y, m = data[i]
                        tok = shift2d(torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)))
                        lg, _ = model(tr_ft[ep], tok)
                        loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
                        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
                    if epoch % 25 == 0 or epoch == a.epochs - 1:
                        print(f"{enc} {obj} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
                model.eval(); torch.save(model.state_dict(), out / f"hole{hole}.pt")
                for ep in ev_eps:
                    tok = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).to(dev).float()
                    with torch.no_grad():
                        lg, _ = model(ev_ft[ep], tok)
                    P[hole].append(torch.sigmoid(lg).cpu().numpy()); Y[hole].append(np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1)
            wp = [(x + y) / 2 for x, y in zip(P["A"], P["B"])]; wy = [x & y for x, y in zip(Y["A"], Y["B"])]
            new[(enc, obj)] = [fmt(P["A"], Y["A"]), fmt(P["B"], Y["B"]), fmt(wp, wy)]
            print(enc, obj, new[(enc, obj)], flush=True)
    vo, joint = reference_rows()
    md = ["Vision + F/T with the FROZEN attention module of the vision-only model, against the jointly trained Vision + F/T (attention learned together with F/T) and vision-only. Evaluation episodes 000+001, "
          "whole raw episodes. Cell: accuracy, FP frames, FN frames, onset lag in frames at P >= 0.85 [AUC]. (ResNet18 large hole A: tight crop in the vision-only and frozen-attention rows, the full ROI in the "
          "jointly trained row.)", "", "| Encoder | Object | Model | Hole A | Hole B | Whole task |", "|---|---|---|---|---|---|"]
    for enc in a.encoders:
        for obj in ("middle", "large"):
            md += [f"| {enc} | {obj} | vision-only | " + " | ".join(vo[(enc, obj)]) + " |", f"| {enc} | {obj} | jointly trained Vision + F/T | " + " | ".join(joint[(enc, obj)]) + " |",
                   f"| {enc} | {obj} | **frozen vision-only attention + F/T** | " + " | ".join(new[(enc, obj)]) + " |"]
    R.mkdir(exist_ok=True); (R / "fused_frozen_attention.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
