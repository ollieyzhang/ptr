#!/usr/bin/env python3
"""Train the per-object Vision + F/T success classifier with a frozen ResNet18 (layer3 tokens) in place of SigLIP2 -- the same structure as train_export_vision_ft.py:
per hole, frozen-encoder tokens -> attention pooler (2 queries, 128-d) + the F/T wrench encoder -> concatenated -> GRU(128) -> sigmoid.  Only the token size differs (256, not 768).
Tokens come from resnet_cache.py (tags resnet18_A / resnet18_Brw / resnet18_Bd, augmented copies for training). Same recipe: BCE on the hole label inside the clean_contact clips,
token-grid shift, attention entropy penalty 0.01, 50 epochs, AdamW 1e-3 cosine, seed 42; trained on the object's training_all_conditions episodes (middle 31, large 34), tested on the
object's evaluation episodes 000+001 (whole raw episodes, P >= 0.85, whole task = both holes filled vs mean of the two outputs).
Cameras: hole A left wrist (224x224 input, 14x14 tokens); hole B right wrist on middle (288x224, 18x14), head crop on large (224x336, 14x21).
Writes data/vision_color_cue/deploy_resnet/<object>/{config.json, holeA.pt, holeB.pt, scaler.pkl} and ./results/deploy_resnet_<object>.md.
Usage (repo root, car_assembly env): python <this file> --obj large|middle
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, fit_scaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH
from train_export_vision_ft import ft_features

V = REPO / "data/vision_color_cue"
dev = "cuda"
HOLES = {"middle": {"A": dict(tag="resnet18_A", naug=3, camera="rgb_left_wrist", roi=[272, 134, 464, 326], hw=[224, 224], grid=[14, 14], col=0),
                    "B": dict(tag="resnet18_Brw", naug=2, camera="rgb_right_wrist", roi=[420, 220, 640, 512], hw=[288, 224], grid=[18, 14], col=1)},
         "large": {"A": dict(tag="resnet18_A", naug=3, camera="rgb_left_wrist", roi=[272, 134, 464, 326], hw=[224, 224], grid=[14, 14], col=0),
                   "B": dict(tag="resnet18_Bd", naug=2, camera="rgb", roi=[1060, 657, 1260, 790], hw=[224, 336], grid=[14, 21], col=1)},
         # large_box2: hole B head box made bigger (top edge 60 px higher, left edge 40 px further left, 240x193), input 224x272 -> 14x17 tokens (the box is 1.24:1); hole A is the same as "large"
         "large_box2": {"A": dict(tag="resnet18_A", naug=3, camera="rgb_left_wrist", roi=[272, 134, 464, 326], hw=[224, 224], grid=[14, 14], col=0),
                        "B": dict(tag="resnet18_Bd2", naug=2, camera="rgb", roi=[1020, 597, 1260, 790], hw=[224, 272], grid=[14, 17], col=1)}}


def shift2d(x, gh, gw, dy, dx):
    """Shift a (T, gh*gw, C) token grid by (dy, dx) patches, zero fill."""
    t = x.shape[0]
    x = torch.roll(x.view(t, gh, gw, -1), (dy, dx), (1, 2))
    if dy > 0: x[:, :dy] = 0
    if dy < 0: x[:, dy:] = 0
    if dx > 0: x[:, :, :dx] = 0
    if dx < 0: x[:, :, dx:] = 0
    return x.view(t, gh * gw, -1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obj", required=True, choices=["middle", "large"]); ap.add_argument("--epochs", type=int, default=50)
    a = ap.parse_args()
    obj, root = a.obj, ROOTS[a.obj]
    eps = sorted(p.stem for p in (V / HOLES[obj]["A"]["tag"] / f"train_{obj}").glob("episode_???.npy"))
    feats = {ep: ft_features(root / "raw" / f"{ep}.npz") for ep in eps}
    scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
    tr_ft = {ep: torch.from_numpy(scaler.transform(f).astype(np.float32)).to(dev) for ep, f in feats.items()}
    out_dir = V / "deploy_resnet" / obj; out_dir.mkdir(parents=True, exist_ok=True)
    scaler.save(out_dir / "scaler.pkl")
    models = {}
    for hole, c in HOLES[obj].items():
        cache = V / c["tag"]; gh, gw = c["grid"]
        data = []
        for ep in eps:
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, c["col"]].astype(np.float32)
            paths = [cache / f"train_{obj}" / f"{ep}.npy"] + [cache / f"train_{obj}" / f"{ep}_aug{k}.npy" for k in range(c["naug"])]
            data.append((ep, paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
        torch.manual_seed(42); rng = np.random.RandomState(42)
        model = VisionFtModel(d_in=256).to(dev)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
        for epoch in range(a.epochs):
            model.train(); tot = 0.
            for i in rng.permutation(len(data)):
                ep, paths, y, m = data[i]
                tok = shift2d(torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)))
                lg, att = model(tr_ft[ep], tok)
                loss = F.binary_cross_entropy_with_logits(lg[m], y[m]) + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if epoch % 25 == 0 or epoch == a.epochs - 1:
                print(f"{obj} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
        model.eval(); models[hole] = model
        torch.save(model.state_dict(), out_dir / f"hole{hole}.pt")
    ev_root, ev_eps = EVAL[obj]
    P = {h: [] for h in "AB"}; Y = {h: [] for h in "AB"}
    for ep in ev_eps:
        x_ft = torch.from_numpy(scaler.transform(ft_features(ev_root / "raw" / f"{ep}.npz")).astype(np.float32)).to(dev)
        lab = np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
        for h in "AB":
            tok = torch.from_numpy(np.load(V / HOLES[obj][h]["tag"] / f"eval_{obj}" / f"{ep}.npy")).to(dev).float()
            with torch.no_grad():
                P[h].append(torch.sigmoid(models[h](x_ft, tok)[0]).cpu().numpy())
            Y[h].append(lab[:, 0 if h == "A" else 1])
    def fmt(ps, ys):
        p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
        for pp, yy in zip(ps, ys):
            l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
        lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
        return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
    whole_p = [(a_ + b_) / 2 for a_, b_ in zip(P["A"], P["B"])]; whole_y = [a_ & b_ for a_, b_ in zip(Y["A"], Y["B"])]
    line = f"{obj} evaluation episodes {ev_eps}: hole A {fmt(P['A'], Y['A'])} | hole B {fmt(P['B'], Y['B'])} | whole task {fmt(whole_p, whole_y)}"
    print(line)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"deploy_resnet_{obj}.md").write_text(f"ResNet18 (layer3 tokens) Vision + F/T per hole, {obj}; accuracy, FP frames, FN frames, onset lag (frames) at P >= 0.85 [AUC]. Whole raw episodes.\n\n{line}\n")
    cfg = {"object": obj, "encoder": "resnet18-layer3", "threshold": 0.85, "token_dim": 256,
           "holes": {h: {"camera": c["camera"], "roi": c["roi"], "input_hw": c["hw"], "token_grid": c["grid"], "weights": f"hole{h}.pt"} for h, c in HOLES[obj].items()},
           "ft": {"samples_per_step": 40, "highpass_alpha": WRENCH_HIGHPASS_ALPHA, "twist_source": TWIST_SOURCE, "input_dim": 246},
           "training": {"episodes": len(eps), "source": f"{obj} training_all_conditions"}}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2)); print("->", out_dir)


if __name__ == "__main__":
    main()
