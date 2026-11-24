#!/usr/bin/env python3
"""Train (large) or re-export (middle) the per-object Vision + F/T success classifier and write the deploy folder used by
src/ptr/rewards/place/vision_ft_attn_gru.py::VisionAttnFtPredictor:  data/vision_color_cue/deploy/<object>/{config.json, holeA.pt, holeB.pt, scaler.pkl}.
Recipe (identical to vision_ft.py, plain variant: vision always on): per hole, frozen SigLIP2 tokens (augmented copies) -> attention pooler + the F/T wrench encoder -> GRU;
BCE on the hole label inside the clean_contact clips; token-grid shift; attention entropy penalty 0.01; 50 epochs, AdamW 1e-3 cosine, seed 42.
middle: the already trained runs/vft_hole{A,B}_plain.pt are reused (only the F/T scaler, which was not saved then, is recomputed from the same training episodes). large: trained here.
Training episodes = the object's training_all_conditions set (middle 31, large 34); the evaluation episodes 000+001 stay out and are scored at the end (whole raw episodes,
P >= 0.85; whole task = both holes filled vs mean of the two outputs).
Cameras: hole A left wrist (272,134,464,326, 224 px); hole B right wrist (420,220,640,512, 224 px) on middle, head crop (1060,657,1260,790, 448 px) on large.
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
from src.ptr.rewards.place.classifier_common import causal_highpass_wrench, load_twist_wrench_episode
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, TWIST_SOURCE, WRENCH_HIGHPASS_ALPHA, fit_scaler
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel
from attn_head import shift_grid, clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH

V = REPO / "data/vision_color_cue"
dev = "cuda"
HOLES = {"middle": {"A": dict(cache=V / "siglip2_A", naug=3, camera="rgb_left_wrist", roi=[272, 134, 464, 326], size=224, grid=14, col=0, ev=V / "siglip2_A" / "eval_middle"),
                    "B": dict(cache=V / "siglip2_Brw", naug=2, camera="rgb_right_wrist", roi=[420, 220, 640, 512], size=224, grid=14, col=1, ev=V / "siglip2_Brw" / "eval_middle")},
         "large": {"A": dict(cache=V / "siglip2_A", naug=3, camera="rgb_left_wrist", roi=[272, 134, 464, 326], size=224, grid=14, col=0, ev=V / "siglip2_A" / "eval_large"),
                   "B": dict(cache=V / "siglip2_Bd", naug=2, camera="rgb", roi=[1060, 657, 1260, 790], size=448, grid=28, col=1, ev=V / "siglip2_Bd" / "eval_large")}}


def ft_features(raw):
    ep = load_twist_wrench_episode(raw, wrench_transform=lambda w: causal_highpass_wrench(w, alpha=WRENCH_HIGHPASS_ALPHA), twist_source=TWIST_SOURCE, use_pose=False)
    return ep["features"].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--obj", required=True, choices=["middle", "large"]); ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--retrain", action="store_true", help="retrain the middle models instead of reusing runs/vft_hole*_plain.pt")
    a = ap.parse_args()
    obj, root = a.obj, ROOTS[a.obj]
    eps = sorted(p.stem for p in (HOLES[obj]["A"]["cache"] / f"train_{obj}").glob("episode_???.npy"))
    feats = {ep: ft_features(root / "raw" / f"{ep}.npz") for ep in eps}
    scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
    tr_ft = {ep: torch.from_numpy(scaler.transform(f).astype(np.float32)).to(dev) for ep, f in feats.items()}
    out_dir = V / "deploy" / obj; out_dir.mkdir(parents=True, exist_ok=True)
    scaler.save(out_dir / "scaler.pkl")
    models = {}
    for hole, c in HOLES[obj].items():
        model = VisionFtModel().to(dev)
        if obj == "middle" and not a.retrain:
            model.load_state_dict(torch.load(V / "runs" / f"vft_hole{hole}_plain.pt")); print(f"hole {hole}: reused runs/vft_hole{hole}_plain.pt")
        else:
            data = []
            for ep in eps:
                y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, c["col"]].astype(np.float32)
                paths = [c["cache"] / f"train_{obj}" / f"{ep}.npy"] + [c["cache"] / f"train_{obj}" / f"{ep}_aug{k}.npy" for k in range(c["naug"])]
                data.append((ep, paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
            torch.manual_seed(42); rng = np.random.RandomState(42)
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
            for epoch in range(a.epochs):
                model.train(); tot = 0.
                for i in rng.permutation(len(data)):
                    ep, paths, y, m = data[i]
                    tok = shift_grid(torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float(), int(rng.randint(-1, 2)), int(rng.randint(-1, 2)), c["grid"])
                    lg, att = model(tr_ft[ep], tok)
                    loss = F.binary_cross_entropy_with_logits(lg[m], y[m]) + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
                if epoch % 25 == 0 or epoch == a.epochs - 1:
                    print(f"{obj} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
        model.eval(); models[hole] = model
        torch.save(model.state_dict(), out_dir / f"hole{hole}.pt")
    # evaluation on the object's own evaluation episodes
    ev_root, ev_eps = EVAL[obj]
    P = {h: [] for h in "AB"}; Y = {h: [] for h in "AB"}
    for ep in ev_eps:
        x_ft = torch.from_numpy(scaler.transform(ft_features(ev_root / "raw" / f"{ep}.npz")).astype(np.float32)).to(dev)
        lab = np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
        for h in "AB":
            tok = torch.from_numpy(np.load(HOLES[obj][h]["ev"] / f"{ep}.npy")).to(dev).float()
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
    (HERE / "results" / f"deploy_{obj}.md").write_text(f"Deployed Vision + F/T model ({obj}); accuracy, FP frames, FN frames, onset lag (frames) at P >= 0.85 [AUC]. Whole raw episodes.\n\n{line}\n")
    cfg = {"object": obj, "encoder": "google/siglip2-base-patch16-224", "threshold": 0.85,
           "holes": {h: {"camera": c["camera"], "roi": c["roi"], "size": c["size"], "weights": f"hole{h}.pt"} for h, c in HOLES[obj].items()},
           "ft": {"samples_per_step": 40, "highpass_alpha": WRENCH_HIGHPASS_ALPHA, "twist_source": TWIST_SOURCE, "input_dim": 246},
           "training": {"episodes": len(eps), "source": f"{obj} training_all_conditions"}}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2)); print("->", out_dir)


if __name__ == "__main__":
    main()
