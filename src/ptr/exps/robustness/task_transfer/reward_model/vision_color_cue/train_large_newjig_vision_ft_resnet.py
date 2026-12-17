#!/usr/bin/env python3
"""Train the place_large_cam Vision + F/T success classifier (ResNet18 layer3 tokens, per hole, no pose) on the OLD-jig training_all_conditions episodes (34) plus the NEW-jig demos
(training_new_jig_no_marker, episode_002 left out). The same model and recipe as train_export_vision_ft_resnet.py (BCE inside clean_contact clips, token-grid shift, attention entropy 0.01,
50 epochs, AdamW 1e-3 cosine, seed 42); the same crop boxes, so the deploy config format is unchanged. New-jig tokens: large_newjig_cache.py.
--holdout lists new-jig episodes that are NOT trained on and are scored instead (plus the old evaluation episodes 000+001 as a regression check). Never writes to deploy_resnet/large.
Writes data/vision_color_cue/deploy_resnet/<--out>/{config.json, holeA.pt, holeB.pt, scaler.pkl} and ./results/<--out>.md.
Usage (repo root, car_assembly env): python <this file> --out large_newjig_holdout --holdout episode_005 episode_010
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
from train_export_vision_ft_resnet import HOLES, shift2d

V = REPO / "data/vision_color_cue"
NEW = REPO / "data/place_large_cam/episodes/training_new_jig_no_marker"
OLD = ROOTS["large"]
dev = "cuda" if torch.cuda.is_available() else "cpu"   # CUDA_VISIBLE_DEVICES= forces CPU (the GPU belongs to the critic training)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--holdout", nargs="*", default=[]); ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--holes-key", default="large", help='HOLES entry (crop boxes, input sizes): "large" (default) or "large_box2" (bigger hole B box)')
    ap.add_argument("--extra-demos", nargs="*", default=[], metavar="NAME=PATH", help="more demo folders, cached with large_newjig_cache.py --extra-demos under the set name NAME")
    ap.add_argument("--extra-holdout", nargs="*", default=[], metavar="NAME/episode_NNN", help="episodes of an --extra-demos set that are NOT trained on and are scored")
    a = ap.parse_args()
    if a.out in ("large", "middle"):
        sys.exit("refusing to overwrite a deployed model folder")
    H = HOLES[a.holes_key]
    extras = {n: (Path(p) if Path(p).is_absolute() else REPO / p) for n, _, p in (s.partition("=") for s in a.extra_demos)}
    old_eps = sorted(p.stem for p in (V / H["A"]["tag"] / "train_large").glob("episode_???.npy"))
    new_all = sorted(p.stem for p in (V / H["A"]["tag"] / "train_large_newjig").glob("episode_???.npy"))
    new_tr = [e for e in new_all if e not in a.holdout]
    items = [("old", e, OLD, "train_large") for e in old_eps] + [("new", e, NEW, "train_large_newjig") for e in new_tr]
    extra_all = {n: sorted(p.stem for p in (V / H["A"]["tag"] / n).glob("episode_???.npy")) for n in extras}
    for n, root in extras.items():
        items += [(n, e, root, n) for e in extra_all[n] if f"{n}/{e}" not in a.extra_holdout]
    print(f"train: {len(old_eps)} old + {len(new_tr)} new episodes + extra { {n: len(v) for n, v in extra_all.items()} }; held out: {a.holdout} {a.extra_holdout}", flush=True)
    feats = {(g, e): ft_features(r / "raw" / f"{e}.npz") for g, e, r, _ in items}
    scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
    tr_ft = {k: torch.from_numpy(scaler.transform(f).astype(np.float32)).to(dev) for k, f in feats.items()}
    out_dir = V / "deploy_resnet" / a.out; out_dir.mkdir(parents=True, exist_ok=True)
    scaler.save(out_dir / "scaler.pkl")
    models = {}
    for hole, c in H.items():
        cache = V / c["tag"]; gh, gw = c["grid"]
        data = []
        for g, e, r, setname in items:
            y = np.load(r / "raw" / f"holes_{e}.npz")["hole_filled"][:, c["col"]].astype(np.float32)
            paths = [cache / setname / f"{e}.npy"] + [cache / setname / f"{e}_aug{k}.npy" for k in range(c["naug"])]
            data.append(((g, e), paths, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(r, e, len(y))).to(dev)))
        torch.manual_seed(42); rng = np.random.RandomState(42)
        model = VisionFtModel(d_in=256).to(dev)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
        for epoch in range(a.epochs):
            model.train(); tot = 0.
            for i in rng.permutation(len(data)):
                k, paths, y, m = data[i]
                tok = shift2d(torch.from_numpy(np.load(paths[int(rng.randint(len(paths)))])).to(dev).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)))
                lg, att = model(tr_ft[k], tok)
                loss = F.binary_cross_entropy_with_logits(lg[m], y[m]) + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
            if epoch % 25 == 0 or epoch == a.epochs - 1:
                print(f"hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
        model.eval(); models[hole] = model
        torch.save(model.state_dict(), out_dir / f"hole{hole}.pt")

    def fmt(ps, ys):
        p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
        for pp, yy in zip(ps, ys):
            l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
        lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
        return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"

    def score(label, root, eps, setname):
        P = {h: [] for h in "AB"}; Y = {h: [] for h in "AB"}; S = []
        for e in eps:
            x_ft = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{e}.npz")).astype(np.float32)).to(dev)
            lab = np.load(root / "raw" / f"holes_{e}.npz")["hole_filled"] >= 1
            for h in "AB":
                tok = torch.from_numpy(np.load(V / H[h]["tag"] / setname / f"{e}.npy")).to(dev).float()
                with torch.no_grad():
                    P[h].append(torch.sigmoid(models[h](x_ft, tok)[0]).cpu().numpy())
                Y[h].append(lab[:, 0 if h == "A" else 1])
        whole_p = [np.minimum(x, y) for x, y in zip(P["A"], P["B"])]; whole_y = [x & y for x, y in zip(Y["A"], Y["B"])]
        # the online success rule: min(A, B) >= 0.85 held 5 steps
        trips = []
        for wp, wy in zip(whole_p, whole_y):
            ok = wp >= THRESH; run = np.convolve(ok.astype(int), np.ones(5, int), "valid") == 5
            trips.append(f"{int(run.any())}/{int(wy.any())}")
        return (f"{label} {list(eps)}: hole A {fmt(P['A'], Y['A'])} | hole B {fmt(P['B'], Y['B'])} | whole task (min of A,B) {fmt(whole_p, whole_y)} | rule trips (model/label) per episode: {' '.join(trips)}")
    lines = [score("old-jig evaluation", *EVAL["large"][:1], EVAL["large"][1], "eval_large")]
    if a.holdout:
        lines.append(score("new-jig held out", NEW, a.holdout, "train_large_newjig"))
    for n, root in extras.items():
        held = [e for e in extra_all[n] if f"{n}/{e}" in a.extra_holdout]
        if held:
            lines.append(score(f"{n} held out", root, held, n))
    for ln in lines:
        print(ln)
    (HERE / "results" / f"{a.out}.md").write_text("ResNet18 Vision + F/T per hole, place_large_cam, old-jig + new-jig demos; accuracy, FP frames, FN frames, onset lag (frames) at P >= 0.85 [AUC]. Whole raw episodes.\n\n" + "\n\n".join(lines) + "\n")
    cfg = {"object": "large", "encoder": "resnet18-layer3", "threshold": 0.85, "token_dim": 256,
           "holes": {h: {"camera": c["camera"], "roi": c["roi"], "input_hw": c["hw"], "token_grid": c["grid"], "weights": f"hole{h}.pt"} for h, c in H.items()},
           "ft": {"samples_per_step": 40, "highpass_alpha": WRENCH_HIGHPASS_ALPHA, "twist_source": TWIST_SOURCE, "input_dim": 246},
           "training": {"episodes": len(items), "source": f"large training_all_conditions ({len(old_eps)}) + training_new_jig_no_marker ({len(new_tr)}, episode_002 left out)" + "".join(f" + {n} ({sum(1 for it in items if it[0] == n)})" for n in extras), "holes_key": a.holes_key, "holdout": a.holdout + a.extra_holdout}}
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2)); print("->", out_dir)


if __name__ == "__main__":
    main()
