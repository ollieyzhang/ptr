#!/usr/bin/env python3
"""Retrain the place_middle_cam fused (frozen-attention vision + F/T GRU) success classifiers with extra demo folders added (e.g. episodes that exposed a false positive).

Same recipe, seed and data as train_newjig_cpu.py (previous training_all_conditions 31 episodes + the 14 new-jig training episodes, now in training_new_jig_no_marker, the old
2026-11-18 folder), plus --extra-demos NAME=PATH (cached with middle_extra_cache_cpu.py under the same NAME). Only the fused stage is trained: the vision-only attention pooler
(runs/vision_only) stays the frozen one of the deployed model, so only the vision-token head + F/T GRU change. Output goes to a NEW folder (never the deployed fused_frozen_attn):
  data/new_jig_table/place_middle_cam/runs/<--out>/{holeA.pt, holeB.pt, scaler.pkl, config.json}
Stages: score (the deployed model on the extra episodes, before training), fused (train), eval (deployed vs new on the held-out sets + the extra episodes).
--holdout-extra NAME/episode_NNN: an extra episode that is NOT trained on (a real test of whether the fix generalizes).
Usage (repo root, car_assembly env; add --device cuda for the GPU): nice -n 19 python <this file> --out fused_frozen_attn_20261127 \
    --extra-demos train_middle_20261127=data/place_middle_cam/episodes/2026-11-27 --stages score fused eval --threads 8
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import train_newjig_cpu as tn
from train_newjig_cpu import (REPO, V, RUNS, ENCODER, OBJ, HOLES, ENC, THRESH, FeatureScaler, VisionFtModel, ft_features, fit_scaler, SCALER_CLIP_VALUE, fmt, trip)

EXTRAS: dict = {}          # NAME -> root
HOLDOUT: set = set()       # "NAME/episode_NNN"


def sources(hole):
    tag = HOLES[hole]["tag"]
    out = []
    for root, sub in ((tn.ROOTS[OBJ], f"train_{OBJ}"), (tn.NEW_ROOT, f"train_{OBJ}_newjig")):
        cache = V / tag / sub
        out.append((root, cache, sorted(p.stem for p in cache.glob("episode_???.npy"))))
    for name, root in EXTRAS.items():
        cache = V / tag / name
        out.append((root, cache, [e for e in sorted(p.stem for p in cache.glob("episode_???.npy")) if f"{name}/{e}" not in HOLDOUT]))
    return out


def all_extra_eps(hole):
    tag = HOLES[hole]["tag"]
    return {name: (root, V / tag / name, sorted(p.stem for p in (V / tag / name).glob("episode_???.npy"))) for name, root in EXTRAS.items()}


def train_on(hole, epochs, use_ft, pool_sd, ft_feats, dev):
    """tn.train (same recipe, seed, data) with the model and every tensor on ``dev`` ("cpu" or "cuda")."""
    import torch.nn.functional as F
    E_ = tn.ENC[ENCODER]; gh, gw = E_["grid"][tn.KEY[hole]]
    data = tn.load_data(hole)
    torch.manual_seed(42); rng = np.random.RandomState(42)
    model = VisionFtModel(d_in=E_["d_in"], use_ft=use_ft).to(dev)
    if pool_sd is not None:
        model.pool.load_state_dict({k[5:]: v for k, v in pool_sd.items() if k.startswith("pool.")})
        for p in model.pool.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(data))
    ft_dev = {k: v.to(dev) for k, v in ft_feats.items()} if use_ft else None
    for d in data:
        d["y"], d["m"] = d["y"].to(dev), d["m"].to(dev)
    for epoch in range(epochs):
        model.train()
        if pool_sd is not None:
            model.pool.eval()
        tot = 0.
        for i in rng.permutation(len(data)):
            d = data[i]
            tok = tn.shift2d(torch.from_numpy(np.load(d["paths"][int(rng.randint(len(d["paths"])))])).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2))).to(dev)
            lg, att = model(ft_dev[d["id"]] if use_ft else None, tok)
            loss = F.binary_cross_entropy_with_logits(lg[d["m"]], d["y"][d["m"]])
            if not use_ft:
                loss = loss + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"{'fused' if use_ft else 'vision'} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}  [{dev}]", flush=True)
    return model.eval().cpu()


def stage_fused(out_name, epochs, dev="cpu"):
    feats = {}
    for root, _, eps in sources("A"):
        for ep in eps:
            feats[(root.name, ep)] = ft_features(root / "raw" / f"{ep}.npz")
    print("train episodes:", sum(len(e) for _, _, e in sources("A")), flush=True)
    scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
    ft = {k: torch.from_numpy(scaler.transform(f).astype(np.float32)) for k, f in feats.items()}
    out = RUNS / out_name; out.mkdir(parents=True, exist_ok=True); scaler.save(out / "scaler.pkl")
    for hole in "AB":
        sd = torch.load(RUNS / "vision_only" / f"hole{hole}.pt", map_location="cpu")
        torch.save(train_on(hole, epochs, True, sd, ft, dev).state_dict(), out / f"hole{hole}.pt")
    cfg = json.loads((RUNS / "fused_frozen_attn" / "config.json").read_text())
    cfg["training"] = (cfg["training"] + "; retrained with extra demos " + ", ".join(f"{n} ({len(sources('A')[2 + i][2])} episodes)" for i, n in enumerate(EXTRAS))
                       + (f"; held out {sorted(HOLDOUT)}" if HOLDOUT else "") + "; train_middle_extra_cpu.py (fused stage only, vision_only attention unchanged)")
    (out / "config.json").write_text(json.dumps(cfg, indent=2)); print("saved", out, flush=True)


@torch.no_grad()
def score_extra(fused_dir):
    """{(name, ep): (P (2, T), labels (T, 2) bool)} for every episode of every extra set, with the fused models in fused_dir."""
    scaler = FeatureScaler.load(fused_dir / "scaler.pkl")
    out = {}
    for hole, col in (("A", 0), ("B", 1)):
        model = VisionFtModel(d_in=ENC[ENCODER]["d_in"], use_ft=True)
        model.load_state_dict(torch.load(fused_dir / f"hole{hole}.pt", map_location="cpu")); model.eval()
        for name, (root, cache, eps) in all_extra_eps(hole).items():
            for ep in eps:
                tok = torch.from_numpy(np.load(cache / f"{ep}.npy")).float()
                x = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{ep}.npz")).astype(np.float32))
                p = torch.sigmoid(model(x, tok)[0]).numpy()
                y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
                P, _ = out.get((name, ep), (np.zeros((2, len(p))), None)); P[col] = p; out[(name, ep)] = (P, y)
    return out


def report(label, fused_dir):
    res = score_extra(fused_dir); lines = [f"### {label}", "", "| Episode | Hole A | Hole B | Whole task | Live rule |", "|---|---|---|---|---|"]
    for (name, ep), (P, y) in sorted(res.items()):
        t = trip(P); on = np.flatnonzero(y.all(1))
        rule = (("ok (no trip)" if t is None else f"FALSE trip @{t}") if not len(on) else ("none" if t is None else f"trip {t - int(on[0]):+d} vs label" + (" (TOO EARLY)" if t < on[0] else "")))
        lines.append(f"| {name}/{ep}{' (held out)' if f'{name}/{ep}' in HOLDOUT else ''} | {fmt([(P[0], y[:, 0])])} | {fmt([(P[1], y[:, 1])])} | {fmt([(P.mean(0), y.all(1))])} | {rule} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="new run folder name under data/new_jig_table/place_middle_cam/runs/")
    ap.add_argument("--extra-demos", nargs="+", required=True, metavar="NAME=PATH")
    ap.add_argument("--holdout-extra", nargs="*", default=[], metavar="NAME/episode_NNN")
    ap.add_argument("--stages", nargs="+", default=["score", "fused", "eval"], choices=["score", "fused", "eval"])
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="training device (cuda = the GPU)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tn.NEW_ROOT = REPO / "data/place_middle_cam/episodes/training_new_jig_no_marker"   # the old 2026-11-18 folder (renamed)
    for item in a.extra_demos:
        n, _, p = item.partition("="); EXTRAS[n] = Path(p) if Path(p).is_absolute() else REPO / p
    HOLDOUT.update(a.holdout_extra)
    tn.sources = sources
    tn.load_data.__globals__["sources"] = sources
    deployed = RUNS / "fused_frozen_attn"; new = RUNS / a.out
    for s in a.stages:
        if s == "score":
            print("\n".join(report("deployed model (before retraining)", deployed)), flush=True)
        elif s == "fused":
            stage_fused(a.out, a.epochs, a.device)
        else:
            md = report("deployed model (fused_frozen_attn)", deployed) + [""] + report(f"NEW model ({a.out})", new) + [""]
            tn.RUNS = RUNS
            for name, (root, cache, eps) in tn.eval_sets("A").items():
                md += [f"### Held-out: {name}", "", "| Model | Hole A | Hole B | Whole task |", "|---|---|---|---|"]
                for label, d in (("deployed", deployed), (f"new ({a.out})", new)):
                    r = tn.score(None, d, "fused")[name]; eps_ = sorted(r)
                    md.append(f"| {label} | {fmt([(r[e][0][0], r[e][1][:, 0]) for e in eps_])} | {fmt([(r[e][0][1], r[e][1][:, 1]) for e in eps_])} | "
                              f"{fmt([(r[e][0].mean(0), r[e][1].all(1)) for e in eps_])} |")
                md.append("")
            p = Path(__file__).resolve().parent / f"results/{a.out}.md"; p.parent.mkdir(exist_ok=True); p.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
