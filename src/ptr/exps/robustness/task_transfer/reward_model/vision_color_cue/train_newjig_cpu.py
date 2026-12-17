#!/usr/bin/env python3
"""CPU training of the ResNet18 place_middle_cam success classifiers on the previous augmented demos + the new-jig demos.

Mix = previous training_all_conditions (31 episodes, token caches train_middle incl. augmented copies) + new demos data/place_middle_cam/episodes/2026-11-18 (14 episodes,
caches train_middle_newjig incl. augmented copies; made by newjig_cache_cpu.py). Held out (never trained on): evaluation_newjig episodes 004, 006, 013 (new jig), and
evaluation_teleop2 episodes 000, 001 (old jig, the earlier test set).
Stages (same recipe/seed as train_vision_only.py and train_fused_frozen_attention.py: BCE on the hole label inside the clean-contact clips, 50 epochs, AdamW 1e-3 cosine, seed 42,
vision-only also an attention entropy penalty 0.01; fused = frozen pooler of the NEW vision-only model + F/T branch + new GRU):
  vision : vision-only models  -> data/new_jig_table/place_middle_cam/runs/vision_only/hole{A,B}.pt
  fused  : frozen-attention vision + F/T -> data/new_jig_table/place_middle_cam/runs/fused_frozen_attn/{hole{A,B}.pt, scaler.pkl, config.json}
  eval   : scores the previous (old) and the new models on both held-out sets -> results/new_demo_check/newjig_models.md
Runs on CPU only (the GPU belongs to the RL learner). Nothing existing is overwritten.
Usage (repo root, car_assembly env): CUDA_VISIBLE_DEVICES= nice -n 19 python <this file> --stages vision fused eval [--threads 24]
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
from src.ptr.rewards.place.classifier_common import FeatureScaler  # noqa: E402
from src.ptr.rewards.place.insertion_gru import SCALER_CLIP_VALUE, fit_scaler  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel  # noqa: E402
from attn_head import ROOTS, EVAL, THRESH, auc, clip_mask, onset_lags  # noqa: E402
from train_export_vision_ft import ft_features  # noqa: E402
from train_export_vision_ft_resnet import shift2d  # noqa: E402
from train_vision_only import ENC, NAUG  # noqa: E402

dev = "cpu"
V = REPO / "data/vision_color_cue"
E = REPO / "data/place_middle_cam/episodes"
RUNS = REPO / "data/new_jig_table/place_middle_cam/runs"      # outputs of this script: vision_only/, fused_frozen_attn/ (the F/T-only run: ft_hole/)
NEW_ROOT, NEW_EVAL_ROOT = E / "2026-11-18", E / "evaluation_newjig"
NEW_EVAL_EPS = ["episode_004", "episode_006", "episode_013"]
OBJ, ENCODER = "middle", "resnet18"
HOLES = {"A": dict(col=0, tag="resnet18_A"), "B": dict(col=1, tag="resnet18_Brw")}
KEY = {"A": "A", "B": ("middle", "B")}


def sources(hole):
    """[(root, cache dir with plain/aug tokens, episodes)] for the old and the new training episodes."""
    tag = HOLES[hole]["tag"]
    out = []
    for root, sub in ((ROOTS[OBJ], f"train_{OBJ}"), (NEW_ROOT, f"train_{OBJ}_newjig")):
        cache = V / tag / sub
        out.append((root, cache, sorted(p.stem for p in cache.glob("episode_???.npy"))))
    return out


def eval_sets(hole):
    tag = HOLES[hole]["tag"]
    ev_root, ev_eps = EVAL[OBJ]
    return {"old jig (evaluation_teleop2)": (ev_root, V / tag / f"eval_{OBJ}", ev_eps),
            "new jig (evaluation_newjig)": (NEW_EVAL_ROOT, V / tag / f"eval_{OBJ}_newjig", NEW_EVAL_EPS)}


def load_data(hole, ft=None):
    col, k = HOLES[hole]["col"], KEY[hole]
    data = []
    for root, cache, eps in sources(hole):
        for ep in eps:
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32)
            paths = [cache / f"{ep}.npy"] + [cache / f"{ep}_aug{j}.npy" for j in range(NAUG[hole])]
            assert all(p.exists() for p in paths), paths
            data.append(dict(id=(root.name, ep), paths=paths, y=torch.from_numpy(y), m=torch.from_numpy(clip_mask(root, ep, len(y))), root=root, ep=ep))
    return data


def train(hole, epochs, use_ft, pool_sd=None, ft_feats=None):
    E_ = ENC[ENCODER]; gh, gw = E_["grid"][KEY[hole]]
    data = load_data(hole)
    torch.manual_seed(42); rng = np.random.RandomState(42)
    model = VisionFtModel(d_in=E_["d_in"], use_ft=use_ft).to(dev)
    if pool_sd is not None:
        model.pool.load_state_dict({k[5:]: v for k, v in pool_sd.items() if k.startswith("pool.")})
        for p in model.pool.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(data))
    for epoch in range(epochs):
        model.train()
        if pool_sd is not None:
            model.pool.eval()
        tot = 0.
        for i in rng.permutation(len(data)):
            d = data[i]
            tok = shift2d(torch.from_numpy(np.load(d["paths"][int(rng.randint(len(d["paths"])))])).float(), gh, gw, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)))
            lg, att = model(ft_feats[d["id"]] if use_ft else None, tok)
            loss = F.binary_cross_entropy_with_logits(lg[d["m"]], d["y"][d["m"]])
            if not use_ft:
                loss = loss + 0.01 * (-(att * (att + 1e-9).log()).sum(-1).mean())
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
        if epoch % 10 == 0 or epoch == epochs - 1:
            print(f"{'fused' if use_ft else 'vision'} hole {hole}: epoch {epoch} loss {tot / len(data):.4f}", flush=True)
    return model.eval()


def stage_vision(epochs):
    out = RUNS / "vision_only"; out.mkdir(parents=True, exist_ok=True)
    for hole in "AB":
        torch.save(train(hole, epochs, use_ft=False).state_dict(), out / f"hole{hole}.pt")
    print("saved", out, flush=True)


def stage_fused(epochs):
    feats = {}
    for root, _, eps in sources("A"):
        for ep in eps:
            feats[(root.name, ep)] = ft_features(root / "raw" / f"{ep}.npz")
    scaler = fit_scaler(list(feats.values()), clip_value=SCALER_CLIP_VALUE)
    ft = {k: torch.from_numpy(scaler.transform(f).astype(np.float32)) for k, f in feats.items()}
    out = RUNS / "fused_frozen_attn"; out.mkdir(parents=True, exist_ok=True); scaler.save(out / "scaler.pkl")
    for hole in "AB":
        sd = torch.load(RUNS / "vision_only" / f"hole{hole}.pt", map_location="cpu")
        torch.save(train(hole, epochs, use_ft=True, pool_sd=sd, ft_feats=ft).state_dict(), out / f"hole{hole}.pt")
    cfg = json.loads((V / "fused_frozen_attn" / ENCODER / OBJ / "config.json").read_text())
    cfg["attention"] = f"frozen pooler of the vision-only model data/new_jig_table/place_middle_cam/runs/vision_only"
    cfg["training"] = ("middle: previous training_all_conditions (31 episodes) + new-jig demos 2026-11-18 (14 episodes; 004, 006, 013 held out in evaluation_newjig); "
                       "train_newjig_cpu.py, CPU")
    (out / "config.json").write_text(json.dumps(cfg, indent=2)); print("saved", out, flush=True)


def trip(p, k=5):
    """First step at which min(A, B) >= THRESH has held for k steps (the live success rule)."""
    ok = (p.min(0) >= THRESH).astype(int)
    for t in range(k - 1, len(ok)):
        if ok[t - k + 1:t + 1].all():
            return t
    return None


@torch.no_grad()
def score(vision_dir, fused_dir, which):
    """-> {set name: {episode: (P (2, T), labels (T, 2) bool)}} for the vision-only ('vision') or the fused ('fused') models."""
    scaler = FeatureScaler.load(fused_dir / "scaler.pkl") if which == "fused" else None
    probs, labels = {}, {}
    for hole in "AB":
        model = VisionFtModel(d_in=ENC[ENCODER]["d_in"], use_ft=(which == "fused")).to(dev)
        model.load_state_dict(torch.load((fused_dir if which == "fused" else vision_dir) / f"hole{hole}.pt", map_location="cpu")); model.eval()
        for name, (root, cache, eps) in eval_sets(hole).items():
            for ep in eps:
                tok = torch.from_numpy(np.load(cache / f"{ep}.npy")).float()
                x = torch.from_numpy(scaler.transform(ft_features(root / "raw" / f"{ep}.npz")).astype(np.float32)) if which == "fused" else None
                lg, _ = model(x, tok)
                probs[(name, ep, hole)] = torch.sigmoid(lg).numpy()
                labels[(name, ep)] = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
    out = {}
    for (name, ep) in labels:
        out.setdefault(name, {})[ep] = (np.stack([probs[(name, ep, "A")], probs[(name, ep, "B")]]), labels[(name, ep)])
    return out


def fmt(items):
    """items: list of (P (T,), y (T,) bool) -> 'acc%, FP, FN, lag [AUC]'."""
    ps, ys = [p for p, _ in items], [y for _, y in items]
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
    for pp, yy in zip(ps, ys):
        l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"


def stage_eval():
    O = V / "vision_only" / ENCODER / OBJ; N = RUNS / "vision_only"
    OF = V / "fused_frozen_attn" / ENCODER / OBJ; NF = RUNS / "fused_frozen_attn"
    runs = [("vision-only, previous (old data)", O, None, "vision"), ("vision-only, NEW (old + new data)", N, None, "vision"),
            ("fused vision+F/T, previous (deployed)", None, OF, "fused"), ("fused vision+F/T, NEW (old + new data)", None, NF, "fused")]
    md = ["Cell: accuracy, FP frames, FN frames, mean onset lag in frames at P >= 0.85 [AUC]; whole raw episodes. Whole task = mean of A and B vs both holes labelled filled.",
          "Live rule = min(A,B) >= 0.85 held for 5 steps: per episode the first trip relative to the first frame where both holes are labelled filled (lag in frames), 'none' = never trips, "
          "'FALSE@t' = trips in an episode without a labelled success.", ""]
    for name in ("new jig (evaluation_newjig)", "old jig (evaluation_teleop2)"):
        md += [f"### Held-out: {name}", "", "| Model | Hole A | Hole B | Whole task | Live rule per episode |", "|---|---|---|---|---|"]
        for label, vdir, fdir, which in runs:
            r = score(vdir, fdir, which)[name]
            eps = sorted(r)
            cell = lambda h: fmt([(r[e][0][h], r[e][1][:, h]) for e in eps])
            whole = fmt([(r[e][0].mean(0), r[e][1].all(1)) for e in eps])
            rule = []
            for e in eps:
                P, y = r[e]; t = trip(P); on = np.flatnonzero(y.all(1))
                if len(on):
                    rule.append(f"{e[-3:]}: " + ("none" if t is None else f"{t - int(on[0]):+d}"))
                else:
                    rule.append(f"{e[-3:]}: " + ("ok (no trip)" if t is None else f"FALSE@{t}"))
            md.append(f"| {label} | {cell(0)} | {cell(1)} | {whole} | {'; '.join(rule)} |")
            print(label, name, cell(0), cell(1), whole, flush=True)
        md.append("")
    out = HERE / "results/new_demo_check/newjig_models.md"; out.parent.mkdir(parents=True, exist_ok=True); out.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", default=["vision", "fused", "eval"], choices=["vision", "fused", "eval"])
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--threads", type=int, default=24)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for s in a.stages:
        {"vision": lambda: stage_vision(a.epochs), "fused": lambda: stage_fused(a.epochs), "eval": stage_eval}[s]()
