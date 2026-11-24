#!/usr/bin/env python3
"""Hole B of the MIDDLE object with the right wrist camera alone ("rw") or right wrist + head camera ("rw+head"): frozen SigLIP2 patch tokens, one learned-attention
pooler per view (K=2 queries each, as in attn_head.py; pooled vectors of the views are concatenated, so a view with fewer tokens is not out-weighted), then a GRU.
Trained on the middle object only: augmented crops (2 copies per episode), token-grid shift, entropy penalty 0.01, 50 epochs, seed 42.
Views: rw = right wrist crop 420,220,640,512 at 224 px (14x14 tokens); head = head crop 512,320,1280,1024 at 448 px (28x28 tokens).
--rw-drop p hides the right wrist (its pooled vector is zeros) for a fraction p of the training steps, so the model can also run head-only.
Tests (whole raw episodes 000+001): middle evaluation (same object) and large evaluation (transfer; both views, the large right wrist view is not useful). With --rw-drop > 0 also head-only.
Cell: accuracy, FP, FN, onset lag in frames at P >= 0.85 [AUC]. Writes ./results/attn_head_mv_holeB<suffix>.md and data/vision_color_cue/runs/.
Usage (repo root, car_assembly env): python <this file> [--only rw|rw+head] [--rw-drop 0.3] [--suffix _x]
"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn_head import shift_grid, clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
CACHE = {"rw": (REPO / "data/vision_color_cue/siglip2_Brw", 14), "head": (REPO / "data/vision_color_cue/siglip2_B", 28)}


class Pool(nn.Module):
    def __init__(s, d_in=768, d=128, K=2, p_tok=0.2):
        super().__init__()
        s.norm, s.proj, s.key = nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.Linear(d, d)
        s.q = nn.Parameter(torch.randn(K, d) * 0.1); s.d, s.p_tok = d, p_tok

    def forward(s, x):
        h = s.proj(s.norm(x))
        lg = torch.einsum("tnd,kd->tkn", s.key(h), s.q) / s.d ** .5
        if s.training and s.p_tok > 0:
            lg = lg.masked_fill(torch.rand(x.shape[0], 1, x.shape[1], device=x.device) < s.p_tok, -1e4)
        att = torch.softmax(lg, -1)
        return torch.einsum("tkn,tnd->tkd", att, h).reshape(x.shape[0], -1), att


class MV(nn.Module):
    def __init__(s, views, d=128, K=2):
        super().__init__()
        s.views = views; s.pools = nn.ModuleDict({v: Pool(d=d, K=K) for v in views}); s.K, s.d = K, d
        s.gru, s.out = nn.GRU(len(views) * K * d, d, batch_first=True), nn.Linear(d, 1)

    def forward(s, xs):
        T = next(iter(xs.values())).shape[0]; pooled, atts = [], {}
        for v in s.views:
            if v in xs:
                p, atts[v] = s.pools[v](xs[v])
            else:
                p = torch.zeros(T, s.K * s.d, device=next(iter(xs.values())).device)
            pooled.append(p)
        o, _ = s.gru(torch.cat(pooled, 1)[None])
        return s.out(o[0]).squeeze(-1), atts


def path(view, split, ep, copy):
    return CACHE[view][0] / split / (f"{ep}.npy" if copy == 0 else f"{ep}_aug{copy - 1}.npy")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--aug", type=int, default=2); ap.add_argument("--rw-drop", type=float, default=0.0)
    ap.add_argument("--only", default="", help="rw or rw+head (default both)"); ap.add_argument("--suffix", default="")
    a = ap.parse_args()
    dev, col = "cuda", 1
    runs = REPO / "data/vision_color_cue/runs"
    root = ROOTS["middle"]
    eps = sorted(p.stem for p in (CACHE["head"][0] / "train_middle").glob("episode_???.npy"))
    ys = {ep: np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32) for ep in eps}
    masks = {ep: torch.from_numpy(clip_mask(root, ep, len(ys[ep]))).to(dev) for ep in eps}
    ev = {}
    for obj, (r, es) in EVAL.items():
        for ep in es:
            ev[(obj, ep)] = (np.load(r / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1,
                             {v: torch.from_numpy(np.load(path(v, f"eval_{obj}", ep, 0))) for v in CACHE})
    results = {}
    for variant, views in [v for v in (("right wrist only", ["rw"]), ("right wrist + head", ["rw", "head"])) if not a.only or "+".join(v[1]) == a.only]:
        torch.manual_seed(42); rng = np.random.RandomState(42)
        model = MV(views).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(eps))
        for epoch in range(a.epochs):
            model.train(); tot = 0.
            for i in rng.permutation(len(eps)):
                ep = eps[i]
                use = [v for v in views if not (len(views) > 1 and v == "rw" and rng.rand() < a.rw_drop)]
                xs = {}
                for v in use:
                    x = torch.from_numpy(np.load(path(v, "train_middle", ep, int(rng.randint(a.aug + 1))))).to(dev).float()
                    xs[v] = shift_grid(x, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)), CACHE[v][1])
                lg, atts = model(xs)
                y, m = torch.from_numpy(ys[ep]).to(dev), masks[ep]
                ent = sum(-(t * (t + 1e-9).log()).sum(-1).mean() for t in atts.values()) / len(atts)
                bce = F.binary_cross_entropy_with_logits(lg[m], y[m])
                loss = bce + 0.01 * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                tot += bce.item()
            if epoch % 10 == 0 or epoch == a.epochs - 1:
                print(f"{variant} epoch {epoch} bce {tot / len(eps):.4f}", flush=True)
        model.eval()
        name = variant.replace(" ", "_").replace("+", "plus") + a.suffix
        torch.save(model.state_dict(), runs / f"attn_mv_holeB_{name}.pt")
        tests = [("middle", views), ("large", views)]
        if len(views) > 1 and a.rw_drop > 0:
            tests += [("middle", ["head"]), ("large", ["head"])]
        for obj, vs in tests:
            ps, yy, lags, miss = [], [], [], 0
            for (o, ep), (y, toks) in ev.items():
                if o != obj:
                    continue
                with torch.no_grad():
                    lg, atts = model({v: toks[v].to(dev).float() for v in vs})
                p = torch.sigmoid(lg).cpu().numpy(); ps.append(p); yy.append(y)
                l, mm = onset_lags(y, p >= THRESH); lags += l; miss += mm
                np.savez_compressed(runs / f"attn_mv_holeB_{name}_test_{obj}_{'-'.join(vs)}_{ep}.npz", p=p, y=y,
                                    **{f"att_{v}": t.cpu().numpy().astype(np.float16) for v, t in atts.items()})
            p, y = np.concatenate(ps), np.concatenate(yy); pos = p >= THRESH
            lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
            results[(variant, obj, "+".join(vs))] = f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
    md = ["Hole B, trained on the MIDDLE object only (frozen SigLIP2 tokens, one attention pooler per view, GRU, augmented crops). Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, "
          f"onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]. Right-wrist drop during training: {a.rw_drop}.", "", "| Model | Test set, views used | Result |", "|---|---|---|"]
    for (variant, obj, vs), r in results.items():
        md.append(f"| {variant} | {obj} evaluation ({'same object' if obj == 'middle' else 'transfer'}), {vs} | {r} |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / f"attn_head_mv_holeB{a.suffix}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
