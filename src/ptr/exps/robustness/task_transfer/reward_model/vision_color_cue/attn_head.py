#!/usr/bin/env python3
"""Frozen SigLIP2 patch tokens + learned-attention head + GRU: success of ONE hole, trained on one object and tested on both objects' evaluation episodes.
Input (cached by siglip_cache.py): per frame 196 patch tokens (14x14 x 768) of the hole's camera crop. No language, no detector, no color rules.
Head: LayerNorm -> Linear(768,128) -> K=2 learned queries do softmax attention over the 196 tokens -> concat (K*128) -> GRU(128) -> sigmoid.
Training (hole label per frame, frames inside the clean_contact clips only, whole episodes as sequences, seed 42): token dropout 0.2, random one-patch shift
of the token grid per episode, attention-entropy penalty 0.01, AdamW 1e-3 cosine, 50 epochs.
Testing: whole raw episodes of evaluation_teleop2 (middle) and evaluation_teleop_training2 (large), episodes 000 and 001; accuracy / FP / FN / onset lag at P >= 0.85
and AUC against raw/holes_<ep>.npz. Writes ./results/attn_head_<tag>.md, attention arrays and models under data/vision_color_cue/runs/.
Usage (repo root, car_assembly env): python <this file> --hole A --tag siglip2_A
"""
import argparse
import json
import re
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
ROOTS = {"middle": REPO / "data/place_middle_cam/episodes/training_all_conditions", "large": REPO / "data/place_large_cam/episodes/training_all_conditions"}
EVAL = {"middle": (REPO / "data/place_middle_cam/episodes/evaluation_teleop2", ["episode_000", "episode_001"]),
        "large": (REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", ["episode_000", "episode_001"])}
THRESH = 0.85


class AttnGRU(nn.Module):
    def __init__(s, d_in=768, d=128, K=2, grid=14, p_tok=0.2, blur=0.0):
        super().__init__()
        s.blur = blur
        s.norm, s.proj, s.key = nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.Linear(d, d)
        s.q = nn.Parameter(torch.randn(K, d) * 0.1)
        s.gru, s.out = nn.GRU(K * d, d, batch_first=True), nn.Linear(d, 1)
        s.K, s.d, s.grid, s.p_tok = K, d, grid, p_tok

    def forward(s, x):                        # x (T, N, 768) -> logits (T,), attention (T, K, N)
        h = s.proj(s.norm(x))
        lg = torch.einsum("tnd,kd->tkn", s.key(h), s.q) / s.d ** .5
        if s.training and s.p_tok > 0:
            drop = torch.rand(x.shape[0], 1, x.shape[1], device=x.device) < s.p_tok
            lg = lg.masked_fill(drop, -1e4)
        att = torch.softmax(lg, dim=-1)
        if s.blur > 0:      # spread each attention map over a region of ~ +-2 sigma patches, so a small camera shift still covers the painted area
            r = int(np.ceil(3 * s.blur)); ax = torch.arange(-r, r + 1, device=x.device, dtype=att.dtype)
            k1 = torch.exp(-ax ** 2 / (2 * s.blur ** 2)); k2 = (k1[:, None] * k1[None, :])[None, None]
            m = F.conv2d(att.reshape(-1, 1, s.grid, s.grid), k2 / k2.sum(), padding=r)
            att = (m / m.sum((-1, -2), keepdim=True)).reshape(att.shape)
        pooled = torch.einsum("tkn,tnd->tkd", att, h).reshape(x.shape[0], -1)
        o, _ = s.gru(pooled[None])
        return s.out(o[0]).squeeze(-1), att


def shift_grid(x, dy, dx, g=14):
    t = x.shape[0]
    x = x.view(t, g, g, -1)
    x = torch.roll(x, (dy, dx), (1, 2))
    if dy > 0: x[:, :dy] = 0
    if dy < 0: x[:, dy:] = 0
    if dx > 0: x[:, :, :dx] = 0
    if dx < 0: x[:, :, dx:] = 0
    return x.view(t, g * g, -1)


def clip_mask(root, ep, n):
    ts = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)["timestamp"].reshape(-1)
    idx_of = {int(t): i for i, t in enumerate(ts)}
    m = np.zeros(n, bool)
    for clip in sorted((root / "dataset").glob(f"{ep}_seg*_clean_contact.npz")):
        ri = [idx_of[int(t)] for t in np.load(clip, allow_pickle=True)["timestamp"].reshape(-1)]
        m[min(ri):max(ri) + 1] = True
    return m


def auc(score, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1.0
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def onset_lags(y, pos):
    lag, miss = [], 0
    for i in range(1, len(y)):
        if y[i] and not y[i - 1]:
            w = np.where(pos[i:])[0]
            lag.append(int(w[0])) if len(w) else None
            miss += len(w) == 0
    return lag, miss


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hole", default="A", choices=["A", "B"])
    ap.add_argument("--tag", default="siglip2_A")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--grid", type=int, default=14)
    ap.add_argument("--entropy", type=float, default=0.01)
    ap.add_argument("--aug", type=int, default=0, help="number of image-level augmented token copies per training episode to use (siglip_cache_aug.py)")
    ap.add_argument("--suffix", default="", help="added to the output names")
    ap.add_argument("--objs", nargs="+", default=["middle", "large"], help="objects to train on and test on (e.g. --objs large)")
    ap.add_argument("--blur", type=float, default=0.0, help="Gaussian sigma (in patches) applied to every attention map before pooling; 0 = off")
    a = ap.parse_args()
    out_tag = a.tag + a.suffix
    col = 0 if a.hole == "A" else 1
    cache = REPO / "data/vision_color_cue" / a.tag
    runs = REPO / "data/vision_color_cue/runs"; runs.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    ev = {}
    for obj, (root, eps) in EVAL.items():
        if obj not in a.objs:
            continue
        for ep in eps:
            x = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).to(dev)
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1
            ev[(obj, ep)] = (x, y)
    rows, md_rows = [], []
    objs = [o for o in ("middle", "large") if o in a.objs]
    for train_obj in objs:
        root = ROOTS[train_obj]
        data = []
        for p in sorted((cache / f"train_{train_obj}").glob("episode_???.npy")):
            ep = p.stem
            xs = [p] + [p.with_name(f"{ep}_aug{m}.npy") for m in range(a.aug)]   # paths; tokens are read from disk (page cache) when a step needs them
            y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col].astype(np.float32)
            data.append((xs, torch.from_numpy(y).to(dev), torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)))
        torch.manual_seed(42); rng = np.random.RandomState(42)
        model = AttnGRU(grid=a.grid, blur=a.blur).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(data))
        for epoch in range(a.epochs):
            model.train(); tot = 0.
            for i in rng.permutation(len(data)):
                xs, y, m = data[i]
                x = torch.from_numpy(np.load(xs[int(rng.randint(len(xs)))])).to(dev).float()
                x = shift_grid(x, int(rng.randint(-1, 2)), int(rng.randint(-1, 2)), a.grid)
                lg, att = model(x)
                bce = F.binary_cross_entropy_with_logits(lg[m], y[m])
                ent = -(att * (att + 1e-9).log()).sum(-1).mean()
                loss = bce + a.entropy * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
                tot += bce.item()
            if epoch % 10 == 0 or epoch == a.epochs - 1:
                print(f"train {train_obj} epoch {epoch} bce {tot / len(data):.4f}", flush=True)
        model.eval()
        torch.save(model.state_dict(), runs / f"attn_{out_tag}_hole{a.hole}_train_{train_obj}.pt")
        for (obj, ep), (x, y) in ev.items():
            with torch.no_grad():
                lg, att = model(x.float())
            p = torch.sigmoid(lg).cpu().numpy()
            np.savez_compressed(runs / f"attn_{out_tag}_hole{a.hole}_train_{train_obj}_test_{obj}_{ep}.npz", p=p, att=att.cpu().numpy().astype(np.float16), y=y)
            rows.append(dict(train=train_obj, test=obj, ep=ep, p=p, y=y))
    names = {"middle": "middle (31 eps)", "large": "large (34 eps)"}
    md = [f"Hole {a.hole}: frozen SigLIP2 patch tokens ({a.tag}) + learned-attention head (K=2) + GRU. Trained on one object, tested on whole raw episodes 000+001 of each evaluation set. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85; AUC in brackets.", "",
          "| Train on | " + " | ".join(f"Test on {o}" for o in objs) + " |", "|---|" + "---|" * len(objs)]
    for tr in objs:
        cells = []
        for te in objs:
            sel = [r for r in rows if r["train"] == tr and r["test"] == te]
            p, y = np.concatenate([r["p"] for r in sel]), np.concatenate([r["y"] for r in sel])
            pos = p >= THRESH
            lags, miss = [], 0
            for r in sel:
                l, mm = onset_lags(r["y"], r["p"] >= THRESH); lags += l; miss += mm
            lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
            cells.append(f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]" + (" (same object)" if tr == te else " (transfer)"))
        md.append(f"| {names[tr]} | " + " | ".join(cells) + " |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / f"attn_head_{out_tag}_hole{a.hole}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
