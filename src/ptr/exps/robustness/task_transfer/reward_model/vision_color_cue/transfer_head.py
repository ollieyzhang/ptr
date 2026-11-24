#!/usr/bin/env python3
"""Transfer of the SUCCESS HEAD across objects. Each object keeps its OWN frozen SigLIP2 + attention module (trained on that object by attn_head.py / attn_head_mv.py);
the module only decides which patch tokens to read. Its output here is the attended RAW SigLIP2 vector: sum over tokens of attention x token (768 numbers per query, 2 queries
-> 1536), which lives in the same SigLIP2 space for both objects (the attention module's own 128-d projection is object specific, so it cannot be shared).
Success head (trained): LayerNorm(1536) -> dropout 0.2 -> GRU(1536,128) over the episode -> Linear -> sigmoid. Trained on one object (hole label, clip frames, augmented token copies,
50 epochs, AdamW 1e-3 cosine, seed 42), tested on both objects' evaluation episodes 000+001 (whole raw episodes). Cell: accuracy, FP, FN, onset lag (frames, P >= 0.85) [AUC].
Hole A: left wrist on both objects (attention modules attn_siglip2_A_aug). Hole B: large = head camera crop 200x133 (attn_siglip2_Bd_crop133), middle = right wrist (attn_mv right wrist only).
Writes ./results/transfer_head.md. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from attn_head import AttnGRU, clip_mask, auc, onset_lags, EVAL, ROOTS, THRESH

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
V = REPO / "data/vision_color_cue"
RUNS = V / "runs"
# hole -> object -> (token cache, n augmented copies, attention-module weights, grid, label column)
CFG = {"A": {"middle": (V / "siglip2_A", 3, RUNS / "attn_siglip2_A_aug_holeA_train_middle.pt", 14),
             "large": (V / "siglip2_A", 3, RUNS / "attn_siglip2_A_aug_holeA_train_large.pt", 14)},
       "B": {"middle": (V / "siglip2_Brw", 2, RUNS / "attn_mv_holeB_right_wrist_only.pt", 14),
             "large": (V / "siglip2_Bd", 2, RUNS / "attn_siglip2_Bd_crop133_holeB_train_large.pt", 28)}}
COL = {"A": 0, "B": 1}
dev = "cuda"


class Head(nn.Module):
    def __init__(s, d_in=1536, d=128):
        super().__init__()
        s.norm, s.drop, s.gru, s.out = nn.LayerNorm(d_in), nn.Dropout(0.2), nn.GRU(d_in, d, batch_first=True), nn.Linear(d, 1)

    def forward(s, f):
        o, _ = s.gru(s.drop(s.norm(f))[None])
        return s.out(o[0]).squeeze(-1)


@torch.no_grad()
def attended(att_model, x):
    """x (T,N,768) -> attended raw SigLIP2 vector (T, 2*768) using the object's own attention weights."""
    h = att_model.proj(att_model.norm(x))
    lg = torch.einsum("tnd,kd->tkn", att_model.key(h), att_model.q) / att_model.d ** .5
    att = torch.softmax(lg, -1)
    return torch.einsum("tkn,tnd->tkd", att, x).reshape(x.shape[0], -1)


def load_att(obj, hole):
    cache, aug, w, g = CFG[hole][obj]
    m = AttnGRU(grid=g).to(dev).eval()
    m.load_state_dict(torch.load(w)); return m


def main():
    res = {}
    for hole in ("A", "B"):
        mods = {o: load_att(o, hole) for o in ("middle", "large")}
        # training features per object: list of (copies of attended features, label, clip mask)
        train = {}
        for obj in ("middle", "large"):
            cache, naug, _, _ = CFG[hole][obj]; root = ROOTS[obj]; items = []
            for p in sorted((cache / f"train_{obj}").glob("episode_???.npy")):
                ep = p.stem
                y = torch.from_numpy(np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, COL[hole]].astype(np.float32)).to(dev)
                m = torch.from_numpy(clip_mask(root, ep, len(y))).to(dev)
                feats = [attended(mods[obj], torch.from_numpy(np.load(q)).to(dev).float()) for q in [p] + [p.with_name(f"{ep}_aug{k}.npy") for k in range(naug)]]
                items.append((feats, y, m))
            train[obj] = items
        ev = {}
        for obj, (root, eps) in EVAL.items():
            cache = CFG[hole][obj][0]
            for ep in eps:
                x = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).to(dev).float()
                ev[(obj, ep)] = (attended(mods[obj], x), np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, COL[hole]] >= 1)
        for tr in ("middle", "large"):
            torch.manual_seed(42); rng = np.random.RandomState(42)
            head = Head().to(dev); items = train[tr]
            opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 50 * len(items))
            for epoch in range(50):
                head.train(); tot = 0.
                for i in rng.permutation(len(items)):
                    feats, y, m = items[i]
                    lg = head(feats[int(rng.randint(len(feats)))])
                    loss = F.binary_cross_entropy_with_logits(lg[m], y[m])
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item()
                if epoch % 25 == 0 or epoch == 49:
                    print(f"hole {hole} head trained on {tr}: epoch {epoch} bce {tot / len(items):.4f}", flush=True)
            head.eval()
            for te in ("middle", "large"):
                ps, ys, lags, miss = [], [], [], 0
                for (o, ep), (f, y) in ev.items():
                    if o != te:
                        continue
                    with torch.no_grad():
                        p = torch.sigmoid(head(f)).cpu().numpy()
                    ps.append(p); ys.append(y); l, mm = onset_lags(y, p >= THRESH); lags += l; miss += mm
                p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
                lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
                res[(hole, tr, te)] = f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
    md = ["Transfer of the success head. Each object uses its own frozen SigLIP2 + attention module; the head (GRU on the attended raw SigLIP2 vector) is trained on one object and tested on both. "
          "Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC].", ""]
    for hole, cams in (("A", "left wrist on both objects"), ("B", "large: head camera 200x133 crop; middle: right wrist camera")):
        md += [f"**Hole {hole}** ({cams})", "| Head trained on | Test on middle | Test on large |", "|---|---|---|"]
        for tr in ("middle", "large"):
            md.append(f"| {tr} | " + " | ".join(res[(hole, tr, te)] + (" (same object)" if tr == te else " (transfer)") for te in ("middle", "large")) + " |")
        md.append("")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "transfer_head.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
