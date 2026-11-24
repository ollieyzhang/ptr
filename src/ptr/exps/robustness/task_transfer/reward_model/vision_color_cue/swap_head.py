#!/usr/bin/env python3
"""Transfer of the success head with each object's OWN attention module, no retraining and no change of features.
For every trained model X (attention module A_X = LayerNorm, proj 768->128, key, 2 queries; success head H_X = GRU(256,128) + Linear): test object Y with
  Y's frozen SigLIP2 tokens -> A_Y (Y's own attention, its own 128-d projection) -> pooled 256-d vector -> H_X (X's GRU and output layer) -> sigmoid.
Y = X is the normal model (control). Hole A: left wrist on both objects (attn_siglip2_A_aug). Hole B: large = head camera crop 200x133 (attn_siglip2_Bd_crop133),
middle = right wrist camera (attn_mv right wrist only). Whole raw episodes 000+001 of the evaluation sets. Cell: accuracy, FP, FN, onset lag (frames, P >= 0.85) [AUC].
Writes ./results/swap_head.md. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import numpy as np
import torch
from attn_head import AttnGRU, auc, onset_lags, EVAL, THRESH

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
V = REPO / "data/vision_color_cue"; RUNS = V / "runs"
CFG = {"A": {"middle": (V / "siglip2_A", RUNS / "attn_siglip2_A_aug_holeA_train_middle.pt", 14), "large": (V / "siglip2_A", RUNS / "attn_siglip2_A_aug_holeA_train_large.pt", 14)},
       "B": {"middle": (V / "siglip2_Brw", RUNS / "attn_mv_holeB_right_wrist_only.pt", 14), "large": (V / "siglip2_Bd", RUNS / "attn_siglip2_Bd_crop133_holeB_train_large.pt", 28)}}
COL = {"A": 0, "B": 1}


def pooled(m, x):
    h = m.proj(m.norm(x))
    att = torch.softmax(torch.einsum("tnd,kd->tkn", m.key(h), m.q) / m.d ** .5, -1)
    return torch.einsum("tkn,tnd->tkd", att, h).reshape(x.shape[0], -1)


@torch.no_grad()
def main():
    res = {}
    for hole in ("A", "B"):
        models = {}
        for o, (_, w, g) in CFG[hole].items():
            m = AttnGRU(grid=g).cuda().eval(); m.load_state_dict(torch.load(w)); models[o] = m
        for te in ("middle", "large"):
            cache = CFG[hole][te][0]; root, eps = EVAL[te]
            data = [(torch.from_numpy(np.load(cache / f"eval_{te}" / f"{ep}.npy")).cuda().float(),
                     np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, COL[hole]] >= 1) for ep in eps]
            for head_of in ("middle", "large"):
                ps, ys, lags, miss = [], [], [], 0
                for x, y in data:
                    f = pooled(models[te], x)                     # the test object's own attention module
                    o, _ = models[head_of].gru(f[None]); p = torch.sigmoid(models[head_of].out(o[0]).squeeze(-1)).cpu().numpy()
                    ps.append(p); ys.append(y); l, mm = onset_lags(y, p >= THRESH); lags += l; miss += mm
                p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
                lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
                thr = np.linspace(0.01, 0.99, 99); accs = [((p >= t) == y).mean() for t in thr]; b = int(np.argmax(accs))
                res[(hole, head_of, te)] = (f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"
                                            f"<br>oracle threshold {thr[b]:.2f}: {100 * accs[b]:.1f}%")
    md = ["Success-head transfer with each object's OWN attention module (no retraining): test object's tokens -> its own attention module -> the other object's GRU + output layer. "
          "Whole raw episodes 000+001. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: the best accuracy any single threshold would give on that test set (an ORACLE that uses the test labels, shown only to size the gap).", ""]
    for hole, cams in (("A", "left wrist on both objects"), ("B", "large: head camera 200x133 crop; middle: right wrist camera")):
        md += [f"**Hole {hole}** ({cams})", "| Success head (GRU + output) from | Test on middle (middle's own attention) | Test on large (large's own attention) |", "|---|---|---|"]
        for h in ("middle", "large"):
            md.append(f"| {h} model | " + " | ".join(res[(hole, h, te)] + (" (same object)" if h == te else " (transfer)") for te in ("middle", "large")) + " |")
        md.append("")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "swap_head.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
