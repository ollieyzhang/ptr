#!/usr/bin/env python3
"""Does a success head trained for hole A work for hole B (and the reverse) on the SAME object? No retraining.
For object O and test hole Y: O's frozen SigLIP2 tokens of hole Y's camera -> hole Y's own attention module -> pooled 256-d -> the GRU + output layer of the model of hole X.
X = Y is the normal model (control). Large: hole A = left wrist (blue), hole B = head camera crop 200x133 (red). Middle: hole A = left wrist, hole B = right wrist.
Whole raw episodes 000+001 of the evaluation set, labels of the test hole. Cell: accuracy, FP, FN, onset lag (frames, P >= 0.85) [AUC]; second line: best single threshold (oracle, uses test labels).
Writes ./results/cross_hole.md. Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import numpy as np
import torch
from attn_head import AttnGRU, auc, onset_lags, EVAL, THRESH
from swap_head import pooled

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
V = REPO / "data/vision_color_cue"; RUNS = V / "runs"
# object -> hole -> (token cache, weights, grid, label column)
CFG = {"large": {"A": (V / "siglip2_A", RUNS / "attn_siglip2_A_aug_holeA_train_large.pt", 14, 0), "B": (V / "siglip2_Bd", RUNS / "attn_siglip2_Bd_crop133_holeB_train_large.pt", 28, 1)},
       "middle": {"A": (V / "siglip2_A", RUNS / "attn_siglip2_A_aug_holeA_train_middle.pt", 14, 0), "B": (V / "siglip2_Brw", RUNS / "attn_mv_holeB_right_wrist_only.pt", 14, 1)}}


@torch.no_grad()
def main():
    md = ["Cross-hole transfer on the same object (no retraining): hole Y's tokens -> hole Y's own attention module -> the GRU + output layer of hole X's model. Whole raw episodes 000+001. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: best single threshold (ORACLE, uses test labels).", ""]
    for obj in ("large", "middle"):
        models = {}
        for h, (_, w, g, _) in CFG[obj].items():
            m = AttnGRU(grid=g).cuda().eval(); m.load_state_dict(torch.load(w)); models[h] = m
        root, eps = EVAL[obj]
        md += [f"**{obj} object**", "| Success head from | Test hole A | Test hole B |", "|---|---|---|"]
        for x in ("A", "B"):
            cells = []
            for y in ("A", "B"):
                cache, _, _, col = CFG[obj][y]
                ps, ys, lags, miss = [], [], [], 0
                for ep in eps:
                    t = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).cuda().float()
                    lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1
                    f = pooled(models[y], t); o, _ = models[x].gru(f[None]); p = torch.sigmoid(models[x].out(o[0]).squeeze(-1)).cpu().numpy()
                    ps.append(p); ys.append(lab); l, mm = onset_lags(lab, p >= THRESH); lags += l; miss += mm
                p, lab = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
                lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
                thr = np.linspace(0.01, 0.99, 99); accs = [((p >= tt) == lab).mean() for tt in thr]; b = int(np.argmax(accs))
                cells.append(f"{100 * (pos == lab).mean():.1f}%, {int((pos & ~lab).sum())}, {int((~pos & lab).sum())}, {lag} [AUC {auc(p, lab):.2f}]<br>oracle threshold {thr[b]:.2f}: {100 * accs[b]:.1f}%"
                             + (" (same hole)" if x == y else " (other hole)"))
            md.append(f"| hole {x} model | " + " | ".join(cells) + " |")
        md.append("")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "cross_hole.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
