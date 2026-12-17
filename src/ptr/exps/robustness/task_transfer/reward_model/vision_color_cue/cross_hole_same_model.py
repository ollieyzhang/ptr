#!/usr/bin/env python3
"""Cross-hole transfer on the SAME object with the SAME encoder, attention module and head (no retraining, no swapping): the model trained for hole X is run as it is on the
frozen SigLIP2 tokens of hole Y's camera crop, scored against hole Y's labels. X = Y is the normal model (control).
Large: hole A = left wrist crop (blue patch), hole B = head camera crop 200x133 (red patch). Middle: hole A = left wrist crop, hole B = right wrist crop.
Whole raw episodes 000+001 of the evaluation set. Cell: accuracy, FP, FN, onset lag (frames, P >= 0.85) [AUC]; second line: best single threshold (oracle, uses test labels).
Also writes the attention of the hole A model on hole B's crop (images/attention_cross_hole_<object>.png, episode 001, before / after the hole B insertion).
Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from attn_head import AttnGRU, auc, onset_lags, EVAL, THRESH
from cross_hole import CFG

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
ROOTS = {"large": REPO / "data/place_large_cam/episodes/evaluation_teleop_training2", "middle": REPO / "data/place_middle_cam/episodes/evaluation_teleop2"}
CROP = {("large", "A"): ("rgb_left_wrist", (272, 134, 464, 326)), ("large", "B"): ("rgb", (1060, 657, 1260, 790)),
        ("middle", "A"): ("rgb_left_wrist", (272, 134, 464, 326)), ("middle", "B"): ("rgb_right_wrist", (420, 220, 640, 512))}


@torch.no_grad()
def main():
    md = ["Cross-hole transfer on the same object, same encoder + attention module + head (the model of hole X run as it is on hole Y's crop; no retraining). Whole raw episodes 000+001. "
          "Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) at P >= 0.85 [AUC]; second line: best single threshold (ORACLE, uses test labels).", ""]
    for obj in ("large", "middle"):
        models = {}
        for h, (_, w, g, _) in CFG[obj].items():
            m = AttnGRU(grid=g).cuda().eval(); m.load_state_dict(torch.load(w)); models[h] = m
        root, eps = EVAL[obj]
        md += [f"**{obj} object**", "| Model trained for | Test on hole A crop | Test on hole B crop |", "|---|---|---|"]
        keep = {}
        for x in ("A", "B"):
            cells = []
            for y in ("A", "B"):
                cache, _, _, col = CFG[obj][y]
                ps, ys, lags, miss = [], [], [], 0
                for ep in eps:
                    t = torch.from_numpy(np.load(cache / f"eval_{obj}" / f"{ep}.npy")).cuda().float()
                    lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1
                    lg, att = models[x](t); p = torch.sigmoid(lg).cpu().numpy()
                    ps.append(p); ys.append(lab); l, mm = onset_lags(lab, p >= THRESH); lags += l; miss += mm
                    if x == "A" and y == "B" and ep == "episode_001":
                        keep = dict(p=p, att=att.cpu().numpy(), y=lab)
                p, lab = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH
                lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
                thr = np.linspace(0.01, 0.99, 99); accs = [((p >= tt) == lab).mean() for tt in thr]; b = int(np.argmax(accs))
                cells.append(f"{100 * (pos == lab).mean():.1f}%, {int((pos & ~lab).sum())}, {int((~pos & lab).sum())}, {lag} [AUC {auc(p, lab):.2f}]<br>oracle threshold {thr[b]:.2f}: {100 * accs[b]:.1f}%"
                             + (" (same hole)" if x == y else " (other hole)"))
            md.append(f"| hole {x} model | " + " | ".join(cells) + " |")
        md.append("")
        p, att, y = keep["p"], keep["att"], keep["y"]; t0 = int(np.where(np.diff(y.astype(int)) == 1)[0][0]) + 1
        cam, (x0, y0, x1, y1) = CROP[(obj, "B")]; fr = np.load(ROOTS[obj] / "raw" / "episode_001.npz", allow_pickle=True)[cam]
        g = 28 if obj == "large" else 14
        fig, ax = plt.subplots(2, 2, figsize=(9, 8))
        for c, (t, name) in enumerate([(t0 - 10, "NOT inserted"), (t0 + 10, "inserted")]):
            crop = fr[t][y0:y1, x0:x1]; m = cv2.resize(att[t].mean(0).reshape(g, g), crop.shape[1::-1], interpolation=cv2.INTER_CUBIC)
            ax[0, c].imshow(crop); ax[0, c].axis("off"); ax[0, c].set_title(f"{obj} hole B crop, frame {t}: {name} (label {int(y[t])})\nHOLE A model: P = {p[t]:.2f}", fontsize=9)
            ax[1, c].imshow(crop); ax[1, c].imshow(m, cmap="jet", alpha=.5); ax[1, c].axis("off"); ax[1, c].set_title(f"hole A model's attention on this crop (peak {att[t].mean(0).max():.2f})", fontsize=9)
        fig.tight_layout(); fig.savefig(REPO / "images" / f"attention_cross_hole_{obj}.png", dpi=70); plt.close(fig)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "cross_hole_same_model.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
