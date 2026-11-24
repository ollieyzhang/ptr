#!/usr/bin/env python3
"""Do the features carry the approach geometry (how far the TCP still has to move to the insertion pose)?
For each object and hole: frames in the 60 steps before the label of the hole first turns 1 (the approach). Target = TCP position at the insertion onset minus the TCP position now
(chassis_T_tcp[:, :3], 3-D, converted to mm assuming metres; a proxy for the remaining displacement to the hole). Ridge regression (alpha chosen by 5-fold CV over training episodes)
from per-frame features, fit on the training episodes (plain token caches), tested on the evaluation episodes 000+001 of the same object. Features (all from frozen SigLIP2 + the
object's trained attention model of that hole):
  mean   mean of all patch tokens (768; no attention)          raw   attended raw SigLIP2 vector (2 x 768)
  proj   attention output / pooled 128-d projections (2 x 128)  hid   GRU hidden state (128)      prob  success probability (1)
Reports R^2 (vs predicting the training-set mean displacement) and the mean absolute error of the displacement NORM in mm (baseline = train-mean prediction).
Usage (repo root, car_assembly env): python <this file>
"""
from pathlib import Path
import numpy as np
import torch
from attn_head import AttnGRU, ROOTS, EVAL
from cross_hole import CFG

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
V = REPO / "data/vision_color_cue"
FEATS = ["mean", "raw", "proj", "hid", "prob"]
WIN = 60


@torch.no_grad()
def feats(m, x):
    h = m.proj(m.norm(x))
    att = torch.softmax(torch.einsum("tnd,kd->tkn", m.key(h), m.q) / m.d ** .5, -1)
    pooled = torch.einsum("tkn,tnd->tkd", att, h).reshape(x.shape[0], -1)
    o, _ = m.gru(pooled[None]); hid = o[0]
    return {"mean": x.mean(1), "raw": torch.einsum("tkn,tnd->tkd", att, x).reshape(x.shape[0], -1), "proj": pooled, "hid": hid, "prob": torch.sigmoid(m.out(hid))}


def episode_data(obj, hole, split, ep, model, cache, col, root):
    x = torch.from_numpy(np.load(cache / (f"train_{obj}" if split == "train" else f"eval_{obj}") / f"{ep}.npy")).cuda().float()
    y = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col] >= 1
    d = np.diff(y.astype(int)); on = np.where(d == 1)[0]
    if not len(on):
        return None
    t0 = int(on[0]) + 1
    pos = np.load(root / "raw" / f"{ep}.npz", allow_pickle=True)["chassis_T_tcp"][:, :3].astype(np.float64)
    ts = np.arange(max(0, t0 - WIN), t0)
    f = {k: v.cpu().numpy()[ts] for k, v in feats(model, x).items()}
    return f, (pos[t0] - pos[ts]) * 1e3


def ridge_fit(X, Y, alpha):
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)


def main():
    rows = {}
    for obj in ("large", "middle"):
        for hole in ("A", "B"):
            cache, w, g, col = CFG[obj][hole]
            m = AttnGRU(grid=g).cuda().eval(); m.load_state_dict(torch.load(w))
            tr, te = [], []
            for p in sorted((cache / f"train_{obj}").glob("episode_???.npy")):
                d = episode_data(obj, hole, "train", p.stem, m, cache, col, ROOTS[obj])
                if d: tr.append(d)
            root, eps = EVAL[obj]
            for ep in eps:
                d = episode_data(obj, hole, "eval", ep, m, cache, col, root)
                if d: te.append(d)
            Ytr, Yte = np.concatenate([d[1] for d in tr]), np.concatenate([d[1] for d in te])
            mu = Ytr.mean(0); base_mae = np.linalg.norm(Yte - mu, axis=1).mean()
            res = {}
            for k in FEATS:
                Xs = [d[0][k] for d in tr]; Xtr = np.concatenate(Xs); Xte = np.concatenate([d[0][k] for d in te])
                m0, s0 = Xtr.mean(0), Xtr.std(0) + 1e-6
                def prep(X): return (X - m0) / s0
                best = None
                for a in (10, 100, 1e3, 1e4):      # 5-fold CV over training episodes
                    err = 0.
                    for f in range(5):
                        hold = [i for i in range(len(tr)) if i % 5 == f]; fit = [i for i in range(len(tr)) if i % 5 != f]
                        Xf, Yf = prep(np.concatenate([Xs[i] for i in fit])), np.concatenate([tr[i][1] for i in fit])
                        W = ridge_fit(Xf, Yf - Yf.mean(0), a)
                        Xh, Yh = prep(np.concatenate([Xs[i] for i in hold])), np.concatenate([tr[i][1] for i in hold])
                        err += ((Xh @ W + Yf.mean(0) - Yh) ** 2).sum()
                    if best is None or err < best[0]:
                        best = (err, a)
                W = ridge_fit(prep(Xtr), Ytr - mu, best[1]); pred = prep(Xte) @ W + mu
                r2 = 1 - ((pred - Yte) ** 2).sum() / ((Yte - mu) ** 2).sum()
                res[k] = (r2, np.linalg.norm(pred - Yte, axis=1).mean())
            rows[(obj, hole)] = (res, base_mae, len(Yte), len(tr), len(te))
            print(f"done {obj} hole {hole}: train episodes {len(tr)}, test episodes {len(te)}, test frames {len(Yte)}", flush=True)
    md = ["Approach-geometry probe: ridge regression from per-frame features to the remaining TCP displacement (mm, 3-D) over the 60 steps before the insertion onset; fit on training episodes, tested on the "
          "evaluation episodes. Cell: R^2 (1.0 perfect, 0 = no better than the training-mean prediction) / MAE of the displacement norm in mm. Last row: MAE of predicting the training mean.", "",
          "| Features | " + " | ".join(f"{o} hole {h}" for o, h in rows) + " |", "|---|" + "---|" * len(rows)]
    names = {"mean": "mean of all tokens (no attention)", "raw": "attended raw SigLIP2 vector", "proj": "attention output (128-d projections)", "hid": "GRU hidden state", "prob": "success probability only"}
    for k in FEATS:
        md.append(f"| {names[k]} | " + " | ".join(f"{rows[r][0][k][0]:.2f} / {rows[r][0][k][1]:.0f}" for r in rows) + " |")
    md.append("| baseline (predict train mean) | " + " | ".join(f"0 / {rows[r][1]:.0f}" for r in rows) + " |")
    md.append("| test frames (episodes) | " + " | ".join(f"{rows[r][2]} ({rows[r][4]})" for r in rows) + " |")
    out = HERE / "results"; out.mkdir(exist_ok=True)
    (out / "probe_approach.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
