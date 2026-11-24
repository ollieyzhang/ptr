#!/usr/bin/env python3
"""Do the frozen SigLIP2 patch tokens carry their grid position? Ridge regression from a token (768) to its (row, col) on the cached tokens
(fit on train-middle episodes, tested on eval-large episodes: a different object). R^2 near 1 = the position is easy to read from the content of a token.
Usage (repo root, car_assembly env): python <this file> [--tag siglip2_A]
"""
import argparse
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[7]


def load(d, n=6, stride=7):
    xs = [np.load(p, mmap_mode="r")[::stride].astype(np.float32) for p in sorted(d.glob("episode_???.npy"))[:n]]
    return np.concatenate(xs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="siglip2_A"); a = ap.parse_args()
    c = REPO / "data/vision_color_cue" / a.tag
    tr, te = load(c / "train_middle", 12), load(c / "eval_large", 2, 3)
    g = 14
    rr, cc = np.divmod(np.arange(g * g), g)
    Y = np.stack([rr, cc], 1).astype(np.float32) / (g - 1)
    def flat(x): return x.reshape(-1, x.shape[-1]), np.tile(Y, (x.shape[0], 1))
    Xtr, Ytr = flat(tr); Xte, Yte = flat(te)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    W = np.linalg.solve(Xtr.T @ Xtr + 100 * np.eye(Xtr.shape[1]), Xtr.T @ (Ytr - Ytr.mean(0)))
    pred = Xte @ W + Ytr.mean(0)
    r2 = 1 - ((pred - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    print(f"R^2 of predicting patch row / col from one token (fit on middle, tested on large): {r2[0]:.3f} / {r2[1]:.3f}")


if __name__ == "__main__":
    main()
