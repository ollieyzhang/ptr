#!/usr/bin/env python3
"""Score the policy's TCN heads on the evaluation episodes, as for the reward models: whole raw episodes 000+001 of each object's evaluation set, window 5 for both heads, P >= 0.85;
accuracy, FP frames, FN frames, onset lag in frames (5 Hz) [AUC].
  F/T TCN      (rewards/place/contact_state_tcn.py, PyTorch): twist + RAW wrench window -> ONE success logit = both holes filled ("whole task" only).
  vision TCN   (rewards/place/vision_encoder_pretrain.py, JAX): frozen ResNet18 global features of the 3 cameras (the legacy reward run's crops) over 5 ticks -> one logit per hole
               (hole A, hole B); whole task = both holes filled vs the mean of the two outputs >= 0.85.
Both are trained on the object's whole pooled demos (training_all_conditions). Run in the project env:
    PYTHONPATH=. uv run --no-sync python <this file>
Reads the newest runs in data/<object>/rl_models (F/T: contact_state_tcn_*, vision: vision_encoder_w5_* with pretrain_full.msgpack). Writes ./results/tcn_heads.md.
"""
import json
import sys
from pathlib import Path
import numpy as np
import torch
import flax.serialization
import jax.numpy as jnp
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from src.ptr.rewards.place.classifier_common import FeatureScaler, load_twist_wrench_episode
from src.ptr.rewards.place import contact_state_tcn as cst
from src.ptr.rewards.place import vision_encoder_pretrain as vep
from attn_head import auc, onset_lags, EVAL, THRESH

W = 5
LEGACY = {"large": "data/place_large_cam/runs_training2/vision_ft_gru_w1_20261024_201413", "middle": "data/place_middle_cam/runs/vision_ft_gru_w1_20261022_190738"}


def metrics(ps, ys):
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
    for pp, yy in zip(ps, ys):
        l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]"


def newest(folder: Path, pattern: str, need: str) -> Path:
    runs = sorted(p for p in folder.glob(pattern) if (p / need).exists())
    if not runs:
        raise SystemExit(f"no run with {need} in {folder}/{pattern}")
    return runs[-1]


def windows_of(x: np.ndarray, w: int = W) -> np.ndarray:
    pad = np.concatenate([np.repeat(x[:1], w - 1, axis=0), x], axis=0)       # left-pad by repeating the first tick, as the live env does
    return np.stack([pad[t:t + w] for t in range(len(x))])


def main():
    rows = []
    for obj in ("large", "middle"):
        root, eps = EVAL[obj]
        run_ft = newest(REPO / f"data/place_{obj}_cam/rl_models", "contact_state_tcn_*", "model_final.pt")
        ck = torch.load(run_ft / "model_final.pt", map_location="cpu", weights_only=False)
        ft = cst._build_model(ck["input_dim"], window=W); ft.load_state_dict(ck["model_state_dict"]); ft.eval(); scaler = FeatureScaler.load(run_ft / "scaler.pkl")
        run_v = newest(REPO / f"data/place_{obj}_cam/rl_models", "vision_encoder_w5_*", "pretrain_full.msgpack")
        params = flax.serialization.msgpack_restore((run_v / "pretrain_full.msgpack").read_bytes()); net = vep._PretrainNet(n_holes=2)
        cfg = json.loads((REPO / LEGACY[obj] / "config.json").read_text()); rois = {k: tuple(v) for k, v in cfg["rois"].items()}
        encoder = vep.FrozenImageEncoder(cfg["encoder"], tuple(cfg["size"]), "cpu")
        P_ft, P_vis, Y = [], {"A": [], "B": []}, {"A": [], "B": [], "both": []}
        for ep in eps:
            raw = root / "raw" / f"{ep}.npz"
            lab = np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"] >= 1
            feats = load_twist_wrench_episode(raw, twist_source=cst.TWIST_SOURCE)["features"]            # raw wrench, as trained
            with torch.no_grad():
                P_ft.append(torch.sigmoid(ft(torch.from_numpy(windows_of(scaler.transform(feats).astype(np.float32))))).numpy())
            blocks = next(iter(vep.load_blocks_augmented(raw, cfg["cameras"], cfg["jitter_cameras"], encoder, rois, cfg["n_aug"], tuple(cfg["jitter_px"]), 42)))   # replica 0: un-jittered crops
            x = np.concatenate(blocks, axis=1).astype(np.float32)
            logits = np.asarray(net.apply({"params": params}, jnp.asarray(windows_of(x))))
            p = 1 / (1 + np.exp(-logits))
            for j, h in enumerate("AB"):
                P_vis[h].append(p[:, j]); Y[h].append(lab[:, j])
            Y["both"].append(lab.all(1))
        whole_vis = [(a + b) / 2 for a, b in zip(P_vis["A"], P_vis["B"])]
        n = sum(len(y) for y in Y["both"])
        rows.append((obj, "F/T TCN (F/T-only success predictor)", n, "-", "-", metrics(P_ft, Y["both"]), run_ft.name))
        rows.append((obj, "vision TCN (vision-only success predictor)", n, metrics(P_vis["A"], Y["A"]), metrics(P_vis["B"], Y["B"]), metrics(whole_vis, Y["both"]), run_v.name))
        print(obj, "done", flush=True)
    md = ["Policy TCN heads (window 5) on the evaluation episodes 000+001, whole raw episodes, P >= 0.85. Cell: accuracy, FP frames, FN frames, onset lag in frames (never = no onset, * = some onsets missed) [AUC]. "
          "Trained on the object's whole pooled demos. The F/T TCN has one output (both holes filled); the vision TCN has one output per hole, whole task = both filled vs the mean of the two outputs.", "",
          "| Object | Head | Frames | Hole A | Hole B | Whole task | Run |", "|---|---|---|---|---|---|---|"]
    md += [f"| place_{o}_cam | {h} | {n} | {a} | {b} | {w} | `{r}` |" for o, h, n, a, b, w, r in rows]
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / "tcn_heads.md").write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
