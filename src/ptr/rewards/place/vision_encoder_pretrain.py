#!/usr/bin/env python3
"""Pretrain the place_large_cam POLICY's vision head (envs/mmt_online_rl_place_large_cam_env.py:
VisionEncoder) on the demonstrations, so online RL starts from a head that already reads the
cameras, instead of a random one.

What is trained: the SAME flax module the policy uses (make_vision_encoder(): per-camera
LayerNorm + Dense, then a causal TCN over a window of ticks, then a Dense to the vision latent),
plus a linear head ``latent -> per-hole logits`` that exists only for pretraining. The target is the
per-hole "placed now" label of the demonstrations (the ``holes_<episode>.npz`` sidecar, the same
label the success reward is trained on), one logit per hole (A, B).

Input: the frozen ResNet18 features of the reward model (same crops, same 5 Hz ticks, the cameras in
the reward run's order), stacked over ``--window`` ticks. A window that starts before the clip
repeats the first tick, as the live env does (_vision_window_feature). The features come from the
reward run's feature cache (image_head.load_blocks_augmented, seed 42), including its docking-jitter
replicas of the head and left-wrist boxes; held-out episodes are scored on the un-jittered crop only
(replica 0), which is what the robot sees.

Validation: leave-one-episode-out (LOEO) over the raw episodes -- train on 10, score the held-out 1,
pick the epoch count with the lowest mean held-out loss, then train the final head on all of them.

Output (``<output_dir>/vision_encoder_w<window>_<timestamp>/``): ``vision_encoder.msgpack`` (flax params
of the ``vision`` module only), ``config.json`` (settings + the LOEO result). Point
``PolicyInputConfig.vision_warmstart`` at that directory (config/place_large_cam_config.py) and
warm_start_encoder_params loads it into the agent.

Usage:
    uv run python src/ptr/rewards/place/vision_encoder_pretrain.py
    uv run python src/ptr/rewards/place/vision_encoder_pretrain.py --no-loeo --epochs 20
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.stats import rankdata

from src.ptr.config import place_large_cam_config as place_config
from src.ptr.envs import mmt_online_rl_place_large_cam_env as place_env
from src.ptr.rewards.place.image_features import FrozenImageEncoder
from src.ptr.rewards.place.image_head import (
    episode_group, load_blocks_augmented, read_hole_labels)

DEFAULT_EPISODES = "data/place_large_cam/episodes/training2/raw/episode_*.npz"
DEFAULT_OUTPUT_DIR = "data/place_large_cam/rl_models"
DEFAULT_SEED = 42   # the reward run's seed: same jitter boxes, so its feature cache is reused


class _PretrainNet(nn.Module):
    """VisionEncoder (param key ``vision``, as in the policy) + a linear per-hole head."""
    n_holes: int

    @nn.compact
    def __call__(self, windows):
        latent = place_env.make_vision_encoder()(windows)
        return nn.Dense(self.n_holes, name="head")(latent)


def _window_index(starts: list[int], lengths: list[int], window: int) -> np.ndarray:
    """``(sum(lengths), window)`` row indices: tick t of a sequence uses ticks t-window+1..t, the
    first tick repeated before the sequence start."""
    rows = []
    for s, n in zip(starts, lengths):
        t = np.arange(n)[:, None] + np.arange(-window + 1, 1)[None, :]
        rows.append(s + np.clip(t, 0, None))
    return np.concatenate(rows).astype(np.int32)


def load_data(episodes_glob: str, run_dir: str, seed: int, device: str = "cpu"):
    """-> dict with ``feats (N, cams*512)``, ``labels (N, K)``, ``group (N,)``, ``replica (N,)``,
    ``seq_start/seq_len`` per sequence, hole names, and the reward run's config. ``device``: where the
    ResNet18 runs for the feature extraction (features are cached on disk, so a later call hits the cache)."""
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    rois = {k: tuple(v) for k, v in cfg["rois"].items()}
    encoder = FrozenImageEncoder(cfg["encoder"], tuple(cfg["size"]), device)
    paths = sorted(Path().glob(episodes_glob))
    if not paths:
        raise SystemExit(f"no episodes match {episodes_glob}")
    feats, labels, groups, replicas, starts, lengths = [], [], [], [], [], []
    names = None
    n = 0
    for p in paths:
        y, hole_names = read_hole_labels(p)
        if names is not None and names != hole_names:
            raise SystemExit(f"{p.name}: hole names {hole_names} != {names}")
        names = hole_names
        for r, blocks in enumerate(load_blocks_augmented(
                p, cfg["cameras"], cfg["jitter_cameras"], encoder, rois, cfg["n_aug"],
                tuple(cfg["jitter_px"]), seed)):
            x = np.concatenate(blocks, axis=1).astype(np.float32)
            assert len(x) == len(y), f"{p.name}: {len(x)} feature rows vs {len(y)} labels"
            feats.append(x)
            labels.append(y.astype(np.float32))
            groups += [episode_group(p)] * len(x)
            replicas += [r] * len(x)
            starts.append(n)
            lengths.append(len(x))
            n += len(x)
    return {"feats": np.concatenate(feats), "labels": np.concatenate(labels),
            "group": np.array(groups), "replica": np.array(replicas),
            "seq_start": starts, "seq_len": lengths, "hole_names": names, "cfg": cfg,
            "paths": [str(p) for p in paths]}


def _auc(score: np.ndarray, label: np.ndarray) -> float:
    """Rank-based ROC AUC; NaN if the labels are all one class."""
    pos = label > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)   # average ranks for ties
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def train(data, widx, train_rows, eval_rows, args, epochs, seed):
    """Train on ``train_rows`` (row ids into data). If ``eval_rows`` is given, return per-epoch
    held-out logits ``(epochs, len(eval_rows), K)``. Returns (params, eval_logits_per_epoch)."""
    x = jnp.asarray(data["feats"])
    y = np.asarray(data["labels"])
    K = y.shape[1]
    pos_rate = np.clip(y[train_rows].mean(0), 1e-3, 1 - 1e-3)
    pos_weight = jnp.asarray(np.clip((1 - pos_rate) / pos_rate, 1.0, args.max_pos_weight), jnp.float32)

    net = _PretrainNet(n_holes=K)
    window = widx.shape[1]
    params = net.init(jax.random.PRNGKey(seed), jnp.zeros((1, window, x.shape[1]), jnp.float32))["params"]
    tx = optax.chain(optax.clip_by_global_norm(1.0),
                     optax.adamw(args.lr, weight_decay=args.weight_decay))
    opt = tx.init(params)

    def loss_fn(p, feats, idx, yb):
        logits = net.apply({"params": p}, feats[idx])                # (B, window, F) -> (B, K)
        bce = optax.sigmoid_binary_cross_entropy(logits, yb)
        return jnp.mean(bce * (1.0 + (pos_weight - 1.0) * yb))

    @jax.jit
    def step(p, o, feats, idx, yb):
        loss, g = jax.value_and_grad(loss_fn)(p, feats, idx, yb)
        upd, o = tx.update(g, o, p)
        return optax.apply_updates(p, upd), o, loss

    @jax.jit
    def predict(p, feats, idx):
        return net.apply({"params": p}, feats[idx])

    rng = np.random.RandomState(seed)
    ev_idx = jnp.asarray(widx[eval_rows]) if eval_rows is not None else None
    out = []
    for _ in range(epochs):
        order = rng.permutation(train_rows)
        for b in range(0, len(order) - args.batch + 1, args.batch):
            rows = order[b:b + args.batch]
            params, opt, _ = step(params, opt, x, jnp.asarray(widx[rows]), jnp.asarray(y[rows]))
        if ev_idx is not None:
            out.append(np.asarray(predict(params, x, ev_idx)))
    return params, (np.stack(out) if out else None)


def run_loeo(data, widx, args):
    """-> per-epoch pooled held-out metrics over all leave-one-episode-out folds."""
    groups = sorted(set(data["group"]))
    y = data["labels"]
    base = data["replica"] == 0
    held_logits = {g: None for g in groups}
    for i, g in enumerate(groups):
        t0 = time.time()
        train_rows = np.where(data["group"] != g)[0]
        eval_rows = np.where((data["group"] == g) & base)[0]
        _, logits = train(data, widx, train_rows, eval_rows, args, args.epochs, args.seed + i)
        held_logits[g] = (eval_rows, logits)
        print(f"  fold {i + 1}/{len(groups)} held-out {g}: {len(eval_rows)} ticks, {time.time() - t0:.0f}s")
    K = y.shape[1]
    metrics = []
    for e in range(args.epochs):
        lg = np.concatenate([held_logits[g][1][e] for g in groups])
        yy = np.concatenate([y[held_logits[g][0]] for g in groups])
        bce = float(np.mean(np.maximum(lg, 0) - lg * yy + np.log1p(np.exp(-np.abs(lg)))))
        auc = [_auc(lg[:, k], yy[:, k]) for k in range(K)]
        acc = float(np.mean((lg > 0) == (yy > 0.5)))
        metrics.append({"epoch": e + 1, "heldout_bce": bce, "heldout_auc": auc, "heldout_acc": acc})
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", default=DEFAULT_EPISODES, help="glob of RAW episodes (with holes_*.npz)")
    ap.add_argument("--run-dir", default=(getattr(place_config.FUSION_REWARD_DEFAULT, "policy_vision_run_dir", None) or place_config.FUSION_REWARD_DEFAULT.run_dir),
                    help="vision_ft_gru.py run whose cameras, crop boxes, ResNet and jitter settings (config.json) define the policy's vision features: the legacy run in "
                         "FusionRewardConfig.policy_vision_run_dir when set (the new frozen-attention reward run has no such config), else the reward run")
    ap.add_argument("--window", type=int, default=place_config.POLICY_INPUT_DEFAULT.vision_window)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-pos-weight", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-loeo", action="store_true", help="skip validation; train on all with --epochs")
    ap.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--feature-device", default="cpu", help="device of the ResNet18 feature extraction (cuda if this torch has it)")
    ap.add_argument("--extract-only", action="store_true", help="only extract and cache the features (e.g. on a GPU torch), then exit")
    args = ap.parse_args()

    if args.window != place_config.POLICY_INPUT_DEFAULT.vision_window:
        raise SystemExit(f"--window {args.window} != PolicyInputConfig.vision_window "
                         f"{place_config.POLICY_INPUT_DEFAULT.vision_window}: the policy would not fit it")
    data = load_data(args.episodes, args.run_dir, args.seed, args.feature_device)
    if args.extract_only:
        print(f"features cached for {len(data['paths'])} episodes ({len(data['labels'])} rows incl. jitter replicas)")
        return
    n_cams = len(data["cfg"]["cameras"])
    if data["feats"].shape[1] != place_env.VISION_TICK_DIM:
        raise SystemExit(f"feature size {data['feats'].shape[1]} != policy VISION_TICK_DIM "
                         f"{place_env.VISION_TICK_DIM}")
    widx = _window_index(data["seq_start"], data["seq_len"], args.window)
    y = data["labels"]
    n_ep = len(set(data["group"]))
    print(f"{len(data['paths'])} raw episodes ({n_ep} groups), {len(y)} rows incl. jitter replicas "
          f"({int((data['replica'] == 0).sum())} un-jittered ticks), cameras {data['cfg']['cameras']}, "
          f"window {args.window}, holes {data['hole_names']}, positive rate per hole "
          f"{[round(float(v), 3) for v in y.mean(0)]}")

    result = {}
    epochs = args.epochs
    if not args.no_loeo:
        print(f"LOEO over {n_ep} episodes, up to {args.epochs} epochs each ...")
        metrics = run_loeo(data, widx, args)
        best = min(metrics, key=lambda m: m["heldout_bce"])
        epochs = best["epoch"]
        result = {"loeo_per_epoch": metrics, "chosen_epochs": epochs, "chosen": best}
        for m in metrics[::5] + [metrics[-1]]:
            print(f"  epoch {m['epoch']:2d}: held-out BCE {m['heldout_bce']:.4f}  AUC {np.round(m['heldout_auc'], 3).tolist()}  acc {m['heldout_acc']:.3f}")
        print(f"best epoch by held-out BCE: {epochs}  (AUC {np.round(best['heldout_auc'], 3).tolist()}, acc {best['heldout_acc']:.3f})")

    print(f"training the final head on all episodes for {epochs} epochs ...")
    params, _ = train(data, widx, np.arange(len(y)), None, args, epochs, args.seed)
    out_dir = Path(args.output_dir) / f"vision_encoder_w{args.window}_{time.strftime('%Y%m%d_%H%M%S')}"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "vision_encoder.msgpack").write_bytes(
        flax.serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray, params["vision"])))
    # the full pretraining network (vision module + the linear per-hole head) -- not loaded by the policy, kept so the head can be scored offline
    (out_dir / "pretrain_full.msgpack").write_bytes(flax.serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray, params)))
    pi = place_config.POLICY_INPUT_DEFAULT
    (out_dir / "config.json").write_text(json.dumps({
        "window": args.window, "n_cameras": pi.n_cameras, "camera_feat_dim": pi.camera_feat_dim,
        "camera_proj_dim": pi.camera_proj_dim, "embed_dim": pi.vision_embed_dim,
        "cameras": data["cfg"]["cameras"], "rois": data["cfg"]["rois"], "encoder": data["cfg"]["encoder"],
        "size": data["cfg"]["size"], "reward_run_dir": args.run_dir, "hole_names": data["hole_names"],
        "episodes": data["paths"], "n_aug": data["cfg"]["n_aug"], "seed": args.seed, "epochs": epochs,
        "lr": args.lr, "weight_decay": args.weight_decay, "batch": args.batch, **result}, indent=2))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
