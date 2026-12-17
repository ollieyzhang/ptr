#!/usr/bin/env python3
"""Policy vision head, option 2: FROZEN reward attention (JAX) -> causal TCN over 5 ticks, trained on the hole labels, and compared with the StatefulGRU of the reward model.

Input per tick: the attended vector of each hole's camera (frozen ResNet18 layer3 tokens -> frozen AttentionPool in JAX, weights = the pool.* of the object's fused reward run, holeA.pt / holeB.pt;
2 queries x 128 = 256 numbers per camera, no position information). Two cameras = 512 numbers per tick, stacked over a window of 5 ticks (a window that starts before the clip repeats the first tick,
as the live env does).
Model: the policy's own flax ``VisionEncoder`` (per-camera LayerNorm + Dense 64 + ReLU, 1x1 conv, causal TemporalBlocks, Dense to 30) + a linear layer to 2 logits (hole A, hole B) that only exists for
this training. Only the "vision" parameters are saved (they are what PolicyInputConfig.vision_warmstart loads).
Training: the recipe of the GRU (train_vision_only.py): same token caches with their augmented copies (3 for hole A, 2 for hole B) and the random one-patch grid shift, BCE on the hole label of the frames inside
the clean_contact clips, AdamW 1e-3 cosine, 50 epochs, seed 42; one episode per step. The attention is frozen, so no entropy penalty. The attended vectors of every (copy, shift) are computed once.
Comparison: on the object's evaluation episodes 000+001 (whole raw episodes), accuracy / FP / FN / onset lag at P >= 0.85 [AUC] per hole and for the whole task, next to the always-"no" baseline and the
vision-only StatefulGRU (data/vision_color_cue/vision_only/resnet18/<object>/hole{A,B}.pt, same attention, same data). The epoch count is fixed in advance (no choice on the evaluation episodes).
Output: results/tcn_head_<object>.md and data/place_<object>_cam/rl_models/vision_encoder_attn_w5_<time>/ (vision_encoder.msgpack, config.json).
Usage (repo root): uv run python <this file> --object middle [--epochs 50] [--seed 42]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import flax.linen as nn
import flax.serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from attn_head import EVAL, ROOTS, THRESH, auc, clip_mask, onset_lags  # noqa: E402
from train_export_vision_ft_resnet import shift2d  # noqa: E402
from train_vision_only import ENC, NAUG, ROI, key  # noqa: E402
from src.ptr.envs.mmt_online_rl_place_middle_cam_env import VisionEncoder  # noqa: E402
from src.ptr.rewards.place.contact_state_tcn import _tcn_config_for_window  # noqa: E402
from src.ptr.rewards.place.jax_attention_pool import load_pool  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_gru import VisionFtModel  # noqa: E402

V = REPO / "data/vision_color_cue"
WINDOW, CAM_DIM, PROJ_DIM, EMBED_DIM = 5, 256, 64, 30
SHIFTS = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


class Net(nn.Module):
    @nn.compact
    def __call__(self, x):
        t = _tcn_config_for_window(WINDOW)
        z = VisionEncoder(n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, embed_dim=EMBED_DIM, num_channels=tuple(t["num_channels"]),
                          kernel_size=t["kernel_size"], dilation_base=t["dilation_base"], name="vision")(x)
        return nn.Dense(2, name="head")(z)


def windows(feat, w=WINDOW):
    """(T, F) -> (T, w, F): tick t sees ticks t-w+1..t, the first tick repeated before the clip start."""
    idx = np.clip(np.arange(len(feat))[:, None] + np.arange(-w + 1, 1)[None], 0, None)
    return feat[idx]


def metrics(ps, ys):
    p, y = np.concatenate(ps), np.concatenate(ys); pos = p >= THRESH; lags, miss = [], 0
    for pp, yy in zip(ps, ys):
        l, mm = onset_lags(yy, pp >= THRESH); lags += l; miss += mm
    lag = "never" if not lags else f"{np.mean(lags):.1f}" + ("*" if miss else "")
    return f"{100 * (pos == y).mean():.1f}%, {int((pos & ~y).sum())}, {int((~pos & y).sum())}, {lag} [AUC {auc(p, y):.2f}]", 100 * (1 - y.mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="middle", choices=["middle", "large"]); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    obj, E = a.object, ENC["resnet18"]
    root = ROOTS[obj]; ev_root, ev_eps = EVAL[obj]
    run = V / f"fused_frozen_attn/resnet18/{obj}"
    cfg = json.loads((run / "config.json").read_text())
    pool, cache, col, grid, gru = {}, {}, {}, {}, {}
    for hole in "AB":
        k = key(obj, hole); col[hole] = ROI[k][2]; cache[hole] = V / E["tag"][k]; grid[hole] = E["grid"][k]
        mod, params, sd = load_pool(run / cfg["holes"][hole]["weights"])
        pool[hole] = jax.jit(lambda x, m=mod, p=params: m.apply(p, x)[0])
        vo = torch.load(V / f"vision_only/resnet18/{obj}/hole{hole}.pt", map_location="cpu")        # the GRU to compare with: same attention?
        same = max(float((sd[f"pool.{n}"] - vo[f"pool.{n}"]).abs().max()) for n in ("q", "norm.weight", "proj.weight", "key.weight"))
        print(f"hole {hole}: fused pool vs vision-only pool max |diff| {same:.1e}")
        g = VisionFtModel(d_in=CAM_DIM, use_ft=False); g.load_state_dict(vo); gru[hole] = g.eval()

    def pooled(hole, tok_np, shift=(0, 0)):
        x = torch.from_numpy(tok_np).float()
        if shift != (0, 0):
            x = shift2d(x, *grid[hole], *shift)
        x = x.numpy()
        return np.concatenate([np.asarray(pool[hole](jnp.asarray(x[i:i + 64]))) for i in range(0, len(x), 64)]).astype(np.float32)

    # ---- training data: pooled vectors of every (copy, shift), labels, clip mask ----
    eps = sorted(p.stem for p in (cache["A"] / f"train_{obj}").glob("episode_???.npy"))
    t0 = time.time(); data = []
    for ep in eps:
        feats = {}
        for hole in "AB":
            paths = [cache[hole] / f"train_{obj}" / f"{ep}.npy"] + [cache[hole] / f"train_{obj}" / f"{ep}_aug{j}.npy" for j in range(NAUG[hole])]
            feats[hole] = np.stack([np.stack([pooled(hole, np.load(p), s) for s in SHIFTS]) for p in paths]).astype(np.float16)   # (copies, shifts, T, 256)
        y = np.stack([np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col[h]] for h in "AB"], 1).astype(np.float32)
        assert feats["A"].shape[2] == feats["B"].shape[2] == len(y), (ep, feats["A"].shape, feats["B"].shape, y.shape)
        data.append((feats, y, clip_mask(root, ep, len(y))))
    print(f"pooled {len(eps)} episodes in {time.time() - t0:.0f} s; frames {sum(len(d[1]) for d in data)}, in clips {sum(int(d[2].sum()) for d in data)}", flush=True)

    # ---- model ----
    net = Net()
    rng = np.random.RandomState(a.seed)
    params = net.init(jax.random.PRNGKey(a.seed), jnp.zeros((2, WINDOW, 2 * CAM_DIM)))
    steps = a.epochs * len(data)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1e-3, steps), weight_decay=1e-2))
    state = opt.init(params)

    @jax.jit
    def step(params, state, x, y, m):
        def loss_fn(p):
            bce = optax.sigmoid_binary_cross_entropy(net.apply(p, x), y)
            return (bce * m[:, None]).sum() / (m.sum() * 2 + 1e-9)
        loss, g = jax.value_and_grad(loss_fn)(params)
        up, state = opt.update(g, state, params)
        return optax.apply_updates(params, up), state, loss

    for epoch in range(a.epochs):
        tot = 0.
        for i in rng.permutation(len(data)):
            feats, y, m = data[i]
            parts = []
            for hole in "AB":
                f = feats[hole]; c, s = int(rng.randint(f.shape[0])), int(rng.randint(len(SHIFTS)))
                parts.append(f[c, s].astype(np.float32))
            x = windows(np.concatenate(parts, 1))
            params, state, loss = step(params, state, jnp.asarray(x), jnp.asarray(y), jnp.asarray(m.astype(np.float32)))
            tot += float(loss)
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"epoch {epoch} train loss {tot / len(data):.4f}", flush=True)

    # ---- evaluation: TCN vs StatefulGRU (vision-only), same eval tokens ----
    apply = jax.jit(net.apply)
    P = {"tcn": {"A": [], "B": []}, "gru": {"A": [], "B": []}}; Y = {"A": [], "B": []}
    for ep in ev_eps:
        feat = []
        for hole in "AB":
            tok = np.load(cache[hole] / f"eval_{obj}" / f"{ep}.npy")
            feat.append(pooled(hole, tok))
            with torch.no_grad():
                lg, _ = gru[hole](None, torch.from_numpy(tok).float())
            P["gru"][hole].append(torch.sigmoid(lg).numpy())
            Y[hole].append(np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col[hole]] >= 1)
        pr = 1 / (1 + np.exp(-np.asarray(apply(params, jnp.asarray(windows(np.concatenate(feat, 1)))))))
        P["tcn"]["A"].append(pr[:, 0]); P["tcn"]["B"].append(pr[:, 1])
    rows, base = [], {}
    for name in ("tcn", "gru"):
        cells = []
        for hole in "AB":
            c, b = metrics(P[name][hole], Y[hole]); cells.append(c); base[hole] = b
        wp = [(x + y) / 2 for x, y in zip(P[name]["A"], P[name]["B"])]; wy = [x & y for x, y in zip(Y["A"], Y["B"])]
        c, base["W"] = metrics(wp, wy); cells.append(c)
        rows.append(f"| {'5-tick TCN head (frozen attention)' if name == 'tcn' else 'StatefulGRU, vision-only (reward model)'} | " + " | ".join(cells) + " |")
    md = [f"{obj} object, ResNet18, evaluation episodes {', '.join(ev_eps)} (whole raw episodes), threshold {THRESH}, seed {a.seed}, {a.epochs} epochs. Cell: accuracy, FP frames, FN frames, onset lag in frames [AUC].",
          f"Always-\"no\" baseline accuracy: hole A {base['A']:.1f}%, hole B {base['B']:.1f}%, whole task {base['W']:.1f}%.", "",
          "| Model | Hole A | Hole B | Whole task |", "|---|---|---|---|", *rows]
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / f"tcn_head_{obj}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    out = REPO / f"data/place_{obj}_cam/rl_models/vision_encoder_attn_w{WINDOW}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vision_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray, params["params"]["vision"])))   # the vision subtree itself, like vision_encoder_pretrain.py
    (out / "config.json").write_text(json.dumps(dict(window=WINDOW, n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, embed_dim=EMBED_DIM, attention_run=str(run.relative_to(REPO)),
                                                     episodes=[str(root / "raw" / f"{e}.npz") for e in eps], epochs=a.epochs, seed=a.seed, results="\n".join(md)), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
