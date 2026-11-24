#!/usr/bin/env python3
"""Policy vision head, option "resnet_tcn": plain ResNet18 features, NO attention and no learned pooler -> causal TCN over 5 ticks, trained on the hole labels.

Same recipe, data, crops and augmentation as train_tcn_head.py (the attention arm), so the two arms differ only in the input. Per tick and hole, the input is the frozen ResNet18 global-average feature (layer4 on the
cached layer3 tokens of the hole's reward crop, then the mean over the 7x7 / 9x7 positions = 512 numbers; the same call is made live by AttnFtResnetPredictor(policy_pool="resnet_gap")). Two cameras (hole A left
wrist 224x224 crop, hole B right wrist 288x224 crop) = 1024 numbers per tick, stacked over 5 ticks (a window that starts before the clip repeats the first tick).
Model: the policy's flax ``VisionEncoder`` (per-camera LayerNorm + Dense 64 + ReLU, 1x1 conv, causal TemporalBlocks, Dense to 30) + a linear layer to 2 logits (hole A, hole B) used only here.
Training: all training_all_conditions episodes (final fit, no leave-one-episode-out), the token caches with their augmented copies (3 for A, 2 for B) and the random one-patch grid shift, BCE on the hole label of
the frames inside the clean_contact clips, AdamW 1e-3 cosine, 50 epochs (fixed, like the attention head), seed 42. The evaluation episodes 000+001 are only REPORTED (nothing is chosen on them).
Output: results/resnet_tcn_head_<object>.md and data/place_<object>_cam/rl_models/vision_encoder_resnet_w5_<time>/ (vision_encoder.msgpack, config.json).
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
import torchvision

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[6]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(HERE))
from attn_head import EVAL, ROOTS, THRESH, clip_mask  # noqa: E402
from train_export_vision_ft_resnet import shift2d  # noqa: E402
from train_tcn_head import PROJ_DIM, EMBED_DIM, SHIFTS, WINDOW, metrics, windows  # noqa: E402
from train_vision_only import ENC, NAUG, ROI, key  # noqa: E402
from src.ptr.envs.mmt_online_rl_place_middle_cam_env import VisionEncoder  # noqa: E402
from src.ptr.rewards.place.contact_state_tcn import _tcn_config_for_window  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import RESNET_WEIGHTS  # noqa: E402

V = REPO / "data/vision_color_cue"
CAM_DIM = 512


class Net(nn.Module):
    @nn.compact
    def __call__(self, x):
        t = _tcn_config_for_window(WINDOW)
        z = VisionEncoder(n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, embed_dim=EMBED_DIM, num_channels=tuple(t["num_channels"]),
                          kernel_size=t["kernel_size"], dilation_base=t["dilation_base"], name="vision")(x)
        return nn.Dense(2, name="head")(z)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--object", default="middle", choices=["middle", "large"]); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    obj, E = a.object, ENC["resnet18"]
    root = ROOTS[obj]; ev_root, ev_eps = EVAL[obj]
    run = V / f"fused_frozen_attn/resnet18/{obj}"
    cfg = json.loads((run / "config.json").read_text())
    cache, col, grid = {}, {}, {}
    for hole in "AB":
        k = key(obj, hole); col[hole] = ROI[k][2]; cache[hole] = V / E["tag"][k]; grid[hole] = E["grid"][k]
        assert tuple(cfg["holes"][hole]["token_grid"]) == tuple(grid[hole]), (hole, cfg["holes"][hole]["token_grid"], grid[hole])
    r = torchvision.models.resnet18(); r.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu")); layer4 = r.layer4.eval()

    @torch.no_grad()
    def gap(hole, tok_np, shift=(0, 0)):
        """(T, N, 256) layer3 tokens -> (T, 512): layer4 + global average, the live policy feature."""
        x = torch.from_numpy(tok_np).float()
        if shift != (0, 0):
            x = shift2d(x, *grid[hole], *shift)
        gh, gw = grid[hole]
        out = [layer4(x[i:i + 256].transpose(1, 2).reshape(-1, 256, gh, gw)).mean((2, 3)) for i in range(0, len(x), 256)]
        return torch.cat(out).numpy().astype(np.float32)

    eps = sorted(p.stem for p in (cache["A"] / f"train_{obj}").glob("episode_???.npy"))
    t0 = time.time(); data = []
    for ep in eps:
        feats = {}
        for hole in "AB":
            paths = [cache[hole] / f"train_{obj}" / f"{ep}.npy"] + [cache[hole] / f"train_{obj}" / f"{ep}_aug{j}.npy" for j in range(NAUG[hole])]
            feats[hole] = np.stack([np.stack([gap(hole, np.load(p), s) for s in SHIFTS]) for p in paths]).astype(np.float16)    # (copies, shifts, T, 512)
        y = np.stack([np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col[h]] for h in "AB"], 1).astype(np.float32)
        assert feats["A"].shape[2] == feats["B"].shape[2] == len(y), (ep, feats["A"].shape, feats["B"].shape, y.shape)
        data.append((feats, y, clip_mask(root, ep, len(y))))
        print(f"  {ep} done ({time.time() - t0:.0f} s)", flush=True)
    print(f"features of {len(eps)} episodes in {time.time() - t0:.0f} s; frames {sum(len(d[1]) for d in data)}, in clips {sum(int(d[2].sum()) for d in data)}", flush=True)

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

    # ---- report on the evaluation episodes (nothing is chosen on them) ----
    apply = jax.jit(net.apply)
    P = {"A": [], "B": []}; Y = {"A": [], "B": []}
    for ep in ev_eps:
        feat = [gap(hole, np.load(cache[hole] / f"eval_{obj}" / f"{ep}.npy")) for hole in "AB"]
        for hole in "AB":
            Y[hole].append(np.load(ev_root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, col[hole]] >= 1)
        pr = 1 / (1 + np.exp(-np.asarray(apply(params, jnp.asarray(windows(np.concatenate(feat, 1)))))))
        P["A"].append(pr[:, 0]); P["B"].append(pr[:, 1])
    cells, base = [], {}
    for hole in "AB":
        c, base[hole] = metrics(P[hole], Y[hole]); cells.append(c)
    wp = [(x + y) / 2 for x, y in zip(P["A"], P["B"])]; wy = [x & y for x, y in zip(Y["A"], Y["B"])]
    c, base["W"] = metrics(wp, wy); cells.append(c)
    md = [f"{obj} object, ResNet18 global-average feature, evaluation episodes {', '.join(ev_eps)} (whole raw episodes), threshold {THRESH}, seed {a.seed}, {a.epochs} epochs. Cell: accuracy, FP frames, FN frames, onset lag in frames [AUC].",
          f"Always-\"no\" baseline accuracy: hole A {base['A']:.1f}%, hole B {base['B']:.1f}%, whole task {base['W']:.1f}%.", "",
          "| Model | Hole A | Hole B | Whole task |", "|---|---|---|---|", "| 5-tick TCN head (ResNet18 global-average feature, no attention) | " + " | ".join(cells) + " |"]
    (HERE / "results").mkdir(exist_ok=True); (HERE / "results" / f"resnet_tcn_head_{obj}.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    out = REPO / f"data/place_{obj}_cam/rl_models/vision_encoder_resnet_w{WINDOW}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "vision_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray, params["params"]["vision"])))
    (out / "config.json").write_text(json.dumps(dict(window=WINDOW, n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, embed_dim=EMBED_DIM, feature="resnet18 layer4 global average of the reward crops (policy_pool=resnet_gap)",
                                                     reward_run=str(run.relative_to(REPO)), episodes=[str(root / "raw" / f"{e}.npz") for e in eps], epochs=a.epochs, seed=a.seed, results="\n".join(md)), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
