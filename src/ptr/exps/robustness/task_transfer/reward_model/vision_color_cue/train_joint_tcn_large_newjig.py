#!/usr/bin/env python3
"""JOINT F/T + vision 5-tick TCN encoder for the place_large_cam policy (frozen there), the large counterpart of train_tcn_heads_newjig.py (joint model only; same JointEncoder class, same recipe).
Data = the SAME as the large Vision + F/T success classifier (train_large_newjig_vision_ft_resnet.py): old-jig training_all_conditions (34 episodes, augmented ResNet18 layer3 token caches) + the new-jig
demos training_new_jig_no_marker (episode_002 left out; large_newjig_cache.py caches). Per tick: [twist 6 (pose_diff), raw wrench 40x6 (z-scored, no high-pass), hole A left-wrist feature 512, hole B head feature 512];
camera feature = ResNet18 layer4 global average over the cached layer3 tokens of the reward crops (A 224x224 crop -> 14x14 grid, B head crop 224x336 -> 14x21 grid). Joint TCN 64 ch -> 60-d embedding, plus a linear layer to
2 logits (hole A, hole B) used only here. BCE on the hole label inside the clean_contact clips; AdamW 1e-3 cosine, 50 epochs, seed 42, one episode per step, random augmented copy + one-patch grid shift per step.
--holdout: new-jig episodes NOT trained on and scored (plus old evaluation episodes 000+001, regression check); the live rule min(A,B) >= 0.85 for 5 steps is reported per episode.
Output: data/place_large_cam/rl_models/<--out>/{joint_encoder.msgpack, head.msgpack, scaler.pkl, config.json}.  Never overwrites an existing folder.
Usage (repo root, car_assembly env): JAX_PLATFORMS=cpu python <this file> --out joint_tcn_w5_<date>_holdout --holdout episode_005 episode_011
(JAX runs on CPU, the ResNet layer4 feature extraction on the GPU.)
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
from attn_head import clip_mask, EVAL, ROOTS  # noqa: E402
from train_export_vision_ft_resnet import HOLES, shift2d  # noqa: E402
from train_tcn_head import SHIFTS, WINDOW, metrics, windows  # noqa: E402
from train_newjig_cpu import trip  # noqa: E402
from src.ptr.envs.mmt_online_rl_place_middle_cam_env import FT_DIM, FT_STEPS, TWIST_FEAT_DIM, JointEncoder  # noqa: E402   (ONE JointEncoder definition, shared with the middle policy)
from src.ptr.rewards.place.classifier_common import fit_scaler, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.contact_state_tcn import SCALER_CLIP_VALUE, TWIST_SOURCE, _tcn_config_for_window  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import RESNET_WEIGHTS  # noqa: E402

V = REPO / "data/vision_color_cue"
NEW = REPO / "data/place_large_cam/episodes/training_new_jig_no_marker"
OLD = ROOTS["large"]
H = HOLES["large"]
OUT = REPO / "data/place_large_cam/rl_models"
CAM_DIM, PROJ_DIM, FT_DIM_TICK, EMBED, CHANNELS = 512, 64, TWIST_FEAT_DIM + FT_STEPS * FT_DIM, 60, 64
dev = "cuda" if torch.cuda.is_available() else "cpu"


class Net(nn.Module):
    @nn.compact
    def __call__(self, x):
        t = _tcn_config_for_window(WINDOW, channels=CHANNELS)
        z = JointEncoder(embed_dim=EMBED, num_channels=tuple(t["num_channels"]), kernel_size=t["kernel_size"], dilation_base=t["dilation_base"], name="joint")(x)
        return nn.Dense(2, name="head")(z)


def make_gap():
    r = torchvision.models.resnet18(); r.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu")); layer4 = r.layer4.eval().to(dev)

    @torch.no_grad()
    def gap(hole, tok_np, shift=(0, 0)):
        x = torch.from_numpy(tok_np).float(); gh, gw = H[hole]["grid"]
        if shift != (0, 0):
            x = shift2d(x, gh, gw, *shift)
        return torch.cat([layer4(x[i:i + 256].to(dev).transpose(1, 2).reshape(-1, 256, gh, gw)).mean((2, 3)).cpu() for i in range(0, len(x), 256)]).numpy().astype(np.float32)
    return gap


def ft_raw(raw):
    return load_twist_wrench_episode(raw, twist_source=TWIST_SOURCE, use_pose=False)["features"].astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True); ap.add_argument("--holdout", nargs="*", default=[]); ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holes-key", default="large", help='HOLES entry (crop boxes, input sizes): "large" (default) or "large_box2" (bigger hole B box)')
    ap.add_argument("--extra-demos", nargs="*", default=[], metavar="NAME=PATH", help="more demo folders, cached with large_newjig_cache.py --extra-demos under the set name NAME")
    ap.add_argument("--extra-holdout", nargs="*", default=[], metavar="NAME/episode_NNN", help="episodes of an --extra-demos set that are NOT trained on and are scored")
    a = ap.parse_args()
    global H
    H = HOLES[a.holes_key]
    extras = {n: (Path(p) if Path(p).is_absolute() else REPO / p) for n, _, p in (s.partition("=") for s in a.extra_demos)}
    out = OUT / a.out
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite")
    assert all(d.platform == "cpu" for d in jax.devices()), jax.devices()
    gap = make_gap(); t0 = time.time(); data = []
    old = sorted(p.stem for p in (V / H["A"]["tag"] / "train_large").glob("episode_???.npy"))
    new = sorted(p.stem for p in (V / H["A"]["tag"] / "train_large_newjig").glob("episode_???.npy"))
    items = [(OLD, "train_large", e) for e in old] + [(NEW, "train_large_newjig", e) for e in new if e not in a.holdout]
    extra_all = {n: sorted(p.stem for p in (V / H["A"]["tag"] / n).glob("episode_???.npy")) for n in extras}
    for n, root in extras.items():
        items += [(root, n, e) for e in extra_all[n] if f"{n}/{e}" not in a.extra_holdout]
    print(f"train: {len(old)} old + {len(items) - len(old)} new/extra; held out {a.holdout} {a.extra_holdout}", flush=True)
    for root, setname, ep in items:
        feats = {}
        for hole in "AB":
            cache = V / H[hole]["tag"] / setname
            paths = [cache / f"{ep}.npy"] + [cache / f"{ep}_aug{j}.npy" for j in range(len(list(cache.glob(f"{ep}_aug*.npy"))))]
            feats[hole] = np.stack([np.stack([gap(hole, np.load(p), s) for s in SHIFTS]) for p in paths]).astype(np.float16)
        y = np.stack([np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, H[h]["col"]] for h in "AB"], 1).astype(np.float32)
        assert feats["A"].shape[2] == feats["B"].shape[2] == len(y), (ep, feats["A"].shape, feats["B"].shape, y.shape)
        data.append(dict(name=f"{root.name}/{ep}", feats=feats, y=y, m=clip_mask(root, ep, len(y)), ft=ft_raw(root / "raw" / f"{ep}.npz")))
    scaler = fit_scaler([d["ft"][d["m"]] for d in data], clip_value=SCALER_CLIP_VALUE)
    for d in data:
        d["ftz"] = scaler.transform(d["ft"]).astype(np.float32)
    print(f"{len(data)} episodes, frames {sum(len(d['y']) for d in data)}, in clips {sum(int(d['m'].sum()) for d in data)}; prep {time.time() - t0:.0f} s", flush=True)

    held = {}
    ev_root, ev_eps = EVAL["large"]
    sets = {"old-jig evaluation": (ev_root, "eval_large", ev_eps)}
    if a.holdout:
        sets["new-jig held out"] = (NEW, "train_large_newjig", a.holdout)
    for n, root in extras.items():
        held_n = [e for e in extra_all[n] if f"{n}/{e}" in a.extra_holdout]
        if held_n:
            sets[f"{n} held out"] = (root, n, held_n)
    for name, (root, setname, eps) in sets.items():
        for ep in eps:
            cam = np.concatenate([gap(h, np.load(V / H[h]["tag"] / setname / f"{ep}.npy")) for h in "AB"], 1)
            held.setdefault(name, {})[ep] = dict(cam=cam, ftz=scaler.transform(ft_raw(root / "raw" / f"{ep}.npz")).astype(np.float32),
                                                 y=np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, :2] >= 1)
    make_x = lambda ftz, cam: windows(np.concatenate([ftz, cam], 1))
    net = Net(); rng = np.random.RandomState(a.seed)
    params = net.init(jax.random.PRNGKey(a.seed), jnp.zeros((2, WINDOW, 2 * CAM_DIM + FT_DIM_TICK)))
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1e-3, a.epochs * len(data)), weight_decay=1e-2)); state = opt.init(params)

    @jax.jit
    def step(params, state, x, y, m):
        def loss_fn(p):
            return (optax.sigmoid_binary_cross_entropy(net.apply(p, x), y) * m[:, None]).sum() / (m.sum() * 2 + 1e-9)
        loss, g = jax.value_and_grad(loss_fn)(params)
        up, state = opt.update(g, state, params)
        return optax.apply_updates(params, up), state, loss

    for epoch in range(a.epochs):
        tot = 0.
        for i in rng.permutation(len(data)):
            d = data[i]; parts = []
            for hole in "AB":
                f = d["feats"][hole]; parts.append(f[int(rng.randint(f.shape[0])), int(rng.randint(len(SHIFTS)))].astype(np.float32))
            params, state, loss = step(params, state, jnp.asarray(make_x(d["ftz"], np.concatenate(parts, 1))), jnp.asarray(d["y"]), jnp.asarray(d["m"].astype(np.float32)))
            tot += float(loss)
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"joint: epoch {epoch} train loss {tot / len(data):.4f} ({time.time() - t0:.0f} s)", flush=True)

    apply = jax.jit(net.apply); lines = []
    for name, eps in held.items():
        P = {e: 1 / (1 + np.exp(-np.asarray(apply(params, jnp.asarray(make_x(v["ftz"], v["cam"])))))) for e, v in eps.items()}
        cells = [metrics([P[e][:, h] for e in eps], [eps[e]["y"][:, h] for e in eps])[0] for h in range(2)]
        cells.append(metrics([P[e].min(1) for e in eps], [eps[e]["y"].all(1) for e in eps])[0])
        rule = []
        for e in eps:
            t = trip(P[e].T); on = np.flatnonzero(eps[e]["y"].all(1))
            rule.append(f"{e[-3:]}: " + (("none" if t is None else f"{t - int(on[0]):+d}") if len(on) else ("ok (no trip)" if t is None else f"FALSE@{t}")))
        lines.append(f"{name} {list(eps)}: hole A {cells[0]} | hole B {cells[1]} | whole (min of A,B) {cells[2]} | live rule vs first both-filled frame: {'; '.join(rule)}")
        print(lines[-1], flush=True)
    out.mkdir(parents=True)
    tree = jax.tree_util.tree_map(np.asarray, params["params"])
    (out / "joint_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(tree["joint"]))
    (out / "head.msgpack").write_bytes(flax.serialization.msgpack_serialize(tree["head"]))
    scaler.save(out / "scaler.pkl")
    (out / "config.json").write_text(json.dumps(dict(
        kind="joint", window=WINDOW, embed_dim=EMBED, tcn_channels=CHANNELS, n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, ft_tick_dim=FT_DIM_TICK,
        tick_layout="[twist 6, raw wrench 40x6 (z-scored with scaler.pkl), cam A 512, cam B 512]",
        feature=f"resnet18 layer4 global average of the cached layer3 tokens of the reward crops (hole A left wrist {H['A']['roi']} {H['A']['hw']}, hole B head {H['B']['roi']} {H['B']['hw']})",
        twist_source=TWIST_SOURCE, training=f"large training_all_conditions ({len(old)}) + training_new_jig_no_marker and extra demos {list(extras)} ({len(items) - len(old)} episodes in total, episode_002 left out); holes_key {a.holes_key}; held out: {a.holdout} {a.extra_holdout}",
        episodes=[d["name"] for d in data], epochs=a.epochs, seed=a.seed, results=lines), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
