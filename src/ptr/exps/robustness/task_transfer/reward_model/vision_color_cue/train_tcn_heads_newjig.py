#!/usr/bin/env python3
"""Two 5-tick TCN heads for the later vision-included online-RL policy (frozen there), trained on the SAME data as the three new-jig success classifiers
(train_newjig_cpu.py / insertion_gru.py): previous training_all_conditions (31 episodes) + new-jig demos 2026-11-18 (14 episodes), their augmented ResNet18 token caches;
held out: evaluation_newjig 004, 006, 013 (new jig); evaluation_teleop2 000, 001 (old jig) are only reported.

  vision : policy VisionEncoder (per-camera LayerNorm + Dense 64 + ReLU, 1x1 conv, causal TemporalBlocks 32 ch, Dense) over the frozen ResNet18 global-average feature of the reward crops
           (hole A left wrist, hole B right wrist, 2 x 512 per tick) -> 30-d embedding.                                   input per tick: 1024
  joint  : F/T and camera in ONE TCN (class JointEncoder lives in the env file, shared with the policy): per tick [twist (6, pose_diff, z-scored), WrenchEncoder(raw 40x6 wrench, z-scored) (16), camera A proj 64, camera B proj 64] -> 1x1 conv ->
           causal TemporalBlocks (64 ch) -> Dense -> 60-d embedding.                                                      input per tick: 246 + 1024
Both: + a linear layer to 2 logits (hole A, hole B) used only for this training; BCE on the hole label of the frames inside the clean_contact clips; AdamW 1e-3 cosine, 50 epochs, seed 42,
one episode per step, random augmented copy + one-patch grid shift of the camera features per step (the F/T part has no augmentation); the 5-tick window repeats the first tick before the episode start.
Wrench is RAW (no high-pass), like the contact TCN. The F/T z-score is fitted on the training clip frames and saved (scaler.pkl), as the frozen contact TCN does.
CPU only (JAX_PLATFORMS=cpu; the GPU belongs to the RL learner). Output: data/new_jig_table/place_middle_cam/rl_models/{vision_tcn_w5,joint_tcn_w5}_<time>/ and results/new_demo_check/tcn_heads_newjig.md.
Usage (repo root): JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= nice -n 19 .venv/bin/python <this file> [--epochs 50] [--models vision joint] [--threads 24]
2026-11-27: --extra-demos NAME=PATH adds demo folders (caches from middle_extra_cpu cache script); --gpu lets JAX use the GPU (offline training is allowed on it):
    .venv/bin/python <this file> --models joint --gpu --extra-demos train_middle_20261127=data/place_middle_cam/episodes/2026-11-27 ...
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
from attn_head import clip_mask  # noqa: E402
from train_export_vision_ft_resnet import shift2d  # noqa: E402
import train_newjig_cpu as _tn  # noqa: E402
from train_newjig_cpu import HOLES, KEY, NEW_EVAL_EPS, NEW_EVAL_ROOT, eval_sets, trip  # noqa: E402
from train_tcn_head import SHIFTS, WINDOW, metrics, windows  # noqa: E402
from train_vision_only import ENC  # noqa: E402
from src.ptr.envs.mmt_online_rl_place_middle_cam_env import FT_DIM, FT_STEPS, TWIST_FEAT_DIM, JointEncoder, VisionEncoder  # noqa: E402   (JointEncoder: ONE definition, shared with the policy)
from src.ptr.rewards.place.classifier_common import fit_scaler, load_twist_wrench_episode  # noqa: E402
from src.ptr.rewards.place.contact_state_tcn import SCALER_CLIP_VALUE, TWIST_SOURCE, _tcn_config_for_window  # noqa: E402
from src.ptr.rewards.place.vision_ft_attn_resnet import RESNET_WEIGHTS  # noqa: E402

OUT = REPO / "data/new_jig_table/place_middle_cam/rl_models"

# The 14 new-jig training demos of 2026-11-18 now live in training_new_jig_no_marker (the 2026-11-18 folder was renamed); --extra-demos NAME=PATH adds more demo folders (caches made by
# middle_extra_cache_cpu.py under the same NAME), trained on in addition to the old 31 + the 14.
_tn.NEW_ROOT = REPO / "data/place_middle_cam/episodes/training_new_jig_no_marker"
EXTRAS: dict = {}
_base_sources = _tn.sources


def sources(hole):
    out = _base_sources(hole)
    for name, root in EXTRAS.items():
        cache = _tn.V / HOLES[hole]["tag"] / name
        out.append((root, cache, sorted(p.stem for p in cache.glob("episode_???.npy"))))
    return out
CAM_DIM, PROJ_DIM, FT_DIM_TICK = 512, 64, TWIST_FEAT_DIM + FT_STEPS * FT_DIM        # 246
EMBED = {"vision": 30, "joint": 60}
CHANNELS = {"vision": 32, "joint": 64}


class Net(nn.Module):
    kind: str

    @nn.compact
    def __call__(self, x):
        t = _tcn_config_for_window(WINDOW, channels=CHANNELS[self.kind]); nc = tuple(t["num_channels"])
        if self.kind == "vision":
            z = VisionEncoder(n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM, embed_dim=EMBED["vision"], num_channels=nc,
                              kernel_size=t["kernel_size"], dilation_base=t["dilation_base"], name="vision")(x)
        else:
            z = JointEncoder(embed_dim=EMBED["joint"], num_channels=nc, kernel_size=t["kernel_size"], dilation_base=t["dilation_base"], name="joint")(x)
        return nn.Dense(2, name="head")(z)


def make_gap():
    r = torchvision.models.resnet18(); r.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu")); layer4 = r.layer4.eval()

    @torch.no_grad()
    def gap(hole, tok_np, shift=(0, 0)):
        """(T, N, 256) cached layer3 tokens -> (T, 512): layer4 + global average (the live policy feature)."""
        x = torch.from_numpy(tok_np).float(); gh, gw = ENC["resnet18"]["grid"][KEY[hole]]
        if shift != (0, 0):
            x = shift2d(x, gh, gw, *shift)
        return torch.cat([layer4(x[i:i + 256].transpose(1, 2).reshape(-1, 256, gh, gw)).mean((2, 3)) for i in range(0, len(x), 256)]).numpy().astype(np.float32)
    return gap


def ft_raw(raw):
    return load_twist_wrench_episode(raw, twist_source=TWIST_SOURCE, use_pose=False)["features"].astype(np.float32)      # raw wrench, pose_diff twist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--models", nargs="+", default=["vision", "joint"], choices=["vision", "joint"])
    ap.add_argument("--extra-demos", nargs="*", default=[], metavar="NAME=PATH", help="more demo folders (raw/ + dataset/, hole labels), cached with middle_extra_cache_cpu.py under the set name NAME")
    ap.add_argument("--gpu", action="store_true", help="let JAX use the GPU (the ResNet layer4 feature step stays on the CPU; .venv torch is CPU-only); default: assert CPU as before")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    for item in a.extra_demos:
        n, _, pth = item.partition("="); EXTRAS[n] = Path(pth) if Path(pth).is_absolute() else REPO / pth
    if not a.gpu:
        assert all(d.platform == "cpu" for d in jax.devices()), jax.devices()
    print("jax devices:", jax.devices(), flush=True)
    gap = make_gap(); stamp = time.strftime("%Y%m%d_%H%M%S")

    # ---- training episodes: old + new, camera features of every (augmented copy, shift), F/T features, labels, clip masks ----
    t0 = time.time(); data = []
    src = {h: sources(h) for h in "AB"}
    for (root, _, eps) in src["A"]:
        for ep in eps:
            feats = {}
            for hole in "AB":
                cache = next(c for r, c, _ in src[hole] if r == root)
                paths = [cache / f"{ep}.npy"] + [cache / f"{ep}_aug{j}.npy" for j in range(len(list(cache.glob(f'{ep}_aug*.npy'))))]
                feats[hole] = np.stack([np.stack([gap(hole, np.load(p), s) for s in SHIFTS]) for p in paths]).astype(np.float16)    # (copies, shifts, T, 512)
            y = np.stack([np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, HOLES[h]["col"]] for h in "AB"], 1).astype(np.float32)
            assert feats["A"].shape[2] == feats["B"].shape[2] == len(y), (ep, feats["A"].shape, feats["B"].shape, y.shape)
            data.append(dict(name=f"{root.name}/{ep}", feats=feats, y=y, m=clip_mask(root, ep, len(y)), ft=ft_raw(root / "raw" / f"{ep}.npz")))
        print(f"  {root.name}: features done ({time.time() - t0:.0f} s)", flush=True)
    scaler = fit_scaler([d["ft"][d["m"]] for d in data], clip_value=SCALER_CLIP_VALUE)
    for d in data:
        d["ftz"] = scaler.transform(d["ft"]).astype(np.float32)
    print(f"{len(data)} episodes, frames {sum(len(d['y']) for d in data)}, in clips {sum(int(d['m'].sum()) for d in data)}; prep {time.time() - t0:.0f} s", flush=True)

    # ---- held-out episodes ----
    held = {}
    for name, (root, cache, eps) in eval_sets("A").items():
        cacheB = eval_sets("B")[name][1]
        for ep in eps:
            cam = np.concatenate([gap("A", np.load(cache / f"{ep}.npy")), gap("B", np.load(cacheB / f"{ep}.npy"))], 1)
            held.setdefault(name, {})[ep] = dict(cam=cam, ftz=scaler.transform(ft_raw(root / "raw" / f"{ep}.npz")).astype(np.float32),
                                                 y=np.load(root / "raw" / f"holes_{ep}.npz")["hole_filled"][:, :2] >= 1)

    def make_x(kind, ftz, cam):
        return windows(cam) if kind == "vision" else windows(np.concatenate([ftz, cam], 1))

    md = [f"Held-out whole raw episodes, threshold 0.85, seed {a.seed}, {a.epochs} epochs; data = old 31 + new 14 episodes. Cell: accuracy, FP frames, FN frames, onset lag at P >= 0.85 [AUC]. "
          "Live rule = min(A,B) >= 0.85 for 5 steps (lag in frames to the first both-filled frame).", ""]
    rows = {n: [] for n in held}
    for kind in a.models:
        net = Net(kind); rng = np.random.RandomState(a.seed)
        params = net.init(jax.random.PRNGKey(a.seed), jnp.zeros((2, WINDOW, 2 * CAM_DIM + (FT_DIM_TICK if kind == "joint" else 0))))
        steps = a.epochs * len(data)
        opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1e-3, steps), weight_decay=1e-2)); state = opt.init(params)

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
                x = make_x(kind, d["ftz"], np.concatenate(parts, 1))
                params, state, loss = step(params, state, jnp.asarray(x), jnp.asarray(d["y"]), jnp.asarray(d["m"].astype(np.float32)))
                tot += float(loss)
            if epoch % 10 == 0 or epoch == a.epochs - 1:
                print(f"{kind}: epoch {epoch} train loss {tot / len(data):.4f} ({time.time() - t0:.0f} s)", flush=True)

        apply = jax.jit(net.apply)
        for name, eps in held.items():
            P = {e: 1 / (1 + np.exp(-np.asarray(apply(params, jnp.asarray(make_x(kind, v["ftz"], v["cam"])))))) for e, v in eps.items()}
            cells = []
            for h, hn in enumerate("AB"):
                cells.append(metrics([P[e][:, h] for e in eps], [eps[e]["y"][:, h] for e in eps])[0])
            cells.append(metrics([P[e].mean(1) for e in eps], [eps[e]["y"].all(1) for e in eps])[0])
            rule = []
            for e in eps:
                t = trip(P[e].T); on = np.flatnonzero(eps[e]["y"].all(1))
                rule.append(f"{e[-3:]}: " + (("none" if t is None else f"{t - int(on[0]):+d}") if len(on) else ("ok (no trip)" if t is None else f"FALSE@{t}")))
            rows[name].append(f"| {kind} TCN head ({EMBED[kind]}-d) | " + " | ".join(cells) + f" | {'; '.join(rule)} |")
            print(kind, name, cells, rule, flush=True)

        out = OUT / f"{kind}_tcn_w5_{stamp}"; out.mkdir(parents=True, exist_ok=True)
        tree = jax.tree_util.tree_map(np.asarray, params["params"])
        (out / f"{'vision' if kind == 'vision' else 'joint'}_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(tree["vision" if kind == "vision" else "joint"]))
        (out / "head.msgpack").write_bytes(flax.serialization.msgpack_serialize(tree["head"]))
        if kind == "joint":
            scaler.save(out / "scaler.pkl")
        (out / "config.json").write_text(json.dumps(dict(
            kind=kind, window=WINDOW, embed_dim=EMBED[kind], tcn_channels=CHANNELS[kind], n_cameras=2, camera_feat_dim=CAM_DIM, camera_proj_dim=PROJ_DIM,
            ft_tick_dim=FT_DIM_TICK if kind == "joint" else 0, tick_layout=("[cam A 512, cam B 512]" if kind == "vision" else "[twist 6, raw wrench 40x6 (z-scored with scaler.pkl), cam A 512, cam B 512]"),
            feature="resnet18 layer4 global average of the reward crops (hole A left wrist 224x224 crop, hole B right wrist 288x224 crop)", twist_source=TWIST_SOURCE,
            training="previous training_all_conditions (31 episodes) + new-jig demos 2026-11-18 (14 episodes)" + "".join(f" + {n}" for n in EXTRAS) + "; held out: evaluation_newjig 004/006/013",
            episodes=[d["name"] for d in data], epochs=a.epochs, seed=a.seed), indent=1))
        print("saved", out, flush=True)

    for name in held:
        md += [f"### Held-out: {name}", "", "| Model | Hole A | Hole B | Whole task | Live rule per episode |", "|---|---|---|---|---|", *rows[name], ""]
    p = HERE / "results/new_demo_check/tcn_heads_newjig.md"; p.parent.mkdir(parents=True, exist_ok=True); p.write_text("\n".join(md) + "\n"); print("\n".join(md))


if __name__ == "__main__":
    main()
