#!/usr/bin/env python3
"""JAX (Flax) copy of the reward model's learned-attention pooler (``Pool`` in vision_ft_attn_gru.py), for the online-RL policy.

Same math as the torch ``Pool`` in eval mode (no token dropout): LayerNorm(d_in) -> Linear(d_in, d) = h; logits = (Linear(d, d)(h) . q_k) / sqrt(d) for K learned queries;
softmax over the N tokens; pooled_k = sum_n att_kn * h_n; output = the K pooled vectors joined, (K * d,). Weights come from a reward run's holeA.pt / holeB.pt (keys ``pool.*``).

Porting details: torch Linear stores (out, in) and Flax Dense stores (in, out), so the kernels are transposed; torch LayerNorm eps is 1e-5 and the Flax default is 1e-6, so eps is set here; Flax also uses a fast variance (E[x^2]-E[x]^2) by default, switched off to match torch.
Check: ``uv run python src/ptr/rewards/place/jax_attention_pool.py <hole.pt> [tokens.npy]`` compares this module with the torch Pool on the same tokens.
"""
from __future__ import annotations

import sys
from pathlib import Path

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np

LN_EPS = 1e-5       # torch nn.LayerNorm default


class AttentionPool(nn.Module):
    d: int = 128
    K: int = 2

    @nn.compact
    def __call__(self, x):
        """x (..., N, d_in) tokens -> (pooled (..., K * d), attention (..., K, N))."""
        h = nn.Dense(self.d, name="proj")(nn.LayerNorm(epsilon=LN_EPS, use_fast_variance=False, name="norm")(x))
        q = self.param("q", nn.initializers.normal(0.1), (self.K, self.d))
        lg = jnp.einsum("...nd,kd->...kn", nn.Dense(self.d, name="key")(h), q) / self.d ** 0.5
        att = nn.softmax(lg, axis=-1)
        pooled = jnp.einsum("...kn,...nd->...kd", att, h)
        return pooled.reshape(*pooled.shape[:-2], self.K * self.d), att


def params_from_torch(state_dict) -> dict:
    """A reward run's state dict (keys ``pool.*``) -> Flax params for AttentionPool."""
    g = lambda k: np.asarray(state_dict[f"pool.{k}"].detach().cpu().numpy() if hasattr(state_dict[f"pool.{k}"], "detach") else state_dict[f"pool.{k}"], np.float32)
    return {"params": {"norm": {"scale": g("norm.weight"), "bias": g("norm.bias")},
                       "proj": {"kernel": g("proj.weight").T, "bias": g("proj.bias")},
                       "key": {"kernel": g("key.weight").T, "bias": g("key.bias")},
                       "q": g("q")}}


def load_pool(path: str | Path):
    """(module, params) from a holeA.pt / holeB.pt of a fused or vision-only reward run."""
    import torch
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd) if isinstance(sd, dict) else sd
    q = sd["pool.q"]
    return AttentionPool(d=int(q.shape[1]), K=int(q.shape[0])), params_from_torch(sd), sd


def _check(path: str, tokens: np.ndarray | None) -> None:
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
    from src.ptr.rewards.place.vision_ft_attn_gru import Pool
    mod, params, sd = load_pool(path)
    d_in = int(sd["pool.norm.weight"].shape[0])
    ref = Pool(d_in=d_in, d=mod.d, K=mod.K)
    ref.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith("pool.")})
    ref.eval()
    x = tokens if tokens is not None else np.random.RandomState(0).randn(8, 196, d_in).astype(np.float32)
    x = x.reshape(-1, x.shape[-2], x.shape[-1])[:16].astype(np.float32)
    with torch.no_grad():
        tp, ta = ref(torch.from_numpy(x))
    with jax.default_matmul_precision("highest"):   # on a GPU the default is TF32 (~1e-3 error); the robot's jax-cpu is already full float32
        jp, ja = mod.apply(params, jnp.asarray(x))
    print(f"{path}: tokens {x.shape}  pooled max|diff| {np.abs(tp.numpy() - np.asarray(jp)).max():.2e} (scale {np.abs(tp.numpy()).max():.2f})  "
          f"attention max|diff| {np.abs(ta.numpy() - np.asarray(ja)).max():.2e}")


if __name__ == "__main__":
    _check(sys.argv[1], np.load(sys.argv[2]) if len(sys.argv) > 2 else None)
