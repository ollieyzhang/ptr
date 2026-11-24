#!/usr/bin/env python3
"""The three vision poolers of the online-RL policy as Flax modules (references: training/mmt_online_il.py, PyTorch). Each maps the token grid of one camera ``(..., N, C)`` to a vector
``(..., 256)``; leading dims (batch, ticks) are free.

  attention   AttentionPool (jax_attention_pool.py): 2 learned queries softmax over the tokens, warm start from the reward model. Content only, no position.
  fixed_map   SERL / HIL-SERL SpatialLearnedEmbeddings: z[c, k] = sum_n F[n, c] * W[n, c, k] (k = 8 features per channel, lecun-normal init, no softmax, no bias), then Dense(256) -> LayerNorm -> tanh.
              The weights do not depend on the image. Deviation from the IL copy: no dropout on z (the RL agent's apply has no rng).
"""
from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp

from src.ptr.rewards.place.jax_attention_pool import LN_EPS, AttentionPool

POOLS = ("attention", "fixed_map")      # the third arm, "resnet_tcn", has no pooler (global-average ResNet feature straight into the TCN head)
POOL_DIM = 256


class FixedMapPool(nn.Module):
    n_feat: int = 8
    d_out: int = POOL_DIM

    @nn.compact
    def __call__(self, x):
        n, c = x.shape[-2:]
        kernel = self.param("kernel", nn.initializers.lecun_normal(), (n, c, self.n_feat))      # fan_in = N * C, as in SERL
        z = jnp.einsum("...nc,nck->...ck", x, kernel).reshape(*x.shape[:-2], c * self.n_feat)
        return jnp.tanh(nn.LayerNorm(epsilon=LN_EPS, use_fast_variance=False, name="norm")(nn.Dense(self.d_out, name="dense")(z)))


def make_pooler(kind: str, name: str) -> nn.Module:
    if kind == "attention":
        return AttentionPool(name=name)         # d = 128, K = 2 -> 256 numbers
    if kind == "fixed_map":
        return FixedMapPool(name=name)
    raise ValueError(f"pool {kind!r} not in {POOLS}")
