"""Isolated attention kernel fixture for focused profiling.

Extracts just the scaled dot-product attention for detailed
HLO inspection without the surrounding transformer noise.
"""

import jax
import jax.numpy as jnp
from mini_transformer import scaled_dot_product_attention

BATCH = 4
HEADS = 4
SEQ_LEN = 64
D_K = 32

_key = jax.random.key(0)
_k1, _k2, _k3 = jax.random.split(_key, 3)
_q = jax.random.normal(_k1, (BATCH, HEADS, SEQ_LEN, D_K))
_k = jax.random.normal(_k2, (BATCH, HEADS, SEQ_LEN, D_K))
_v = jax.random.normal(_k3, (BATCH, HEADS, SEQ_LEN, D_K))
_mask = jnp.tril(jnp.ones((SEQ_LEN, SEQ_LEN), dtype=jnp.bool_))[None, None, :, :]


def fixture():
    """jax-perf fixture: scaled dot-product attention."""
    return scaled_dot_product_attention, (_q, _k, _v, _mask), {}


tolerance = {"atol": 1e-5, "rtol": 1e-5}
