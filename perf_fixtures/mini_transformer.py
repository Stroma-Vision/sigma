"""Mini transformer model for jax-perf demonstration.

A small but realistic transformer block with:
- Multi-head self-attention (scaled dot-product)
- LayerNorm
- Feed-forward network (MLP with GELU)
- Residual connections

The fixture runs a single forward pass suitable for profiling.
"""

import jax
import jax.numpy as jnp

# ---------------------------------------------------------------------------
# Model components
# ---------------------------------------------------------------------------


def layer_norm(x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5) -> jax.Array:
    """Apply layer normalization along the last axis."""
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return gamma * (x - mean) / jnp.sqrt(var + eps) + beta


def gelu(x: jax.Array) -> jax.Array:
    """Gaussian Error Linear Unit activation."""
    return x * 0.5 * (1.0 + jax.lax.erf(x / jnp.sqrt(2.0)))


def linear(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
    """Dense linear projection: x @ w + b."""
    return jnp.dot(x, w) + b


def scaled_dot_product_attention(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array | None = None) -> jax.Array:
    """Scaled dot-product attention.

    Args:
        q: queries  [batch, heads, seq_len, d_k]
        k: keys     [batch, heads, seq_len, d_k]
        v: values   [batch, heads, seq_len, d_v]
        mask: optional boolean mask [batch, 1, 1, seq_len]
    """
    d_k = q.shape[-1]
    scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / jnp.sqrt(d_k).astype(q.dtype)
    if mask is not None:
        scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)
    weights = jax.nn.softmax(scores, axis=-1)
    return jnp.matmul(weights, v)


def multi_head_attention(x: jax.Array, params: dict, n_heads: int) -> jax.Array:
    """Multi-head self-attention.

    params: {wq, bq, wk, bk, wv, bv, wo, bo}
    """
    batch, seq_len, d_model = x.shape
    d_k = d_model // n_heads

    q = linear(x, params["wq"], params["bq"])
    k = linear(x, params["wk"], params["bk"])
    v = linear(x, params["wv"], params["bv"])

    # Reshape to [batch, heads, seq_len, d_k]
    q = q.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)
    k = k.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)
    v = v.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)

    # Causal mask
    causal_mask = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))
    causal_mask = causal_mask[None, None, :, :]  # [1, 1, seq, seq]

    attn_out = scaled_dot_product_attention(q, k, v, mask=causal_mask)

    # Reshape back to [batch, seq_len, d_model]
    attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)

    return linear(attn_out, params["wo"], params["bo"])


def feed_forward(x: jax.Array, params: dict) -> jax.Array:
    """Position-wise feed-forward network with GELU."""
    h = linear(x, params["w1"], params["b1"])
    h = gelu(h)
    return linear(h, params["w2"], params["b2"])


def transformer_block(x: jax.Array, params: dict, n_heads: int) -> jax.Array:
    """Single transformer block: attention + FFN with residual + layer norm."""
    # Self-attention with residual
    attn_out = multi_head_attention(x, params["attn"], n_heads)
    x = layer_norm(x + attn_out, params["ln1"]["gamma"], params["ln1"]["beta"])

    # Feed-forward with residual
    ff_out = feed_forward(x, params["ffn"])
    x = layer_norm(x + ff_out, params["ln2"]["gamma"], params["ln2"]["beta"])

    return x


def transformer_forward(token_ids: jax.Array, params: dict, n_heads: int, n_layers: int) -> jax.Array:
    """Full transformer forward pass: embedding + N blocks + output projection."""
    # Token embedding + positional encoding
    x = params["embed"][token_ids]  # [batch, seq_len, d_model]
    seq_len = x.shape[1]
    x += params["pos_embed"][:seq_len]

    # Transformer blocks
    for i in range(n_layers):
        x = transformer_block(x, params["blocks"][i], n_heads)

    # Output projection to vocab logits
    logits = jnp.dot(x, params["embed"].T)  # weight tying
    return logits


def cross_entropy_loss(logits: jax.Array, targets: jax.Array) -> jax.Array:
    """Cross-entropy loss for next-token prediction."""
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    # Shift: predict token t+1 from position t
    shift_logits = log_probs[:, :-1, :]
    shift_targets = targets[:, 1:]
    one_hot = jax.nn.one_hot(shift_targets, logits.shape[-1])
    return -jnp.sum(shift_logits * one_hot) / shift_targets.size


# ---------------------------------------------------------------------------
# Parameter initialization
# ---------------------------------------------------------------------------


def init_params(
    key: jax.Array,
    vocab_size: int = 512,
    d_model: int = 128,
    d_ff: int = 512,
    n_heads: int = 4,
    n_layers: int = 2,
    max_seq: int = 64,
) -> dict:
    """Initialize transformer parameters with Xavier-style init."""
    params: dict = {}

    k1, k2, key = jax.random.split(key, 3)
    params["embed"] = jax.random.normal(k1, (vocab_size, d_model)) * 0.02
    params["pos_embed"] = jax.random.normal(k2, (max_seq, d_model)) * 0.02

    params["blocks"] = []
    for _ in range(n_layers):
        block: dict = {}
        # Attention projections
        attn: dict = {}
        for name in ("wq", "wk", "wv", "wo"):
            key, k = jax.random.split(key)
            attn[name] = jax.random.normal(k, (d_model, d_model)) * (d_model**-0.5)
        for name in ("bq", "bk", "bv", "bo"):
            attn[name] = jnp.zeros(d_model)
        block["attn"] = attn

        # FFN
        ffn: dict = {}
        key, k1, k2 = jax.random.split(key, 3)
        ffn["w1"] = jax.random.normal(k1, (d_model, d_ff)) * (d_model**-0.5)
        ffn["b1"] = jnp.zeros(d_ff)
        ffn["w2"] = jax.random.normal(k2, (d_ff, d_model)) * (d_ff**-0.5)
        ffn["b2"] = jnp.zeros(d_model)
        block["ffn"] = ffn

        # Layer norms
        block["ln1"] = {"gamma": jnp.ones(d_model), "beta": jnp.zeros(d_model)}
        block["ln2"] = {"gamma": jnp.ones(d_model), "beta": jnp.zeros(d_model)}

        params["blocks"].append(block)

    return params


# ---------------------------------------------------------------------------
# Training step (forward + backward)
# ---------------------------------------------------------------------------


def train_step(params: dict, token_ids: jax.Array, n_heads: int, n_layers: int) -> tuple:
    """Single training step: forward pass + loss + gradients."""

    def loss_fn(p):
        logits = transformer_forward(token_ids, p, n_heads, n_layers)
        return cross_entropy_loss(logits, token_ids)

    loss, grads = jax.value_and_grad(loss_fn)(params)
    return loss, grads


# ---------------------------------------------------------------------------
# jax-perf fixture interface
# ---------------------------------------------------------------------------

# Model config
VOCAB_SIZE = 512
D_MODEL = 128
D_FF = 512
N_HEADS = 4
N_LAYERS = 2
BATCH_SIZE = 4
SEQ_LEN = 32

_key = jax.random.key(42)
_params = init_params(_key, VOCAB_SIZE, D_MODEL, D_FF, N_HEADS, N_LAYERS, SEQ_LEN)
_key, _k = jax.random.split(_key)
_tokens = jax.random.randint(_k, (BATCH_SIZE, SEQ_LEN), 0, VOCAB_SIZE)


def fixture():
    """jax-perf fixture: forward pass through mini transformer."""

    def fn(params, tokens):
        return transformer_forward(tokens, params, N_HEADS, N_LAYERS)

    return fn, (_params, _tokens), {}


def fixture_train():
    """jax-perf fixture: training step (forward + backward)."""

    def fn(params, tokens):
        return train_step(params, tokens, N_HEADS, N_LAYERS)

    return fn, (_params, _tokens), {}


tolerance = {"atol": 1e-4, "rtol": 1e-4}
