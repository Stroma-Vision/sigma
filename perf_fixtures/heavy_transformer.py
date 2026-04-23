"""Heavy transformer model for profiling with Scalene.

A larger transformer (d_model=512, n_heads=8, n_layers=6, seq_len=256) that
runs in ~50-100ms on CPU, producing enough work for Scalene's statistical
sampler to capture per-line timing data.

Uses the same architecture as ``mini_transformer.py`` but with bigger
dimensions so the unified Python + HLO view has real timing data.
"""

# Model config -- large enough for ~50-100ms CPU execution
_VOCAB_SIZE = 1024
_D_MODEL = 512
_D_FF = 2048
_N_HEADS = 8
_N_LAYERS = 6
_BATCH_SIZE = 2
_SEQ_LEN = 256


def _build_model():  # noqa: PLR0915
    """Build model components, params, and inputs. Deferred to avoid top-level JAX import."""
    import jax  # noqa: PLC0415
    import jax.numpy as jnp  # noqa: PLC0415

    # -----------------------------------------------------------------------
    # Model components (inlined to keep source locations in this file)
    # -----------------------------------------------------------------------

    def layer_norm(x: jax.Array, gamma: jax.Array, beta: jax.Array, eps: float = 1e-5) -> jax.Array:
        mean = jnp.mean(x, axis=-1, keepdims=True)
        var = jnp.var(x, axis=-1, keepdims=True)
        return gamma * (x - mean) / jnp.sqrt(var + eps) + beta

    def gelu(x: jax.Array) -> jax.Array:
        return x * 0.5 * (1.0 + jax.lax.erf(x / jnp.sqrt(2.0)))

    def linear(x: jax.Array, w: jax.Array, b: jax.Array) -> jax.Array:
        return jnp.dot(x, w) + b

    def scaled_dot_product_attention(q: jax.Array, k: jax.Array, v: jax.Array, mask: jax.Array) -> jax.Array:
        d_k = q.shape[-1]
        scores = jnp.matmul(q, jnp.swapaxes(k, -2, -1)) / jnp.sqrt(d_k).astype(q.dtype)
        scores = jnp.where(mask, scores, jnp.finfo(scores.dtype).min)
        weights = jax.nn.softmax(scores, axis=-1)
        return jnp.matmul(weights, v)

    def multi_head_attention(x: jax.Array, params: dict, n_heads: int, mask: jax.Array) -> jax.Array:
        batch, seq_len, d_model = x.shape
        d_k = d_model // n_heads

        q = linear(x, params["wq"], params["bq"])
        k = linear(x, params["wk"], params["bk"])
        v = linear(x, params["wv"], params["bv"])

        q = q.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)
        k = k.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)
        v = v.reshape(batch, seq_len, n_heads, d_k).transpose(0, 2, 1, 3)

        attn_out = scaled_dot_product_attention(q, k, v, mask)
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(batch, seq_len, d_model)
        return linear(attn_out, params["wo"], params["bo"])

    def feed_forward(x: jax.Array, params: dict) -> jax.Array:
        h = linear(x, params["w1"], params["b1"])
        h = gelu(h)
        return linear(h, params["w2"], params["b2"])

    def transformer_block(x: jax.Array, params: dict, n_heads: int, mask: jax.Array) -> jax.Array:
        attn_out = multi_head_attention(x, params["attn"], n_heads, mask)
        x = layer_norm(x + attn_out, params["ln1"]["gamma"], params["ln1"]["beta"])
        ff_out = feed_forward(x, params["ffn"])
        x = layer_norm(x + ff_out, params["ln2"]["gamma"], params["ln2"]["beta"])
        return x

    def transformer_forward(
        token_ids: jax.Array, params: dict, n_heads: int, n_layers: int, mask: jax.Array
    ) -> jax.Array:
        x = params["embed"][token_ids]
        seq_len = x.shape[1]
        x += params["pos_embed"][:seq_len]
        for i in range(n_layers):
            x = transformer_block(x, params["blocks"][i], n_heads, mask)
        logits = jnp.dot(x, params["embed"].T)
        return logits

    # -----------------------------------------------------------------------
    # Parameter initialization
    # -----------------------------------------------------------------------

    def init_params(key: jax.Array) -> dict:
        params: dict = {}
        k1, k2, key = jax.random.split(key, 3)
        params["embed"] = jax.random.normal(k1, (_VOCAB_SIZE, _D_MODEL)) * 0.02
        params["pos_embed"] = jax.random.normal(k2, (_SEQ_LEN, _D_MODEL)) * 0.02

        params["blocks"] = []
        for _ in range(_N_LAYERS):
            block: dict = {}
            attn: dict = {}
            for name in ("wq", "wk", "wv", "wo"):
                key, k = jax.random.split(key)
                attn[name] = jax.random.normal(k, (_D_MODEL, _D_MODEL)) * (_D_MODEL**-0.5)
            for name in ("bq", "bk", "bv", "bo"):
                attn[name] = jnp.zeros(_D_MODEL)
            block["attn"] = attn

            ffn: dict = {}
            key, k1, k2 = jax.random.split(key, 3)
            ffn["w1"] = jax.random.normal(k1, (_D_MODEL, _D_FF)) * (_D_MODEL**-0.5)
            ffn["b1"] = jnp.zeros(_D_FF)
            ffn["w2"] = jax.random.normal(k2, (_D_FF, _D_MODEL)) * (_D_FF**-0.5)
            ffn["b2"] = jnp.zeros(_D_MODEL)
            block["ffn"] = ffn

            block["ln1"] = {"gamma": jnp.ones(_D_MODEL), "beta": jnp.zeros(_D_MODEL)}
            block["ln2"] = {"gamma": jnp.ones(_D_MODEL), "beta": jnp.zeros(_D_MODEL)}
            params["blocks"].append(block)

        return params

    # -----------------------------------------------------------------------
    # Build inputs
    # -----------------------------------------------------------------------

    rng = jax.random.key(42)
    params = init_params(rng)
    rng, k = jax.random.split(rng)
    tokens = jax.random.randint(k, (_BATCH_SIZE, _SEQ_LEN), 0, _VOCAB_SIZE)
    causal_mask = jnp.tril(jnp.ones((_SEQ_LEN, _SEQ_LEN), dtype=jnp.bool_))[None, None, :, :]

    return transformer_forward, params, tokens, causal_mask


def fixture():
    """jax-perf fixture: heavy transformer forward pass (~50-100ms on CPU)."""
    transformer_forward, params, tokens, causal_mask = _build_model()

    def forward(params, tokens):
        return transformer_forward(tokens, params, _N_HEADS, _N_LAYERS, causal_mask)

    return forward, (params, tokens), {}


tolerance = {"atol": 1e-4, "rtol": 1e-4}
