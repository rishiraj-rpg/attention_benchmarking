"""KV-head reduction for the owned Qwen3 (separate experiment, see README.md).

Merges the checkpoint's 8 KV heads into n_kv in {4, 2, 1} by mean-pooling adjacent heads'
K/V projection weights, without retraining:
  dequantize (group 64, 4 bit) -> reshape (n_kv, 8/n_kv, head_dim, hidden) -> mean over each
  group -> quantize again with the same group size / bits / scale dtype.
Packed 4-bit values are never averaged. n_kv = 8 returns the model untouched (stock tensors).

Only k_proj / v_proj and the head count change. q_proj, o_proj, q_norm / k_norm (shared
across heads, per head_dim), RoPE, MLP, embeddings and norms are left as loaded. qwen3_own.py
already reshapes by attn.n_kv_heads, the KV cache takes its shape from the first keys stored,
and MLX scaled_dot_product_attention handles 16 query heads over n_kv KV heads.

Usage:
    from convert import load_reduced
    model, tokenizer, config = load_reduced(4)       # GQA-4
"""

import sys
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # python/ (load_own, qwen3_own)
import load_own  # noqa: E402

VALID = (8, 4, 2, 1)
LABELS = {8: "GQA-8", 4: "GQA-4", 2: "GQA-2", 1: "MQA-1"}


def pool_linear(q: nn.QuantizedLinear, n_src: int, n_kv: int, head_dim: int) -> nn.QuantizedLinear:
    """Mean-pool a quantized (n_src*head_dim, hidden) projection down to n_kv heads.
    n_kv == n_src gives a plain dequantize -> requantize roundtrip (used for validation)."""
    gs, bits = q.group_size, q.bits
    w = mx.dequantize(q.weight, q.scales, q.biases, group_size=gs, bits=bits)
    hidden = w.shape[-1]
    assert w.shape[0] == n_src * head_dim, (w.shape, n_src, head_dim)
    w = w.astype(mx.float32).reshape(n_kv, n_src // n_kv, head_dim, hidden).mean(axis=1)
    w = w.reshape(n_kv * head_dim, hidden).astype(q.scales.dtype)
    out = nn.QuantizedLinear(hidden, n_kv * head_dim, bias=False, group_size=gs, bits=bits)
    out.weight, out.scales, out.biases = mx.quantize(w, group_size=gs, bits=bits)
    assert "bias" not in q, "Qwen3 k/v projections have no bias"
    return out


def reduce_kv_heads(model, n_kv: int, force: bool = False):
    """In place. n_kv == 8 is a bypass unless force=True (roundtrip without pooling)."""
    if n_kv not in VALID:
        raise ValueError(f"n_kv must be one of {VALID}, got {n_kv}")
    n_src = model.args.num_key_value_heads
    if n_kv == n_src and not force:
        return model
    head_dim = model.args.head_dim
    for layer in model.layers:
        a = layer.self_attn
        a.k_proj = pool_linear(a.k_proj, n_src, n_kv, head_dim)
        a.v_proj = pool_linear(a.v_proj, n_src, n_kv, head_dim)
        a.n_kv_heads = n_kv
    model.args.num_key_value_heads = n_kv
    mx.eval(model.parameters())
    return model


def load_reduced(kv_heads_override: int = 8, path=load_own.DEFAULT_MODEL, force: bool = False):
    """load_own.load() + reduce_kv_heads(). Returns (model, tokenizer, config); config's
    num_key_value_heads is updated to match."""
    model, tokenizer, config = load_own.load(path, return_config=True)
    reduce_kv_heads(model, kv_heads_override, force=force)
    config = dict(config, num_key_value_heads=model.args.num_key_value_heads)
    return model, tokenizer, config
