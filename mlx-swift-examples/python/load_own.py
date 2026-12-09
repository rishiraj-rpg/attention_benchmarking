"""Load a Qwen3 MLX checkpoint into the owned model in qwen3_own.py.

Uses mlx-lm's own loading path (download, config, sanitize, 4-bit quantization from the
checkpoint's "quantization" config, weight loading, tokenizer); only the model class is
swapped. So the owned model gets exactly the same 4-bit weights as stock `mlx_lm.load`.

Usage:
    from load_own import load
    model, tokenizer = load()                      # default checkpoint
    model, tokenizer = load("path/or/hf-repo")
"""

import json
from pathlib import Path

from mlx_lm.utils import _download, load_model, load_tokenizer

import qwen3_own

DEFAULT_MODEL = "mlx-community/Qwen3-1.7B-4bit"


def _own_classes(config):
    if config["model_type"] != "qwen3":
        raise ValueError(f"load_own only supports qwen3, got {config['model_type']!r}")
    return qwen3_own.Model, qwen3_own.ModelArgs


def load(path_or_hf_repo: str = DEFAULT_MODEL, revision=None, return_config=False):
    model_path = _download(path_or_hf_repo, revision=revision)
    model, config = load_model(model_path, get_model_classes=_own_classes)
    # Pruned SFT's tokenizer_config.json (newer transformers) stores extra_special_tokens as a
    # list; the venv's transformers expects a dict. The tokens are in added_tokens_decoder anyway.
    extra = None
    tc = Path(model_path) / "tokenizer_config.json"
    if tc.exists() and isinstance(json.loads(tc.read_text()).get("extra_special_tokens"), list):
        extra = {"extra_special_tokens": {}}
    tokenizer = load_tokenizer(model_path, tokenizer_config_extra=extra,
                               eos_token_ids=config.get("eos_token_id"))
    return (model, tokenizer, config) if return_config else (model, tokenizer)


if __name__ == "__main__":
    import mlx.core as mx

    model, tokenizer, config = load(return_config=True)
    print("model class:", type(model).__module__ + "." + type(model).__name__)
    print("quantization:", config.get("quantization"))
    attn = model.layers[0].self_attn
    print("layer0 k_proj:", type(attn.k_proj).__name__, "weight", attn.k_proj.weight.shape)
    ids = mx.array([tokenizer.encode("Hello, how are you?")])
    logits = model(ids)
    mx.eval(logits)
    print("forward ok, logits", logits.shape)
