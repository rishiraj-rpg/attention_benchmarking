"""Per-token NLL breakdown: stock GQA-8 vs distilled GQA-4 on the validation set (first used for
results/kv_heads/distill/2026-11-26T202730). Shows where whole-sequence perplexity differences come from.
Usage (repo root): python/.venv/bin/python python/kv_heads/nll_breakdown.py
"""
import sys, collections
sys.path.insert(0, "python/kv_heads"); sys.path.insert(0, "python")
import mlx.core as mx, mlx.nn as nn
import convert
from diagnose import make_sequences
from make_workloads import load_system_prompt
W = "models/kv_heads/gqa4_distill/2026-11-26T202730/attn_weights.safetensors"
model, tok, _ = convert.load_reduced(8)
seqs = make_sequences(tok, load_system_prompt(), 16, 4, None)
def nll(seq):
    ids = mx.array(seq["ids"]); lp = nn.log_softmax(model(ids[None, :-1])[0].astype(mx.float32), -1)[seq["score_from"]-1:]
    t = ids[seq["score_from"]:]; return (-mx.take_along_axis(lp, t[:, None], -1)[:, 0]), t
T = [nll(s) for s in seqs]
w = mx.load(W)
for i, l in enumerate(model.layers):
    a = l.self_attn
    for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
        q = getattr(a, p); out_dim = w[f"model.layers.{i}.self_attn.{p}.scales"].shape[0]
        m = nn.QuantizedLinear(2048 if p != "o_proj" else 2048, out_dim, bias=False, group_size=64, bits=4)
        for t in ("weight", "scales", "biases"): setattr(m, t, w[f"model.layers.{i}.self_attn.{p}.{t}"])
        setattr(a, p, m)
    a.n_kv_heads = 4
S = [nll(s) for s in seqs]
tn = mx.concatenate([x for x, _ in T]); sn = mx.concatenate([x for x, _ in S]); toks = mx.concatenate([t for _, t in T])
import numpy as np
print(f"mean NLL teacher {tn.mean().item():.3f}  student {sn.mean().item():.3f}  (n={tn.size})")
for thr in (8, 12):
    m = tn > thr
    print(f"teacher NLL>{thr}: {m.sum().item()} tokens ({m.mean().item():.1%}), share of teacher total NLL {(tn*m).sum().item()/tn.sum().item():.1%}; "
          f"teacher mean there {(tn*m).sum().item()/max(m.sum().item(),1):.1f} vs student {(sn*m).sum().item()/max(m.sum().item(),1):.1f}")
m = tn <= 8
print(f"remaining tokens: teacher {(tn*m).sum().item()/m.sum().item():.3f} vs student {(sn*m).sum().item()/m.sum().item():.3f}")
import numpy as np; ta=np.array(toks); tna=np.array(tn); c = collections.Counter(tok.decode([int(x)]) for x in ta[tna > 12])
print("most common tokens with teacher NLL>12:", c.most_common(8))
