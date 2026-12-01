"""Sliding-window KV cache with attention sinks (StreamingLLM-style) for the owned Qwen3.

Method: every query at absolute position p attends to
    the first `sinks` tokens (positions 0..sinks-1)  +  the last `window` tokens (p-window+1 .. p).
Budget = sinks + window keys per layer and KV head. The GQA attention code (qwen3_own.py) is
unchanged: the cache decides which keys/values exist, so sparsity is physical (tokens outside
sinks + window are dropped from memory, not masked).

Why not mlx-lm's RotatingKVCache(max_size, keep=4): its multi-token (prefill) mask is a plain
window over cache slots, so inside a prefill chunk the sink tokens are masked out for every query
after the first. Sinks are only respected during single-token decode. This class keeps them
visible in both phases.

Layout: a buffer of at most `budget` slots per layer.
  slots 0..sinks-1 : the sink tokens (never evicted)
  slots sinks..    : the window, a ring buffer once full (`_idx` = next slot to overwrite)
Positions are absolute: keys are RoPE-rotated at their true position before they are cached
(cache.offset counts all tokens seen), so evicting tokens leaves the remaining keys valid.

Phases:
  - decode (1 token): write the new K/V in place (overwrites the oldest window token once full),
    attend to the whole buffer with no mask. Order inside the buffer does not matter for
    attention because RoPE is already applied.
  - prefill chunk (S tokens): attend to [sinks, previous window in temporal order, chunk] with an
    explicit mask implementing the rule above (only needed when some key is outside a query's
    window), then keep sinks + the last `window` tokens in temporal order.
While the total token count is <= budget nothing is evicted and the cache behaves exactly like
mlx-lm's KVCache (same values, "causal"/None masks), so outputs equal the baseline.
"""

import mlx.core as mx


class SinkWindowCache:
    step = 256  # growth step while filling, like mlx-lm's KVCache

    def __init__(self, budget: int, sinks: int = 4):
        assert budget > sinks >= 0, (budget, sinks)
        self.budget = budget
        self.sinks = sinks
        self.window = budget - sinks
        self.keys = None
        self.values = None
        self.offset = 0  # absolute position of the next token (tokens seen so far)
        self._idx = 0    # next slot to write
        self._full = False  # buffer holds `budget` tokens and window slots are a ring
        self._mask = None   # mask for the current prefill chunk (set in make_mask)

    # ---- helpers ----
    def _temporal(self, v):
        """Valid part of the buffer, in temporal order (sinks first, then window oldest->newest)."""
        if not self._full:
            return v[..., : self._idx, :]
        s, i = self.sinks, self._idx
        if i == s:  # ring index at the window start: already in order
            return v
        return mx.concatenate([v[..., :s, :], v[..., i:, :], v[..., s:i, :]], axis=2)

    def _positions(self):
        """Absolute positions of the keys returned by the prefill path, in order."""
        n_valid = min(self.offset, self.budget)
        if self.offset <= self.budget:
            return mx.arange(self.offset)
        s = self.sinks
        return mx.concatenate([mx.arange(s), mx.arange(self.offset - (n_valid - s), self.offset)])

    # ---- mask (called once per forward by Qwen3Model via create_attention_mask(h, cache[0])) ----
    def make_mask(self, N, return_array=False, window_size=None):
        if N == 1:
            return None  # decode: buffer already holds exactly sinks + window
        # Keys this chunk will see: retained tokens (before this chunk) + the chunk itself
        key_pos = mx.concatenate([self._positions(), mx.arange(self.offset, self.offset + N)])
        if self.offset + N <= self.budget and not return_array:
            return "causal"  # no query has an out-of-window key: identical to the baseline
        q_pos = mx.arange(self.offset, self.offset + N)[:, None]
        k = key_pos[None]
        return (k <= q_pos) & ((k < self.sinks) | (k > q_pos - self.window))

    # ---- update ----
    def update_and_fetch(self, keys, values):
        if keys.shape[2] == 1:
            return self._update_decode(keys, values)
        return self._update_prefill(keys, values)

    def _update_decode(self, keys, values):
        B, H, _, Dk = keys.shape
        Dv = values.shape[3]
        if not self._full:
            if self.keys is None or self._idx >= self.keys.shape[2]:
                grow = min(self.step, self.budget - self._idx)
                nk = mx.zeros((B, H, grow, Dk), keys.dtype)
                nv = mx.zeros((B, H, grow, Dv), values.dtype)
                if self.keys is None:
                    self.keys, self.values = nk, nv
                else:
                    self.keys = mx.concatenate([self.keys[..., : self._idx, :], nk], axis=2)
                    self.values = mx.concatenate([self.values[..., : self._idx, :], nv], axis=2)
            self.keys[..., self._idx : self._idx + 1, :] = keys
            self.values[..., self._idx : self._idx + 1, :] = values
            self._idx += 1
            self.offset += 1
            if self._idx == self.budget:
                self._full, self._idx = True, self.sinks
            return self.keys[..., : min(self.offset, self.budget), :], \
                self.values[..., : min(self.offset, self.budget), :]
        # Full: overwrite the oldest window token (ring over slots sinks..budget-1)
        self.keys[..., self._idx : self._idx + 1, :] = keys
        self.values[..., self._idx : self._idx + 1, :] = values
        self._idx += 1
        if self._idx == self.budget:
            self._idx = self.sinks
        self.offset += 1
        return self.keys, self.values

    def _update_prefill(self, keys, values):
        S = keys.shape[2]
        if self.keys is None:
            k_all, v_all = keys, values
        else:
            k_all = mx.concatenate([self._temporal(self.keys), keys], axis=2)
            v_all = mx.concatenate([self._temporal(self.values), values], axis=2)
        self.offset += S
        # Retain sinks + last `window` tokens, in temporal order
        n = k_all.shape[2]
        if n > self.budget:
            s = self.sinks
            self.keys = mx.concatenate([k_all[..., :s, :], k_all[..., n - self.window :, :]], axis=2)
            self.values = mx.concatenate([v_all[..., :s, :], v_all[..., n - self.window :, :]], axis=2)
            self._full, self._idx = True, self.sinks  # oldest window token is at slot `sinks`
        else:
            self.keys, self.values = k_all, v_all
            self._full = n == self.budget
            self._idx = self.sinks if self._full else n
        return k_all, v_all  # this chunk attends to everything it may see (masked in make_mask)

    # ---- state / copy ----
    @property
    def state(self):
        """Valid keys/values (physical cache contents). Not in temporal order once the ring wraps."""
        n = min(self.offset, self.budget)
        return self.keys[..., :n, :], self.values[..., :n, :]

    def nbytes(self):
        return sum(a.nbytes for a in self.state)

    def __len__(self):
        return min(self.offset, self.budget)

    def copy(self):
        # New array objects: indexed assignment mutates the Python array object it is called on, so
        # the copy must not share objects with this cache (checked: mx.array(a) is independent).
        c = SinkWindowCache(self.budget, self.sinks)
        if self.keys is not None:
            c.keys, c.values = mx.array(self.keys), mx.array(self.values)
        c.offset, c._idx, c._full = self.offset, self._idx, self._full
        return c


def make_cache(model, budget: int, sinks: int = 4):
    return [SinkWindowCache(budget, sinks) for _ in model.layers]


def copy_cache(cache):
    return [c.copy() for c in cache]
