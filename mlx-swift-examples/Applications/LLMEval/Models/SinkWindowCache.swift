//
//  SinkWindowCache.swift
//  LLMEval
//
//  Sliding-window KV cache with attention sinks: Swift port of python/sliding/sink_cache.py
//  (same rule, same layout, same masks). The attention code in OwnQwen3.swift is unchanged: it
//  reads K/V through `cache.update` and takes its mask from `cache.makeMask`, so this cache alone
//  decides which keys/values exist (tokens outside sinks + window are dropped, not masked).
//
//  Rule: a query at absolute position p attends to positions 0..<sinks and p-window+1...p,
//  window = budget - sinks. RoPE is applied at the absolute position (cache.offset) before keys
//  are cached, so evicting tokens leaves the remaining keys valid.
//
//  Why not MLXLMCommon's RotatingKVCache(maxSize:keep:): like mlx-lm's, its multi-token (prefill)
//  mask is a plain window over cache slots, so inside a prefill chunk the sinks are masked out for
//  every query after the first.
//
//  Layout: at most `budget` slots per layer. Slots 0..<sinks hold the sinks (never evicted); the
//  rest is the window, a ring buffer once full (`idx` = next slot to overwrite).
//  - decode (1 token): write in place, attend to the whole buffer with no mask (order inside the
//    buffer does not matter, RoPE is already applied).
//  - prefill chunk (n tokens): attend to [sinks, previous window in temporal order, chunk] with an
//    explicit sink+window mask (only when some key is out of a query's window, else `.causal`),
//    then keep sinks + the last `window` tokens.
//  While all tokens fit in the budget it behaves exactly like KVCacheSimple (same values, same
//  `.causal` / `.none` masks), so the output equals Baseline (checked in-app).
//

import Foundation
import MLX
import MLXLMCommon

final class SinkWindowCache: KVCache, CustomDebugStringConvertible {
    let budget: Int
    let sinks: Int
    var window: Int { budget - sinks }
    /// Growth step while filling during decode, like KVCacheSimple.
    let step = 256

    private(set) var offset = 0
    private var keys: MLXArray?
    private var values: MLXArray?
    /// Next slot to write.
    private var idx = 0
    /// Buffer holds `budget` tokens and the window slots are a ring.
    private var full = false

    init(budget: Int, sinks: Int) {
        precondition(budget > sinks && sinks >= 0, "budget \(budget) must exceed sinks \(sinks)")
        self.budget = budget
        self.sinks = sinks
    }

    var maxSize: Int? { budget }

    // MARK: - Helpers

    /// Valid part of the buffer in temporal order (sinks, then window oldest -> newest).
    private func temporal(_ v: MLXArray) -> MLXArray {
        if !full { return v[.ellipsis, ..<idx, 0...] }
        if idx == sinks { return v }
        return concatenated(
            [v[.ellipsis, ..<sinks, 0...], v[.ellipsis, idx..., 0...], v[.ellipsis, sinks ..< idx, 0...]],
            axis: 2)
    }

    /// Absolute positions of the retained tokens, in the order `temporal` returns them.
    private func retainedPositions() -> MLXArray {
        if offset <= budget { return MLXArray(Int32(0) ..< Int32(offset)) }
        return concatenated([
            MLXArray(Int32(0) ..< Int32(sinks)),
            MLXArray(Int32(offset - window) ..< Int32(offset)),
        ])
    }

    // MARK: - Mask (called once per forward pass, before the layers update the cache)

    func makeMask(n: Int, windowSize: Int?, returnArray: Bool)
        -> MLXFast.ScaledDotProductAttentionMaskMode
    {
        if n == 1 { return .none }  // decode: the buffer holds exactly sinks + window
        if offset + n <= budget && !returnArray { return .causal }  // nothing out of window: as Baseline
        let chunkPos = MLXArray(Int32(offset) ..< Int32(offset + n))
        // Empty cache (first chunk): keys are the chunk itself; avoids concatenating an empty array
        let keyPos = offset == 0 ? chunkPos : concatenated([retainedPositions(), chunkPos])
        let q = chunkPos[0..., .newAxis]
        let k = keyPos[.newAxis]
        let causal = k .<= q
        let inWindow = (k .< sinks) | (k .> (q - window))
        return .array(causal & inWindow)
    }

    // MARK: - Update

    func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        keys.dim(2) == 1 ? updateDecode(keys, values) : updatePrefill(keys, values)
    }

    private func updateDecode(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        if !full {
            if keys == nil || idx >= keys!.dim(2) {
                let grow = min(step, budget - idx)
                let nk = MLXArray.zeros([k.dim(0), k.dim(1), grow, k.dim(3)], dtype: k.dtype)
                let nv = MLXArray.zeros([v.dim(0), v.dim(1), grow, v.dim(3)], dtype: v.dtype)
                if let ck = keys, let cv = values {
                    keys = concatenated([ck[.ellipsis, ..<idx, 0...], nk], axis: 2)
                    values = concatenated([cv[.ellipsis, ..<idx, 0...], nv], axis: 2)
                } else {
                    keys = nk
                    values = nv
                }
            }
            keys?[.ellipsis, idx ..< idx + 1, 0...] = k
            values?[.ellipsis, idx ..< idx + 1, 0...] = v
            idx += 1
            offset += 1
            if idx == budget {
                full = true
                idx = sinks
            }
            let n = min(offset, budget)
            return (keys![.ellipsis, ..<n, 0...], values![.ellipsis, ..<n, 0...])
        }
        // Full: overwrite the oldest window token (ring over slots sinks..<budget)
        keys?[.ellipsis, idx ..< idx + 1, 0...] = k
        values?[.ellipsis, idx ..< idx + 1, 0...] = v
        idx += 1
        if idx == budget { idx = sinks }
        offset += 1
        return (keys!, values!)
    }

    private func updatePrefill(_ k: MLXArray, _ v: MLXArray) -> (MLXArray, MLXArray) {
        let kAll: MLXArray
        let vAll: MLXArray
        if let ck = keys, let cv = values {
            kAll = concatenated([temporal(ck), k], axis: 2)
            vAll = concatenated([temporal(cv), v], axis: 2)
        } else {
            kAll = k
            vAll = v
        }
        offset += k.dim(2)
        // Retain sinks + last `window` tokens, in temporal order
        let n = kAll.dim(2)
        if n > budget {
            keys = concatenated([kAll[.ellipsis, ..<sinks, 0...], kAll[.ellipsis, (n - window)..., 0...]], axis: 2)
            values = concatenated([vAll[.ellipsis, ..<sinks, 0...], vAll[.ellipsis, (n - window)..., 0...]], axis: 2)
            full = true
            idx = sinks  // oldest window token is at slot `sinks`
        } else {
            keys = kAll
            values = vAll
            full = n == budget
            idx = full ? sinks : n
        }
        return (kAll, vAll)  // the chunk attends to everything it may see (masked in makeMask)
    }

    // MARK: - State / copy

    /// Valid keys/values (physical cache contents; not in temporal order once the ring wraps).
    var state: [MLXArray] {
        get {
            guard let keys, let values else { return [] }
            let n = min(offset, budget)
            return [keys[.ellipsis, ..<n, 0...], values[.ellipsis, ..<n, 0...]]
        }
        set {
            // Only used by ReplyGenerator's batchReplies path (repeat along batch); layout unchanged.
            precondition(newValue.count == 2, "SinkWindowCache state must be [keys, values]")
            keys = newValue[0]
            values = newValue[1]
        }
    }

    var metaState: [String] {
        get { [String(budget), String(sinks), String(offset), String(idx), String(full)] }
        set {
            precondition(newValue.count == 5 && Int(newValue[0]) == budget && Int(newValue[1]) == sinks)
            offset = Int(newValue[2]) ?? 0
            idx = Int(newValue[3]) ?? 0
            full = newValue[4] == "true"
        }
    }

    var isTrimmable: Bool { false }

    @discardableResult
    func trim(_ n: Int) -> Int { 0 }

    func innerState() -> [MLXArray] {
        [keys, values].compactMap { $0 }
    }

    /// Independent copy. `[.ellipsis]` makes new array objects, so in-place writes into the copy
    /// never touch this cache (same approach as KVCacheSimple.copy).
    func copy() -> any KVCache {
        let c = SinkWindowCache(budget: budget, sinks: sinks)
        c.keys = keys?[.ellipsis]
        c.values = values?[.ellipsis]
        c.offset = offset
        c.idx = idx
        c.full = full
        return c
    }

    var debugDescription: String {
        "SinkWindowCache budget \(budget), sinks \(sinks), offset \(offset), idx \(idx), full \(full), "
            + "keys \(keys?.shape.description ?? "-")"
    }
}

// MARK: - Which cache ReplyGenerator uses

/// Attention method + budget, i.e. which KV cache a reply run uses. Baseline uses the model's own
/// cache (`model.newCache`, KVCacheSimple) exactly as before.
struct CacheConfig: Sendable, Equatable {
    var method: AttentionMethod = .baseline
    /// Keys per layer and KV head, sinks included (ignored for Baseline).
    var budget: Int = 1024

    static let budgets = [256, 512, 1024]
    /// StreamingLLM-style sink count for plain Window.
    static let plainSinks = 4

    /// CSV `method` column / file names: "Baseline", "Window-512", "Window+sys-1024" (same as the
    /// Mac results in results/sliding/).
    var label: String { method.usesWindow ? "\(method.rawValue)-\(budget)" : method.rawValue }

    /// Sink tokens for this prompt. Window+sys: the whole system block, i.e. every token up to and
    /// including the first "<|im_end|>" and the newline after it (74 tokens for the app prompt, as
    /// on the Mac).
    func sinks(promptTokens: [Int], imEndId: Int?) -> Int {
        switch method {
        case .baseline, .mla:
            return 0
        case .window:
            return Self.plainSinks
        case .windowSys:
            guard let imEndId, let i = promptTokens.firstIndex(of: imEndId) else {
                return Self.plainSinks
            }
            return min(i + 2, budget - 1)
        }
    }

    func makeCache(model: any LanguageModel, promptTokens: [Int], imEndId: Int?) -> [KVCache] {
        let base = model.newCache(parameters: nil)
        guard method.usesWindow else { return base }
        let s = sinks(promptTokens: promptTokens, imEndId: imEndId)
        return base.map { _ in SinkWindowCache(budget: budget, sinks: s) }
    }
}
