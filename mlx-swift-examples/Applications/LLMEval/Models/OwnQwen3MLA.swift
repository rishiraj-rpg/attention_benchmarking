//
//  OwnQwen3MLA.swift
//  LLMEval
//
//  Qwen3 with Multi-head Latent Attention, converted from the stock GQA-8 checkpoint with TransMLA
//  (TransMLA side experiment, results/transmla/SUMMARY.md). Port of `MLAAttention` (absorbed form,
//  `fast` decode path) in python/transmla/mla.py; the weights come from python/transmla/export.py
//  (model_type "qwen3_mla"). Everything except the attention is identical to OwnQwen3.swift.
//
//  Per layer: stock q_proj / q_norm / k_proj / k_norm / o_proj (4-bit, quantized by the loader as
//  usual) plus four new 8-bit matrices that the loader does not touch:
//    k_down (r+64 x 1024)  on the k_norm output  -> [c_k (r) ; k_rope (64)]
//    v_down (r x 2048)     on the layer input     -> c_v (r)         (replaces v_proj)
//    q_up   (16 x (r+64) x 128), per head, on the q_norm output -> [q_c (r) ; q_rope (64)]
//    v_up   (16 x 128 x r), per head                            -> head output (128)
//  Cache per token: latent c = c_k + c_v (r = 512) as "keys" and RoPE'd k_rope (64) as "values" of
//  a standard KVCacheSimple (one head each): 576 values per token per layer vs 2048 for GQA-8.
//  The MLA part runs in float16 (mla_compute_dtype), the rest in the model dtype (bfloat16).
//
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

/// Quantized matrix (affine, `bits`, `groupSize`) that is called directly: one matrix
/// (`quantizedMM`) or a stack of per-head matrices applied to the head axis -3 of x
/// (`gatherQuantizedMM`). Not a `Linear`, so the loader's quantization pass leaves it alone.
final class MLAQuantMatrix: Module {
    @ParameterInfo(key: "weight") var weight: MLXArray
    @ParameterInfo(key: "scales") var scales: MLXArray
    @ParameterInfo(key: "biases") var biases: MLXArray

    let heads: Int?
    let bits: Int
    let groupSize: Int

    init(heads: Int?, outDim: Int, inDim: Int, bits: Int, groupSize: Int, dtype: DType) {
        self.heads = heads
        self.bits = bits
        self.groupSize = groupSize
        let lead = heads.map { [$0] } ?? []
        _weight.wrappedValue = MLXArray.zeros(lead + [outDim, inDim * bits / 32], dtype: .uint32)
        _scales.wrappedValue = MLXArray.zeros(lead + [outDim, inDim / groupSize], dtype: dtype)
        _biases.wrappedValue = MLXArray.zeros(lead + [outDim, inDim / groupSize], dtype: dtype)
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        if let heads {
            let idx = MLXArray((0 ..< heads).map { Int32($0) })
            return gatherQuantizedMM(
                x, weight, scales: scales, biases: biases, rhsIndices: idx, transpose: true,
                groupSize: groupSize, bits: bits)
        }
        return quantizedMM(
            x, weight, scales: scales, biases: biases, transpose: true, groupSize: groupSize,
            bits: bits)
    }
}

class OwnQwen3MLAAttention: Module {
    let args: OwnQwen3Configuration
    let mla: OwnQwen3MLAConfiguration
    let scale: Float
    let computeDType: DType

    @ModuleInfo(key: "q_proj") var wq: Linear
    @ModuleInfo(key: "k_proj") var wk: Linear
    @ModuleInfo(key: "o_proj") var wo: Linear

    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    @ModuleInfo(key: "k_down") var kDown: MLAQuantMatrix
    @ModuleInfo(key: "v_down") var vDown: MLAQuantMatrix
    @ModuleInfo(key: "q_up") var qUp: MLAQuantMatrix
    @ModuleInfo(key: "v_up") var vUp: MLAQuantMatrix

    /// 1/theta of the kept RoPE pairs (MLXFast.RoPE `freqs`).
    @ParameterInfo(key: "rope_freqs") var ropeFreqs: MLXArray

    init(_ args: OwnQwen3Configuration, _ mla: OwnQwen3MLAConfiguration) {
        self.args = args
        self.mla = mla
        let dim = args.hiddenSize
        let heads = args.attentionHeads
        let kvHeads = args.kvHeads
        let headDim = args.headDim
        self.scale = pow(Float(headDim), -0.5)
        self.computeDType = mla.computeDType == "float16" ? .float16 : .bfloat16

        _wq.wrappedValue = Linear(dim, heads * headDim, bias: false)
        _wk.wrappedValue = Linear(dim, kvHeads * headDim, bias: false)
        _wo.wrappedValue = Linear(heads * headDim, dim, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: args.rmsNormEps)

        let r = mla.kvRank
        let rope = mla.ropeDim
        let (b, gs, dt) = (mla.bits, mla.groupSize, computeDType)
        _kDown.wrappedValue = MLAQuantMatrix(
            heads: nil, outDim: r + rope, inDim: kvHeads * headDim, bits: b, groupSize: gs, dtype: dt)
        _vDown.wrappedValue = MLAQuantMatrix(
            heads: nil, outDim: r, inDim: dim, bits: b, groupSize: gs, dtype: dt)
        _qUp.wrappedValue = MLAQuantMatrix(
            heads: heads, outDim: r + rope, inDim: headDim, bits: b, groupSize: gs, dtype: dt)
        _vUp.wrappedValue = MLAQuantMatrix(
            heads: heads, outDim: headDim, inDim: r, bits: b, groupSize: gs, dtype: dt)
        _ropeFreqs.wrappedValue = MLXArray.zeros([rope / 2], dtype: .float32)
    }

    private func applyRope(_ x: MLXArray, offset: Int) -> MLXArray {
        // x (..., 64) = [re 32 | im 32]; dim j pairs with j + 32 (traditional = false)
        MLXFast.RoPE(
            x, dimensions: mla.ropeDim, traditional: false, base: nil, scale: 1.0, offset: offset,
            freqs: ropeFreqs)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        let (B, L) = (x.dim(0), x.dim(1))
        let r = mla.kvRank
        let dt = x.dtype
        let cd = computeDType

        let q = qNorm(wq(x).reshaped(B, L, args.attentionHeads, -1)).transposed(0, 2, 1, 3)
            .asType(cd)                                                    // (B,16,L,128)
        let kn = kNorm(wk(x).reshaped(B, L, args.kvHeads, -1)).reshaped(B, L, -1).asType(cd)
        let ql = qUp(q)                                                    // (B,16,L,r+64)
        let kl = kDown(kn)                                                 // (B,L,r+64)
        var c = (kl[.ellipsis, ..<r] + vDown(x.asType(cd))).expandedDimensions(axis: 1)  // (B,1,L,r)

        let offset = cache?.offset ?? 0
        var kRope = applyRope(kl[.ellipsis, r...].expandedDimensions(axis: 1), offset: offset)
        let qC = ql[.ellipsis, ..<r]
        let qRope = applyRope(ql[.ellipsis, r...], offset: offset)
        if let cache {
            (c, kRope) = cache.update(keys: c, values: kRope)
        }
        let T = c.dim(2)

        // Score matmuls in the compute dtype (no float32 copy of the cache), softmax in float32
        var s =
            (matmul(qC, c.swappedAxes(-1, -2)) + matmul(qRope, kRope.swappedAxes(-1, -2)))
            .asType(.float32) * scale                                      // (B,16,L,T)
        switch mask {
        case .causal:
            s = which(createCausalMask(n: L, offset: T - L), s, MLXArray(-Float.infinity))
        case .array(let m):
            s = m.dtype == .bool ? which(m, s, MLXArray(-Float.infinity)) : s + m.asType(.float32)
        default:
            if L > 1 {
                s = which(createCausalMask(n: L, offset: T - L), s, MLXArray(-Float.infinity))
            }
        }
        let p = softmax(s, axis: -1).asType(c.dtype)
        let o = vUp(matmul(p, c))                                          // (B,16,L,128)
        return wo(o.transposed(0, 2, 1, 3).reshaped(B, L, -1).asType(dt))
    }
}

class OwnQwen3MLATransformerBlock: Module {
    @ModuleInfo(key: "self_attn") var attention: OwnQwen3MLAAttention
    let mlp: OwnQwen3MLP

    @ModuleInfo(key: "input_layernorm") var inputLayerNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postAttentionLayerNorm: RMSNorm

    init(_ args: OwnQwen3Configuration, _ mla: OwnQwen3MLAConfiguration) {
        _attention.wrappedValue = OwnQwen3MLAAttention(args, mla)
        self.mlp = OwnQwen3MLP(dimensions: args.hiddenSize, hiddenDimensions: args.intermediateSize)
        _inputLayerNorm.wrappedValue = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
        _postAttentionLayerNorm.wrappedValue = RMSNorm(
            dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    func callAsFunction(
        _ x: MLXArray, mask: MLXFast.ScaledDotProductAttentionMaskMode, cache: KVCache?
    ) -> MLXArray {
        var r = attention(inputLayerNorm(x), mask: mask, cache: cache)
        let h = x + r
        r = mlp(postAttentionLayerNorm(h))
        return h + r
    }
}

public class OwnQwen3MLAModelInner: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding

    fileprivate let layers: [OwnQwen3MLATransformerBlock]
    let norm: RMSNorm

    init(_ args: OwnQwen3Configuration, _ mla: OwnQwen3MLAConfiguration) {
        precondition(args.vocabularySize > 0)
        _embedTokens.wrappedValue = Embedding(
            embeddingCount: args.vocabularySize, dimensions: args.hiddenSize)
        self.layers = (0 ..< args.hiddenLayers).map { _ in OwnQwen3MLATransformerBlock(args, mla) }
        self.norm = RMSNorm(dimensions: args.hiddenSize, eps: args.rmsNormEps)
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]? = nil) -> MLXArray {
        var h = embedTokens(inputs)
        let mask = createAttentionMask(h: h, cache: cache?.first)
        for (i, layer) in layers.enumerated() {
            h = layer(h, mask: mask, cache: cache?[i])
        }
        return norm(h)
    }
}

public class OwnQwen3MLAModel: Module, LLMModel, KVCacheDimensionProvider {
    public let vocabularySize: Int
    /// One "head" per layer cache: keys = latent c (r), values = k_rope (64).
    public let kvHeads: [Int]

    public let model: OwnQwen3MLAModelInner
    let configuration: OwnQwen3Configuration

    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    public init(_ args: OwnQwen3Configuration, _ mla: OwnQwen3MLAConfiguration) {
        self.configuration = args
        self.vocabularySize = args.vocabularySize
        self.kvHeads = (0 ..< args.hiddenLayers).map { _ in 1 }
        self.model = OwnQwen3MLAModelInner(args, mla)
        if !args.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(args.hiddenSize, args.vocabularySize, bias: false)
        }
    }

    public func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        var out = model(inputs, cache: cache)
        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var weights = weights
        if configuration.tieWordEmbeddings {
            weights["lm_head.weight"] = nil
        }
        return weights
    }

    /// Creator for the "qwen3_mla" model type (config.json written by python/transmla/export.py).
    static func create(_ data: Data) throws -> OwnQwen3MLAModel {
        let decoder = JSONDecoder.json5()
        return OwnQwen3MLAModel(
            try decoder.decode(OwnQwen3Configuration.self, from: data),
            try decoder.decode(OwnQwen3MLAConfiguration.self, from: data))
    }
}

/// MLA settings from config.json (python/transmla/export.py).
public struct OwnQwen3MLAConfiguration: Codable, Sendable {
    var kvRank: Int
    var ropeDim: Int
    var bits: Int
    var groupSize: Int
    var computeDType: String

    enum CodingKeys: String, CodingKey {
        case kvRank = "mla_kv_rank"
        case ropeDim = "mla_rope_dim"
        case bits = "mla_bits"
        case groupSize = "mla_group_size"
        case computeDType = "mla_compute_dtype"
    }
}

// MARK: - LoRA (required by LLMModel; not used)

extension OwnQwen3MLAModel: LoRAModel {
    public var loraLayers: [Module] {
        model.layers
    }
}
