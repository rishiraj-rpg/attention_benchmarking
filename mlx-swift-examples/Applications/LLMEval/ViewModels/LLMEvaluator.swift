// Copyright © 2025 Apple Inc.

import Hub
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import Metal
import SwiftUI
import Tokenizers

@Observable
@MainActor
class LLMEvaluator {

    var running = false

    var includeWeatherTool = false
    var enableThinking = false
    var maxTokens = 2048

    var prompt = ""
    var output = ""
    var modelInfo = ""

    // Download progress tracking
    var downloadProgress: Double?
    var totalSize: String?

    // Performance metrics
    var tokensPerSecond: Double = 0.0
    var timeToFirstToken: Double = 0.0
    var promptLength: Int = 0
    var totalTokens: Int = 0
    var totalTime: Double = 0.0

    // Track if generation was truncated due to hitting max tokens
    var wasTruncated: Bool = false

    // Reply suggestions
    var thread = ""
    var replies: [String] = []
    var replyStats: ReplyStats?
    var replyError: String?
    var attentionMethod = AttentionMethod.dense

    // Timer for tracking TTFT in real-time
    private var ttftTimer: Timer?
    private var generationStartTime: TimeInterval = 0

    // Timer for tracking tokens/sec and total time in real-time
    private var generationTimer: Timer?
    private var firstTokenTime: TimeInterval = 0

    /// This controls which model loads.
    //  var modelConfiguration = LLMRegistry.qwen3_8b_4bit
    //  var modelConfiguration = LLMRegistry.qwen3_0_6b_4bit
    var modelConfiguration = LLMRegistry.qwen3_1_7b_4bit

    /// Parameters controlling the generation output (max tokens and temperature).
    var generateParameters: GenerateParameters {
        GenerateParameters(maxTokens: maxTokens, temperature: 0.6)
    }

    /// A task responsible for handling the generation process.
    var generationTask: Task<Void, Error>?

    /// Tool executor for function calling
    private let toolExecutor = ToolExecutor()

    enum LoadState {
        case idle
        case loading
        case loaded(ModelContainer)
    }

    var loadState = LoadState.idle

    var isLoading: Bool {
        if case .loading = loadState {
            return true
        }
        return false
    }

    /// Short model name extracted from the full model ID.
    private var modelName: String {
        modelConfiguration.name.components(separatedBy: "/").last ?? modelConfiguration.name
    }

    /// Load and return the model. Can be called multiple times; subsequent calls return the cached model.
    func load() async throws -> ModelContainer {
        while true {
            switch loadState {
            case .idle:
                return try await performLoad()

            case .loading:
                // Already loading, wait and retry
                try await Task.sleep(for: .milliseconds(100))

            case .loaded(let modelContainer):
                return modelContainer
            }
        }
    }

    private func performLoad() async throws -> ModelContainer {
        loadState = .loading
        modelInfo = "Downloading \(modelName)..."
        downloadProgress = 0.0

        Memory.cacheLimit = 20 * 1024 * 1024

        do {
            let downloader = #hubDownloader()

            let resolved = try await resolve(
                configuration: modelConfiguration, from: downloader, useLatest: false
            ) { [weak self] progress in
                Task { @MainActor in
                    self?.updateDownloadProgress(progress)
                }
            }

            // Verify the download succeeded by checking for model files
            let fileManager = FileManager.default
            let directoryExists = fileManager.fileExists(atPath: resolved.modelDirectory.path)
            let contents =
                (try? fileManager.contentsOfDirectory(atPath: resolved.modelDirectory.path)) ?? []
            let hasSafetensors = contents.contains { $0.hasSuffix(".safetensors") }

            if !directoryExists || !hasSafetensors {
                throw NSError(
                    domain: "LLMEvaluator",
                    code: -1,
                    userInfo: [
                        NSLocalizedDescriptionKey:
                            "Model download failed. Please check your network connection and try again."
                    ]
                )
            }

            modelInfo = "Loading \(modelName)..."
            downloadProgress = nil
            totalSize = nil

            let modelContainer = try await LLMModelFactory.shared.loadContainer(
                from: resolved.modelDirectory,
                using: #huggingFaceTokenizerLoader())

            let numParams = await modelContainer.perform { $0.model.numParameters() }

            self.prompt = PresetPrompts.all[0].prompt
            self.modelInfo = formatModelInfo(name: modelConfiguration.name, parameters: numParams)
            loadState = .loaded(modelContainer)
            return modelContainer

        } catch {
            resetLoadingState()
            throw error
        }
    }

    private func updateDownloadProgress(_ progress: Progress) {
        modelInfo = "Downloading \(modelName) (\(Int(progress.fractionCompleted * 100))%)"
        downloadProgress = progress.fractionCompleted

        // Get file count info
        if progress.totalUnitCount > 0 && progress.totalUnitCount < 100 {
            totalSize = "File \(progress.completedUnitCount + 1) of \(progress.totalUnitCount)"
        } else if progress.totalUnitCount > 0 {
            totalSize =
                "\(formatBytes(progress.completedUnitCount)) of \(formatBytes(progress.totalUnitCount))"
        } else {
            totalSize = nil
        }
    }

    private func resetLoadingState() {
        loadState = .idle
        downloadProgress = nil
        totalSize = nil
    }

    private func formatModelInfo(name: String, parameters: Int) -> String {
        // Extract model name from full ID (e.g., "mlx-community/Qwen3-8B-4bit" -> "Qwen3-8B-4bit")
        let modelName = name.components(separatedBy: "/").last ?? name

        // Format parameter count (convert millions to billions if appropriate)
        let paramMillions = parameters / (1024 * 1024)
        let paramString: String
        if paramMillions >= 1000 {
            let paramBillions = Double(paramMillions) / 1000.0
            paramString = String(format: "%.1fB", paramBillions)
        } else {
            paramString = "\(paramMillions)M"
        }

        return "\(modelName) • \(paramString) parameters"
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let formatter = ByteCountFormatter()
        formatter.allowedUnits = [.useMB, .useGB]
        formatter.countStyle = .file
        return formatter.string(fromByteCount: bytes)
    }

    private func generate(prompt: String, toolResult: String? = nil) async {
        // Only clear output if this is a fresh generation (not a tool continuation)
        if toolResult == nil {
            self.output = ""
            // Reset metrics at start
            self.totalTokens = 0
            self.tokensPerSecond = 0.0
            self.promptLength = 0
            self.timeToFirstToken = 0.0
            self.totalTime = 0.0
            self.wasTruncated = false

            // Start the real-time TTFT timer
            generationStartTime = Date.timeIntervalSinceReferenceDate
            ttftTimer?.invalidate()
            ttftTimer = Timer.scheduledTimer(withTimeInterval: 0.01, repeats: true) {
                [weak self] _ in
                guard let self = self else { return }
                Task { @MainActor in
                    let elapsed = Date.timeIntervalSinceReferenceDate - self.generationStartTime
                    self.timeToFirstToken = elapsed * 1000  // Convert to ms
                }
            }
        }

        var chat: [Chat.Message] = [
            .system("You are a helpful assistant"),
            .user(prompt),
        ]

        if let toolResult {
            chat.append(.tool(toolResult))
        }

        let userInput = UserInput(
            chat: chat,
            tools: includeWeatherTool ? toolExecutor.allToolSchemas : nil,
            additionalContext: ["enable_thinking": enableThinking]
        )

        do {
            let modelContainer = try await load()

            // Capture parameters on MainActor before entering perform block
            let parameters = generateParameters

            // Seed random generator to ensure varied output each generation
            MLXRandom.seed(UInt64(Date.timeIntervalSinceReferenceDate * 1000))

            let lmInput = try await modelContainer.prepare(input: userInput)
            let promptTokenCount = lmInput.text.tokens.size
            let start = Date.timeIntervalSinceReferenceDate
            let stream = try await modelContainer.generate(input: lmInput, parameters: parameters)

            var iterator = stream.makeAsyncIterator()
            if let first = await iterator.next() {
                let firstTick = Date.timeIntervalSinceReferenceDate
                let promptTime = firstTick - start

                // Update TTFT and prompt length
                Task { @MainActor in
                    self.ttftTimer?.invalidate()
                    self.ttftTimer = nil
                    self.timeToFirstToken = promptTime * 1000  // Convert to ms
                    self.promptLength = promptTokenCount

                    // Start real-time generation metrics tracking
                    self.firstTokenTime = Date.timeIntervalSinceReferenceDate
                    self.generationTimer?.invalidate()
                    self.generationTimer = Timer.scheduledTimer(
                        withTimeInterval: 0.1, repeats: true
                    ) { [weak self] _ in
                        guard let self = self else { return }
                        Task { @MainActor in
                            let elapsed =
                                Date.timeIntervalSinceReferenceDate - self.firstTokenTime
                            if elapsed > 0 && self.totalTokens > 0 {
                                self.tokensPerSecond = Double(self.totalTokens) / elapsed
                                self.totalTime = elapsed
                            }
                        }
                    }
                }

                var generateTokens: Double = 1
                var pendingToolCall: ToolCall?

                // Check if first token is a tool call
                if let toolCall = first.toolCall {
                    pendingToolCall = toolCall
                } else if let chunk = first.chunk {
                    if !chunk.isEmpty {
                        Task { @MainActor [chunk] in
                            self.output += chunk
                            self.totalTokens += 1
                        }
                    }
                }

                // Only continue iterating if we haven't hit a tool call
                if pendingToolCall == nil {
                    while let next = await iterator.next() {
                        // Check for tool calls
                        if let toolCall = next.toolCall {
                            pendingToolCall = toolCall
                            break
                        }

                        // Handle text chunks
                        if let chunk = next.chunk {
                            if !chunk.isEmpty {
                                Task { @MainActor [chunk] in
                                    self.output += chunk
                                    self.totalTokens += 1
                                }
                                generateTokens += 1
                            }
                        }
                    }
                }
                let secondTick = Date.timeIntervalSinceReferenceDate
                let generateTime = secondTick - firstTick
                let generateTps = generateTokens / generateTime

                Task { @MainActor in
                    self.generationTimer?.invalidate()
                    self.generationTimer = nil
                    self.tokensPerSecond = generateTps
                    self.totalTime = generateTime

                    // Check if generation was truncated due to max tokens
                    if self.totalTokens >= parameters.maxTokens ?? Int.max {
                        self.wasTruncated = true
                    }
                }

                // Handle tool call if one was made
                if let toolCall = pendingToolCall {
                    await self.executeToolAndContinue(
                        toolCall: toolCall, originalPrompt: prompt)
                }
            }

        } catch {
            ttftTimer?.invalidate()
            ttftTimer = nil
            generationTimer?.invalidate()
            generationTimer = nil
            output = "Failed: \(error)"
        }
    }

    private func executeToolAndContinue(toolCall: ToolCall, originalPrompt: String) async {
        // Show tool execution in output
        self.output += "\n\n[Executing tool: \(toolCall.function.name)...]\n\n"

        let result: String
        do {
            result = try await toolExecutor.execute(toolCall)
        } catch {
            result = "Error executing tool: \(error.localizedDescription)"
        }

        // Continue generation with tool result
        await generate(prompt: originalPrompt, toolResult: result)
    }

    func generate() {
        guard !running else { return }

        let currentPrompt = prompt
        guard !currentPrompt.isEmpty else { return }

        generationTask = Task {
            running = true
            await generate(prompt: currentPrompt)
            prompt = ""
            running = false
        }
    }

    /// Generate three suggested replies to the pasted thread.
    func suggestReplies() {
        guard !running else { return }
        let thread = self.thread
        guard !thread.isEmpty else { return }

        generationTask = Task {
            running = true
            replyError = nil
            do {
                let modelContainer = try await load()
                let result = try await ReplyGenerator.generate(
                    container: modelContainer, thread: thread)
                replies = result.replies
                replyStats = result.stats
            } catch {
                replyError = "Failed: \(error)"
            }
            running = false
        }
    }

    func cancelGeneration() {
        generationTask?.cancel()
        ttftTimer?.invalidate()
        ttftTimer = nil
        generationTimer?.invalidate()
        generationTimer = nil
        running = false
    }
}

// MARK: - Reply suggestions

enum AttentionMethod: String, CaseIterable, Identifiable {
    case dense = "Dense"
    var id: Self { self }
}

struct ReplyStats: Sendable {
    var promptTokens = 0
    var ttftMs = 0.0
    var itlMedianMs = 0.0
    var itlP95Ms = 0.0
    /// generated tokens across all replies (excluding the first, which comes from prefill) / decode time
    var decodeTokensPerSec = 0.0
    var totalMs = 0.0
    var kvCacheBytes = 0
    var peakMemoryBytes = 0
    var thinkingLeaked = false
}

struct ReplyResult: Sendable {
    var replies: [String]
    var stats: ReplyStats
}

/// One prompt for a single short reply, prefilled once, then sampled `numReplies` times as a batch
/// that shares the prefilled KV cache.
enum ReplyGenerator {

    static let systemPrompt = """
        You are texting a friend. Reply to their last message in one short, casual text message.

        Example 1
        Friend: Want to grab lunch tomorrow?
        You: Sure! Noon works for me.

        Example 2
        Friend: I failed my driving test again.
        You: Ugh, I'm sorry. You'll get it next time!
        """

    /// Split a pasted thread into chat turns: `Them:` lines -> user, `Me:` lines -> assistant.
    /// Unlabeled lines continue the current turn (or start a `Them` turn); consecutive lines
    /// from the same speaker are merged into one turn.
    static func chatTurns(from thread: String) -> [Chat.Message] {
        var turns: [(isMe: Bool, text: String)] = []
        for rawLine in thread.components(separatedBy: .newlines) {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            guard !line.isEmpty else { continue }

            var isMe: Bool?
            var text = line
            for (prefix, me) in [("me:", true), ("them:", false)]
            where line.lowercased().hasPrefix(prefix) {
                isMe = me
                text = String(line.dropFirst(prefix.count)).trimmingCharacters(in: .whitespaces)
            }

            let speaker = isMe ?? turns.last?.isMe ?? false
            if let last = turns.last, last.isMe == speaker {
                turns[turns.count - 1].text += "\n" + text
            } else {
                turns.append((speaker, text))
            }
        }
        return turns.map { $0.isMe ? .assistant($0.text) : .user($0.text) }
    }

    static func generate(
        container: ModelContainer, thread: String,
        numReplies: Int = 3, maxTokens: Int = 60, batchReplies: Bool = false,
        temperature: Float = 0.7, topP: Float = 0.8, topK: Int = 20,
        prefillStepSize: Int = 512
    ) async throws -> ReplyResult {
        let input = UserInput(
            chat: [.system(systemPrompt)] + chatTurns(from: thread),
            additionalContext: ["enable_thinking": false]
        )
        let lmInput = try await container.prepare(input: input)

        return try await container.perform(nonSendable: lmInput) { context, lmInput in
            let model = context.model
            let tokenizer = context.tokenizer

            var eosIds = context.configuration.eosTokenIds
            if let id = tokenizer.eosTokenId { eosIds.insert(id) }
            for token in context.configuration.extraEOSTokens.union(["<|im_end|>"]) {
                if let id = tokenizer.convertTokenToId(token) { eosIds.insert(id) }
            }

            let sampler: LogitSampler =
                temperature == 0
                ? ArgMaxSampler() : TopPSampler(temperature: temperature, topP: topP, topK: topK)
            let promptTokens = lmInput.text.tokens
            let promptLength = promptTokens.dim(0)

            // Debug: show the exact prompt the model sees (chat template applied, special tokens kept)
            let promptIds = promptTokens.asType(.int32).asArray(Int32.self).map { Int($0) }
            print("=== PROMPT (\(promptLength) tokens) ===\n\(tokenizer.decode(tokenIds: promptIds))\n=== END PROMPT ===")

            Memory.clearCache()
            Memory.peakMemory = 0
            let start = Date.timeIntervalSinceReferenceDate

            // Prefill once (batch 1), in chunks like mlx-lm
            var cache = model.newCache(parameters: nil)
            var offset = 0
            while promptLength - offset > prefillStepSize {
                let chunk = promptTokens[offset ..< offset + prefillStepSize]
                _ = model(chunk.expandedDimensions(axis: 0), cache: cache)
                eval(cache.flatMap { $0.state })
                offset += prefillStepSize
            }
            let prefillLogits = model(
                promptTokens[offset ..< promptLength].expandedDimensions(axis: 0), cache: cache)

            let lastLogits = prefillLogits[0..., -1, 0...]
            eval([lastLogits] + cache.flatMap { $0.state })

            var tokens = Array(repeating: [Int](), count: numReplies)
            var done = Array(repeating: false, count: numReplies)
            var decodeTokens = 0
            var itl: [Double] = []
            var firstTokenTime: TimeInterval?

            /// Record sampled token ids; `rows[j]` is the reply that batch row j belongs to.
            func accept(_ y: MLXArray, rows: [Int]) -> Int {
                var accepted = 0
                let ids = y.asType(.int32).asArray(Int32.self)
                for (j, row) in rows.enumerated() where !done[row] {
                    if eosIds.contains(Int(ids[j])) {
                        done[row] = true
                    } else {
                        tokens[row].append(Int(ids[j]))
                        accepted += 1
                    }
                }
                return accepted
            }

            /// Decode the replies in `rows` as one batch, using `cache` (batch size == rows.count).
            func decode(cache: [KVCache], rows: [Int]) {
                var y = sampler.sample(
                    logits: repeated(lastLogits, count: rows.count, axis: 0))
                eval(y)
                if firstTokenTime == nil { firstTokenTime = Date.timeIntervalSinceReferenceDate }
                _ = accept(y, rows: rows)

                var step = 1
                while step < maxTokens && rows.contains(where: { !done[$0] }) {
                    let t0 = Date.timeIntervalSinceReferenceDate
                    let logits = model(y.expandedDimensions(axis: 1), cache: cache)
                    y = sampler.sample(logits: logits[0..., -1, 0...])
                    eval(y)
                    itl.append((Date.timeIntervalSinceReferenceDate - t0) * 1000)
                    decodeTokens += accept(y, rows: rows)
                    step += 1
                }
            }

            if batchReplies {
                // Share the prefilled cache across the batch of replies
                for i in cache.indices {
                    cache[i].state = cache[i].state.map { repeated($0, count: numReplies, axis: 0) }
                }
                decode(cache: cache, rows: Array(0 ..< numReplies))
            } else {
                // One reply at a time (batch 1), each from its own copy of the prefilled cache
                for row in 0 ..< numReplies {
                    decode(cache: cache.map { $0.copy() }, rows: [row])
                }
            }
            let end = Date.timeIntervalSinceReferenceDate
            let firstTick = firstTokenTime ?? end

            var replies: [String] = []
            var thinkingLeaked = false
            for ids in tokens {
                let text = tokenizer.decode(tokenIds: ids)
                if text.contains("<think>") || text.contains("</think>") { thinkingLeaked = true }
                replies.append(text.trimmingCharacters(in: .whitespacesAndNewlines))
            }

            let sortedItl = itl.sorted()
            func percentile(_ p: Double) -> Double {
                guard !sortedItl.isEmpty else { return 0 }
                let index = Int((Double(sortedItl.count - 1) * p).rounded())
                return sortedItl[index]
            }
            let decodeTime = end - firstTick

            let stats = ReplyStats(
                promptTokens: promptLength,
                ttftMs: (firstTick - start) * 1000,
                itlMedianMs: percentile(0.5),
                itlP95Ms: percentile(0.95),
                decodeTokensPerSec: decodeTime > 0 ? Double(decodeTokens) / decodeTime : 0,
                totalMs: (end - start) * 1000,
                kvCacheBytes: cache.flatMap { $0.state }.reduce(0) { $0 + $1.nbytes },
                peakMemoryBytes: Memory.peakMemory,
                thinkingLeaked: thinkingLeaked
            )
            return ReplyResult(replies: replies, stats: stats)
        }
    }
}
