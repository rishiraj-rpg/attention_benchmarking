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
    var attentionMethod = AttentionMethod.baseline
    /// KV budget (keys per layer and KV head, sinks included) for the Window methods.
    var windowBudget = 1024
    /// Which KV cache reply runs use (method + budget).
    var cacheConfig: CacheConfig { CacheConfig(method: attentionMethod, budget: windowBudget) }

    /// Which Qwen3 code runs: our copy `OwnQwen3Model` (default) or stock MLXLLM `Qwen3Model`.
    var modelImpl = ModelImpl.owned
    /// Which checkpoint the Weights picker selects: stock GQA-8 (downloaded) or GQA-4 (bundled).
    var weights = ModelWeights.gqa8
    /// Separate Model picker: stock Qwen3-1.7B checkpoints (other pickers apply) or the pruned SFT
    /// model (GQA-8 attention, own copy; Baseline / Window / Window+sys; MLA, Model code, Weights locked).
    var modelFamily = ModelFamily.stock
    /// The checkpoint that actually loads: the MLA model when the MLA method is selected, else the
    /// pruned SFT model when chosen in the Model picker, else the Weights picker's selection.
    var activeWeights: ModelWeights {
        if attentionMethod == .mla { return .mla }
        return modelFamily == .prunedSFT ? .prunedSFT : weights
    }
    /// Class name of the loaded model, shown in the UI and written to the benchmark CSV.
    var modelClass = ""

    // Benchmark
    var benchmarkRunning = false
    var benchmarkProgress: String?
    var benchmarkCSV: URL?
    /// Report written by the stock-vs-owned equivalence check.
    var reportFile: URL?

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

    /// Short model name (CSV `model` column, file names): the loaded weights, else the selected ones.
    private var modelName: String {
        switch loadedWeights ?? activeWeights {
        case .gqa8:
            modelConfiguration.name.components(separatedBy: "/").last ?? modelConfiguration.name
        case .gqa4Distilled, .mla, .prunedSFT:
            (loadedWeights ?? activeWeights).folderName ?? ""
        }
    }

    /// Implementation and weights of the currently loaded model (nil when nothing is loaded).
    private var loadedImpl: ModelImpl?
    private var loadedWeights: ModelWeights?

    /// Load and return the model selected in `modelImpl`. Can be called multiple times; subsequent
    /// calls return the cached model, or reload if the selected implementation changed.
    func load() async throws -> ModelContainer {
        try await load(impl: modelImpl)
    }

    private func load(impl: ModelImpl) async throws -> ModelContainer {
        while true {
            switch loadState {
            case .idle:
                return try await performLoad(impl: impl)

            case .loading:
                // Already loading, wait and retry
                try await Task.sleep(for: .milliseconds(100))

            case .loaded(let modelContainer):
                if loadedImpl == impl && loadedWeights == activeWeights { return modelContainer }
                // Other implementation or weights requested: drop this model first (one model in memory)
                loadState = .idle
                loadedImpl = nil
                loadedWeights = nil
                Memory.clearCache()
            }
        }
    }

    private func performLoad(impl: ModelImpl) async throws -> ModelContainer {
        loadState = .loading
        modelInfo = activeWeights == .gqa8 ? "Downloading \(modelName)..." : "Loading \(modelName)..."
        downloadProgress = activeWeights == .gqa8 ? 0.0 : nil

        Memory.cacheLimit = 20 * 1024 * 1024

        do {
            let modelDirectory: URL
            let loadingWeights = activeWeights
            if loadingWeights != .gqa8 {
                modelDirectory = try loadingWeights.bundledDirectory()
            } else {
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
                modelDirectory = resolved.modelDirectory
            }

            modelInfo = "Loading \(modelName)..."
            downloadProgress = nil
            totalSize = nil

            // Point the "qwen3" model type at the chosen implementation before loading
            await impl.register()

            let modelContainer = try await LLMModelFactory.shared.loadContainer(
                from: modelDirectory,
                using: #huggingFaceTokenizerLoader())

            let numParams = await modelContainer.perform { $0.model.numParameters() }
            let loadedClass = await modelContainer.perform { String(describing: type(of: $0.model)) }
            let kvHeads = await modelContainer.perform {
                ($0.model as? KVCacheDimensionProvider)?.kvHeads.first ?? 0
            }

            self.prompt = PresetPrompts.all[0].prompt
            self.modelClass = loadedClass
            self.modelInfo =
                "\(loadingWeights.label) (\(kvHeads) KV heads) • "
                + formatModelInfo(name: modelName, parameters: numParams)
                + " • \(loadedClass)"
            loadedImpl = impl
            loadedWeights = loadingWeights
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
                    container: modelContainer, thread: thread, cacheConfig: cacheConfig)
                replies = result.replies
                replyStats = result.stats
            } catch {
                replyError = "Failed: \(error)"
            }
            running = false
        }
    }

    /// Run every bundled DailyDialog thread (`dailydialog_buckets.json`) through `ReplyGenerator`
    /// and write one CSV row per run to Documents. `threadsPerBucket` limits the run (smoke test).
    func runBenchmark(threadsPerBucket: Int? = nil, bucketPause: Duration = .seconds(30)) {
        guard !running else { return }

        generationTask = Task {
            running = true
            benchmarkRunning = true
            replyError = nil
            benchmarkCSV = nil
            setIdleTimerDisabled(true)
            do {
                try await benchmark(threadsPerBucket: threadsPerBucket, bucketPause: bucketPause)
            } catch is CancellationError {
                benchmarkProgress = "Stopped (partial CSV kept)"
            } catch {
                replyError = "Benchmark failed: \(error)"
            }
            setIdleTimerDisabled(false)
            benchmarkRunning = false
            running = false
        }
    }

    /// The bundled `dailydialog_buckets.json`.
    private func loadWorkload() throws -> Workload {
        guard
            let workloadURL = Bundle.main.url(
                forResource: "dailydialog_buckets", withExtension: "json")
        else {
            throw NSError(
                domain: "LLMEvaluator", code: -2,
                userInfo: [
                    NSLocalizedDescriptionKey:
                        "dailydialog_buckets.json is not in the app bundle (check its LLMEval target membership in Xcode)"
                ])
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(Workload.self, from: Data(contentsOf: workloadURL))
    }

    private func benchmark(threadsPerBucket: Int?, bucketPause: Duration) async throws {
        let workload = try loadWorkload()

        let modelContainer = try await load()
        let cacheConfig = self.cacheConfig
        let method = cacheConfig.label  // "Baseline", "Window-512", "Window+sys-1024"
        let modelClass = self.modelClass
        let stamp = Date().formatted(.iso8601.year().month().day().time(includingFractionalSeconds: false))
            .replacingOccurrences(of: ":", with: "")
        let csvURL = URL.documentsDirectory.appending(
            path: "bench_\(modelName)_\(method.lowercased())_\(stamp).csv")
        var csv = BenchmarkCSV.header + "\n"
        try csv.write(to: csvURL, atomically: true, encoding: .utf8)
        benchmarkCSV = csvURL

        // Fixed-length decode (ignoreEOS) so timings compare across threads and methods
        func run(_ item: Workload.Item, seed: UInt64) async throws -> ReplyResult {
            try await ReplyGenerator.generate(
                container: modelContainer, thread: item.thread, logPrompt: false, ignoreEOS: true,
                seed: seed, cacheConfig: cacheConfig)
        }

        // Seed depends only on the thread's position in the JSON, so a thread gets the same
        // replies in a smoke test, a full run, and a rerun
        let seeds = Dictionary(
            uniqueKeysWithValues: workload.threads.enumerated().map {
                ($1.id, UInt64(1000 + $0))
            })

        benchmarkProgress = "Warmup"
        _ = try await run(workload.threads[0], seed: 0)

        var runIndex = 0
        for (b, bucket) in workload.buckets.enumerated() {
            let items = workload.threads.filter { $0.bucket == bucket }
                .prefix(threadsPerBucket ?? Int.max)
            for (t, item) in items.enumerated() {
                try Task.checkCancellation()
                let coolWait = try await waitUntilNominal()
                let thermalStart = ProcessInfo.processInfo.thermalState
                benchmarkProgress =
                    "Bucket \(bucket) (\(b + 1)/\(workload.buckets.count)) · thread \(t + 1)/\(items.count)"

                let seed = seeds[item.id] ?? 0
                let result = try await run(item, seed: seed)
                replies = result.replies
                replyStats = result.stats

                csv += BenchmarkCSV.row(
                    model: modelName, method: method, modelClass: modelClass, item: item,
                    result: result, seed: seed,
                    thermalStart: thermalStart, coolWaitSeconds: coolWait) + "\n"
                try csv.write(to: csvURL, atomically: true, encoding: .utf8)
                runIndex += 1
            }
            if b < workload.buckets.count - 1 && bucketPause > .zero {
                benchmarkProgress = "Cooling down before next bucket"
                try await Task.sleep(for: bucketPause)
            }
        }
        benchmarkProgress = "Done: \(runIndex) runs → \(csvURL.lastPathComponent)"
    }

    /// Compare stock MLXLLM `Qwen3Model` with `OwnQwen3Model` on the first thread of the 128 / 1024 /
    /// 4096 buckets: last-position prefill logits, logits at 60 greedy decode steps, and the greedy
    /// tokens. The two models are loaded one at a time. Writes a report to Documents, then reloads
    /// the implementation selected in the UI.
    func runEquivalenceCheck() {
        guard !running else { return }

        generationTask = Task {
            running = true
            benchmarkRunning = true
            replyError = nil
            reportFile = nil
            setIdleTimerDisabled(true)
            do {
                try await equivalenceCheck()
            } catch is CancellationError {
                benchmarkProgress = "Equivalence check stopped"
            } catch {
                replyError = "Equivalence check failed: \(error)"
            }
            setIdleTimerDisabled(false)
            benchmarkRunning = false
            running = false
        }
    }

    private func equivalenceCheck() async throws {
        let workload = try loadWorkload()
        let items = [128, 1024, 4096].compactMap { bucket in
            workload.threads.first { $0.bucket == bucket }
        }
        let tolerance: Float = 1e-5

        var outputs: [ModelImpl: [EquivalenceRun]] = [:]
        for impl in [ModelImpl.stock, .owned] {
            try Task.checkCancellation()
            // load(impl:) drops the other model first, so only one is in memory at a time
            let container = try await load(impl: impl)
            var runs: [EquivalenceRun] = []
            for (i, item) in items.enumerated() {
                try Task.checkCancellation()
                benchmarkProgress =
                    "Equivalence: \(modelClass), thread \(i + 1)/\(items.count) (\(item.id))"
                runs.append(try await EquivalenceRun.make(container: container, thread: item.thread))
            }
            outputs[impl] = runs
        }
        guard let stock = outputs[.stock], let own = outputs[.owned] else { return }

        var pass = true
        var rows: [String] = []
        for (i, item) in items.enumerated() {
            let a = stock[i]
            let b = own[i]
            let lastDiff = EquivalenceRun.maxAbsDiff(a.lastLogits, b.lastLogits)
            let decodeDiff =
                zip(a.stepLogits, b.stepLogits).map { EquivalenceRun.maxAbsDiff($0, $1) }.max() ?? 0
            let sameTokens = a.tokens == b.tokens
            let think = b.text.contains("<think>")
            let ok =
                a.promptTokens == b.promptTokens && sameTokens && !think
                && lastDiff <= tolerance && decodeDiff <= tolerance
            pass = pass && ok
            let reply = b.text.components(separatedBy: "<|im_end|>").first ?? b.text
            rows.append(
                "\(item.id): \(b.promptTokens) prompt tokens | "
                    + "last-pos max Δ \(String(format: "%.2e", lastDiff)) | "
                    + "decode max Δ \(String(format: "%.2e", decodeDiff)) | "
                    + "tokens identical \(sameTokens) | <think> \(think)\n"
                    + "  reply (owned): \(reply.trimmingCharacters(in: .whitespacesAndNewlines))")
        }

        #if DEBUG
            let build = "Debug"
        #else
            let build = "Release"
        #endif
        let stamp = Date().formatted(
            .iso8601.year().month().day().time(includingFractionalSeconds: false)
        ).replacingOccurrences(of: ":", with: "")
        let report =
            [
                "Equivalence check: stock MLXLLM Qwen3Model vs OwnQwen3Model (\(stamp))",
                "RESULT: \(pass ? "PASS" : "FAIL") (max |Δlogit| <= \(tolerance) at the last prompt "
                    + "position and every one of \(EquivalenceRun.greedySteps) greedy steps; "
                    + "tokens identical; no <think>)",
                "model: \(modelName), build: \(build), "
                    + "thermal: \(BenchmarkCSV.thermalName(ProcessInfo.processInfo.thermalState))",
                "models loaded one at a time; prefill in chunks of 512 like ReplyGenerator",
                "",
            ] + rows
        let text = report.joined(separator: "\n") + "\n"
        print(text)

        let url = URL.documentsDirectory.appending(path: "equivalence_\(stamp).txt")
        try text.write(to: url, atomically: true, encoding: .utf8)
        reportFile = url
        benchmarkProgress = "Equivalence \(pass ? "PASS" : "FAIL") → \(url.lastPathComponent)"

        // Back to the implementation selected in the UI
        _ = try await load()
    }

    /// Sliding-window check on the loaded model (use "Own copy"), first thread of the 128 / 1024 /
    /// 4096 buckets, same greedy procedure as the equivalence check:
    ///  A. Window and Window+sys with budget 8192 (>= every prompt + 60 tokens, nothing evicted)
    ///     must equal Baseline: max |Δlogit| <= 1e-5 at the last prompt position and every greedy
    ///     step, identical tokens (CLAUDE.md: budget = full context reproduces Baseline).
    ///  B. Window-256 and Window+sys-256: the cache physically holds min(tokens, 256) entries after
    ///     prefill and after decoding (eviction is real). Divergence from Baseline is reported only.
    func runWindowCheck() {
        guard !running else { return }

        generationTask = Task {
            running = true
            benchmarkRunning = true
            replyError = nil
            reportFile = nil
            setIdleTimerDisabled(true)
            do {
                try await windowCheck()
            } catch is CancellationError {
                benchmarkProgress = "Window check stopped"
            } catch {
                replyError = "Window check failed: \(error)"
            }
            setIdleTimerDisabled(false)
            benchmarkRunning = false
            running = false
        }
    }

    private func windowCheck() async throws {
        let workload = try loadWorkload()
        let items = [128, 1024, 4096].compactMap { bucket in
            workload.threads.first { $0.bucket == bucket }
        }
        let tolerance: Float = 1e-5
        let fullBudget = 8192
        let smallBudget = 256
        let container = try await load()
        let modelClass = self.modelClass

        var pass = true
        var rows: [String] = []
        for (i, item) in items.enumerated() {
            try Task.checkCancellation()
            benchmarkProgress = "Window check: thread \(i + 1)/\(items.count) (\(item.id)), Baseline"
            let base = try await EquivalenceRun.make(container: container, thread: item.thread)
            rows.append("\(item.id): \(base.promptTokens) prompt tokens")

            for method in [AttentionMethod.window, .windowSys] {
                for budget in [fullBudget, smallBudget] {
                    try Task.checkCancellation()
                    let cfg = CacheConfig(method: method, budget: budget)
                    benchmarkProgress =
                        "Window check: thread \(i + 1)/\(items.count) (\(item.id)), \(cfg.label)"
                    let run = try await EquivalenceRun.make(
                        container: container, thread: item.thread, cacheConfig: cfg)
                    let lastDiff = EquivalenceRun.maxAbsDiff(base.lastLogits, run.lastLogits)
                    let firstMismatch = zip(base.tokens, run.tokens).enumerated()
                        .first { $0.element.0 != $0.element.1 }?.offset
                    // Steps with identical inputs: up to and including the first token mismatch
                    let nSame = firstMismatch.map { $0 + 1 } ?? base.stepLogits.count
                    let decodeDiff =
                        zip(base.stepLogits.prefix(nSame), run.stepLogits.prefix(nSame))
                        .map { EquivalenceRun.maxAbsDiff($0, $1) }.max() ?? 0
                    let total = base.promptTokens + EquivalenceRun.greedySteps
                    let ok: Bool
                    let test: String
                    if total <= budget {
                        test = "A (= Baseline)"
                        ok = firstMismatch == nil && lastDiff <= tolerance && decodeDiff <= tolerance
                    } else {
                        test = "B (eviction)"
                        ok =
                            run.cacheTokensAfterPrefill == min(base.promptTokens, budget)
                            && run.cacheTokensAtEnd == min(total, budget)
                    }
                    pass = pass && ok
                    let reply = run.text.components(separatedBy: "<|im_end|>").first ?? run.text
                    rows.append(
                        "  \(cfg.label) [\(test)] \(ok ? "ok" : "FAIL") | sinks \(run.sinks) | "
                            + "cache tokens after prefill \(run.cacheTokensAfterPrefill), at end \(run.cacheTokensAtEnd) | "
                            + "last-pos Δ \(String(format: "%.2e", lastDiff)) | "
                            + "decode Δ (before 1st mismatch) \(String(format: "%.2e", decodeDiff)) | "
                            + "first token mismatch \(firstMismatch.map { String($0) } ?? "none")\n"
                            + "    reply: \(reply.trimmingCharacters(in: .whitespacesAndNewlines))")
                }
            }
            let baseReply = base.text.components(separatedBy: "<|im_end|>").first ?? base.text
            rows.append("  Baseline reply: \(baseReply.trimmingCharacters(in: .whitespacesAndNewlines))")
        }

        #if DEBUG
            let build = "Debug"
        #else
            let build = "Release"
        #endif
        let stamp = Date().formatted(
            .iso8601.year().month().day().time(includingFractionalSeconds: false)
        ).replacingOccurrences(of: ":", with: "")
        let report =
            [
                "Window check: Window / Window+sys vs Baseline on \(modelClass) (\(stamp))",
                "RESULT: \(pass ? "PASS" : "FAIL")",
                "A: budget \(fullBudget) (nothing evicted) must equal Baseline: max |Δlogit| <= \(tolerance) "
                    + "at the last prompt position and every one of \(EquivalenceRun.greedySteps) greedy steps, "
                    + "tokens identical.",
                "B: budget \(smallBudget): cache holds min(tokens, \(smallBudget)) after prefill and at the end "
                    + "(physical eviction). Divergence from Baseline is expected and only reported.",
                "model: \(modelName), build: \(build), "
                    + "thermal: \(BenchmarkCSV.thermalName(ProcessInfo.processInfo.thermalState))",
                "",
            ] + rows
        let text = report.joined(separator: "\n") + "\n"
        print(text)

        let url = URL.documentsDirectory.appending(path: "window_check_\(stamp).txt")
        try text.write(to: url, atomically: true, encoding: .utf8)
        reportFile = url
        benchmarkProgress = "Window check \(pass ? "PASS" : "FAIL") → \(url.lastPathComponent)"
    }

    /// MLA check (TransMLA side experiment): run the bundled MLA model with the EquivalenceRun
    /// procedure on the 3 threads of the Mac reference `mla_reference.json` (written into the model
    /// folder by python/transmla/export.py from the evaluated Python model) and compare. Not
    /// bit-exact across devices (bfloat16 / float16 kernels differ), so the check is: same prompt
    /// tokens, same top-1 token at the last prompt position, max |Δlogit| over the Mac top-64 tokens
    /// <= 0.5, and the first 20 greedy tokens identical. Writes a report to Documents.
    func runMLACheck() {
        guard !running else { return }

        generationTask = Task {
            running = true
            benchmarkRunning = true
            replyError = nil
            reportFile = nil
            setIdleTimerDisabled(true)
            do {
                try await mlaCheck()
            } catch is CancellationError {
                benchmarkProgress = "MLA check stopped"
            } catch {
                replyError = "MLA check failed: \(error)"
            }
            setIdleTimerDisabled(false)
            benchmarkRunning = false
            running = false
        }
    }

    private struct MLAReference: Decodable {
        struct Thread: Decodable {
            var id: String
            var promptTokens: Int
            var lastTopIds: [Int]
            var lastTopLogits: [Float]
            var greedyTokens: [Int]
            var greedyTokenLogits: [Float]
        }
        var threads: [Thread]
    }

    private func mlaCheck() async throws {
        let logitTolerance: Float = 0.5
        let minSameTokens = 20
        attentionMethod = .mla
        let container = try await load()
        let modelClass = self.modelClass
        let refURL = try ModelWeights.mla.bundledDirectory().appending(path: "mla_reference.json")
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let reference = try decoder.decode(MLAReference.self, from: Data(contentsOf: refURL))
        let workload = try loadWorkload()

        var pass = true
        var rows: [String] = []
        for (i, ref) in reference.threads.enumerated() {
            try Task.checkCancellation()
            guard let item = workload.threads.first(where: { $0.id == ref.id }) else {
                throw NSError(
                    domain: "LLMEvaluator", code: -4,
                    userInfo: [NSLocalizedDescriptionKey: "thread \(ref.id) not in the workload"])
            }
            benchmarkProgress = "MLA check: thread \(i + 1)/\(reference.threads.count) (\(ref.id))"
            let run = try await EquivalenceRun.make(container: container, thread: item.thread)
            let topDiff = zip(ref.lastTopIds, ref.lastTopLogits)
                .map { abs(run.lastLogits[$0.0] - $0.1) }.max() ?? .infinity
            let phoneTop1 = run.lastLogits.indices.max { run.lastLogits[$0] < run.lastLogits[$1] } ?? -1
            let firstMismatch = zip(ref.greedyTokens, run.tokens).enumerated()
                .first { $0.element.0 != $0.element.1 }?.offset
            let nSame = firstMismatch ?? ref.greedyTokens.count
            // Logit of each matching greedy token (inputs identical up to the first mismatch)
            let stepDiff = (0 ..< nSame).map {
                abs(run.stepLogits[$0][ref.greedyTokens[$0]] - ref.greedyTokenLogits[$0])
            }.max() ?? 0
            let ok =
                run.promptTokens == ref.promptTokens && phoneTop1 == ref.lastTopIds.first
                && topDiff <= logitTolerance && nSame >= minSameTokens
            pass = pass && ok
            let reply = run.text.components(separatedBy: "<|im_end|>").first ?? run.text
            rows.append(
                "\(ref.id) \(ok ? "ok" : "FAIL") | prompt tokens phone \(run.promptTokens) / Mac \(ref.promptTokens) | "
                    + "top-1 phone \(phoneTop1) / Mac \(ref.lastTopIds.first ?? -1) | "
                    + "max |Δlogit| top-64 \(String(format: "%.3f", topDiff)) | "
                    + "greedy tokens identical \(nSame)/\(ref.greedyTokens.count) | "
                    + "max |Δlogit| of matching greedy tokens \(String(format: "%.3f", stepDiff)) | "
                    + "cache tokens \(run.cacheTokensAtEnd)\n"
                    + "    reply: \(reply.trimmingCharacters(in: .whitespacesAndNewlines))")
        }

        #if DEBUG
            let build = "Debug"
        #else
            let build = "Release"
        #endif
        let stamp = Date().formatted(
            .iso8601.year().month().day().time(includingFractionalSeconds: false)
        ).replacingOccurrences(of: ":", with: "")
        let report =
            [
                "MLA check: \(modelClass) on the phone vs Mac reference (\(stamp))",
                "RESULT: \(pass ? "PASS" : "FAIL")",
                "Per thread: same prompt tokens, same last-position top-1, max |Δlogit| over the Mac "
                    + "top-64 <= \(logitTolerance), first \(minSameTokens) of \(EquivalenceRun.greedySteps) "
                    + "greedy tokens identical (bf16/fp16 kernels differ across devices, so not bit-exact).",
                "model: \(modelName), build: \(build), "
                    + "thermal: \(BenchmarkCSV.thermalName(ProcessInfo.processInfo.thermalState))",
                "",
            ] + rows
        let text = report.joined(separator: "\n") + "\n"
        print(text)

        let url = URL.documentsDirectory.appending(path: "mla_check_\(stamp).txt")
        try text.write(to: url, atomically: true, encoding: .utf8)
        reportFile = url
        benchmarkProgress = "MLA check \(pass ? "PASS" : "FAIL") → \(url.lastPathComponent)"
    }

    /// Wait until the phone is back to nominal thermal state, so every run starts cool. Gives up
    /// after `maxWait` (e.g. a charging phone that never reaches nominal). Returns seconds waited.
    private func waitUntilNominal(maxWait: Duration = .seconds(600)) async throws -> Double {
        let clock = ContinuousClock()
        let start = clock.now
        while ProcessInfo.processInfo.thermalState != .nominal && clock.now - start < maxWait {
            let state = BenchmarkCSV.thermalName(ProcessInfo.processInfo.thermalState)
            let waited = (clock.now - start).components.seconds
            benchmarkProgress = "Cooling to nominal (now \(state), waited \(waited) s)"
            try await Task.sleep(for: .seconds(10))
        }
        let waited = (clock.now - start).components
        return Double(waited.seconds) + Double(waited.attoseconds) / 1e18
    }

    /// Keep the screen on during a benchmark; a locked phone suspends the app.
    private func setIdleTimerDisabled(_ disabled: Bool) {
        #if os(iOS)
            UIApplication.shared.isIdleTimerDisabled = disabled
        #endif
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
    /// The model's own attention (GQA: 16 query heads share 8 KV heads) over the full KV cache.
    /// Not called "Dense", which reads as full multi-head attention (MHA).
    case baseline = "Baseline"
    /// Sliding window + 4 sink tokens (StreamingLLM-style), `SinkWindowCache`. Same as
    /// python/sliding/sink_cache.py.
    case window = "Window"
    /// Sliding window with the whole system block (system prompt + template wrapper, 74 tokens)
    /// as sinks, so the reply instruction is never evicted. Same total budget as Window.
    case windowSys = "Window+sys"
    /// TransMLA side experiment (not one of the 4 compared methods): the model converted to
    /// Multi-head Latent Attention, full latent cache. Needs its own weights, so choosing it loads
    /// the bundled MLA model (`ModelWeights.mla`) instead of the Weights picker's selection.
    case mla = "MLA"
    var id: Self { self }

    /// Window methods evict tokens (`SinkWindowCache`); Baseline and MLA keep the full cache.
    var usesWindow: Bool { self == .window || self == .windowSys }
}

struct ReplyStats: Sendable {
    /// `CacheConfig.label` of the run ("Baseline", "Window-512", ...).
    var method = ""
    /// Tokens in the KV cache after prefill (per layer); < promptTokens when the window evicted.
    var cacheTokens = 0
    var promptTokens = 0
    var ttftMs = 0.0
    /// prompt tokens / TTFT
    var prefillTokensPerSec = 0.0
    /// tokens sampled across all replies, including the first (with `ignoreEOS`, numReplies * maxTokens)
    var generatedTokens = 0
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

/// `TopPSampler` (MLXLMCommon) with a seeded random state. The library sampler always seeds
/// from the clock, so `MLXRandom.seed` does not make it reproducible. Same filters, same order
/// (top-p, then top-k; min-p unused).
struct SeededTopPSampler: LogitSampler {
    let temp: MLXArray
    let topP: MLXArray?
    let topK: Int?
    let negInf = MLXArray(-Float.infinity)
    let randomState: MLXRandom.RandomState

    init(temperature: Float, topP: Float, topK: Int, seed: UInt64) {
        self.temp = MLXArray(temperature)
        self.topP = topP > 0 && topP < 1 ? MLXArray(topP) : nil
        self.topK = topK > 0 ? topK : nil
        self.randomState = MLXRandom.RandomState(seed: seed)
    }

    func sample(logits: MLXArray) -> MLXArray {
        var logits = logits
        if logits.dtype == .bfloat16 {
            logits = logits.asType(.float32)
        }

        return withRandomState(randomState) {
            // log-softmax (MLXNN's `logSoftmax`, written with MLX core ops)
            var logprobs = logits - logSumExp(logits, axis: -1, keepDims: true)
            if let topP {
                let sortedIndices = argSort(logprobs, axis: -1)
                let sortedLogprobs = takeAlong(logprobs, sortedIndices, axis: -1)
                let cumulativeProbs = cumsum(exp(sortedLogprobs), axis: -1)
                let filtered = MLX.where(cumulativeProbs .> (1 - topP), sortedLogprobs, negInf)
                logprobs = putAlong(logprobs, sortedIndices, values: filtered, axis: -1)
            }
            if let topK, topK < logprobs.dim(-1) {
                let maskIndices = argPartition(-logprobs, kth: topK - 1, axis: -1)[0..., topK...]
                logprobs = putAlong(logprobs, maskIndices, values: negInf, axis: -1)
            }
            return categorical(logprobs * (1 / temp))
        }
    }
}

// MARK: - Model implementation (stock vs owned)

/// Which checkpoint the app loads. Labels name the KV configuration so it is always clear which
/// model is being tested (side experiments: results/kv_heads/SUMMARY.md, results/transmla/SUMMARY.md).
enum ModelWeights: String, CaseIterable, Identifiable, Sendable {
    /// Stock mlx-community/Qwen3-1.7B-4bit (8 KV heads), downloaded from the Hub as before.
    case gqa8
    /// 4 KV heads, pooled + distilled toward GQA-8; exported by python/kv_heads/export.py and
    /// bundled with the app as a folder reference named `gqa4FolderName`.
    case gqa4Distilled
    /// GQA-8 converted to MLA with TransMLA (latent 512 + RoPE key 64 per token and layer), model
    /// type "qwen3_mla" (`OwnQwen3MLAModel`); exported by python/transmla/export.py and bundled as
    /// a folder reference named `mlaFolderName`.
    case mla
    /// Separate model, not an attention method: Qwen3-1.7B fine-tuned for replies (SFT v0), 9.4 % of
    /// MLP neurons removed (intermediate_size 5568), vocabulary trimmed to 68,896 tokens (own
    /// tokenizer.json, renumbered ids), 4-bit scales corrected toward the 16-bit model. Same
    /// attention as GQA-8, so it runs on `OwnQwen3Model`. Bundled as a folder reference named
    /// `prunedSFTFolderName`. Not comparable with the stock-checkpoint results.
    case prunedSFT

    static let gqa4FolderName = "Qwen3-1.7B-4bit-GQA4-distilled"
    static let mlaFolderName = "Qwen3-1.7B-4bit-MLA-r512"
    static let prunedSFTFolderName = "b1-w5568-4bit-v69k-dwq"
    /// Shown in the Weights picker. MLA is chosen through the attention-method picker, the pruned
    /// SFT model through the Model picker (`ModelFamily`).
    static let pickable: [ModelWeights] = [.gqa8, .gqa4Distilled]

    var id: Self { self }

    var label: String {
        switch self {
        case .gqa8: "GQA-8"
        case .gqa4Distilled: "GQA-4 (distilled)"
        case .mla: "MLA (TransMLA)"
        case .prunedSFT: "Pruned SFT"
        }
    }

    /// Bundled folder name (nil for the downloaded stock model).
    var folderName: String? {
        switch self {
        case .gqa8: nil
        case .gqa4Distilled: Self.gqa4FolderName
        case .mla: Self.mlaFolderName
        case .prunedSFT: Self.prunedSFTFolderName
        }
    }

    /// Does this config.json belong to these weights?
    private func matches(_ config: [String: Any]) -> Bool {
        switch self {
        case .gqa8: false
        case .gqa4Distilled:
            config["model_type"] as? String == "qwen3" && config["num_key_value_heads"] as? Int == 4
        case .mla: config["model_type"] as? String == "qwen3_mla"
        case .prunedSFT:
            config["model_type"] as? String == "qwen3"
                && config["intermediate_size"] as? Int == 5568
                && config["vocab_size"] as? Int == 68896
        }
    }

    /// Bundled model: either a folder `folderName` (Xcode folder reference, blue) or its files copied
    /// flat into the bundle root (Xcode group, yellow; only one bundled model can be flat). Must
    /// contain model.safetensors and a matching config.json.
    func bundledDirectory() throws -> URL {
        let name = folderName ?? rawValue
        let candidates = [
            Bundle.main.url(forResource: name, withExtension: nil),
            Bundle.main.resourceURL,
        ].compactMap { $0 }
        for url in candidates {
            let fm = FileManager.default
            guard fm.fileExists(atPath: url.appending(path: "model.safetensors").path),
                let data = try? Data(contentsOf: url.appending(path: "config.json")),
                let config = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                matches(config)
            else { continue }
            if url == Bundle.main.resourceURL { return try flatView(of: url, name: name) }
            return url
        }
        throw NSError(
            domain: "LLMEvaluator", code: -3,
            userInfo: [
                NSLocalizedDescriptionKey:
                    "\(name) is not in the app bundle (add it to the LLMEval target as a folder "
                    + "reference in Xcode; check Build Phases > Copy Bundle Resources)"
            ])
    }

    /// The MLX loader walks the model directory recursively and merges every .safetensors it finds,
    /// so a model copied flat into the bundle root would also pick up the weights inside the other
    /// bundled model folders (e.g. the pruned SFT k_proj overwriting GQA-4's). Give it a temporary
    /// directory holding symlinks to the bundle root's top-level files only.
    private func flatView(of root: URL, name: String) throws -> URL {
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appending(path: "flat-\(name)")
        try? fm.removeItem(at: dir)
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        for file in try fm.contentsOfDirectory(
            at: root, includingPropertiesForKeys: [.isDirectoryKey])
        {
            let isDir = (try? file.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            if isDir { continue }
            try fm.createSymbolicLink(
                at: dir.appending(path: file.lastPathComponent), withDestinationURL: file)
        }
        return dir
    }
}

/// Model picker: the stock Qwen3-1.7B checkpoints (GQA-8 / GQA-4 / MLA, chosen by the other pickers)
/// or the separate pruned SFT model (`ModelWeights.prunedSFT`).
enum ModelFamily: String, CaseIterable, Identifiable, Sendable {
    case stock
    case prunedSFT

    var id: Self { self }

    var label: String {
        switch self {
        case .stock: "Qwen3-1.7B"
        case .prunedSFT: "Pruned SFT"
        }
    }
}

/// Which Swift code runs the "qwen3" model type. Both load the same 4-bit checkpoint.
enum ModelImpl: String, CaseIterable, Identifiable, Sendable {
    /// MLXLLM's `Qwen3Model` from the mlx-swift-lm package.
    case stock
    /// Our copy, `OwnQwen3Model` in `Models/OwnQwen3.swift`.
    case owned

    var id: Self { self }

    var label: String {
        switch self {
        case .stock: "Stock (MLXLLM)"
        case .owned: "Own copy"
        }
    }

    /// Register this implementation for "qwen3" in the shared model factory (affects the next load).
    func register() async {
        let creator: @Sendable (Data) throws -> any LanguageModel
        switch self {
        case .stock:
            creator = { data in
                Qwen3Model(try JSONDecoder.json5().decode(Qwen3Configuration.self, from: data))
            }
        case .owned:
            creator = { data in
                OwnQwen3Model(
                    try JSONDecoder.json5().decode(OwnQwen3Configuration.self, from: data))
            }
        }
        await LLMModelFactory.shared.typeRegistry.registerModelType("qwen3", creator: creator)
        // MLA export (python/transmla/export.py): one implementation, independent of stock / own
        await LLMModelFactory.shared.typeRegistry.registerModelType(
            "qwen3_mla", creator: { data in try OwnQwen3MLAModel.create(data) })
    }
}

/// Outputs of one model on one thread, for the stock-vs-owned equivalence check.
struct EquivalenceRun: Sendable {
    static let greedySteps = 60

    var promptTokens: Int
    /// Prefill logits at the last prompt position.
    var lastLogits: [Float]
    /// Logits before each greedy token (the first equals `lastLogits`).
    var stepLogits: [[Float]]
    var tokens: [Int]
    var text: String
    /// Tokens held by the layer-0 KV cache after prefill and after the greedy steps, and the sink
    /// count (0 for Baseline). Used by the window check (physical eviction).
    var cacheTokensAfterPrefill = 0
    var cacheTokensAtEnd = 0
    var sinks = 0

    /// Same prompt as `ReplyGenerator` (system prompt + chat turns, thinking off); prefill in chunks
    /// of 512, then `greedySteps` argmax steps with the KV cache (EOS ignored). `cacheConfig`
    /// selects the KV cache exactly as in `ReplyGenerator` (default Baseline: model.newCache).
    static func make(
        container: ModelContainer, thread: String, cacheConfig: CacheConfig = CacheConfig()
    ) async throws -> EquivalenceRun {
        let input = UserInput(
            chat: [.system(ReplyGenerator.systemPrompt)] + ReplyGenerator.chatTurns(from: thread),
            additionalContext: ["enable_thinking": false]
        )
        let lmInput = try await container.prepare(input: input)

        return try await container.perform(nonSendable: lmInput) { context, lmInput in
            let model = context.model
            let prompt = lmInput.text.tokens
            let n = prompt.dim(0)
            let stepSize = 512

            let promptIds = prompt.asType(.int32).asArray(Int32.self).map { Int($0) }
            let imEndId = context.tokenizer.convertTokenToId("<|im_end|>")
            let cache = cacheConfig.makeCache(model: model, promptTokens: promptIds, imEndId: imEndId)
            var offset = 0
            while n - offset > stepSize {
                _ = model(prompt[offset ..< offset + stepSize].expandedDimensions(axis: 0), cache: cache)
                eval(cache.flatMap { $0.state })
                offset += stepSize
            }
            var logits = model(prompt[offset ..< n].expandedDimensions(axis: 0), cache: cache)[
                0..., -1, 0...]
            eval(logits)
            let afterPrefill = cache.first?.state.first?.dim(2) ?? 0

            var stepLogits: [[Float]] = []
            var tokens: [Int] = []
            for _ in 0 ..< greedySteps {
                let l32 = logits.asType(.float32)
                let y = argMax(l32, axis: -1)
                eval(l32, y)
                stepLogits.append(l32.asArray(Float.self))
                tokens.append(Int(y.asType(.int32).asArray(Int32.self)[0]))
                logits = model(y.expandedDimensions(axis: 1), cache: cache)[0..., -1, 0...]
            }

            eval(logits)
            return EquivalenceRun(
                promptTokens: n,
                lastLogits: stepLogits.first ?? [],
                stepLogits: stepLogits,
                tokens: tokens,
                text: context.tokenizer.decode(tokenIds: tokens),
                cacheTokensAfterPrefill: afterPrefill,
                cacheTokensAtEnd: cache.first?.state.first?.dim(2) ?? 0,
                sinks: cacheConfig.sinks(promptTokens: promptIds, imEndId: imEndId)
            )
        }
    }

    static func maxAbsDiff(_ a: [Float], _ b: [Float]) -> Float {
        guard a.count == b.count else { return .infinity }
        var m: Float = 0
        for i in a.indices { m = max(m, abs(a[i] - b[i])) }
        return m
    }
}

// MARK: - Benchmark

/// `workloads/dailydialog_buckets.json`, written by `python/make_workloads.py`.
struct Workload: Decodable {
    struct Item: Decodable {
        var id: String
        var bucket: Int
        var promptTokens: Int
        var thread: String
    }
    var buckets: [Int]
    var threads: [Item]
}

enum BenchmarkCSV {

    static let header = [
        "model", "method", "model_class", "decode_mode", "bucket", "thread_id", "seed",
        "prompt_tokens_json", "prompt_tokens_app", "tokens_match",
        "ttft_ms", "prefill_tok_s", "itl_p50_ms", "itl_p95_ms", "decode_tok_s", "total_ms",
        "gen_tokens", "kv_bytes", "peak_bytes",
        "thermal_start", "thermal_end", "cool_wait_s", "think_leaked", "timestamp",
        "reply1", "reply2", "reply3",
    ].joined(separator: ",")

    static func row(
        model: String, method: String, modelClass: String, item: Workload.Item,
        result: ReplyResult, seed: UInt64,
        thermalStart: ProcessInfo.ThermalState, coolWaitSeconds: Double
    ) -> String {
        let s = result.stats
        let fields: [String] = [
            model, method, modelClass, "sequential", "\(item.bucket)", item.id, "\(seed)",
            "\(item.promptTokens)", "\(s.promptTokens)", "\(item.promptTokens == s.promptTokens)",
            String(format: "%.1f", s.ttftMs), String(format: "%.1f", s.prefillTokensPerSec),
            String(format: "%.2f", s.itlMedianMs), String(format: "%.2f", s.itlP95Ms),
            String(format: "%.2f", s.decodeTokensPerSec), String(format: "%.1f", s.totalMs),
            "\(s.generatedTokens)", "\(s.kvCacheBytes)", "\(s.peakMemoryBytes)",
            thermalName(thermalStart), thermalName(ProcessInfo.processInfo.thermalState),
            String(format: "%.0f", coolWaitSeconds), "\(s.thinkingLeaked)",
            Date().formatted(.iso8601),
        ] + (0 ..< 3).map { $0 < result.replies.count ? result.replies[$0] : "" }
        return fields.map(escape).joined(separator: ",")
    }

    static func thermalName(_ state: ProcessInfo.ThermalState) -> String {
        switch state {
        case .nominal: "nominal"
        case .fair: "fair"
        case .serious: "serious"
        case .critical: "critical"
        @unknown default: "unknown"
        }
    }

    private static func escape(_ field: String) -> String {
        guard field.contains(where: { $0 == "," || $0 == "\"" || $0.isNewline }) else {
            return field
        }
        return "\"" + field.replacingOccurrences(of: "\"", with: "\"\"") + "\""
    }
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
        prefillStepSize: Int = 512,
        logPrompt: Bool = true,
        ignoreEOS: Bool = false,
        seed: UInt64? = nil,
        cacheConfig: CacheConfig = CacheConfig()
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

            let sampler: LogitSampler
            if temperature == 0 {
                sampler = ArgMaxSampler()
            } else if let seed {
                sampler = SeededTopPSampler(
                    temperature: temperature, topP: topP, topK: topK, seed: seed)
            } else {
                sampler = TopPSampler(temperature: temperature, topP: topP, topK: topK)
            }
            let promptTokens = lmInput.text.tokens
            let promptLength = promptTokens.dim(0)

            // Token ids on the CPU (before timing): logged below, and Window+sys finds its sinks in them
            let promptIds = promptTokens.asType(.int32).asArray(Int32.self).map { Int($0) }
            let imEndId = tokenizer.convertTokenToId("<|im_end|>")

            // Debug: show the exact prompt the model sees (chat template applied, special tokens kept)
            if logPrompt {
                print("=== PROMPT (\(promptLength) tokens) ===\n\(tokenizer.decode(tokenIds: promptIds))\n=== END PROMPT ===")
            }

            Memory.clearCache()
            Memory.peakMemory = 0
            let start = Date.timeIntervalSinceReferenceDate

            // Prefill once (batch 1), in chunks like mlx-lm. Baseline: model.newCache (unchanged);
            // Window / Window+sys: SinkWindowCache per layer.
            var cache = cacheConfig.makeCache(model: model, promptTokens: promptIds, imEndId: imEndId)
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
            let cacheTokens = cache.first?.state.first?.dim(2) ?? 0

            var tokens = Array(repeating: [Int](), count: numReplies)
            var done = Array(repeating: false, count: numReplies)
            // Hit EOS: the reply text is final. With `ignoreEOS` decoding continues (for fixed-length
            // timing) but later tokens are not added to the reply.
            var ended = Array(repeating: false, count: numReplies)
            var decodeTokens = 0
            var generatedTokens = 0
            var itl: [Double] = []
            var firstTokenTime: TimeInterval?

            /// Record sampled token ids; `rows[j]` is the reply that batch row j belongs to.
            /// Returns the number of tokens counted as generated.
            func accept(_ y: MLXArray, rows: [Int]) -> Int {
                var accepted = 0
                let ids = y.asType(.int32).asArray(Int32.self)
                for (j, row) in rows.enumerated() where !done[row] {
                    let id = Int(ids[j])
                    if eosIds.contains(id) {
                        ended[row] = true
                        done[row] = !ignoreEOS
                    } else if !ended[row] {
                        tokens[row].append(id)
                    }
                    if !done[row] { accepted += 1 }
                }
                generatedTokens += accepted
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
                // Pruned SFT sometimes writes a stray "</think>\n\n" before the reply (prompt is not
                // its SFT format); show only the text after it. The flag above still records the leak.
                // No-op for models that never emit "</think>".
                let visible = text.components(separatedBy: "</think>").last ?? text
                replies.append(visible.trimmingCharacters(in: .whitespacesAndNewlines))
            }

            let sortedItl = itl.sorted()
            func percentile(_ p: Double) -> Double {
                guard !sortedItl.isEmpty else { return 0 }
                let index = Int((Double(sortedItl.count - 1) * p).rounded())
                return sortedItl[index]
            }
            let decodeTime = end - firstTick

            let stats = ReplyStats(
                method: cacheConfig.label,
                cacheTokens: cacheTokens,
                promptTokens: promptLength,
                ttftMs: (firstTick - start) * 1000,
                prefillTokensPerSec: firstTick > start
                    ? Double(promptLength) / (firstTick - start) : 0,
                generatedTokens: generatedTokens,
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
