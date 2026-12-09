// Copyright © 2025 Apple Inc.

import MLX
import MLXLLM
import MLXLMCommon
import Metal
import SwiftUI
import Tokenizers

struct ContentView: View {
    @State var llm = LLMEvaluator()
    @State private var copiedIndex: Int?
    @FocusState private var threadFocused: Bool

    enum DisplayStyle: String, CaseIterable, Identifiable {
        case plain, markdown
        var id: Self { self }
    }

    var body: some View {
        // Scrollable so the stats/progress lines below "Run benchmark" stay reachable
        // when the pickers and three replies fill the screen.
        ScrollView {
        VStack(alignment: .leading, spacing: 12) {
            // Separate model choice: stock Qwen3-1.7B (other pickers below) or the pruned SFT model.
            // Pruned SFT keeps GQA-8 attention, so it runs with Baseline, Window or Window+sys (own
            // copy). MLA (needs its own weights), Model code and Weights are locked while it is selected.
            Picker("Model", selection: $llm.modelFamily) {
                ForEach(ModelFamily.allCases) { family in
                    Text(family.label).tag(family)
                }
            }
            .pickerStyle(.segmented)
            .disabled(llm.running || llm.isLoading)
            .onChange(of: llm.modelFamily) {
                if llm.modelFamily == .prunedSFT {
                    if llm.attentionMethod == .mla { llm.attentionMethod = .baseline }
                    llm.modelImpl = .owned
                }
                // Reload with the selected model (the previous model is dropped first)
                Task {
                    do {
                        _ = try await llm.load()
                    } catch {
                        llm.replyError = "Failed: \(error)"
                    }
                }
            }

            Picker("Attention", selection: $llm.attentionMethod) {
                // No MLA on Pruned SFT: MLA is a separate converted checkpoint.
                ForEach(AttentionMethod.allCases.filter {
                    llm.modelFamily != .prunedSFT || $0 != .mla
                }) { method in
                    Text(method.rawValue).tag(method)
                }
            }
            .pickerStyle(.segmented)
            .disabled(llm.running || llm.isLoading)
            .onChange(of: llm.attentionMethod) {
                // MLA needs its own model: reload when switching to or from it (no-op otherwise)
                Task {
                    do {
                        _ = try await llm.load()
                    } catch {
                        llm.replyError = "Failed: \(error)"
                    }
                }
            }

            if llm.attentionMethod.usesWindow {
                // KV budget per layer and KV head, sinks included (Window: 4 sinks, Window+sys: the
                // 74-token system block)
                Picker("KV budget", selection: $llm.windowBudget) {
                    ForEach(CacheConfig.budgets, id: \.self) { b in
                        Text("\(b) keys").tag(b)
                    }
                }
                .pickerStyle(.segmented)
                .disabled(llm.running)
            }

            Picker("Model code", selection: $llm.modelImpl) {
                ForEach(ModelImpl.allCases) { impl in
                    Text(impl.label).tag(impl)
                }
            }
            .pickerStyle(.segmented)
            .disabled(llm.running || llm.isLoading || llm.modelFamily == .prunedSFT)
            .onChange(of: llm.modelImpl) {
                // Reload with the selected implementation (the previous model is dropped first)
                Task {
                    do {
                        _ = try await llm.load()
                    } catch {
                        llm.replyError = "Failed: \(error)"
                    }
                }
            }

            Picker("Weights", selection: $llm.weights) {
                ForEach(ModelWeights.pickable) { w in
                    Text(w.label).tag(w)
                }
            }
            .pickerStyle(.segmented)
            .disabled(
                llm.running || llm.isLoading || llm.attentionMethod == .mla
                    || llm.modelFamily == .prunedSFT)
            .onChange(of: llm.weights) {
                // Reload with the selected weights (the previous model is dropped first)
                Task {
                    do {
                        _ = try await llm.load()
                    } catch {
                        llm.replyError = "Failed: \(error)"
                    }
                }
            }

            if !llm.modelInfo.isEmpty {
                // e.g. "GQA-8 (8 KV heads) • Qwen3-1.7B-4bit • 1.7B parameters • OwnQwen3Model"
                Text(llm.modelInfo)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
            }

            Text("Paste a message or chat thread")
                .font(.caption)
                .foregroundStyle(.secondary)

            TextEditor(text: $llm.thread)
                .frame(height: 160)
                .overlay(
                    RoundedRectangle(cornerRadius: 8).stroke(.secondary.opacity(0.3))
                )
                .disabled(llm.running)
                .focused($threadFocused)
                .toolbar {
                    ToolbarItemGroup(placement: .keyboard) {
                        Spacer()
                        Button("Done") { threadFocused = false }
                    }
                }

            HStack {
                Button("Clear") {
                    llm.thread = ""
                    llm.replies = []
                }
                .disabled(llm.running || llm.thread.isEmpty)

                Spacer()

                Button {
                    threadFocused = false
                    copiedIndex = nil
                    llm.suggestReplies()
                } label: {
                    Label(
                        llm.running ? "Generating…" : "Suggest replies",
                        systemImage: "sparkles")
                }
                .buttonStyle(.borderedProminent)
                .disabled(llm.running || llm.isLoading || llm.thread.isEmpty)
            }

            ForEach(Array(llm.replies.enumerated()), id: \.offset) { index, reply in
                Button {
                    copyToClipboard(reply)
                    copiedIndex = index
                } label: {
                    HStack {
                        Text(reply)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        Image(systemName: copiedIndex == index ? "checkmark" : "doc.on.doc")
                            .foregroundStyle(.secondary)
                    }
                    .padding(10)
                    .background(.blue.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
                }
                .buttonStyle(.plain)
            }

            if let error = llm.replyError {
                Text(error).foregroundStyle(.red).font(.caption)
            }

            Spacer()

            HStack {
                if llm.benchmarkRunning {
                    Button("Stop benchmark", role: .destructive) { llm.cancelGeneration() }
                } else {
                    Menu {
                        Button("Full run (10 threads per bucket)") { llm.runBenchmark() }
                        Button("Smoke test (1 thread per bucket)") {
                            llm.runBenchmark(threadsPerBucket: 1, bucketPause: .zero)
                        }
                        Button("Check equivalence (stock vs own model)") {
                            llm.runEquivalenceCheck()
                        }
                        Button("Check window (Window / Window+sys vs Baseline)") {
                            llm.runWindowCheck()
                        }
                        Button("Check MLA (vs Mac reference; loads MLA weights)") {
                            llm.runMLACheck()
                        }
                    } label: {
                        Label("Run benchmark", systemImage: "speedometer")
                    }
                    .disabled(llm.running || llm.isLoading)
                }

                Spacer()

                if let csv = llm.benchmarkCSV, !llm.benchmarkRunning {
                    ShareLink(item: csv) {
                        Label("Share CSV", systemImage: "square.and.arrow.up")
                    }
                }

                if let report = llm.reportFile, !llm.benchmarkRunning {
                    ShareLink(item: report) {
                        Label("Share report", systemImage: "doc.text")
                    }
                }
            }

            if let progress = llm.benchmarkProgress {
                Text(progress)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
            }

            if let stats = llm.replyStats {
                Text(statsLine(stats))
                    .font(.caption.monospaced())
                    .foregroundStyle(stats.thinkingLeaked ? .red : .secondary)
            }
        }
        .padding()
        }
        .scrollDismissesKeyboard(.interactively)
        .contentShape(Rectangle())
        .onTapGesture { threadFocused = false }
        .task {
            do {
                // pre-load the weights on launch to speed up the first generation
                _ = try await llm.load()
            } catch {
                llm.replyError = "Failed: \(error)"
            }
        }
        .overlay {
            if llm.isLoading {
                LoadingOverlayView(
                    modelInfo: llm.modelInfo,
                    downloadProgress: llm.downloadProgress,
                    progressDescription: llm.totalSize
                )
            }
        }
    }

    private func statsLine(_ s: ReplyStats) -> String {
        var line = s.method.isEmpty ? "" : "\(s.method) · KV holds \(s.cacheTokens) tok\n"
        line += String(
            format: "prompt %d tok · TTFT %.0f ms · %.1f tok/s\nITL %.1f / %.1f ms (p50/p95) · total %.2f s\n",
            s.promptTokens, s.ttftMs, s.decodeTokensPerSec, s.itlMedianMs, s.itlP95Ms,
            s.totalMs / 1000)
        line += "KV \(FormatUtilities.formatMemory(s.kvCacheBytes)) · "
        line += "peak \(FormatUtilities.formatMemory(s.peakMemoryBytes))"
        if s.thinkingLeaked { line += "\n<think> found in output" }
        return line
    }

    private func copyToClipboard(_ string: String) {
        #if os(macOS)
            NSPasteboard.general.clearContents()
            NSPasteboard.general.setString(string, forType: .string)
        #else
            UIPasteboard.general.string = string
        #endif
    }
}
