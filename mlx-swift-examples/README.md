# On-Device Reply Suggestions: Which Compression Technique Actually Helps on an iPhone?

An iPhone app takes a pasted chat thread and suggests three replies. Everything is generated on the phone (iPhone 13 Pro, 6 GB) by Qwen3-1.7B-4bit running in MLX Swift. We compare compression techniques on the real device and measure speed, memory and reply quality:

- **Sliding window + attention sinks** (StreamingLLM-style KV cache)
- **GQA-8 → GQA-4** (fewer KV heads, with recovery fine-tuning)
- **GQA → MLA** (TransMLA conversion)
- **Pruned model** (MLP pruning + vocabulary trim)

The full method, results and discussion are in the report (`report_v2/`).

## Repo layout

| Path | Contents |
|---|---|
| `Applications/LLMEval/` | The iPhone app: paste box, three replies, stats, method picker, benchmark button |
| `python/` | Mac code: owned Qwen3 model, baseline benchmark, workloads, figures |
| `python/sliding/`, `python/kv_heads/`, `python/transmla/` | One folder per technique, each with its own README |
| `workloads/` | Test threads (DailyDialog, 128–4096 tokens) and planted-fact threads |
| `results/` | CSVs, plots and notes, one timestamped folder per run |
| `report_v2/` | Final report (LaTeX; `overleaf_report_v2.zip` uploads straight to Overleaf) |
| `FINAL_SLIDES.md` | Final presentation outline |

## Running

**Mac (Python):**
```bash
python3 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
python/.venv/bin/python python/bench_mac.py      # baseline benchmark
```
Technique-specific scripts and their usage are listed in each technique folder's README.

**iPhone:** open `mlx-swift-examples.xcodeproj` in Xcode, set your Team on the `LLMEval` target, and run a Release build on the device. Choose the attention method in the app, then tap "Run benchmark" to write a CSV.

## Based on

A fork of [ml-explore/mlx-swift-examples](https://github.com/ml-explore/mlx-swift-examples); its original README is in `UPSTREAM_README.md`. Model: [mlx-community/Qwen3-1.7B-4bit](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit).
