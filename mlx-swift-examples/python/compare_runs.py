"""Compare two benchmark CSVs (same workload) side by side: medians per bucket, % difference,
and per-thread checks (KV bytes, prompt tokens, replies).

Writes <out-base>/<timestamp>/{compare.csv, NOTES.md}; refuses to overwrite.

Usage:
  python/.venv/bin/python python/compare_runs.py A.csv B.csv --labels stock owned \
      --out-base results/phaseA/compare_stock_vs_owned_mac
"""

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
METRICS = [  # column, label, scale
    ("ttft_ms", "TTFT ms", 1),
    ("itl_p50_ms", "ITL p50 ms", 1),
    ("itl_p95_ms", "ITL p95 ms", 1),
    ("decode_tok_s", "decode tok/s", 1),
    ("total_ms", "total ms", 1),
    ("kv_bytes", "KV MB", 1e-6),
    ("peak_bytes", "peak MB", 1e-6),
]


def rel(p):
    p = Path(p).resolve()
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--labels", nargs=2, default=["A", "B"])
    ap.add_argument("--out-base", type=Path, required=True)
    args = ap.parse_args()
    la, lb = args.labels

    a, b = pd.read_csv(args.a), pd.read_csv(args.b)
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M%S")
    out_dir = args.out_base / stamp
    out_dir.mkdir(parents=True, exist_ok=False)

    rows = []
    for bucket in sorted(set(a.bucket) & set(b.bucket)):
        ra, rb = a[a.bucket == bucket], b[b.bucket == bucket]
        row = {"bucket": bucket, "n": min(len(ra), len(rb))}
        for col, _, scale in METRICS:
            ma, mb = ra[col].median() * scale, rb[col].median() * scale
            row[f"{col}_{la}"] = ma
            row[f"{col}_{lb}"] = mb
            row[f"{col}_diff_pct"] = (mb - ma) / ma * 100 if ma else float("nan")
        rows.append(row)
    cmp = pd.DataFrame(rows)
    cmp.to_csv(out_dir / "compare.csv", index=False, float_format="%.4g")

    j = a.merge(b, on="thread_id", suffixes=("_a", "_b"))
    kv_equal = int((j.kv_bytes_a == j.kv_bytes_b).sum())
    tok_equal = int((j.prompt_tokens_app_a == j.prompt_tokens_app_b).sum())
    rep_equal = sum(int((j[f"reply{k}_a"].fillna("") == j[f"reply{k}_b"].fillna("")).sum())
                    for k in (1, 2, 3))

    lines = [
        f"# Comparison: {la} vs {lb} ({stamp})",
        "",
        f"- {la}: `{rel(args.a)}`",
        f"- {lb}: `{rel(args.b)}`",
        f"- Command: `python/.venv/bin/python python/compare_runs.py {rel(args.a)} {rel(args.b)} "
        f"--labels {la} {lb} --out-base {rel(args.out_base)}`",
        "",
        f"Medians per bucket; diff = ({lb} − {la}) / {la}.",
        "",
        "| bucket | n | " + " | ".join(
            f"{lab} {la} | {lab} {lb} | diff" for _, lab, _ in METRICS) + " |",
        "|---|---|" + "---|---|---|" * len(METRICS),
    ]
    for r in rows:
        cells = []
        for col, _, _ in METRICS:
            cells += [f"{r[f'{col}_{la}']:.1f}", f"{r[f'{col}_{lb}']:.1f}",
                      f"{r[f'{col}_diff_pct']:+.1f}%"]
        lines.append(f"| {r['bucket']} | {r['n']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Per-thread checks:",
        "",
        f"- Threads in both runs: {len(j)}",
        f"- KV cache bytes identical: {kv_equal}/{len(j)}",
        f"- Prompt token counts identical: {tok_equal}/{len(j)}",
        f"- Replies word-for-word identical: {rep_equal}/{3 * len(j)}",
        "",
        "## Observations",
        "",
        "_(fill in)_",
        "",
    ]
    (out_dir / "NOTES.md").write_text("\n".join(lines))

    show = cmp[["bucket"] + [c for c in cmp.columns if c.endswith("diff_pct")]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:+.1f}%"))
    print(f"KV equal {kv_equal}/{len(j)}, prompt tokens equal {tok_equal}/{len(j)}, "
          f"replies equal {rep_equal}/{3 * len(j)}")
    print(f"-> {rel(out_dir)}")


if __name__ == "__main__":
    main()
