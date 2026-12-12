#!/usr/bin/env python3
"""Charts from results/phase-a-summary.csv. Skips gracefully without matplotlib."""

import csv
import sys
from pathlib import Path

SUMMARY = Path("results/phase-a-summary.csv")
CHART_DIR = Path("results/charts")


def main():
    if not SUMMARY.exists():
        print("No summary CSV yet; run scripts/summarize.py first.")
        return 1
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping charts (CSV is the source of truth).")
        return 0

    rows = list(csv.DictReader(SUMMARY.open()))
    CHART_DIR.mkdir(parents=True, exist_ok=True)

    baseline = [r for r in rows if r["label"].startswith("a1-bf16-c")]
    baseline.sort(key=lambda r: int(r["concurrency"]))
    if baseline:
        conc = [int(r["concurrency"]) for r in baseline]
        fig, ax1 = plt.subplots(figsize=(7, 4))
        ax1.plot(conc, [float(r["output_tokens_per_s"]) for r in baseline],
                 marker="o", label="Output tokens/s")
        ax1.set_xlabel("Concurrency")
        ax1.set_ylabel("Output tokens/s")
        ax1.set_xscale("log", base=2)
        ax2 = ax1.twinx()
        ax2.plot(conc, [float(r["ttft_p50_s"]) for r in baseline],
                 marker="s", color="tab:red", label="TTFT p50 (s)")
        ax2.set_ylabel("TTFT p50 (s)")
        ax1.set_title("Baseline BF16: throughput vs TTFT by concurrency")
        fig.tight_layout()
        fig.savefig(CHART_DIR / "a1-concurrency.png", dpi=150)
        print(f"Wrote {CHART_DIR / 'a1-concurrency.png'}")

    prefix = [r for r in rows if r["label"].startswith("a3-")]
    if prefix:
        labels = [r["label"].replace("a3-", "") for r in prefix]
        ttft = [float(r["ttft_p50_s"]) for r in prefix]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(labels, ttft)
        ax.set_ylabel("TTFT p50 (s)")
        ax.set_title("Prefix caching: shared vs unique prompts")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(CHART_DIR / "a3-prefix-caching.png", dpi=150)
        print(f"Wrote {CHART_DIR / 'a3-prefix-caching.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
