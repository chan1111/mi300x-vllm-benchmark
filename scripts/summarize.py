#!/usr/bin/env python3
"""Combine per-run summary JSON files into results/phase-a-summary.csv."""

import csv
import json
import sys
from pathlib import Path

RAW_DIR = Path("results/phase-a-raw")
OUT = Path("results/phase-a-summary.csv")

FIELDS = [
    "label", "model", "concurrency", "target_input_tokens",
    "target_output_tokens", "shared_prefix", "requests", "errors",
    "wall_time_s", "output_tokens_per_s", "total_tokens_per_s",
    "ttft_p50_s", "ttft_p95_s", "tpot_p50_s", "tpot_p95_s",
    "latency_p50_s", "latency_p95_s",
]


def main():
    summaries = sorted(RAW_DIR.glob("*.summary.json"))
    if not summaries:
        print(f"No summary files in {RAW_DIR}; run Phase A first.")
        return 1
    rows = [json.loads(p.read_text()) for p in summaries]
    rows.sort(key=lambda r: r["label"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {OUT} ({len(rows)} runs)")
    for row in rows:
        print(f"  {row['label']:<28} out tok/s={row.get('output_tokens_per_s')} "
              f"TTFT p50={row.get('ttft_p50_s')}s TPOT p50={row.get('tpot_p50_s')}s "
              f"errors={row.get('errors')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
