# MI300X + vLLM Inference Benchmark

Hands-on measurements of LLM inference on a single AMD Instinct MI300X
(192 GB) with ROCm and vLLM, run on a rented cloud instance.

> Status: scripts ready, results pending. This README will be rewritten
> results-first after the Phase A run. No numbers here yet, on purpose:
> every claim in this repo must trace back to a raw file under `results/`.

## What I am testing and why

1. **Baseline latency/throughput** across concurrency (1/4/16/64):
   where is the bottleneck at low concurrency vs high concurrency?
2. **BF16 vs FP8**: how much does FP8 help, and under what conditions?
3. **Prefix caching** on/off with shared-prefix and unique-prompt
   workloads: when does it help, and when does it not?
4. **Long context (~8k input)**: TTFT growth and KV-cache behaviour.

Metrics are reported as TTFT and TPOT separately (p50/p95), plus output
and total tokens/sec. Throughput alone hides latency problems, so it is
never reported on its own.

## How to reproduce

```bash
# On a single-MI300X instance with ROCm + vLLM available:
./scripts/check_env.sh
MODEL=Qwen/Qwen2.5-32B-Instruct ./scripts/run_phase_a.sh
python3 scripts/summarize.py
python3 scripts/make_charts.py   # optional, needs matplotlib
```

See `RUNBOOK.md` for the full rental-day checklist, budget gates, and
the exact run order. Raw per-request data lands in
`results/phase-a-raw/`; the combined table is
`results/phase-a-summary.csv`; the environment record is
`results/env.txt`.

## What surprised me / what failed

_To be filled in after the run, from `notes/failures-and-limitations.md`.
Failures stay in the repo; they are part of the evidence._

## Limitations

- Single GPU, single model family, synthetic repeated-text prompts.
  Prompt token counts are recorded from server usage, not assumed.
- Cloud instance performance may differ from bare metal; provider and
  instance type will be recorded in `results/env.txt`.
- FP8 comparison depends on checkpoint/ROCm support at run time; if the
  FP8 path fails, that failure is reported instead of worked around
  silently.

## What I would test next

- Multi-GPU tensor parallelism (TP=1/2/4) with RCCL all-reduce
  microbenchmarks, to separate compute from communication in decode.
- A deliberately misconfigured run that is ~20% slower than baseline,
  diagnosed step by step (see `notes/customer-20-percent-slower.md`).
