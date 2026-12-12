# MI300X + vLLM Inference Benchmark

Hands-on measurements of LLM inference on a single AMD Instinct MI300X
(192 GB) with ROCm and vLLM, run on a rented cloud instance.

> Status: scripts ready, results pending. This README will be rewritten
> results-first after the Phase A run. No numbers here yet, on purpose:
> every claim in this repo must trace back to a raw file under `results/`.

![Experiment overview](assets/experiment-overview.svg)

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

![Bottleneck diagnosis](assets/bottleneck-diagnosis.svg)

## Experiment flow

```mermaid
flowchart LR
    A[Rent single MI300X] --> B[check_env.sh<br/>record versions + topology]
    B --> C[A0 sanity model]
    C --> D[A1 baseline BF16<br/>concurrency sweep]
    D --> E[A3 prefix caching<br/>on/off + control]
    E --> F[A4 long context 8k]
    F --> G[A2 FP8 comparison]
    G --> H[Download results<br/>terminate instance]
    H --> I[Publish raw CSV + charts]
    I --> J[Phase B: TP sweep + RCCL]
```

## Charts (generated after the run)

`scripts/make_charts.py` builds these from `results/phase-a-summary.csv`
once real data exists. They are intentionally absent until then; this
repo does not ship placeholder numbers.

| Chart | Question it answers |
|---|---|
| `results/charts/a1-concurrency.png` | Throughput vs TTFT as concurrency grows: where does batching stop helping latency? |
| `results/charts/a3-prefix-caching.png` | Prefix caching TTFT on shared vs unique prompts: when does it help, and when does it not? |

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
- FP8 comparison uses on-the-fly quantization of the same BF16 checkpoint
  (`--quantization fp8`), so it measures the quantization path, not a
  separately calibrated checkpoint. If the FP8 path fails at run time,
  that failure is reported instead of worked around silently.

## Phase B: multi-GPU (scripts ready)

```bash
# On a multi-MI300X instance, after Phase A is published:
MODEL=Qwen/Qwen2.5-32B-Instruct GPUS=4 ./scripts/run_phase_b.sh
```

Phase B captures topology, runs RCCL all-reduce microbenchmarks from
8 B to 512 MB (`scripts/run_rccl_tests.sh`), then sweeps tensor
parallelism TP=1/2/4 (optionally 8) at concurrency 1 and 16. The
hypothesis under test: TP does not help, or hurts, at concurrency 1
because decode-time all-reduce latency dominates, and helps at higher
concurrency when compute/memory pressure is high.

A deliberately misconfigured run that is ~20% slower than baseline,
diagnosed step by step, is documented in
`notes/customer-20-percent-slower.md`.
