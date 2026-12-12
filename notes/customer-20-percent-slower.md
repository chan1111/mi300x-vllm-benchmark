# Customer scenario: "20% slower than claimed"

To be completed with Phase A/B data. Structure:

1. **Claimed baseline**, stated precisely: model, precision, input/output
   length, concurrency, metric, number.
2. **The gap**: a mismatched configuration from my own runs that is
   roughly 20% slower (e.g. BF16 vs FP8, concurrency 1 vs 16, prefix
   caching off on a shared-prefix workload).
3. **Investigation**: clarify the baseline -> reproduce apples-to-apples
   -> separate prefill/decode (TTFT vs TPOT) -> check config deltas
   (precision, batching, caching, max model len) -> isolate one variable
   -> fix -> re-measure.
4. **Report back**: what caused the gap, what changed, remaining
   limitations, next steps.
