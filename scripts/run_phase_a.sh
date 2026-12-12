#!/usr/bin/env bash
# Phase A: single-GPU MI300X + vLLM benchmark sequence.
#
# Runs, in order:
#   A0  sanity model smoke test            (skipped if SANITY_MODEL empty)
#   A1  baseline BF16, prefix caching off, concurrency 1/4/16/64
#   A3  prefix caching on vs off, shared-prefix workload
#   A4  long context (~8k input), concurrency 1/4
#   A2  FP8 comparison                     (on-the-fly FP8 from MODEL by
#                                           default; a pre-quantized
#                                           MODEL_FP8 checkpoint overrides)
#
# The server is restarted between configurations so settings never leak
# across experiments. Every run writes raw CSV + summary JSON under
# results/phase-a-raw/, and server logs under results/phase-a-raw/logs/.
#
# Usage:
#   MODEL=Qwen/Qwen2.5-32B-Instruct ./scripts/run_phase_a.sh
#   QUICK=1 MODEL=... ./scripts/run_phase_a.sh     # smaller sweep, ~1/3 time
#   MODEL=... ./scripts/run_phase_a.sh   # A2 uses on-the-fly FP8, no extra download
#   MODEL=... MODEL_FP8=<fp8-checkpoint> ./scripts/run_phase_a.sh  # pre-quantized instead
#   SKIP_FP8=1 MODEL=... ./scripts/run_phase_a.sh                 # skip A2 entirely
#
# Before renting: read RUNBOOK.md. Set a timer. Terminate the instance
# right after downloading results/.
set -uo pipefail
cd "$(dirname "$0")/.."

: "${MODEL:?Set MODEL, e.g. MODEL=Qwen/Qwen2.5-32B-Instruct}"
SANITY_MODEL="${SANITY_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
MODEL_FP8="${MODEL_FP8:-}"
PORT="${PORT:-8000}"
BASE_URL="http://localhost:${PORT}"
OUT_DIR="results/phase-a-raw"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$LOG_DIR"

if [[ "${QUICK:-0}" == "1" ]]; then
  CONCURRENCIES=(1 16)
  OUTPUT_TOKENS=128
else
  CONCURRENCIES=(1 4 16 64)
  OUTPUT_TOKENS=256
fi

SERVER_PID=""

start_server() {
  local model="$1" prefix="$2" log_name="$3" quantization="${4:-}"
  echo "=== Starting server: model=$model prefix_caching=$prefix quantization=${quantization:-none} ==="
  MODEL="$model" PREFIX_CACHING="$prefix" QUANTIZATION="$quantization" PORT="$PORT" \
    ./scripts/run_vllm_server.sh > "${LOG_DIR}/${log_name}.log" 2>&1 &
  SERVER_PID=$!
  local waited=0
  until curl -sf "${BASE_URL}/v1/models" > /dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Server exited early. Last log lines:"
      tail -30 "${LOG_DIR}/${log_name}.log"
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
    if (( waited > 1800 )); then
      echo "Server did not become ready within 30 minutes."
      return 1
    fi
  done
  echo "Server ready after ~${waited}s (log: ${LOG_DIR}/${log_name}.log)"
}

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Stopping server (pid $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    for _ in $(seq 1 24); do
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 5
    done
    kill -9 "$SERVER_PID" 2>/dev/null || true
  fi
  SERVER_PID=""
  sleep 5  # let GPU memory clear before the next config
}
trap stop_server EXIT

bench() {
  local label="$1" model="$2" concurrency="$3" input_tokens="$4" shared="${5:-}"
  local num_requests=$(( concurrency > 8 ? concurrency : 8 ))
  local extra=()
  [[ "$shared" == "shared" ]] && extra+=(--shared-prefix)
  python3 scripts/bench_client.py \
    --base-url "$BASE_URL" --model "$model" --label "$label" \
    --concurrency "$concurrency" --num-requests "$num_requests" \
    --input-tokens "$input_tokens" --output-tokens "$OUTPUT_TOKENS" \
    --out-dir "$OUT_DIR" "${extra[@]}" \
    || echo "WARNING: bench $label reported errors (kept in raw data)"
}

echo "Phase A started at $(date -Is)"
./scripts/check_env.sh results/env.txt || true

# --- A0: sanity -----------------------------------------------------------
if [[ -n "$SANITY_MODEL" ]]; then
  if start_server "$SANITY_MODEL" off "a0-sanity"; then
    bench "a0-sanity-c1" "$SANITY_MODEL" 1 512
    stop_server
  else
    echo "A0 sanity failed; fix the stack before burning time on the main model."
    exit 1
  fi
fi

# --- A1: baseline BF16, prefix caching off --------------------------------
start_server "$MODEL" off "a1-baseline-bf16" || exit 1
for c in "${CONCURRENCIES[@]}"; do
  bench "a1-bf16-c${c}" "$MODEL" "$c" 512
done
# A3 (off half) + A4 reuse this same server config
bench "a3-prefix-off-shared-c4" "$MODEL" 4 2048 shared
bench "a4-longctx-c1" "$MODEL" 1 8192
bench "a4-longctx-c4" "$MODEL" 4 8192
stop_server

# --- A3: prefix caching on, shared-prefix workload -------------------------
start_server "$MODEL" on "a3-prefix-on" || exit 1
bench "a3-prefix-on-shared-c4" "$MODEL" 4 2048 shared
# Control: same server, non-shared prompts. Prefix caching should not help here.
bench "a3-prefix-on-unique-c4" "$MODEL" 4 2048
stop_server

# --- A2: FP8 comparison ----------------------------------------------------
# Default: on-the-fly FP8 quantization of the same BF16 checkpoint
# (--quantization fp8, supported on MI300X via ROCm). Same weights as A1,
# no second ~32 GB checkpoint download on a paid clock. Set MODEL_FP8 to
# benchmark a pre-quantized checkpoint instead, SKIP_FP8=1 to skip A2.
if [[ "${SKIP_FP8:-0}" == "1" ]]; then
  echo "SKIP_FP8=1; skipping A2 FP8 comparison."
elif [[ -n "$MODEL_FP8" ]]; then
  if start_server "$MODEL_FP8" off "a2-fp8"; then
    bench "a2-fp8-c1" "$MODEL_FP8" 1 512
    bench "a2-fp8-c16" "$MODEL_FP8" 16 512
    stop_server
  else
    echo "FP8 server failed to start; record this in notes/failures-and-limitations.md"
  fi
else
  if start_server "$MODEL" off "a2-fp8" "fp8"; then
    bench "a2-fp8-c1" "$MODEL" 1 512
    bench "a2-fp8-c16" "$MODEL" 16 512
    stop_server
  else
    echo "FP8 server failed to start; record this in notes/failures-and-limitations.md"
  fi
fi

echo
echo "Phase A finished at $(date -Is)"
python3 scripts/summarize.py || true
echo "Next: download results/, then TERMINATE the instance."
