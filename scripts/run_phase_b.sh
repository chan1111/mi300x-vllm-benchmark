#!/usr/bin/env bash
# Phase B: multi-GPU tensor parallelism + RCCL on MI300X.
#
# Only run after Phase A results are downloaded and published.
# Budget gate: US$80 max, hard stop time decided before launch.
#
# Runs:
#   B0  topology capture (in check_env output)
#   B1  rccl-tests all-reduce across message sizes
#   B2  TP sweep (1/2/4, optionally 8) at concurrency 1 and 16
#       Hypothesis: TP hurts or does not help at concurrency 1
#       (decode all-reduce latency dominates), helps at higher
#       concurrency when compute/memory pressure is high.
#
# Usage:
#   MODEL=Qwen/Qwen2.5-32B-Instruct GPUS=4 ./scripts/run_phase_b.sh
#   MODEL=... GPUS=8 TP_LIST="1 2 4 8" ./scripts/run_phase_b.sh
set -uo pipefail
cd "$(dirname "$0")/.."

: "${MODEL:?Set MODEL, e.g. MODEL=Qwen/Qwen2.5-32B-Instruct}"
GPUS="${GPUS:-4}"
TP_LIST="${TP_LIST:-1 2 4}"
PORT="${PORT:-8000}"
BASE_URL="http://localhost:${PORT}"
OUT_DIR="results/phase-b-raw"
LOG_DIR="${OUT_DIR}/logs"
mkdir -p "$LOG_DIR"

SERVER_PID=""

start_server_tp() {
  local tp="$1"
  echo "=== Starting server: model=$MODEL tensor_parallel=$tp ==="
  MODEL="$MODEL" PREFIX_CACHING=off PORT="$PORT" \
    EXTRA_ARGS="--tensor-parallel-size ${tp}" \
    ./scripts/run_vllm_server.sh > "${LOG_DIR}/b2-tp${tp}.log" 2>&1 &
  SERVER_PID=$!
  local waited=0
  until curl -sf "${BASE_URL}/v1/models" > /dev/null 2>&1; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "Server exited early. Last log lines:"
      tail -30 "${LOG_DIR}/b2-tp${tp}.log"
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
    if (( waited > 1800 )); then
      echo "Server did not become ready within 30 minutes."
      return 1
    fi
  done
  echo "Server ready after ~${waited}s"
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
  sleep 5
}
trap stop_server EXIT

bench() {
  local label="$1" concurrency="$2"
  local num_requests=$(( concurrency > 8 ? concurrency : 8 ))
  python3 scripts/bench_client.py \
    --base-url "$BASE_URL" --model "$MODEL" --label "$label" \
    --concurrency "$concurrency" --num-requests "$num_requests" \
    --input-tokens 512 --output-tokens 256 \
    --out-dir "$OUT_DIR" \
    || echo "WARNING: bench $label reported errors (kept in raw data)"
}

echo "Phase B started at $(date -Is) with GPUS=$GPUS TP_LIST='$TP_LIST'"
./scripts/check_env.sh results/env-phase-b.txt || true

# B1: RCCL microbenchmarks first, before any server holds GPU memory.
GPUS="$GPUS" ./scripts/run_rccl_tests.sh || true

# B2: TP sweep. Same model, same workload, one variable at a time.
for tp in $TP_LIST; do
  if (( tp > GPUS )); then
    echo "Skipping TP=$tp (only $GPUS GPUs)"
    continue
  fi
  if start_server_tp "$tp"; then
    bench "b2-tp${tp}-c1" 1
    bench "b2-tp${tp}-c16" 16
    stop_server
  else
    echo "TP=$tp server failed; record in notes/failures-and-limitations.md"
  fi
done

echo
echo "Phase B finished at $(date -Is)"
echo "Compare TP scaling vs TP=1 in $OUT_DIR/*.summary.json"
echo "Next: download results/, then TERMINATE the instance."
