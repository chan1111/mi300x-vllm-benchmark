#!/usr/bin/env bash
# Phase B1: RCCL all-reduce microbenchmarks.
#
# Requires rccl-tests built on the instance (or provided by the image).
# If the binary is missing, this script records that fact and exits
# without failing the whole Phase B run; building rccl-tests from source
# on a paid clock is a decision to make deliberately, not by default.
#
# Usage:
#   GPUS=4 ./scripts/run_rccl_tests.sh
#   RCCL_TEST_BIN=/path/to/all_reduce_perf GPUS=2 ./scripts/run_rccl_tests.sh
set -uo pipefail
cd "$(dirname "$0")/.."

GPUS="${GPUS:-4}"
OUT_DIR="results/phase-b-raw"
mkdir -p "$OUT_DIR"
OUT="${OUT_DIR}/rccl-allreduce-${GPUS}gpu.txt"

BIN="${RCCL_TEST_BIN:-}"
if [[ -z "$BIN" ]]; then
  for candidate in all_reduce_perf /opt/rccl-tests/build/all_reduce_perf \
                   "$HOME/rccl-tests/build/all_reduce_perf"; do
    if command -v "$candidate" > /dev/null 2>&1 || [[ -x "$candidate" ]]; then
      BIN="$candidate"
      break
    fi
  done
fi

{
  echo "=== date ==="; date -Is
  echo "=== GPUs requested: $GPUS ==="
  rocm-smi --showtopo 2>/dev/null || echo "topology not available"
  echo
  if [[ -z "$BIN" ]]; then
    echo "rccl-tests all_reduce_perf NOT FOUND on this instance."
    echo "Recorded as a finding. To build: https://github.com/ROCm/rccl-tests"
  else
    echo "=== $BIN -b 8 -e 512M -f 2 -g $GPUS ==="
    # Small messages (latency-bound, decode-like) through large messages
    # (bandwidth-bound). -c 0 disables correctness checking for speed;
    # run once with -c 1 manually if results look wrong.
    "$BIN" -b 8 -e 512M -f 2 -g "$GPUS" -c 0
  fi
} | tee "$OUT"

echo "Wrote $OUT"
