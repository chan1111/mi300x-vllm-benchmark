#!/usr/bin/env bash
# Start a vLLM server with explicit, recorded settings.
#
# Usage:
#   MODEL=Qwen/Qwen2.5-32B-Instruct PREFIX_CACHING=off ./scripts/run_vllm_server.sh
#
# Env vars:
#   MODEL            (required) Hugging Face model id or local path
#   PORT             default 8000
#   DTYPE            default bfloat16, or auto when QUANTIZATION is
#                    fp8/ptpc_fp8 (per AMD ROCm vLLM guidance)
#   QUANTIZATION     optional, e.g. fp8 for on-the-fly FP8 quantization of
#                    a BF16 checkpoint (leave empty for a plain BF16 run;
#                    for an FP8 checkpoint model, vLLM usually auto-detects)
#   PREFIX_CACHING   on | off   (default off; note vLLM V1 enables prefix
#                    caching by default, so "off" must be explicit)
#   MAX_MODEL_LEN    default 16384
#   GPU_MEM_UTIL     default 0.90
#   EXTRA_ARGS       any extra vllm serve flags, recorded in the log
set -euo pipefail

: "${MODEL:?Set MODEL, e.g. MODEL=Qwen/Qwen2.5-32B-Instruct}"
PORT="${PORT:-8000}"
QUANTIZATION="${QUANTIZATION:-}"
if [[ -z "${DTYPE:-}" ]]; then
  case "$QUANTIZATION" in
    fp8|ptpc_fp8) DTYPE="auto" ;;
    *) DTYPE="bfloat16" ;;
  esac
fi
PREFIX_CACHING="${PREFIX_CACHING:-off}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-16384}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

ARGS=(
  serve "$MODEL"
  --host 0.0.0.0
  --port "$PORT"
  --dtype "$DTYPE"
  --max-model-len "$MAX_MODEL_LEN"
  --gpu-memory-utilization "$GPU_MEM_UTIL"
)

if [[ -n "$QUANTIZATION" ]]; then
  ARGS+=(--quantization "$QUANTIZATION")
fi

if [[ "$PREFIX_CACHING" == "on" ]]; then
  ARGS+=(--enable-prefix-caching)
else
  ARGS+=(--no-enable-prefix-caching)
fi

echo "Starting: vllm ${ARGS[*]} ${EXTRA_ARGS}"
# shellcheck disable=SC2086
exec vllm "${ARGS[@]}" ${EXTRA_ARGS}
