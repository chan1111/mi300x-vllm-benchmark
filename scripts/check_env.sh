#!/usr/bin/env bash
# Record the exact environment. Run this first on the rented instance;
# the output goes into the repo as results/env.txt.
set -u
mkdir -p results
OUT="${1:-results/env.txt}"

{
  echo "=== date ==="
  date -Is
  echo
  echo "=== uname ==="
  uname -a
  echo
  echo "=== rocminfo (GPU agents) ==="
  rocminfo 2>/dev/null | grep -E "Name:|Marketing Name:|Device Type:" || echo "rocminfo not available"
  echo
  echo "=== rocm-smi ==="
  rocm-smi 2>/dev/null || echo "rocm-smi not available"
  echo
  echo "=== rocm-smi topology ==="
  rocm-smi --showtopo 2>/dev/null || echo "topology not available"
  echo
  echo "=== ROCm version ==="
  cat /opt/rocm/.info/version 2>/dev/null || amd-smi version 2>/dev/null || echo "unknown"
  echo
  echo "=== python / torch / vllm ==="
  python3 - <<'PY'
import sys
print("python:", sys.version)
try:
    import torch
    print("torch:", torch.__version__)
    print("torch HIP version:", getattr(torch.version, "hip", None))
    print("cuda/hip available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device 0:", torch.cuda.get_device_name(0))
        props = torch.cuda.get_device_properties(0)
        print("device 0 total memory GB:", round(props.total_memory / 1e9, 1))
except Exception as exc:
    print("torch check failed:", exc)
try:
    import vllm
    print("vllm:", vllm.__version__)
except Exception as exc:
    print("vllm check failed:", exc)
PY
  echo
  echo "=== disk / memory ==="
  df -h . | tail -1
  free -g | head -2
} | tee "$OUT"

echo
echo "Wrote $OUT"
