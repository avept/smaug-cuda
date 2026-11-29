#!/usr/bin/env bash
# Focused Nsight capture of one CUDA polynomial product.
# Timings from these tools are profiling measurements. They are not benchmark results.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

if [[ -x /usr/local/cuda/bin/nvcc ]]; then
  CUDA_PATH="/usr/local/cuda"
elif [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
  CUDA_PATH="${CUDA_PATH}"
elif command -v nvcc >/dev/null 2>&1; then
  CUDA_PATH="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
else
  echo "nvcc was not found. Set CUDA_PATH to the CUDA toolkit." >&2
  exit 1
fi
export CUDA_PATH
export PATH="${CUDA_PATH}/bin:${PATH}"
if [[ -d "${CUDA_PATH}/lib64" ]]; then
  export LD_LIBRARY_PATH="${CUDA_PATH}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

BIN="${1:-$ROOT/build/cuda-profiling/smaug_bench}"
if [[ ! -x "$BIN" && -x "$ROOT/build/cuda-release/smaug_bench" ]]; then
  BIN="$ROOT/build/cuda-release/smaug_bench"
fi
if [[ ! -x "$BIN" ]]; then
  echo "benchmark binary not found: $BIN" >&2
  exit 1
fi

OUT="$ROOT/results/raw/nsight-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
{
  echo "cuda_path=${CUDA_PATH}"
  nvcc --version
  nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader || true
  nsys --version || true
  ncu --version || true
} > "$OUT/environment.txt"

record_failure() {
  local tool="$1"
  local status="$2"
  echo "${tool} failed with exit ${status}" | tee "$OUT/${tool}-failed.txt" >&2
}

if ! command -v nsys >/dev/null 2>&1; then
  echo "nsys is not installed; system timeline was not collected" | tee "$OUT/nsys-missing.txt"
  exit 1
fi
set +e
nsys profile --force-overwrite=true -o "$OUT/timeline" \
  "$BIN" --research --group arith --operation poly_mul_ternary --backend cuda-sparse --level 1 \
  --samples 3 --budget-ms 0 --repetitions 1 --output "$OUT/bench-nsys"
nsys_status=$?
set -e
if [[ "$nsys_status" -ne 0 || ! -s "$OUT/timeline.nsys-rep" ]]; then
  record_failure nsys "$nsys_status"
  exit 1
fi
echo "nsys report: $OUT/timeline.nsys-rep"

if ! command -v ncu >/dev/null 2>&1; then
  echo "ncu is not installed; kernel metrics were not collected" | tee "$OUT/ncu-missing.txt"
  exit 1
fi
set +e
ncu --target-processes all --kernel-name regex:sparse_matvec_kernel --launch-count 4 \
  -o "$OUT/kernels" --force-overwrite \
  "$BIN" --research --group arith --operation poly_mul_ternary --backend cuda-sparse --level 1 \
  --samples 1 --budget-ms 0 --repetitions 1 --output "$OUT/bench-ncu"
ncu_status=$?
set -e
if [[ "$ncu_status" -ne 0 || ! -s "$OUT/kernels.ncu-rep" ]]; then
  record_failure ncu "$ncu_status"
  echo "Nsight Systems report is valid. Nsight Compute did not produce kernels.ncu-rep." >&2
  exit "$ncu_status"
fi
echo "ncu report: $OUT/kernels.ncu-rep"
echo "Profiling reports are not benchmark results. Use smaug_bench --research for measurements."
