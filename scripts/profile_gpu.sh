#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="${HOME}/.local/cuda-12.8/bin:${PATH}"
BIN="${1:-$ROOT/build/cuda-profiling/smaug_bench}"
if [[ ! -x "$BIN" ]]; then
  echo "benchmark binary not found: $BIN" >&2
  exit 1
fi
OUT="$ROOT/results/raw/nsight-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
if command -v nsys >/dev/null; then
  nsys profile -o "$OUT/timeline" --force-overwrite true "$BIN" --research --output "$OUT/bench"
  echo "nsys report: $OUT/timeline.nsys-rep"
else
  echo "nsys is not installed; system timeline was not collected" | tee "$OUT/nsys-missing.txt"
fi
if command -v ncu >/dev/null; then
  ncu --target-processes all -o "$OUT/kernels" --force-overwrite "$BIN" --research --output "$OUT/bench-ncu" || true
  echo "ncu report: $OUT/kernels.ncu-rep"
else
  echo "ncu is not installed; kernel metrics were not collected" | tee "$OUT/ncu-missing.txt"
fi
if command -v compute-sanitizer >/dev/null; then
  compute-sanitizer --tool memcheck "$ROOT/build/cuda-release/smaug_tests" --gtest_filter='OfficialKatTest.AllCases/6' \
    > "$OUT/memcheck.txt" || true
  echo "memcheck: $OUT/memcheck.txt"
else
  echo "compute-sanitizer is not installed" | tee "$OUT/sanitizer-missing.txt"
fi
