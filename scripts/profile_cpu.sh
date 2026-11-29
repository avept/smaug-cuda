#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/build/cpu-profiling/smaug_bench}"
if [[ ! -x "$BIN" && -x "$ROOT/build/cpu-release/smaug_bench" ]]; then
  BIN="$ROOT/build/cpu-release/smaug_bench"
fi
if ! command -v perf >/dev/null 2>&1; then
  echo "perf is not installed" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  echo "benchmark binary not found: $BIN" >&2
  exit 1
fi
OUT="$ROOT/results/raw/perf-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
set +e
perf record -g --call-graph dwarf -o "$OUT/perf.data" -- \
  "$BIN" --research --group arith --operation poly_mul_ternary --backend cpu-sparse --level 1 \
  --samples 5 --budget-ms 0 --repetitions 1 --output "$OUT/bench"
perf_status=$?
set -e
if [[ "$perf_status" -ne 0 || ! -s "$OUT/perf.data" ]]; then
  echo "perf record failed with exit ${perf_status}" | tee "$OUT/perf-failed.txt" >&2
  exit 1
fi
perf report --stdio -i "$OUT/perf.data" > "$OUT/report.txt"
if [[ ! -s "$OUT/report.txt" ]]; then
  echo "perf report was not written" | tee "$OUT/perf-failed.txt" >&2
  exit 1
fi
echo "perf report: $OUT/report.txt"
