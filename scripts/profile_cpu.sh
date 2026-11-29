#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/build/cpu-profiling/smaug_bench}"
if ! command -v perf >/dev/null; then
  echo "perf is not installed" >&2
  exit 1
fi
if [[ ! -x "$BIN" ]]; then
  echo "benchmark binary not found: $BIN" >&2
  exit 1
fi
OUT="$ROOT/results/raw/perf-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
perf record -g --call-graph dwarf -o "$OUT/perf.data" -- "$BIN" --benchmark_filter=BM_DenseMul --benchmark_min_time=1s
perf report --stdio -i "$OUT/perf.data" > "$OUT/report.txt"
echo "perf report: $OUT/report.txt"
