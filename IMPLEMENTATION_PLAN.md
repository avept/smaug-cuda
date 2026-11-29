# Implementation plan

SMAUG v0.9 CPU and CUDA backends, locked to the official KpqC Round 1 responses. Academic analysis stays with the project owner.

## Status

| Milestone | State |
| --- | --- |
| M0–M1 Repository and CMake presets | Done |
| M2–M5 Modular, polynomial, and matrix arithmetic | Done |
| M6–M9 OpenSSL, KAT DRBG, sampling, rounding, packing | Done |
| M10–M12 CPU PKE/KEM and 300 `cpu-dense` KATs | Done |
| M13 `cpu-sparse` differential tests and 300 KATs | Done |
| M14–M17 CUDA dense/sparse, hybrid KEM, CUDA KATs | Done. Release suite: 38 tests passed, including 1,200 KAT combinations and 192 cross-backend workflows |
| M18–M20 Batch API, cross-backend triples, CLI | KEM batches use chunked device kernels and a reusable workspace. Scalar APIs remain |
| M21–M24 Benchmarks, profiling, sanitizers, docs | Comparable polynomial products, PKE jobs, and full KEM batch sizes are in the research harness. ASan/UBSan: 31 passed, 7 CUDA skips. Compute Sanitizer memcheck, racecheck, initcheck, and synccheck: 0 errors on the batch and CUDA-vs-CPU arithmetic tests. Profiling scripts target the installed CUDA toolkit and a single GPU workload |

## Architecture

Public API in `include/smaug`. One PKE/KEM implementation in `src/protocol` and `src/kem.cpp`. Arithmetic dispatch in `src/backend/arith.cpp`. CUDA kernels in `src/backend/cuda/arith.cu` are compiled only when `SMAUG_ENABLE_CUDA` is on.

Randomness for ordinary calls is OpenSSL `RAND_bytes`. The AES-256 CTR DRBG is constructed only by tests and by callers that pass a `KatDrbg`.

## Batch and GPU memory

CPU batches draw coins in index order and then evaluate jobs in that order. CUDA matrix products use one launch whose grid covers every job, not a loop of synchronous single-job launches. Device buffers are allocated for the call, outside the per-coefficient loop. Empty batches return success and do not allocate.

## Benchmarks

`smaug_bench --research` writes `results.json`, `results.csv`, and `samples.jsonl`. The default group is `summary`. `--group all` is the full matrix, including PKE and KEM batch sizes 1 through 16384. `poly_mul_ternary` is the same dense-by-ternary product on every backend. Dense-by-dense multiplication is `poly_mul_dense`. A matrix-vector row is not a polynomial multiplication. Speedup is only meaningful for the same operation, level, batch, and timing scope. A kernel-only row is not comparable to a full CPU KEM row, and an Nsight report is not a benchmark result. Figures come from `scripts/plot_results.py`.

## Blockers

None for the CPU targets. CUDA execution needs Toolkit 12.4+ and a device. The profiling script detects `/usr/local/cuda` or `CUDA_PATH` and records a missing tool or a failed report instead of inventing one. Nsight Compute can fail when the driver denies performance-counter access.
