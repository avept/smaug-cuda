# SMAUG v0.9

Historical research implementation of the original SMAUG key-encapsulation mechanism submitted to KpqC Round 1 on 22 November 2022. The target is byte-for-byte compatibility with the official known-answer tests. This is not a production cryptosystem and it does not claim current security or constant-time behavior.

The supplied archive SHA-256 is `e91b28e2a24c9327fc3a466f7c30ffba30bb78f5f825238dacd087516a2e8658`. The reference sources inside that archive are an external correctness oracle. They are not compiled into this library.

## Parameter sets

| Level | Rank | Secret weight | Ephemeral weight | Public key | Secret key | Ciphertext |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SMAUG128 | 2 | 70 | 66 | 672 | 174 | 768 |
| SMAUG192 | 3 | 50 | 49 | 992 | 185 | 1024 |
| SMAUG256 | 5 | 29 | 28 | 1632 | 182 | 1536 |

All sets use `n = 256`, `q = 1024`, `p = 256`, `t = 2`. Table 1 of the submission PDF swaps `p` and `q`; the values above are the ones required by the official responses. Weights are per polynomial. The PDF table lists the totals `k * h`.

## Backends

| Name | Role |
| --- | --- |
| `cpu-dense` | Schoolbook negacyclic products |
| `cpu-sparse` | Ternary rotate-and-add products |
| `cuda-dense` | The same schoolbook products on a GPU |
| `cuda-sparse` | The same sparse products on a GPU |

Sampling, hashing, serialization, and the KEM protocol stay on the host. CUDA is optional. A CPU-only build does not enable the CUDA language.

## Historical behavior that the KATs require

- Secret-vector components are identical. The submission writes a per-polynomial counter into a buffer that the sampler does not read.
- Key generation computes `b = e - A s`. Encryption rounds `A^T r`. That is the opposite orientation from the PDF formulas, and it is what the responses match.
- Encapsulation does not apply the PDF's extra SHA3-512 `G`. The message is the PKE randomness. Ephemeral polynomials are sampled from `message || SHA3-256(pk) || index`.
- The shared secret is `SHAKE256(message || SHA3-256(ciphertext), 32)`. Implicit rejection uses the stored 32-byte value in place of the message. The public API does not return a validity flag.
- Decapsulation needs the public key separately. The serialized secret key is the sparse secret, `neg_start` bytes, and the rejection secret.

Passing the KATs shows compatibility with that submission. It does not show that the scheme is safe to deploy.

## Dependencies

- CMake 3.25 or newer
- A C++20 compiler
- OpenSSL 3
- CUDA Toolkit 12.4 or newer, only for the CUDA presets
- Google Test and Google Benchmark are fetched by CMake

Ubuntu packages: `cmake`, `g++`, `libssl-dev`.

## Build

```bash
cmake --preset cpu-release
cmake --build --preset cpu-release -j
ctest --test-dir build/cpu-release --output-on-failure
```

Other presets: `cpu-debug`, `cpu-sanitizer`, `cpu-profiling`, `cuda-release`, `cuda-profiling`.

```bash
cmake --preset cuda-release -DCMAKE_CUDA_COMPILER="$CUDA_PATH/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_PATH"
cmake --build --preset cuda-release -j
```

`CMAKE_CUDA_ARCHITECTURES` defaults to `native`. Do not edit source to hard-code a GPU.

## CLI

```bash
./build/cpu-release/smaug_cli info
./build/cpu-release/smaug_cli demo --level 1 --backend cpu-sparse
./build/cpu-release/smaug_cli keygen --level 1 --backend cpu-sparse --pk pk.bin --sk sk.bin
./build/cpu-release/smaug_cli encapsulate --backend cpu-sparse --pk pk.bin --ct ct.bin --ss ss.bin
./build/cpu-release/smaug_cli decapsulate --backend cpu-dense --pk pk.bin --sk sk.bin --ct ct.bin --ss ss2.bin
./build/cpu-release/smaug_cli batch-demo --level 3 --backend cpu-sparse --batch 32
```

Secret keys and shared secrets are written only to the requested files.

## Tests and benchmarks

Official responses live in `tests/kat/vectors`. The suite checks their SHA-256 checksums and runs all 100 cases for every backend that the build can execute. CUDA cases are skipped, and reported as skipped, when the toolkit or a device is absent.

```bash
export PATH="/usr/local/cuda/bin:${PATH}"
export CUDA_PATH="/usr/local/cuda"
export LD_LIBRARY_PATH="/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
./build/cuda-release/smaug_bench --research --output results/raw/cuda
./build/cuda-release/smaug_bench --research --group all --samples 5 --repetitions 1 --budget-ms 1000 --output results/raw/full
./build/cuda-release/smaug_bench --research --group batch --level 1 --backend cuda-sparse --batch 32 --output results/raw/one
python3 scripts/plot_results.py results/raw/cuda/results.json results/figures
bash scripts/profile_gpu.sh
```

`--group summary` is the default and keeps the run small: level 1, and batch sizes 1 and 32 for batch jobs, plus arithmetic, sampling, and primitive jobs. `--group all` runs every supported workload: three security levels, four backends, PKE key generation, encryption, and decryption, KEM key generation, encapsulation, and decapsulation, and KEM batch sizes 1, 8, 32, 128, 512, 1024, 4096, and 16384. `--group` also accepts `arith`, `sampling`, `primitive`, `pke`, `kem`, and `batch`.

`poly_mul_ternary` is one dense polynomial times one ternary polynomial on every backend. `poly_mul_dense` is the separate dense-by-dense product and is only defined for the dense backends. `matrix_vector` remains a rank-2 matrix-vector product. Decapsulation batch jobs repeat one ciphertext so the batch size is the number of decapsulations; the shared secret is checked before timing. A setup failure is written as a failed workload.

`--samples` is the number of warm timing samples (default 5). `--repetitions` repeats the whole cold-then-warm series and is not another name for a sample. `--budget-ms` lets a small workload collect extra samples up to `--max-samples` (default 30). Batches of 512 and larger stay at `--samples` unless `--budget-ms` is passed. p95 is omitted below 20 samples and p99 below 100 samples. `end_to_end_cold` is the measured first call on a fresh workspace. It is not an unmeasured warm-up. Warm samples start only after one untimed call on the same warm workspace. That call is checked, its timing counters are cleared, and it is not stored as a sample. `cuda_context_init` measures stream and workspace creation in this process. It does not by itself represent complete CUDA context initialization from a fresh process, because the driver may already have been used. Kernel and transfer rows are device intervals from the warm samples. They are not wall-clock time and are not added into it.

Each `samples.jsonl` row has the run id, security level, operation, backend, batch size, sample index, repetition index, timing scope, and the measured values. `batch_executions` counts finished batch calls. `completed_operations` counts cryptographic operations inside end-to-end rows. Component rows leave those counts at zero so they are not added twice. A directory that already contains `results.json` is not overwritten; the run is stored in a new subdirectory.

`scripts/profile_gpu.sh` uses `CUDA_PATH` or `/usr/local/cuda`, profiles `poly_mul_ternary` on `cuda-sparse`, and keeps the report only when the tool exits 0 and the report file is non-empty. Nsight timings are not benchmark results. Raw measurements stay under `results/raw/<run>/`. The plotting script does not draw conclusions.

## Layout

Protocol code is shared. Backend code only changes polynomial products, inner products, and q-to-p rounding. See `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, and `docs/LIMITATIONS.md`.

## Team

Repository owner: avept.

The academic contribution statement is left for the project owner. This repository does not supply that statement.
