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
./build/cuda-release/smaug_bench --research --output results/raw/cuda
./build/cuda-release/smaug_bench --research --group all --output results/raw/full
./build/cuda-release/smaug_bench --research --group batch --level 1 --backend cuda-sparse --batch 32 --output results/raw/one
python3 scripts/plot_results.py results/raw/cuda/results.json results/figures
PATH="$HOME/.local/cuda-12.8/bin:$PATH" bash scripts/profile_gpu.sh
```

`--group summary` is the default and keeps the run small. `--group all` runs every operation, level, backend, and batch size. `--group` accepts `arith`, `sampling`, `primitive`, `kem`, and `batch`. A directory that already contains `results.json` is not overwritten; the run is stored in a new subdirectory. Raw samples are `samples.jsonl`. Summaries are `results.json` and `results.csv`. Percentile p95 is omitted below 20 samples and p99 below 100 samples.

Raw measurements stay under `results/raw/<run>/`. The plotting script does not draw conclusions.

## Layout

Protocol code is shared. Backend code only changes polynomial products, inner products, and q-to-p rounding. See `IMPLEMENTATION_PLAN.md`, `docs/TRACEABILITY.md`, and `docs/LIMITATIONS.md`.

## Team

Repository owner: avept.

The academic contribution statement is left for the project owner. This repository does not supply that statement.
