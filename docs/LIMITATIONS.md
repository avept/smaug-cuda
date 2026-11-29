# Limitations

This tree reproduces SMAUG v0.9 as submitted. It is a historical research artifact.

- Every component of a secret vector is the same polynomial. A counter intended to separate them is not passed to the sampler. The resulting secret has much less entropy than the parameter table suggests. Compatibility with the official responses required keeping that behavior. There is no repaired sampling mode in this tree.
- The PDF and the responses disagree on matrix orientation and on the encapsulation hash `G`. The responses win. See `docs/TRACEABILITY.md`.
- Sparse multiplication reads secret indices. That access pattern depends on the secret. Dense multiplication is more regular and is still not claimed to be constant-time.
- GPU buffers that held secrets are released with `cudaFree`. That does not guarantee the device memory was wiped.
- Host secrets are cleared with a volatile byte loop before release. Copies and compiler-visible registers are outside that wipe.
- Official KAT success is a byte-level compatibility result. It is not a security proof, a decryption-failure measurement, or evidence that the parameter labels still match a modern attack cost.
- `scripts/profile_gpu.sh` profiles one `cuda-sparse` polynomial product with Nsight Systems and Nsight Compute. It does not turn those traces into benchmark rows. A failed or missing tool is written next to the attempt. On this machine Nsight Systems wrote a timeline, and Nsight Compute stopped with `ERR_NVGPUCTRPERM` because GPU performance counters are not permitted for this user. No kernel-counter report was invented in that case.
- KEM decapsulation batches repeat one ciphertext. The batch size is the number of decapsulations, not the number of distinct ciphertexts. The shared secret is checked before the timed section.
- A cold workspace sample is the measured first call on a new workspace. It is not an unmeasured warm-up. Warm samples follow one untimed, checked call on the reused warm workspace, so the first stored warm sample does not include that workspace's buffer allocation. `cuda_context_init` measures stream and workspace creation in the benchmark process. It does not by itself represent complete CUDA context initialization from a fresh process. Kernel time and transfer time remain sequential device intervals, not wall-clock time.
- Percentiles p95 and p99 are omitted when a workload has fewer than 20 or 100 samples. Large batches default to five warm samples because collecting 100 samples is not practical.
- A KEM batch must use one parameter set. Mixed levels are rejected. Device launches are chunked at 4096 jobs, 128 MiB of matrix payload, or the test override, whichever is smaller, and also at the CUDA grid limit of 65535.
- A `ComputeWorkspace` is not thread-safe. Kernel time and transfer time are separate sums of sequential intervals, not a single wall-clock duration.
- The discrete Gaussian is the submission's 10-bit constant-time circuit for D1 (`sigma = 1.0625`), not a fresh sampler from a continuous normal distribution.
