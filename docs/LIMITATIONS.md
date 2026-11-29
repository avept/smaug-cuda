# Limitations

This tree reproduces SMAUG v0.9 as submitted. It is a historical research artifact.

- Every component of a secret vector is the same polynomial. A counter intended to separate them is not passed to the sampler. The resulting secret has much less entropy than the parameter table suggests. Compatibility with the official responses required keeping that behavior. There is no repaired sampling mode in this tree.
- The PDF and the responses disagree on matrix orientation and on the encapsulation hash `G`. The responses win. See `docs/TRACEABILITY.md`.
- Sparse multiplication reads secret indices. That access pattern depends on the secret. Dense multiplication is more regular and is still not claimed to be constant-time.
- GPU buffers that held secrets are released with `cudaFree`. That does not guarantee the device memory was wiped.
- Host secrets are cleared with a volatile byte loop before release. Copies and compiler-visible registers are outside that wipe.
- Official KAT success is a byte-level compatibility result. It is not a security proof, a decryption-failure measurement, or evidence that the parameter labels still match a modern attack cost.
- The discrete Gaussian is the submission's 10-bit constant-time circuit for D1 (`sigma = 1.0625`), not a fresh sampler from a continuous normal distribution.
