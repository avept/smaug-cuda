# Specification traceability

Source specification: `references/Smaug.pdf`, SMAUG v0.9, KpqC Round 1. Acceptance oracle: `tests/kat/vectors`.

| Spec item | Implementation | Test | Compatibility note |
| --- | --- | --- | --- |
| `R_q`, `R_p`, `x^256 = -1` | `include/smaug/math/poly.hpp` | `tests/unit/math_test.cpp` | Canonical residues, not the MSB `uint16` layout |
| Schoolbook and sparse products | `poly.hpp`, `sparse.hpp`, `src/backend/cuda/arith.cu` | math tests, differential test, KATs | Sparse form is `sum_P x^i a - sum_N x^j a` |
| Matrix orientation | `src/protocol/compat.hpp` | non-symmetric matrix test, KATs | Keygen uses `e - A s`. Encrypt uses `A^T r` |
| HWT | `src/protocol/sampling.cpp` | KAT secret keys | SHAKE256 blocks of 32 bytes, six 10-bit trials per word |
| Repeated secrets | `sample_secret_polynomial` | KAT structural test | Counter buffer is not the sampler input |
| D1 noise | `d1_centered` | KAT public keys | 10-bit constant-time circuit, magnitude 0..3 |
| Public matrix | `expand_a` | KATs | SHAKE128, row-major, 320 bytes per polynomial |
| Rounding | `rounding.hpp`, CUDA rounding kernel | exhaustive residue tests, KATs | `(x + 2) >> 2` into `Z_256`; `(y + 64) >> 7` into `Z_2` |
| Packing | `packing.hpp` | bit-position tests, KATs | Four 10-bit coefficients per five bytes |
| KEM hashes | `src/kem.cpp`, `src/protocol/pke.cpp` | KATs | No SHA3-512 `G`. `K = SHAKE256(mu \|\| SHA3-256(ct))` |
| Implicit rejection | `decapsulate` | negative and KAT decapsulation | No public validity flag |
| KAT DRBG | `src/crypto/drbg.cpp` | `crypto_test.cpp`, KAT suite | AES-256 CTR, update after each request |

Where the PDF and the archived responses disagree, the response bytes were kept and the difference is recorded here.
