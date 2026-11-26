# xaes

`github.com/greatliontech/xaes` implements [C2SP XAES-256-GCM](https://c2sp.org/XAES-256-GCM) extended-nonce authenticated encryption in pure Go with zero external dependencies.

## Features

- **C2SP XAES-256-GCM Conformance:** Constant-time AES-256 CMAC `K1` subkey derivation (`GF(2^128)` `0x87` reduction) and per-96-bit-prefix `KX` derivation (`M1 || M2`), verified against all official C2SP vectors including the 10,000-iteration SHAKE-128 accumulated randomized vector.
- **Amortized Nonce-Epoch Sealer (`NextNonce`, `SealAppendNonce`):** Mints collision-free 192-bit nonces (`N1[12] || fixed[4] || seq_le64[8]`) for up to `2^32` invocations per CSPRNG epoch before rotating `(N1, fixed)` automatically, amortizing subkey derivation and GCM key schedule setup across `2^32` seals.
- **Lock-Free Multi-Stream Subkey Cache (`Open`, `OpenSuffixNonce`, `SealWithNonce`):** 256-slot 4-probe `atomic.Pointer` cache scoped per `Cipher` instance (zero mutable package-level globals), sustaining zero-allocation multi-file/multi-segment reads across over a hundred concurrent active prefixes.
- **Cache-Bypassing One-Shot Operations (`SealOneShot`, `OpenOneShot`):** Encrypts and decrypts single-use-nonce payloads (such as large stream frames with random 192-bit nonces) without reading or polluting the 256-slot subkey cache, expanding and wiping ephemeral stack-resident GCM schedules with `0 allocs/op` on `GOEXPERIMENT=simd && amd64`.
- **Fail-Closed Lifecycle Teardown (`Zero`, `ErrZeroed`):** Concurrency-safe, idempotent `(*Cipher).Zero()` atomically detaches the master key schedule, active nonce-epoch sealer, and all 256 cached subkey schedules without read-path lock contention; subsequent calls fail closed with `ErrZeroed` (or panic on `SealWithNonce` / `SealOneShot`).
- **Optional `GOEXPERIMENT=simd` Acceleration (`amd64`):**
  - Default build (`!goexperiment.simd || !amd64`): standard-library `crypto/aes` + `crypto/cipher` kernel.
  - `GOEXPERIMENT=simd` on `amd64`: runtime-dispatched three-tier backend:
    1. **512-bit AVX-512 (`VAES` + `VPCLMULQDQ`)** — single-pass 16-block (`256 B`) 4x-ZMM stitched CTR + 16-way aggregated GHASH (e.g. AMD Zen 4 / Zen 5).
    2. **256-bit AVX2 (`VAES` + `VPCLMULQDQ`)** — single-pass 8-block (`128 B`) 4x-YMM stitched CTR + 8-way aggregated GHASH with zero AVX-512/ZMM/EVEX or legacy non-VEX SSE instructions (e.g. Intel Lunar Lake / Arrow Lake / Alder Lake).
    3. **Scalar/AES-NI fallback** — automatic fallback to Go's standard library on CPUs without `VAES`/`VPCLMULQDQ` or under `GODEBUG=simd=0`.
  - Every SIMD entry point executes `VZEROUPPER` (`archsimd.ClearAVXUpperBits()`) before returning to callers.

## Layering

`xaes` owns Layer 1 (the XAES-256-GCM cryptographic primitive, nonce-epoch lifecycle, and subkey cache). Storage wire envelopes, domain-separated additional authenticated data (AAD), and key-commitment headers (Layer 2) remain owned by each consumer.
