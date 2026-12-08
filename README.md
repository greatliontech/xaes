# xaes

[![Go Reference](https://pkg.go.dev/badge/github.com/greatliontech/xaes.svg)](https://pkg.go.dev/github.com/greatliontech/xaes)
[![CI](https://github.com/greatliontech/xaes/actions/workflows/ci.yaml/badge.svg)](https://github.com/greatliontech/xaes/actions/workflows/ci.yaml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

`xaes` is a pure-Go, zero-dependency implementation of [C2SP XAES-256-GCM](https://c2sp.org/XAES-256-GCM) extended-nonce authenticated encryption (`256`-bit key, `192`-bit nonce, `128`-bit tag).

Requires Go `1.27` or newer.

## Features

- **C2SP XAES-256-GCM conformance:** Constant-time AES-256 CMAC `K1` derivation (`GF(2^128)` `0x87` reduction) and per-96-bit-prefix `KX` derivation, verified against the official C2SP test vectors, including the 10,000-iteration SHAKE-128 accumulated vector.
- **Amortized nonce-epoch sealer (`SealAppendNonce`, `NextNonce`):** Generates collision-free 192-bit nonces (`N1[12] || fixed[4] || seq_le64[8]`) for up to `2^32` seals per CSPRNG epoch before rotating `(N1, fixed)` automatically, amortizing subkey derivation and GCM key-schedule setup across an entire epoch.
- **Lock-free multi-stream subkey cache (`Open`, `OpenSuffixNonce`, `SealWithNonce`, `AEAD`):** A 256-slot 4-probe `atomic.Pointer` cache scoped to each `*Cipher` (zero mutable package-level globals) keeps repeated reads across many concurrent streams allocation-free.
- **Cache-bypassing one-shot operations (`SealOneShot`, `OpenOneShot`, `OneShotAEAD`):** Encrypts and decrypts single-use random-nonce payloads without polluting the subkey cache.
- **Standard `crypto/cipher.AEAD` adapters (`AEAD`, `OneShotAEAD`):** Exposes 24-byte-nonce, 16-byte-tag `cipher.AEAD` views for libraries and protocols typed against Go's standard AEAD interface.
- **Fail-closed teardown (`Zero`, `ErrZeroed`):** Concurrency-safe, idempotent `(*Cipher).Zero()` detaches the master key schedule, active epoch, and all cached subkeys. Every subsequent operation fails closed.
- **Optional `GOEXPERIMENT=simd` acceleration on `amd64`:** Runtime-dispatched AVX-512 (`VAES` + `VPCLMULQDQ`) and AVX2 (`VAES` + `VPCLMULQDQ`) kernels with automatic fallback to Go's standard library `crypto/aes` + `crypto/cipher`.

## Installation

```sh
go get github.com/greatliontech/xaes
```

## Quick Start

```go
package main

import (
	"crypto/rand"
	"fmt"
	"log"

	"github.com/greatliontech/xaes"
)

func main() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		log.Fatal(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		log.Fatal(err)
	}
	defer c.Zero()

	aad := []byte("record-v1")
	var nonceScratch [xaes.NonceSize]byte

	// Appends ciphertext || tag[16] || nonce[24] (len(plaintext) + xaes.Overhead).
	sealed, err := c.SealAppendNonce(nil, []byte("hello, xaes"), aad, &nonceScratch)
	if err != nil {
		log.Fatal(err)
	}

	plaintext, err := c.OpenSuffixNonce(nil, sealed, aad)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(string(plaintext))
}
```

## Choosing an API

| Use case | Methods | Subkey cache | Wire format |
| :--- | :--- | :--- | :--- |
| Standard encrypt/decrypt with automatic nonces | `SealAppendNonce` / `OpenSuffixNonce` | Uses epoch + cache | `ciphertext \|\| tag[16] \|\| nonce[24]` (`xaes.Overhead` = 40 B) |
| Custom wire layout with zero-alloc sealing | `NextNonce` + `aead.Seal(dst, nonce[12:24], ...)` | Uses epoch | Caller-defined (`nonce[24]` + contiguous `ciphertext \|\| tag[16]`) |
| Explicit 24-byte nonces with repeated 96-bit `N1` prefixes | `SealWithNonce` / `Open` | Populates/reads 256-slot cache | `ciphertext \|\| tag[16]` (`xaes.TagSize` = 16 B) |
| Explicit single-use random 24-byte nonces | `SealOneShot` / `OpenOneShot` | Bypasses cache completely | `ciphertext \|\| tag[16]` (`xaes.TagSize` = 16 B) |
| `crypto/cipher.AEAD` consumers with repeated `N1` prefixes | `c.AEAD()` (`NonceSize() == 24`, `Overhead() == 16`) | Populates/reads 256-slot cache | `ciphertext \|\| tag[16]` (`xaes.TagSize` = 16 B) |
| `crypto/cipher.AEAD` consumers with random 24-byte nonces | `c.OneShotAEAD()` (`NonceSize() == 24`, `Overhead() == 16`) | Bypasses cache completely | `ciphertext \|\| tag[16]` (`xaes.TagSize` = 16 B) |

## AEAD Composition Patterns

C2SP XAES-256-GCM splits its 24-byte nonce into `N1[0:12] || N2[12:24]`. `N1` derives a per-prefix 256-bit AES subkey `KX`, and `N2` serves as a standard 12-byte AES-256-GCM nonce under `KX`. That two-layer structure supports three common AEAD patterns beyond `SealAppendNonce`.

### 1. Standard `crypto/cipher.AEAD` Integration (`AEAD` and `OneShotAEAD`)

When passing `xaes` to a higher-level protocol or library that accepts Go's `cipher.AEAD`, use `c.OneShotAEAD()` if each message draws an independent random 24-byte nonce, or `c.AEAD()` if messages share 12-byte `N1` prefixes (such as a per-session prefix plus a counter):

```go
func sealPacket(aead cipher.AEAD, aad, plaintext []byte) ([]byte, error) {
	nonce := make([]byte, aead.NonceSize()) // 24 bytes
	if _, err := rand.Read(nonce); err != nil {
		return nil, err
	}
	// Prepend nonce[24] before ciphertext || tag[16].
	return aead.Seal(nonce, nonce, plaintext, aad), nil
}

func openPacket(aead cipher.AEAD, aad, packet []byte) ([]byte, error) {
	if len(packet) < aead.NonceSize()+aead.Overhead() {
		return nil, xaes.ErrOpen
	}
	ns := aead.NonceSize()
	return aead.Open(nil, packet[:ns], packet[ns:], aad)
}

// Random per-packet nonces: bypass the subkey cache with OneShotAEAD.
packet, err := sealPacket(c.OneShotAEAD(), []byte("rpc-v1"), []byte("payload"))
```

### 2. Custom Wire Framing and Prefix Nonces (`NextNonce`)

`NextNonce` mints a collision-free 24-byte nonce in the active epoch and returns the already-expanded 12-byte-nonce `cipher.AEAD` for `N1 = nonce[0:12]`. Passing `nonce[12:24]` to `aead.Seal` lets you place a cleartext header, the 24-byte nonce, and the contiguous `ciphertext || tag[16]` payload anywhere in a preallocated buffer without extra copies or heap allocations (layouts that store a detached 16-byte tag separately slice out the trailing tag after `Seal` and recombine `ciphertext || tag` before `Open`):

```go
// Wire record: [version(1) | seq_be64(8) | nonce(24) | ciphertext(N) | tag(16)]
const hdrSize = 1 + 8
frame := make([]byte, hdrSize+xaes.NonceSize, hdrSize+xaes.NonceSize+len(payload)+xaes.TagSize)
frame[0] = 1
binary.BigEndian.PutUint64(frame[1:9], seq)

var nonce [xaes.NonceSize]byte
innerAEAD, err := c.NextNonce(&nonce)
if err != nil {
	return err
}
copy(frame[hdrSize:hdrSize+xaes.NonceSize], nonce[:])

// Bind the cleartext header as AAD and seal payload directly after the nonce.
frame = innerAEAD.Seal(frame, nonce[12:24], payload, frame[:hdrSize])

// Open verifies the header AAD alongside the ciphertext and tag.
plain, err := c.Open(nil, frame[hdrSize:hdrSize+xaes.NonceSize], frame[hdrSize+xaes.NonceSize:], frame[:hdrSize])
```

### 3. Ordered Chunked Stream Encryption (`SealWithNonce` / `Open`)

To encrypt a multi-chunk file or stream (STREAM online authenticated encryption), draw one random 16-byte stream ID (`nonce[0:16]`, keeping `N1 = nonce[0:12]` fixed across the stream while using the extra 32 random bits in `nonce[12:16]` for 128-bit multi-stream collision resistance) and pack a 63-bit chunk index plus a 1-bit final-chunk marker into `nonce[16:24]`. Because `N1` stays constant for the whole stream, `SealWithNonce` and `Open` derive the subkey once and hit the lock-free cache on every chunk:

```go
func chunkNonce(streamID [16]byte, index uint64, final bool) [xaes.NonceSize]byte {
	if index >= 1<<63 {
		panic("stream chunk counter overflow")
	}
	var n [xaes.NonceSize]byte
	copy(n[0:16], streamID[:])
	word := index << 1
	if final {
		word |= 1
	}
	binary.BigEndian.PutUint64(n[16:24], word)
	return n
}
```

To prevent chunk reordering, dropping, and stream truncation, enforce two framing rules on top of `chunkNonce`:

1. Always emit at least one chunk (encode an empty stream as a single zero-length chunk with `index = 0` and `final = true`), carry each frame's `final` marker in its wire header, and fail closed on the receiver if EOF arrives before authenticating a frame with `final == true`.
2. Reject any trailing frames or bytes after authenticating the `final == true` frame.

## Lifecycle and Security Notes

- **Concurrency:** A `*Cipher` is safe for concurrent use by multiple goroutines across all methods, including `AEAD()`, `OneShotAEAD()`, and concurrent calls to `Zero()`.
- **In-place buffers:** To reuse an input buffer in place, pass `input[:0]` as `dst` (or `buf[:hdr]` with input at `buf[hdr:]`). Otherwise `dst`'s remaining capacity must not overlap the input or `additionalData` (when `dst` has sufficient capacity, invalid overlap with the written output panics, including `SealAppendNonce`'s trailing 24-byte nonce). For `SealAppendNonce`, passing a non-nil `nonceScratch`, `cap(dst)-len(dst) >= len(plaintext)+Overhead`, and `plaintext` aliasing `dst[len(dst):]` encrypts in place with zero allocations. On `ErrOpen`, `Open`, `OpenOneShot`, `OpenSuffixNonce`, and the `Open` method of `AEAD` or `OneShotAEAD` may overwrite and zero `dst`'s remaining capacity up to the plaintext length.
- **Fail-closed teardown:** Call `c.Zero()` when a key is retired. After `Zero()`, `NextNonce`, `SealAppendNonce`, `Open`, `OpenOneShot`, `OpenSuffixNonce`, and the `Open` method of `AEAD` or `OneShotAEAD` return `ErrZeroed`, while `SealWithNonce`, `SealOneShot`, and the `Seal` method of `AEAD` or `OneShotAEAD` panic (matching `cipher.AEAD.Seal`'s non-error signature).
- **AAD and key commitment:** Pass domain-separated `additionalData` (such as protocol version, record type, and identifier) to prevent ciphertext transplantation across contexts. Because XAES-256-GCM (like AES-GCM) is not key-committing on its own, protocols requiring key commitment should verify a separate key-commitment tag (for example, an HMAC-SHA256 over a fixed domain label) alongside the ciphertext.

## Optional SIMD Acceleration (`amd64`)

- **Default build (`!goexperiment.simd || !amd64`):** Uses Go's standard library `crypto/aes` and `crypto/cipher`.
- **`GOEXPERIMENT=simd` on `amd64`:** Selects the best kernel at `Cipher` creation time:
  1. **AVX-512 (`VAES` + `VPCLMULQDQ`)** — single-pass 16-block (`256 B`) stitched CTR + 16-way aggregated GHASH.
  2. **AVX2 (`VAES` + `VPCLMULQDQ`)** — single-pass 8-block (`128 B`) stitched CTR + 8-way aggregated GHASH with zero AVX-512/ZMM/EVEX instructions.
  3. **Standard-library fallback** — used automatically on CPUs without `VAES`/`VPCLMULQDQ` or when `GODEBUG=simd=0` is set.

Every SIMD entry point executes `VZEROUPPER` (`archsimd.ClearAVXUpperBits()`) before returning.

## Errors

All sentinel errors are immutable values of type `xaes.Error` and can be checked with `errors.Is`:

| Sentinel | Meaning |
| :--- | :--- |
| `ErrInvalidKeySize` | Master key length passed to `New` is not `KeySize` (32 bytes) |
| `ErrInvalidNonceSize` | Nonce length passed to `Open`, `OpenOneShot`, or an `AEAD`/`OneShotAEAD` `Open` call is not `NonceSize` (24 bytes) |
| `ErrOpen` | Authentication failed or `OpenSuffixNonce` input is shorter than `Overhead` (40 bytes) |
| `ErrZeroed` | Operation attempted on a `Cipher` after `Zero()` |

## Testing

```sh
# Standard build
go test -race -count=1 ./...

# Optional amd64 SIMD build
GOEXPERIMENT=simd go test -race -count=1 ./...
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
