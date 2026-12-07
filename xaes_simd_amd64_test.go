//go:build goexperiment.simd && amd64

package xaes

import (
	"bytes"
	"crypto/aes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"simd/archsimd"
	"strconv"
	"strings"
	"testing"
)

func newCipherTierForTest(t testing.TB, key []byte, tier simdTier) *Cipher {
	t.Helper()
	var keyCopy [KeySize]byte
	copy(keyCopy[:], key)
	c := &Cipher{randReader: rand.Reader}
	b := &cipherBackend{}
	b.initBackendTier(&keyCopy, tier)
	c.backend.Store(b)
	if err := c.rotateSealEpoch(nil); err != nil {
		t.Fatal(err)
	}
	return c
}

func availableTestTiers() []struct {
	name string
	tier simdTier
} {
	tiers := []struct {
		name string
		tier simdTier
	}{
		{"scalar-stdlib", tierScalar},
	}
	hw := detectSIMDTier()
	if hw >= tierAVX2 {
		tiers = append(tiers, struct {
			name string
			tier simdTier
		}{"avx2-vaes", tierAVX2})
	}
	if hw >= tierAVX512 {
		tiers = append(tiers, struct {
			name string
			tier simdTier
		}{"avx512-vaes", tierAVX512})
	}
	return tiers
}

// TestSelectSIMDTierTruthTable exhaustively evaluates all 2^7 * 5 = 640 feature
// and vector-width combinations of selectSIMDTier, ensuring AVX-512 is never
// selected without AVX512+AVX512VAES+AVX512VPCLMUL+vecBits>=512 and AVX2 is
// never selected without !emulated+hasCLMUL+AVX2+VAES+vecBits>=256.
func TestSelectSIMDTierTruthTable(t *testing.T) {
	vecSizes := []int{0, 128, 255, 256, 511, 512, 1024}
	for mask := 0; mask < (1 << 7); mask++ {
		emulated := (mask & (1 << 0)) != 0
		hasCLMUL := (mask & (1 << 1)) != 0
		hasAVX512 := (mask & (1 << 2)) != 0
		hasAVX512VAES := (mask & (1 << 3)) != 0
		hasAVX512VPCLMUL := (mask & (1 << 4)) != 0
		hasAVX2 := (mask & (1 << 5)) != 0
		hasVAES := (mask & (1 << 6)) != 0

		for _, vecBits := range vecSizes {
			got := selectSIMDTier(
				emulated, hasCLMUL, vecBits,
				hasAVX512, hasAVX512VAES, hasAVX512VPCLMUL,
				hasAVX2, hasVAES,
			)
			var want simdTier
			switch {
			case emulated || !hasCLMUL:
				want = tierScalar
			case vecBits >= 512 && hasAVX512 && hasAVX512VAES && hasAVX512VPCLMUL:
				want = tierAVX512
			case vecBits >= 256 && hasAVX2 && hasVAES:
				want = tierAVX2
			default:
				want = tierScalar
			}
			if got != want {
				t.Fatalf("mask=%#02x vecBits=%d: got tier %d, want %d", mask, vecBits, got, want)
			}
		}
	}

	// Exact boundary checks on GCM 64 GiB plaintext/ciphertext limits.
	checkGCMPlaintextSize(0)
	checkGCMPlaintextSize(gcmMaxPlaintextSize)
	panicked := false
	func() {
		defer func() {
			if recover() != nil {
				panicked = true
			}
		}()
		checkGCMPlaintextSize(gcmMaxPlaintextSize + 1)
	}()
	if !panicked {
		t.Fatal("checkGCMPlaintextSize(gcmMaxPlaintextSize + 1) did not panic")
	}
	if validGCMCiphertextSize(-1) || validGCMCiphertextSize(0) || validGCMCiphertextSize(TagSize-1) {
		t.Fatal("validGCMCiphertextSize accepted short length")
	}
	if !validGCMCiphertextSize(TagSize) || !validGCMCiphertextSize(gcmMaxPlaintextSize+TagSize) {
		t.Fatal("validGCMCiphertextSize rejected valid boundary length")
	}
	if validGCMCiphertextSize(gcmMaxPlaintextSize + TagSize + 1) {
		t.Fatal("validGCMCiphertextSize accepted oversized length")
	}
}

// TestSIMDTiersC2SP10000AccumulatedVector runs the official 10,000-iteration
// C2SP SHAKE-128 accumulated test vector independently on every available tier
// (scalar-stdlib, avx2-vaes Lunar Lake, avx512-vaes Zen 5).
func TestSIMDTiersC2SP10000AccumulatedVector(t *testing.T) {
	wantAcc := mustHex(t, "e6b9edf2df6cec60c8cbd864e2211b597fb69a529160cd040d56c0c210081939")
	for _, tierCase := range availableTestTiers() {
		t.Run(tierCase.name, func(t *testing.T) {
			got := runC2SPAccumulatedVector(t, 10_000, func(key []byte) *Cipher {
				return newCipherTierForTest(t, key, tierCase.tier)
			})
			if !bytes.Equal(got[:], wantAcc) {
				t.Fatalf("%s 10,000-iter digest = %x, want %x", tierCase.name, got, wantAcc)
			}
			gotOneShot := runC2SPAccumulatedVectorMode(t, 10_000, true, func(key []byte) *Cipher {
				return newCipherTierForTest(t, key, tierCase.tier)
			})
			if !bytes.Equal(gotOneShot[:], wantAcc) {
				t.Fatalf("%s 10,000-iter one-shot digest = %x, want %x", tierCase.name, gotOneShot, wantAcc)
			}
		})
	}
}

// TestSIMDTiersDifferentialBoundaryMatrix tests every consecutive integer
// plaintext length in [0, 520], every consecutive integer AAD length in
// [0, 260], multi-stride boundaries up to 65,537 bytes, cross-tier
// (sealTier x openTier) interoperability, single-bit flip rejection, in-place
// zeroing on failed Open, and invalid buffer overlap panics across all tiers.
func TestSIMDTiersDifferentialBoundaryMatrix(t *testing.T) {
	maxPlain := make([]byte, 65537)
	for i := range maxPlain {
		maxPlain[i] = byte(i*31 + 7)
	}
	maxAAD := make([]byte, 4097)
	for i := range maxAAD {
		maxAAD[i] = byte(i*17 + 3)
	}

	plainSizes := make([]int, 0, 545)
	for n := 0; n <= 520; n++ {
		plainSizes = append(plainSizes, n)
	}
	plainSizes = append(plainSizes,
		767, 768, 769,
		1023, 1024, 1025,
		2047, 2048, 2049,
		4095, 4096, 4097,
		8191, 8192, 8193,
		65535, 65536, 65537,
	)

	keys := [][]byte{
		bytes.Repeat([]byte{0x01}, KeySize), // MSB(L) == 0
		bytes.Repeat([]byte{0x03}, KeySize), // MSB(L) == 1 (0x87 reduction)
	}
	nonce := []byte("ABCDEFGHIJKLMNOPQRSTUVWX")
	tiers := availableTestTiers()

	for _, tierCase := range tiers {
		t.Run(tierCase.name, func(t *testing.T) {
			for kIdx, key := range keys {
				c := newCipherTierForTest(t, key, tierCase.tier)
				cStd := newCipherTierForTest(t, key, tierScalar)

				if c.backend.Load().k1 != cStd.backend.Load().k1 {
					t.Fatalf("key %d K1 = %x, want %x", kIdx, c.backend.Load().k1, cStd.backend.Load().k1)
				}
				kxGot := c.deriveSubkey([12]byte(nonce[:12]))
				kxStd := cStd.deriveSubkey([12]byte(nonce[:12]))
				if kxGot != kxStd {
					t.Fatalf("key %d deriveSubkey = %x, want %x", kIdx, kxGot, kxStd)
				}

				// 1. Dense consecutive plaintext sweep [0, 520] + multi-stride boundaries up to 65,537.
				for _, pLen := range plainSizes {
					aLen := (pLen * 11) % 261
					plain := maxPlain[:pLen]
					aad := maxAAD[:aLen]

					want := cStd.SealWithNonce(nil, nonce, plain, aad)
					got := c.SealWithNonce(nil, nonce, plain, aad)
					if !bytes.Equal(got, want) {
						t.Fatalf("pLen=%d aLen=%d SealWithNonce mismatch", pLen, aLen)
					}
					gotOS := c.SealOneShot(nil, nonce, plain, aad)
					if !bytes.Equal(gotOS, want) {
						t.Fatalf("pLen=%d aLen=%d SealOneShot mismatch", pLen, aLen)
					}
					decOS, err := c.OpenOneShot(nil, nonce, gotOS, aad)
					if err != nil || !bytes.Equal(decOS, plain) {
						t.Fatalf("pLen=%d aLen=%d OpenOneShot failed: %v", pLen, aLen, err)
					}

					dstPrefix := []byte("PREFIX:")
					opened, err := c.Open(bytes.Clone(dstPrefix), nonce, got, aad)
					if err != nil {
						t.Fatalf("pLen=%d aLen=%d Open failed: %v", pLen, aLen, err)
					}
					if !bytes.Equal(opened[:len(dstPrefix)], dstPrefix) || !bytes.Equal(opened[len(dstPrefix):], plain) {
						t.Fatalf("pLen=%d aLen=%d Open output mismatch", pLen, aLen)
					}

					// In-place Seal + failed-Open zeroing + in-place Open.
					inPlace := make([]byte, pLen, pLen+TagSize)
					copy(inPlace, plain)
					inPlaceCT := c.SealWithNonce(inPlace[:0], nonce, inPlace, aad)
					if !bytes.Equal(inPlaceCT, want) {
						t.Fatalf("pLen=%d aLen=%d in-place Seal mismatch", pLen, aLen)
					}

					tampered := bytes.Clone(inPlaceCT)
					tampered[len(tampered)-1] ^= 0x80
					cappedDst := bytes.Repeat([]byte{0xee}, 8)
					if _, err := c.Open(cappedDst[:4:4], nonce, tampered, aad); !errors.Is(err, ErrOpen) {
						t.Fatalf("pLen=%d aLen=%d tampered tag accepted: %v", pLen, aLen, err)
					}
					if !bytes.Equal(cappedDst, bytes.Repeat([]byte{0xee}, 8)) {
						t.Fatalf("pLen=%d aLen=%d failed Open mutated capped backing array!", pLen, aLen)
					}
					uncappedDst := bytes.Repeat([]byte{0xdd}, 8)
					if _, err := c.Open(uncappedDst[:4], nonce, tampered, aad); !errors.Is(err, ErrOpen) {
						t.Fatalf("pLen=%d aLen=%d tampered tag accepted (uncapped): %v", pLen, aLen, err)
					}
					if !bytes.Equal(uncappedDst[:4], bytes.Repeat([]byte{0xdd}, 4)) {
						t.Fatalf("pLen=%d aLen=%d failed Open mutated dst prefix!", pLen, aLen)
					}
					if _, err := c.Open(tampered[:0], nonce, tampered, aad); !errors.Is(err, ErrOpen) {
						t.Fatalf("pLen=%d aLen=%d in-place tampered tag accepted: %v", pLen, aLen, err)
					}
					if pLen >= 8 && bytes.Equal(tampered[:pLen], plain) {
						t.Fatalf("pLen=%d aLen=%d failed in-place Open leaked plaintext!", pLen, aLen)
					}

					decInPlace, err := c.Open(inPlaceCT[:0], nonce, inPlaceCT, aad)
					if err != nil || !bytes.Equal(decInPlace, plain) {
						t.Fatalf("pLen=%d aLen=%d in-place Open failed: %v", pLen, aLen, err)
					}

					// Per-tier in-place SealOneShot + tampered-OpenOneShot zeroing + capped/prefixed dst preservation.
					inPlaceOS := make([]byte, len(dstPrefix)+pLen, len(dstPrefix)+pLen+TagSize)
					copy(inPlaceOS[:len(dstPrefix)], dstPrefix)
					copy(inPlaceOS[len(dstPrefix):], plain)
					sealedOS := c.SealOneShot(inPlaceOS[:len(dstPrefix)], nonce, inPlaceOS[len(dstPrefix):], aad)
					if !bytes.Equal(sealedOS[:len(dstPrefix)], dstPrefix) || !bytes.Equal(sealedOS[len(dstPrefix):], want) {
						t.Fatalf("pLen=%d aLen=%d in-place SealOneShot mismatch", pLen, aLen)
					}

					tamperedOS := bytes.Clone(sealedOS)
					tamperedOS[len(tamperedOS)-1] ^= 0x80
					cappedOS := bytes.Repeat([]byte{0xee}, 8)
					if _, err := c.OpenOneShot(cappedOS[:4:4], nonce, tamperedOS[len(dstPrefix):], aad); !errors.Is(err, ErrOpen) {
						t.Fatalf("pLen=%d aLen=%d OpenOneShot tampered tag accepted (capped): %v", pLen, aLen, err)
					}
					if !bytes.Equal(cappedOS, bytes.Repeat([]byte{0xee}, 8)) {
						t.Fatalf("pLen=%d aLen=%d failed OpenOneShot mutated capped backing array", pLen, aLen)
					}
					if _, err := c.OpenOneShot(tamperedOS[:len(dstPrefix)], nonce, tamperedOS[len(dstPrefix):], aad); !errors.Is(err, ErrOpen) {
						t.Fatalf("pLen=%d aLen=%d in-place OpenOneShot tampered tag accepted: %v", pLen, aLen, err)
					}
					if !bytes.Equal(tamperedOS[:len(dstPrefix)], dstPrefix) {
						t.Fatalf("pLen=%d aLen=%d failed OpenOneShot clobbered dst prefix", pLen, aLen)
					}
					for z := 0; z < pLen; z++ {
						if tamperedOS[len(dstPrefix)+z] != 0 {
							t.Fatalf("pLen=%d aLen=%d failed OpenOneShot left non-zero byte at %d", pLen, aLen, z)
						}
					}
					decInPlaceOS, err := c.OpenOneShot(sealedOS[:len(dstPrefix)], nonce, sealedOS[len(dstPrefix):], aad)
					if err != nil || !bytes.Equal(decInPlaceOS[:len(dstPrefix)], dstPrefix) || !bytes.Equal(decInPlaceOS[len(dstPrefix):], plain) {
						t.Fatalf("pLen=%d aLen=%d in-place OpenOneShot failed: %v", pLen, aLen, err)
					}
				}

				// 2. Dense consecutive AAD sweep [0, 260] + multi-stride boundaries up to 4,097.
				aadSweep := make([]int, 0, 275)
				for a := 0; a <= 260; a++ {
					aadSweep = append(aadSweep, a)
				}
				aadSweep = append(aadSweep, 511, 512, 513, 1024, 4095, 4096, 4097)
				for _, pLen := range []int{0, 7, 8, 9, 64, 128, 275} {
					plain := maxPlain[:pLen]
					for _, aLen := range aadSweep {
						aad := maxAAD[:aLen]
						want := cStd.SealWithNonce(nil, nonce, plain, aad)
						got := c.SealWithNonce(nil, nonce, plain, aad)
						if !bytes.Equal(got, want) {
							t.Fatalf("AAD sweep pLen=%d aLen=%d Seal mismatch", pLen, aLen)
						}
						dec, err := c.Open(nil, nonce, got, aad)
						if err != nil || !bytes.Equal(dec, plain) {
							t.Fatalf("AAD sweep pLen=%d aLen=%d Open failed: %v", pLen, aLen, err)
						}
					}
				}

				// 3. Single-bit flip sensitivity across ciphertext + tag + AAD on this tier.
				pSample := maxPlain[:275]
				aSample := maxAAD[:141]
				ctSample := c.SealWithNonce(nil, nonce, pSample, aSample)
				for bit := 0; bit < len(ctSample)*8; bit++ {
					bad := bytes.Clone(ctSample)
					bad[bit/8] ^= 1 << (bit % 8)
					if _, err := c.Open(nil, nonce, bad, aSample); !errors.Is(err, ErrOpen) {
						t.Fatalf("tier %s accepted ct/tag bit %d flip", tierCase.name, bit)
					}
				}
				for bit := 0; bit < len(aSample)*8; bit++ {
					badA := bytes.Clone(aSample)
					badA[bit/8] ^= 1 << (bit % 8)
					if _, err := c.Open(nil, nonce, ctSample, badA); !errors.Is(err, ErrOpen) {
						t.Fatalf("tier %s accepted aad bit %d flip", tierCase.name, bit)
					}
				}

				// 4. Invalid buffer overlap panics on AEAD Seal and Open (both valid and tampered tags).
				var ns [NonceSize]byte
				aead, err := c.NextNonce(&ns)
				if err != nil {
					t.Fatal(err)
				}
				if aead.NonceSize() != 12 || aead.Overhead() != 16 {
					t.Fatalf("AEAD sizes = (%d, %d), want (12, 16)", aead.NonceSize(), aead.Overhead())
				}
				for sLen := 0; sLen < TagSize; sLen++ {
					if _, err := aead.Open(nil, ns[12:24], make([]byte, sLen), nil); !errors.Is(err, ErrOpen) {
						t.Fatalf("short ciphertext len=%d returned %v, want ErrOpen", sLen, err)
					}
				}
				overlapBuf := make([]byte, 64)
				expectPanic := func(name string, fn func()) {
					t.Helper()
					panicked := false
					func() {
						defer func() {
							if recover() != nil {
								panicked = true
							}
						}()
						fn()
					}()
					if !panicked {
						t.Fatalf("%s did not panic", name)
					}
				}
				expectPanic("Seal inexact overlap +1", func() {
					_ = aead.Seal(overlapBuf[:0], ns[12:24], overlapBuf[1:17], nil)
				})
				expectPanic("Seal inexact overlap -1", func() {
					_ = aead.Seal(overlapBuf[1:1], ns[12:24], overlapBuf[0:16], nil)
				})
				expectPanic("Seal AAD overlap", func() {
					_ = aead.Seal(overlapBuf[:0], ns[12:24], overlapBuf[:16], overlapBuf[8:24])
				})
				expectPanic("Seal bad nonce len", func() {
					_ = aead.Seal(nil, ns[:8], []byte("x"), nil)
				})
				expectPanic("Open bad nonce len", func() {
					_, _ = aead.Open(nil, ns[:8], make([]byte, 32), nil)
				})
				validCT := aead.Seal(nil, ns[12:24], make([]byte, 32), nil)
				copy(overlapBuf[1:], validCT)
				expectPanic("Open inexact overlap valid tag", func() {
					_, _ = aead.Open(overlapBuf[:0], ns[12:24], overlapBuf[1:1+len(validCT)], nil)
				})
				overlapBuf[1+len(validCT)-1] ^= 0xff
				expectPanic("Open inexact overlap tampered tag", func() {
					_, _ = aead.Open(overlapBuf[:0], ns[12:24], overlapBuf[1:1+len(validCT)], nil)
				})
				expectPanic("Open AAD overlap tampered tag", func() {
					_, _ = aead.Open(overlapBuf[:0], ns[12:24], validCT, overlapBuf[8:24])
				})
				for sLen := 0; sLen < TagSize; sLen++ {
					if _, err := c.OpenOneShot(nil, nonce, make([]byte, sLen), nil); !errors.Is(err, ErrOpen) {
						t.Fatalf("OpenOneShot short ciphertext len=%d returned %v, want ErrOpen", sLen, err)
					}
				}
				expectPanic("SealOneShot inexact overlap +1", func() {
					_ = c.SealOneShot(overlapBuf[:0], nonce, overlapBuf[1:17], nil)
				})
				expectPanic("SealOneShot inexact overlap -1", func() {
					_ = c.SealOneShot(overlapBuf[1:1], nonce, overlapBuf[0:16], nil)
				})
				expectPanic("SealOneShot AAD overlap", func() {
					_ = c.SealOneShot(overlapBuf[:0], nonce, overlapBuf[:16], overlapBuf[8:24])
				})
				validOSCT := c.SealOneShot(nil, nonce, make([]byte, 32), nil)
				copy(overlapBuf[1:], validOSCT)
				expectPanic("OpenOneShot inexact overlap valid tag", func() {
					_, _ = c.OpenOneShot(overlapBuf[:0], nonce, overlapBuf[1:1+len(validOSCT)], nil)
				})
				overlapBuf[1+len(validOSCT)-1] ^= 0xff
				expectPanic("OpenOneShot inexact overlap tampered tag", func() {
					_, _ = c.OpenOneShot(overlapBuf[:0], nonce, overlapBuf[1:1+len(validOSCT)], nil)
				})
				expectPanic("OpenOneShot AAD overlap", func() {
					_, _ = c.OpenOneShot(overlapBuf[:0], nonce, validOSCT, overlapBuf[8:24])
				})

				// dst-overlapping-nonce parity across AEAD Seal/Open, SealWithNonce/Open, and SealOneShot/OpenOneShot.
				for _, pLen := range []int{0, 12, 16, 24, 129, 513} {
					plain := bytes.Clone(maxPlain[:pLen])
					aad := maxAAD[:36]
					want24 := cStd.SealWithNonce(nil, nonce, plain, aad)

					nb := make([]byte, NonceSize, NonceSize+pLen+TagSize)
					copy(nb, nonce)
					if got := c.SealOneShot(nb[:0], nb[:NonceSize], plain, aad); !bytes.Equal(got, want24) {
						t.Fatalf("tier %s pLen=%d SealOneShot dst-overlapping-nonce mismatch", tierCase.name, pLen)
					}
					copy(nb[:NonceSize], nonce)
					if got := c.SealWithNonce(nb[:0], nb[:NonceSize], plain, aad); !bytes.Equal(got, want24) {
						t.Fatalf("tier %s pLen=%d SealWithNonce dst-overlapping-nonce mismatch", tierCase.name, pLen)
					}
					copy(nb[:NonceSize], nonce)
					if dec, err := c.OpenOneShot(nb[:0], nb[:NonceSize], want24, aad); err != nil || !bytes.Equal(dec, plain) {
						t.Fatalf("tier %s pLen=%d OpenOneShot dst-overlapping-nonce failed: %v", tierCase.name, pLen, err)
					}
					copy(nb[:NonceSize], nonce)
					if dec, err := c.Open(nb[:0], nb[:NonceSize], want24, aad); err != nil || !bytes.Equal(dec, plain) {
						t.Fatalf("tier %s pLen=%d Open dst-overlapping-nonce failed: %v", tierCase.name, pLen, err)
					}
					if pLen <= NonceSize {
						pf := append(bytes.Clone(nonce), want24...)
						if dec, err := c.OpenOneShot(pf[:0], pf[:NonceSize], pf[NonceSize:], aad); err != nil || !bytes.Equal(dec, plain) {
							t.Fatalf("tier %s pLen=%d OpenOneShot prefix-nonce failed: %v", tierCase.name, pLen, err)
						}
						pf2 := append(bytes.Clone(nonce), want24...)
						if dec, err := c.Open(pf2[:0], pf2[:NonceSize], pf2[NonceSize:], aad); err != nil || !bytes.Equal(dec, plain) {
							t.Fatalf("tier %s pLen=%d Open prefix-nonce failed: %v", tierCase.name, pLen, err)
						}
					}

					want12 := aead.Seal(nil, bytes.Clone(ns[12:24]), plain, aad)
					nb12 := make([]byte, 12, 12+pLen+TagSize)
					copy(nb12, ns[12:24])
					if got := aead.Seal(nb12[:0], nb12[:12], plain, aad); !bytes.Equal(got, want12) {
						t.Fatalf("tier %s pLen=%d aead.Seal dst-overlapping-nonce mismatch", tierCase.name, pLen)
					}
					copy(nb12[:12], ns[12:24])
					if dec, err := aead.Open(nb12[:0], nb12[:12], want12, aad); err != nil || !bytes.Equal(dec, plain) {
						t.Fatalf("tier %s pLen=%d aead.Open dst-overlapping-nonce failed: %v", tierCase.name, pLen, err)
					}
					if pLen <= 12 {
						pf12 := append(bytes.Clone(ns[12:24]), want12...)
						if dec, err := aead.Open(pf12[:0], pf12[:12], pf12[12:], aad); err != nil || !bytes.Equal(dec, plain) {
							t.Fatalf("tier %s pLen=%d aead.Open prefix-nonce failed: %v", tierCase.name, pLen, err)
						}
					}
				}

				// 5. Pre-sized non-zero dst prefix (in-place frame layout) + 0-alloc hot path on this tier.
				const hdrLen = 19
				hdr := bytes.Repeat([]byte{0xab}, hdrLen)
				for _, framePLen := range []int{0, 15, 16, 48, 64, 127, 128, 129, 256, 513} {
					frameCap := hdrLen + framePLen + Overhead
					frame := make([]byte, hdrLen+framePLen, frameCap)
					copy(frame[:hdrLen], hdr)
					copy(frame[hdrLen:], maxPlain[:framePLen])
					aad := maxAAD[:36]

					var frameNS [NonceSize]byte
					frameAEAD, ferr := c.NextNonce(&frameNS)
					if ferr != nil {
						t.Fatal(ferr)
					}
					sealedFrame := frameAEAD.Seal(frame[:hdrLen], frameNS[12:24], frame[hdrLen:hdrLen+framePLen], aad)
					wantFrameCT := cStd.SealWithNonce(nil, frameNS[:], maxPlain[:framePLen], aad)
					if !bytes.Equal(sealedFrame[:hdrLen], hdr) || !bytes.Equal(sealedFrame[hdrLen:], wantFrameCT) {
						t.Fatalf("framePLen=%d prefixed in-place Seal mismatch", framePLen)
					}

					// Tampered prefixed in-place Open must preserve frame[:hdrLen] and zero frame[hdrLen:hdrLen+framePLen].
					tamperedFrame := bytes.Clone(sealedFrame)
					tamperedFrame[len(tamperedFrame)-1] ^= 0x01
					if _, ferr = frameAEAD.Open(tamperedFrame[:hdrLen], frameNS[12:24], tamperedFrame[hdrLen:], aad); !errors.Is(ferr, ErrOpen) {
						t.Fatalf("framePLen=%d tampered prefixed Open accepted: %v", framePLen, ferr)
					}
					if !bytes.Equal(tamperedFrame[:hdrLen], hdr) {
						t.Fatalf("framePLen=%d tampered prefixed Open clobbered header", framePLen)
					}
					for z := 0; z < framePLen; z++ {
						if tamperedFrame[hdrLen+z] != 0 {
							t.Fatalf("framePLen=%d tampered prefixed Open left non-zero byte at %d", framePLen, z)
						}
					}

					openedFrame, ferr := frameAEAD.Open(sealedFrame[:hdrLen], frameNS[12:24], sealedFrame[hdrLen:], aad)
					if ferr != nil || !bytes.Equal(openedFrame[:hdrLen], hdr) || !bytes.Equal(openedFrame[hdrLen:], maxPlain[:framePLen]) {
						t.Fatalf("framePLen=%d prefixed in-place Open failed: %v", framePLen, ferr)
					}
				}

				for _, allocPLen := range []int{64, 512} {
					allocBuf := make([]byte, hdrLen+allocPLen, hdrLen+allocPLen+Overhead)
					var scratch [NonceSize]byte
					allocs := testing.AllocsPerRun(50, func() {
						copy(allocBuf[:hdrLen], hdr)
						copy(allocBuf[hdrLen:hdrLen+allocPLen], maxPlain[:allocPLen])
						s, serr := c.SealAppendNonce(allocBuf[:hdrLen], allocBuf[hdrLen:hdrLen+allocPLen], maxAAD[:36], &scratch)
						if serr != nil {
							t.Fatal(serr)
						}
						if _, oerr := c.OpenSuffixNonce(s[:hdrLen], s[hdrLen:], maxAAD[:36]); oerr != nil {
							t.Fatal(oerr)
						}
					})
					if allocs != 0 {
						t.Fatalf("tier %s (pLen=%d) allocated %v allocs/op on hot path, want 0", tierCase.name, allocPLen, allocs)
					}
				}
			}
		})
	}

	// 6. Cross-tier (sealTier x openTier) round-trip across SealAppendNonce / OpenSuffixNonce.
	for _, sTier := range tiers {
		for _, oTier := range tiers {
			cs := newCipherTierForTest(t, keys[1], sTier.tier)
			co := newCipherTierForTest(t, keys[1], oTier.tier)
			for _, pLen := range []int{0, 1, 8, 15, 16, 31, 64, 128, 256, 513, 4096} {
				plain := maxPlain[:pLen]
				aad := maxAAD[:37]
				sealed, err := cs.SealAppendNonce(nil, plain, aad, nil)
				if err != nil {
					t.Fatal(err)
				}
				got, err := co.OpenSuffixNonce(nil, sealed, aad)
				if err != nil || !bytes.Equal(got, plain) {
					t.Fatalf("cross-tier %s -> %s (pLen=%d) failed: %v", sTier.name, oTier.name, pLen, err)
				}
			}
		}
	}
}

// TestSIMD32BitCounterWrapAndEmptyGHASH directly pins NIST SP 800-38D inc_32
// 32-bit modular counter wraparound (0xfffffffe -> 0xffffffff -> 0x00000000 ->
// 0x00000001 without carrying into nonce[8:12]) across encrypt4Blocks256,
// ctrTail256, and (on AVX-512 hosts) makeCtrVec512, plus empty-input GHASH
// state preservation.
func TestSIMD32BitCounterWrapAndEmptyGHASH(t *testing.T) {
	if detectSIMDTier() < tierAVX2 {
		t.Skip("CPU lacks AVX2+VAES+VPCLMULQDQ")
	}
	defer archsimd.ClearAVXUpperBits()

	var kx [KeySize]byte
	for i := range kx {
		kx[i] = byte(0x33 + i*5)
	}
	block, err := aes.NewCipher(kx[:])
	if err != nil {
		t.Fatal(err)
	}
	nonce := [gcmNonceSize]byte{0xff, 0xee, 0xdd, 0xcc, 0xbb, 0xaa, 0x99, 0x88, 0xff, 0xff, 0xff, 0xff}

	g256 := newVAESGCM256(&kx)
	wantY := [4]uint64{0x0123456789abcdef, 0xfedcba9876543210, 0, 0}
	gotY := wantY
	ghashBlocks256(g256, &gotY, nil)
	if gotY != wantY {
		t.Fatalf("ghashBlocks256(nil) mutated state: got %x, want %x", gotY, wantY)
	}

	// Verify 8 consecutive counter blocks starting at 0xfffffffd wrap strictly in
	// bytes 12..15 (inc_32) while leaving nonce[8:12] == 0xffffffff intact.
	const startCtr = uint32(0xfffffffd)
	var wantKS [128]byte
	for i := uint32(0); i < 8; i++ {
		var cb [16]byte
		copy(cb[0:12], nonce[:])
		binary.BigEndian.PutUint32(cb[12:16], startCtr+i)
		block.Encrypt(wantKS[i*16:(i+1)*16], cb[:])
	}

	b0, b1, b2, b3 := encrypt4Blocks256(g256, &nonce, startCtr)
	var gotKS [128]byte
	b0.Store(gotKS[0:32])
	b1.Store(gotKS[32:64])
	b2.Store(gotKS[64:96])
	b3.Store(gotKS[96:128])
	if gotKS != wantKS {
		t.Fatalf("encrypt4Blocks256 inc_32 wrap mismatch:\ngot:  %x\nwant: %x", gotKS, wantKS)
	}

	var src [91]byte
	for i := range src {
		src[i] = byte(i*13 + 7)
	}
	var gotTail [91]byte
	ctrTail256(&g256.rk256, gotTail[:], src[:], &nonce, startCtr)
	for i := range src {
		if want := src[i] ^ wantKS[i]; gotTail[i] != want {
			t.Fatalf("ctrTail256 inc_32 wrap byte %d = %#02x, want %#02x", i, gotTail[i], want)
		}
	}

	if detectSIMDTier() >= tierAVX512 {
		verifyCtrWrap512(t, &kx, &nonce, startCtr, wantY)
	}
}

func TestSIMDOneShotZeroAllocCacheBypassAndScheduleWipe(t *testing.T) {
	hw := detectSIMDTier()
	if hw < tierAVX2 {
		t.Skip("CPU lacks AVX2+VAES+VPCLMULQDQ")
	}

	// 1. Direct verification of stack schedule & subkey wiping helpers.
	kx256 := [KeySize]byte{0x11, 0x22, 0x33, 0x44, 0x55}
	var g256 vaesGCM256
	initVAESGCM256(&g256, &kx256)
	archsimd.ClearAVXUpperBits()
	if g256 == (vaesGCM256{}) {
		t.Fatal("initVAESGCM256 produced all-zero schedule")
	}
	wipeOneShot256(&g256, &kx256)
	if kx256 != ([KeySize]byte{}) || g256 != (vaesGCM256{}) {
		t.Fatal("wipeOneShot256 did not completely zero kx and vaesGCM256")
	}
	if hw >= tierAVX512 {
		verifyWipe512(t)
	}

	// 2. Zero allocations (0 allocs/op) and zero openCache touches across 0 B,
	//    64 B, 4 KiB, and 64 KiB payloads with fresh random 24B nonces on every
	//    call across every hardware SIMD tier.
	key := bytes.Repeat([]byte{0x73}, KeySize)
	maxPlain := make([]byte, 64<<10)
	for i := range maxPlain {
		maxPlain[i] = byte(i*23 + 5)
	}

	for _, tierCase := range availableTestTiers() {
		if tierCase.tier == tierScalar {
			continue
		}
		t.Run(tierCase.name, func(t *testing.T) {
			c := newCipherTierForTest(t, key, tierCase.tier)
			for i := range c.openCache {
				c.openCache[i].Store(nil)
			}

			for _, pLen := range []int{0, 64, 4 << 10, 64 << 10} {
				plain := maxPlain[:pLen]
				ctDst := make([]byte, 0, pLen+TagSize)
				ptDst := make([]byte, 0, pLen)

				const nonceCount = 128
				randomNonces := make([][NonceSize]byte, nonceCount)
				preSealed := make([][]byte, nonceCount)
				for i := 0; i < nonceCount; i++ {
					if _, err := rand.Read(randomNonces[i][:]); err != nil {
						t.Fatal(err)
					}
					var aadInit [36]byte
					binary.LittleEndian.PutUint64(aadInit[0:8], uint64(i))
					preSealed[i] = c.SealOneShot(nil, randomNonces[i][:], plain, aadInit[:])
				}

				sealIdx := 0
				sealAllocs := testing.AllocsPerRun(100, func() {
					// Stack-allocated nonce and AAD prove caller slices never escape.
					var nonce [NonceSize]byte
					nonce = randomNonces[sealIdx&(nonceCount-1)]
					nonce[16] ^= byte(sealIdx)
					var aad [36]byte
					binary.LittleEndian.PutUint64(aad[0:8], uint64(sealIdx))
					ctDst = c.SealOneShot(ctDst[:0], nonce[:], plain, aad[:])
					sealIdx++
				})
				if sealAllocs != 0 {
					t.Fatalf("tier %s pLen=%d SealOneShot allocated %v allocs/op, want 0", tierCase.name, pLen, sealAllocs)
				}

				openIdx := 0
				openAllocs := testing.AllocsPerRun(100, func() {
					idx := openIdx & (nonceCount - 1)
					var nonce [NonceSize]byte
					nonce = randomNonces[idx]
					var aad [36]byte
					binary.LittleEndian.PutUint64(aad[0:8], uint64(idx))
					var err error
					ptDst, err = c.OpenOneShot(ptDst[:0], nonce[:], preSealed[idx], aad[:])
					if err != nil {
						t.Fatal(err)
					}
					openIdx++
				})
				if openAllocs != 0 {
					t.Fatalf("tier %s pLen=%d OpenOneShot allocated %v allocs/op, want 0", tierCase.name, pLen, openAllocs)
				}

				for s := range c.openCache {
					if c.openCache[s].Load() != nil {
						t.Fatalf("tier %s pLen=%d OneShot populated openCache[%d]", tierCase.name, pLen, s)
					}
				}
			}
		})
	}

	// 3. Cross-tier interoperability across SealOneShot/OpenOneShot and SealWithNonce/Open.
	tiers := availableTestTiers()
	for _, sTier := range tiers {
		for _, oTier := range tiers {
			cs := newCipherTierForTest(t, key, sTier.tier)
			co := newCipherTierForTest(t, key, oTier.tier)
			for _, pLen := range []int{0, 15, 64, 256, 513, 4096, 65536} {
				var nonce [NonceSize]byte
				if _, err := rand.Read(nonce[:]); err != nil {
					t.Fatal(err)
				}
				aad := []byte("cross-tier-oneshot-aad")
				plain := maxPlain[:pLen]

				ctOS := cs.SealOneShot(nil, nonce[:], plain, aad)
				gotOS, err := co.OpenOneShot(nil, nonce[:], ctOS, aad)
				if err != nil || !bytes.Equal(gotOS, plain) {
					t.Fatalf("SealOneShot(%s) -> OpenOneShot(%s) pLen=%d failed: %v", sTier.name, oTier.name, pLen, err)
				}
				gotCached, err := co.Open(nil, nonce[:], ctOS, aad)
				if err != nil || !bytes.Equal(gotCached, plain) {
					t.Fatalf("SealOneShot(%s) -> Open(%s) pLen=%d failed: %v", sTier.name, oTier.name, pLen, err)
				}
				ctCached := cs.SealWithNonce(nil, nonce[:], plain, aad)
				gotFromCached, err := co.OpenOneShot(nil, nonce[:], ctCached, aad)
				if err != nil || !bytes.Equal(gotFromCached, plain) {
					t.Fatalf("SealWithNonce(%s) -> OpenOneShot(%s) pLen=%d failed: %v", sTier.name, oTier.name, pLen, err)
				}
			}
		}
	}
}

//go:noinline
func verifyWipe512(t *testing.T) {
	t.Helper()
	kx512 := [KeySize]byte{0xaa, 0xbb, 0xcc, 0xdd}
	var g512 vaesGCM512
	initVAESGCM512(&g512, &kx512)
	archsimd.ClearAVXUpperBits()
	if g512 == (vaesGCM512{}) {
		t.Fatal("initVAESGCM512 produced all-zero schedule")
	}
	wipeOneShot512(&g512, &kx512)
	if kx512 != ([KeySize]byte{}) || g512 != (vaesGCM512{}) {
		t.Fatal("wipeOneShot512 did not completely zero kx and vaesGCM512")
	}
}

//go:noinline
func verifyCtrWrap512(t *testing.T, kx *[KeySize]byte, nonce *[gcmNonceSize]byte, startCtr uint32, wantY [4]uint64) {
	t.Helper()
	g512 := newVAESGCM512(kx)
	gotY512 := wantY
	ghashBlocks512(g512, &gotY512, nil)
	if gotY512 != wantY {
		t.Fatalf("ghashBlocks512(nil) mutated state: got %x, want %x", gotY512, wantY)
	}
	cVec := makeCtrVec512(nonce, startCtr)
	var words [16]uint32
	cVec.StoreArray(&words)
	for lane := uint32(0); lane < 4; lane++ {
		if words[lane*4+2] != 0xffffffff {
			t.Fatalf("makeCtrVec512 lane %d corrupted nonce[8:12]: %#08x", lane, words[lane*4+2])
		}
		if words[lane*4+3] != startCtr+lane {
			t.Fatalf("makeCtrVec512 lane %d counter = %#08x, want %#08x", lane, words[lane*4+3], startCtr+lane)
		}
	}
}

func BenchmarkKernelComparison(b *testing.B) {
	key := bytes.Repeat([]byte{0x42}, KeySize)
	aad := make([]byte, 36)
	aad4K := make([]byte, 4<<10)
	sizes := []struct {
		name  string
		bytes int
	}{
		{"0B", 0},
		{"48B", 48},
		{"64B", 64},
		{"128B", 128},
		{"256B", 256},
		{"512B", 512},
		{"4KiB", 4 << 10},
		{"16KiB", 16 << 10},
		{"64KiB", 64 << 10},
		{"1MiB", 1 << 20},
	}

	for _, tierCase := range availableTestTiers() {
		b.Run(tierCase.name, func(b *testing.B) {
			c := newCipherTierForTest(b, key, tierCase.tier)

			b.Run("cold-subkey/64B", func(b *testing.B) {
				plain := make([]byte, 64)
				dst := make([]byte, 0, 64+TagSize)
				var nonce [NonceSize]byte
				b.SetBytes(64)
				b.ReportAllocs()
				for i := uint64(1); b.Loop(); i++ {
					binary.LittleEndian.PutUint64(nonce[0:8], i)
					dst = c.SealWithNonce(dst[:0], nonce[:], plain, aad)
				}
			})

			b.Run("ghash-aad/4KiB", func(b *testing.B) {
				dst := make([]byte, 0, Overhead)
				var ns [NonceSize]byte
				b.SetBytes(int64(len(aad4K)))
				b.ReportAllocs()
				for b.Loop() {
					if _, err := c.SealAppendNonce(dst[:0], nil, aad4K, &ns); err != nil {
						b.Fatal(err)
					}
				}
			})

			for _, sz := range sizes {
				b.Run(fmt.Sprintf("seal/%s", sz.name), func(b *testing.B) {
					buf := make([]byte, sz.bytes, sz.bytes+Overhead)
					var ns [NonceSize]byte
					if sz.bytes > 0 {
						b.SetBytes(int64(sz.bytes))
					}
					b.ReportAllocs()
					for b.Loop() {
						if _, err := c.SealAppendNonce(buf[:0], buf[:sz.bytes], aad, &ns); err != nil {
							b.Fatal(err)
						}
					}
				})
				b.Run(fmt.Sprintf("open/%s", sz.name), func(b *testing.B) {
					plain := make([]byte, sz.bytes)
					var ns [NonceSize]byte
					sealed, err := c.SealAppendNonce(nil, plain, aad, &ns)
					if err != nil {
						b.Fatal(err)
					}
					dst := make([]byte, 0, sz.bytes)
					if sz.bytes > 0 {
						b.SetBytes(int64(sz.bytes))
					}
					b.ReportAllocs()
					for b.Loop() {
						if _, err := c.OpenSuffixNonce(dst[:0], sealed, aad); err != nil {
							b.Fatal(err)
						}
					}
				})
			}
		})
	}
}

func isEVEXOperandToken(tok string) bool {
	if len(tok) < 2 {
		return false
	}
	switch tok[0] {
	case 'X', 'Y':
		n, err := strconv.Atoi(tok[1:])
		return err == nil && n >= 16 && n <= 31
	case 'Z':
		n, err := strconv.Atoi(tok[1:])
		return err == nil && n >= 0 && n <= 31
	case 'K':
		n, err := strconv.Atoi(tok[1:])
		return err == nil && n >= 0 && n <= 7
	default:
		return false
	}
}

func isLegacySSEVectorMnemonic(mnem string) bool {
	switch mnem {
	case "MOVUPS", "MOVAPS", "MOVDQU", "MOVDQA", "MOVOU", "MOVOA",
		"PXOR", "PAND", "PANDN", "POR", "PSHUFB", "PSHUFD",
		"PADDB", "PADDW", "PADDD", "PADDQ", "PSLLDQ", "PSRLDQ",
		"AESENC", "AESENCLAST", "AESDEC", "AESDECLAST", "AESIMC", "AESKEYGENASSIST",
		"PCLMULQDQ":
		return true
	}
	return strings.HasPrefix(mnem, "PUNPCK") ||
		strings.HasPrefix(mnem, "PINSR") ||
		strings.HasPrefix(mnem, "PEXTR")
}

func isAVX2VectorKernelSymbol(sym string) bool {
	for _, needle := range []string{
		".expandKey256VAES(",
		".encryptBlock128(",
		".deriveSubkey256VAES(",
		".ghash8Blocks256(",
		".ghashBlocks256(",
		".encrypt4Blocks256(",
		".computeJ0AndFinalize256(",
		".ctrTail256(",
		".(*vaesGCM256).sealAndHash256(",
		".(*vaesGCM256).openAndHash256(",
	} {
		if strings.Contains(sym, needle) {
			return true
		}
	}
	return false
}

func auditAVX2Objdump(disasm string) []string {
	requiredSymbols := []string{
		"github.com/greatliontech/xaes.expandKey256VAES(SB)",
		"github.com/greatliontech/xaes.encryptBlock128(SB)",
		"github.com/greatliontech/xaes.deriveSubkey256VAES(SB)",
		"github.com/greatliontech/xaes.initVAESGCM256(SB)",
		"github.com/greatliontech/xaes.newVAESGCM256(SB)",
		"github.com/greatliontech/xaes.wipeOneShot256(SB)",
		"github.com/greatliontech/xaes.sealOneShot256(SB)",
		"github.com/greatliontech/xaes.openOneShot256(SB)",
		"github.com/greatliontech/xaes.sealOneShot512(SB)",
		"github.com/greatliontech/xaes.openOneShot512(SB)",
		"github.com/greatliontech/xaes.ghashBlocks256(SB)",
		"github.com/greatliontech/xaes.ctrTail256(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).Seal(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).Open(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).seal256(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).open256(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).sealAndHash256(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM256).openAndHash256(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM512).Seal(SB)",
		"github.com/greatliontech/xaes.(*vaesGCM512).Open(SB)",
		"github.com/greatliontech/xaes.(*cipherBackend).initBackendTier(SB)",
		"github.com/greatliontech/xaes.(*cipherBackend).newGCM(SB)",
		"github.com/greatliontech/xaes.(*cipherBackend).sealOneShot(SB)",
		"github.com/greatliontech/xaes.(*cipherBackend).openOneShot(SB)",
	}
	requireVZeroUpper := map[string]bool{
		"github.com/greatliontech/xaes.deriveSubkey256VAES(SB)":              false,
		"github.com/greatliontech/xaes.sealOneShot256(SB)":                   false,
		"github.com/greatliontech/xaes.openOneShot256(SB)":                   false,
		"github.com/greatliontech/xaes.sealOneShot512(SB)":                   false,
		"github.com/greatliontech/xaes.openOneShot512(SB)":                   false,
		"github.com/greatliontech/xaes.(*vaesGCM256).Seal(SB)":               false,
		"github.com/greatliontech/xaes.(*vaesGCM256).Open(SB)":               false,
		"github.com/greatliontech/xaes.(*vaesGCM512).Seal(SB)":               false,
		"github.com/greatliontech/xaes.(*vaesGCM512).Open(SB)":               false,
		"github.com/greatliontech/xaes.(*cipherBackend).initBackendTier(SB)": false,
		"github.com/greatliontech/xaes.(*cipherBackend).newGCM(SB)":          false,
	}

	insnCounts := make(map[string]int)
	var violations []string
	var curSym string

	for _, rawLine := range strings.Split(disasm, "\n") {
		if strings.HasPrefix(rawLine, "TEXT ") {
			fields := strings.Fields(rawLine)
			if len(fields) >= 2 {
				curSym = fields[1]
				insnCounts[curSym] = 0
			}
			continue
		}
		if curSym == "" {
			continue
		}
		fields := strings.Fields(rawLine)
		if len(fields) < 4 || !strings.HasPrefix(fields[1], "0x") {
			continue
		}
		insnCounts[curSym]++
		hexBytes := strings.ToLower(fields[2])
		mnem := fields[3]
		insnRest := strings.Join(fields[3:], " ")

		if mnem == "VZEROUPPER" {
			if _, ok := requireVZeroUpper[curSym]; ok {
				requireVZeroUpper[curSym] = true
			}
		}
		if strings.Contains(curSym, "512") || strings.Contains(curSym, "ZMM") {
			continue
		}

		// Opcode 0x62 is invalid (BOUND) in 64-bit mode and exclusively encodes
		// the 4-byte AVX-512 EVEX prefix on amd64.
		evex := strings.HasPrefix(hexBytes, "62") ||
			strings.HasPrefix(mnem, "VMOVDQU64") ||
			strings.HasPrefix(mnem, "VMOVDQA64") ||
			strings.HasPrefix(mnem, "VPTERNLOG")
		if !evex {
			for _, tok := range strings.FieldsFunc(insnRest, func(r rune) bool {
				return !(r >= 'A' && r <= 'Z' || r >= 'a' && r <= 'z' || r >= '0' && r <= '9' || r == '.' || r == '_')
			}) {
				if isEVEXOperandToken(tok) {
					evex = true
					break
				}
			}
		}
		if evex {
			violations = append(violations, fmt.Sprintf("EVEX instruction in non-AVX512 symbol %s: %s (%s)", curSym, insnRest, hexBytes))
		}

		if isAVX2VectorKernelSymbol(curSym) && isLegacySSEVectorMnemonic(mnem) {
			violations = append(violations, fmt.Sprintf("legacy non-VEX SSE instruction in AVX2 kernel %s: %s (%s)", curSym, insnRest, hexBytes))
		}
	}

	for _, req := range requiredSymbols {
		if insnCounts[req] == 0 {
			violations = append(violations, fmt.Sprintf("missing or empty required AVX2 symbol %s", req))
		}
	}
	for sym, seen := range requireVZeroUpper {
		if insnCounts[sym] > 0 && !seen {
			violations = append(violations, fmt.Sprintf("missing VZEROUPPER in %s", sym))
		}
	}
	return violations
}

// TestAVX2TierDisassemblyNoEVEXOrLegacySSE compiles an unstripped test binary
// (`go test` strips symbol tables from ephemeral binaries by default) and
// inspects `go tool objdump` output to verify that:
//  1. Zero non-AVX512 symbols emit EVEX-encoded instructions (0x62 prefix,
//     X16..X31, Y16..Y31, Z0..Z31, K0..K7, VMOVDQU64/VMOVDQA64), catching
//     register-pressure spills into Y16+ even when tests run on AVX-512 hosts.
//  2. Zero AVX2/VAES SIMD kernel symbols emit legacy non-VEX SSE vector
//     instructions (which suffer AVX-SSE transition penalties with dirty YMMs).
//  3. Every AVX2 entry point executes VZEROUPPER before returning to callers.
func TestAVX2TierDisassemblyNoEVEXOrLegacySSE(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping objdump disassembly build in -short mode")
	}
	goBin := filepath.Join(runtime.GOROOT(), "bin", "go")
	if _, statErr := os.Stat(goBin); statErr != nil {
		var lookErr error
		goBin, lookErr = exec.LookPath("go")
		if lookErr != nil {
			t.Fatalf("locate go toolchain for objdump: stat=%v lookpath=%v", statErr, lookErr)
		}
	}

	var disasm string
	if exe, exeErr := os.Executable(); exeErr == nil {
		if out, objErr := exec.Command(goBin, "tool", "objdump", "-s", `^github\.com/greatliontech/xaes\.`, exe).CombinedOutput(); objErr == nil {
			disasm = string(out)
		}
	}
	if disasm == "" {
		binPath := filepath.Join(t.TempDir(), "xaes_disasm.test")
		buildCmd := exec.Command(goBin, "test", "-c", "-o", binPath, ".")
		buildCmd.Env = append(os.Environ(), "GOEXPERIMENT=simd")
		if buildOut, err := buildCmd.CombinedOutput(); err != nil {
			t.Fatalf("go test -c for objdump failed: %v\n%s", err, buildOut)
		}
		out, err := exec.Command(goBin, "tool", "objdump", "-s", `^github\.com/greatliontech/xaes\.`, binPath).CombinedOutput()
		if err != nil {
			t.Fatalf("go tool objdump failed: %v\n%s", err, out)
		}
		disasm = string(out)
	}

	if violations := auditAVX2Objdump(disasm); len(violations) > 0 {
		t.Fatalf("AVX2 disassembly invariant violations (%d):\n  %s", len(violations), strings.Join(violations, "\n  "))
	}

	// Self-verify detector sensitivity against EVEX Y16+ leak, legacy SSE leak,
	// and missing symbol regressions.
	injectedEVEX := disasm + "\nTEXT github.com/greatliontech/xaes.(*vaesGCM256).sealAndHash256(SB) xaes_simd_amd64.go\n" +
		"  xaes_simd_amd64.go:659\t0x5fe310\t62e3352844c300\tVPCLMULQDQ $0x0, Y3, Y9, Y16\n"
	if v := auditAVX2Objdump(injectedEVEX); len(v) == 0 {
		t.Fatal("auditAVX2Objdump failed to detect injected EVEX Y16 VPCLMULQDQ")
	}

	injectedLegacySSE := disasm + "\nTEXT github.com/greatliontech/xaes.deriveSubkey256VAES(SB) xaes_simd_amd64.go\n" +
		"  xaes_simd_amd64.go:310\t0x5fcce1\t440f1030\tMOVUPS 0(AX), X14\n" +
		"  xaes_simd_amd64.go:311\t0x5fcce5\tc5f877\tVZEROUPPER\n"
	if v := auditAVX2Objdump(injectedLegacySSE); len(v) == 0 {
		t.Fatal("auditAVX2Objdump failed to detect injected legacy non-VEX MOVUPS")
	}

	if v := auditAVX2Objdump(""); len(v) == 0 {
		t.Fatal("auditAVX2Objdump failed to detect missing required symbols")
	}
}
