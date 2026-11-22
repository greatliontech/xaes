//go:build goexperiment.simd && amd64

package xaes

import (
	"bytes"
	"crypto/rand"
	"encoding/binary"
	"errors"
	"fmt"
	"testing"
)

func newCipherTierForTest(t testing.TB, key []byte, tier simdTier) *Cipher {
	t.Helper()
	var keyCopy [KeySize]byte
	copy(keyCopy[:], key)
	c := &Cipher{randReader: rand.Reader}
	c.initBackendTier(&keyCopy, tier)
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

				if c.k1 != cStd.k1 {
					t.Fatalf("key %d K1 = %x, want %x", kIdx, c.k1, cStd.k1)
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
			}
		})
	}

	// 5. Cross-tier (sealTier x openTier) round-trip across SealAppendNonce / OpenSuffixNonce.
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

func BenchmarkKernelComparison(b *testing.B) {
	key := bytes.Repeat([]byte{0x42}, KeySize)
	aad := make([]byte, 36)
	sizes := []struct {
		name  string
		bytes int
	}{
		{"0B", 0},
		{"48B", 48},
		{"64B", 64},
		{"512B", 512},
		{"4KiB", 4 << 10},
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
