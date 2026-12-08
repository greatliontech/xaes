package xaes

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"crypto/sha3"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"testing"
)

func mustHex(t testing.TB, s string) []byte {
	t.Helper()
	b, err := hex.DecodeString(s)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// refXAES256GCMSeal is an independent clean-room reference implementation of
// C2SP XAES-256-GCM (https://c2sp.org/XAES-256-GCM) directly from the
// specification equations, sharing zero code with Cipher.
func refXAES256GCMSeal(t testing.TB, key, nonce, plaintext, aad []byte) []byte {
	t.Helper()
	block, err := aes.NewCipher(key)
	if err != nil {
		t.Fatal(err)
	}
	var l [16]byte
	block.Encrypt(l[:], make([]byte, 16))
	msb := l[0] >> 7
	var k1 [16]byte
	for i := 0; i < 15; i++ {
		k1[i] = (l[i] << 1) | (l[i+1] >> 7)
	}
	k1[15] = (l[15] << 1) ^ (msb * 0x87)

	var m1, m2 [16]byte
	copy(m1[:4], []byte{0x00, 0x01, 'X', 0x00})
	copy(m1[4:16], nonce[:12])
	copy(m2[:4], []byte{0x00, 0x02, 'X', 0x00})
	copy(m2[4:16], nonce[:12])
	for i := 0; i < 16; i++ {
		m1[i] ^= k1[i]
		m2[i] ^= k1[i]
	}
	var kx [32]byte
	block.Encrypt(kx[0:16], m1[:])
	block.Encrypt(kx[16:32], m2[:])

	sub, err := aes.NewCipher(kx[:])
	if err != nil {
		t.Fatal(err)
	}
	gcm, err := cipher.NewGCM(sub)
	if err != nil {
		t.Fatal(err)
	}
	return gcm.Seal(nil, nonce[12:24], plaintext, aad)
}

func runC2SPAccumulatedVectorMode(t testing.TB, iterations int, oneShot bool, makeCipher func(key []byte) *Cipher) [32]byte {
	t.Helper()
	// Sanity-check C2SP RNG prefix on a separate SHAKE-128 instance.
	checkRNG := sha3.NewSHAKE128()
	var prefix [16]byte
	if _, err := checkRNG.Read(prefix[:]); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(prefix[:], mustHex(t, "7f9c2ba4e88f827d616045507605853e")) {
		t.Fatalf("SHAKE-128 initial stream = %x, does not match C2SP spec", prefix)
	}

	rng := sha3.NewSHAKE128()
	acc := sha3.NewSHAKE128()

	var key [KeySize]byte
	var nonce [NonceSize]byte
	var lenByte [1]byte
	var plainBuf [255]byte
	var aadBuf [255]byte
	var ctBuf []byte
	var decBuf []byte

	for i := 0; i < iterations; i++ {
		if _, err := rng.Read(key[:]); err != nil {
			t.Fatal(err)
		}
		if _, err := rng.Read(nonce[:]); err != nil {
			t.Fatal(err)
		}
		if _, err := rng.Read(lenByte[:]); err != nil {
			t.Fatal(err)
		}
		pLen := int(lenByte[0])
		plain := plainBuf[:pLen]
		if _, err := rng.Read(plain); err != nil {
			t.Fatal(err)
		}
		if _, err := rng.Read(lenByte[:]); err != nil {
			t.Fatal(err)
		}
		aLen := int(lenByte[0])
		aad := aadBuf[:aLen]
		if _, err := rng.Read(aad); err != nil {
			t.Fatal(err)
		}

		c := makeCipher(key[:])
		var err error
		if oneShot {
			ctBuf = c.SealOneShot(ctBuf[:0], nonce[:], plain, aad)
			if _, werr := acc.Write(ctBuf); werr != nil {
				t.Fatal(werr)
			}
			decBuf, err = c.OpenOneShot(decBuf[:0], nonce[:], ctBuf, aad)
		} else {
			ctBuf = c.SealWithNonce(ctBuf[:0], nonce[:], plain, aad)
			if _, werr := acc.Write(ctBuf); werr != nil {
				t.Fatal(werr)
			}
			decBuf, err = c.Open(decBuf[:0], nonce[:], ctBuf, aad)
		}
		if err != nil || !bytes.Equal(decBuf, plain) {
			t.Fatalf("iter %d (oneShot=%v, pLen=%d, aLen=%d): Open failed: %v", i, oneShot, pLen, aLen, err)
		}
	}

	var digest [32]byte
	if _, err := acc.Read(digest[:]); err != nil {
		t.Fatal(err)
	}
	return digest
}

func runC2SPAccumulatedVector(t testing.TB, iterations int, makeCipher func(key []byte) *Cipher) [32]byte {
	t.Helper()
	return runC2SPAccumulatedVectorMode(t, iterations, false, makeCipher)
}

// TestOfficialC2SPVectors verifies byte-for-byte conformance against all
// official C2SP XAES-256-GCM test vectors (https://c2sp.org/XAES-256-GCM):
// Vector 1 (0x01*32, MSB(L)==0), Vector 2 (0x03*32, MSB(L)==1 0x87 reduction),
// and the 10,000-iteration SHAKE-128 accumulated randomized test vector.
func TestOfficialC2SPVectors(t *testing.T) {
	k1Key := bytes.Repeat([]byte{0x01}, KeySize)
	c1, err := New(k1Key)
	if err != nil {
		t.Fatal(err)
	}
	wantK1 := mustHex(t, "e531954aca063d5b8d9c47a47d4cc6f0")
	if gotK1 := c1.backend.Load().k1; !bytes.Equal(gotK1[:], wantK1) {
		t.Fatalf("vector 1 K1 = %x, want %x", gotK1, wantK1)
	}

	nonce := []byte("ABCDEFGHIJKLMNOPQRSTUVWX")
	kx1 := c1.deriveSubkey([12]byte(nonce[:12]))
	wantKX1 := mustHex(t, "c8612c9ed53fe43e8e005b828a1631a0bbcb6ab2f46514ec4f439fcfd0fa969b")
	if !bytes.Equal(kx1[:], wantKX1) {
		t.Fatalf("vector 1 KX = %x, want %x", kx1, wantKX1)
	}

	plain := []byte("XAES-256-GCM")
	wantCT1 := mustHex(t, "ce546ef63c9cc60765923609b33a9a1974e96e52daf2fcf7075e2271")
	gotCT1 := c1.SealWithNonce(nil, nonce, plain, nil)
	if !bytes.Equal(gotCT1, wantCT1) {
		t.Fatalf("vector 1 ciphertext = %x, want %x", gotCT1, wantCT1)
	}
	if gotOneShot1 := c1.SealOneShot(nil, nonce, plain, nil); !bytes.Equal(gotOneShot1, wantCT1) {
		t.Fatalf("vector 1 SealOneShot = %x, want %x", gotOneShot1, wantCT1)
	}
	dec1, err := c1.Open(nil, nonce, gotCT1, nil)
	if err != nil || !bytes.Equal(dec1, plain) {
		t.Fatalf("vector 1 open = (%q, %v), want %q", dec1, err, plain)
	}
	decOneShot1, err := c1.OpenOneShot(nil, nonce, gotCT1, nil)
	if err != nil || !bytes.Equal(decOneShot1, plain) {
		t.Fatalf("vector 1 OpenOneShot = (%q, %v), want %q", decOneShot1, err, plain)
	}

	k2Key := bytes.Repeat([]byte{0x03}, KeySize)
	c2, err := New(k2Key)
	if err != nil {
		t.Fatal(err)
	}
	aad2 := []byte("c2sp.org/XAES-256-GCM")
	wantCT2 := mustHex(t, "986ec1832593df5443a179437fd083bf3fdb41abd740a21f71eb769d")
	gotCT2 := c2.SealWithNonce(nil, nonce, plain, aad2)
	if !bytes.Equal(gotCT2, wantCT2) {
		t.Fatalf("vector 2 ciphertext = %x, want %x", gotCT2, wantCT2)
	}
	if gotOneShot2 := c2.SealOneShot(nil, nonce, plain, aad2); !bytes.Equal(gotOneShot2, wantCT2) {
		t.Fatalf("vector 2 SealOneShot = %x, want %x", gotOneShot2, wantCT2)
	}
	dec2, err := c2.Open(nil, nonce, gotCT2, aad2)
	if err != nil || !bytes.Equal(dec2, plain) {
		t.Fatalf("vector 2 open = (%q, %v), want %q", dec2, err, plain)
	}
	decOneShot2, err := c2.OpenOneShot(nil, nonce, gotCT2, aad2)
	if err != nil || !bytes.Equal(decOneShot2, plain) {
		t.Fatalf("vector 2 OpenOneShot = (%q, %v), want %q", decOneShot2, err, plain)
	}
	if _, err := c2.Open(nil, nonce, gotCT2, []byte("wrong-aad")); !errors.Is(err, ErrOpen) {
		t.Fatalf("wrong AAD err = %v, want ErrOpen", err)
	}
	if _, err := c2.OpenOneShot(nil, nonce, gotCT2, []byte("wrong-aad")); !errors.Is(err, ErrOpen) {
		t.Fatalf("OpenOneShot wrong AAD err = %v, want ErrOpen", err)
	}
	if _, err := c1.Open(nil, nonce, gotCT2, aad2); !errors.Is(err, ErrOpen) {
		t.Fatalf("wrong key err = %v, want ErrOpen", err)
	}
	if _, err := c1.OpenOneShot(nil, nonce, gotCT2, aad2); !errors.Is(err, ErrOpen) {
		t.Fatalf("OpenOneShot wrong key err = %v, want ErrOpen", err)
	}

	makeNew := func(key []byte) *Cipher {
		c, cerr := New(key)
		if cerr != nil {
			t.Fatal(cerr)
		}
		return c
	}
	wantAcc := mustHex(t, "e6b9edf2df6cec60c8cbd864e2211b597fb69a529160cd040d56c0c210081939")
	gotAcc := runC2SPAccumulatedVector(t, 10_000, makeNew)
	if !bytes.Equal(gotAcc[:], wantAcc) {
		t.Fatalf("10,000-iteration C2SP accumulated digest = %x, want %x", gotAcc, wantAcc)
	}
	gotAccOneShot := runC2SPAccumulatedVectorMode(t, 10_000, true, makeNew)
	if !bytes.Equal(gotAccOneShot[:], wantAcc) {
		t.Fatalf("10,000-iteration C2SP one-shot accumulated digest = %x, want %x", gotAccOneShot, wantAcc)
	}
}

// TestDenseLengthSweepAndReferenceOracle tests every consecutive integer
// plaintext length in [0, 520] and every consecutive integer AAD length in
// [0, 260] (zero skipped byte counts), plus multi-stride boundaries up to
// 65,537 bytes, against the clean-room reference oracle.
func TestDenseLengthSweepAndReferenceOracle(t *testing.T) {
	key := bytes.Repeat([]byte{0xa5}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}

	maxBuf := make([]byte, 65537)
	for i := range maxBuf {
		maxBuf[i] = byte(i*29 + 11)
	}
	nonce := []byte("0123456789abcdefghijklmn")

	plainLengths := make([]int, 0, 545)
	for n := 0; n <= 520; n++ {
		plainLengths = append(plainLengths, n)
	}
	plainLengths = append(plainLengths,
		767, 768, 769,
		1023, 1024, 1025,
		2047, 2048, 2049,
		4095, 4096, 4097,
		8191, 8192, 8193,
		65535, 65536, 65537,
	)

	var ns [NonceSize]byte
	for _, pLen := range plainLengths {
		aLen := (pLen * 7) % 261
		plain := maxBuf[:pLen]
		aad := maxBuf[100 : 100+aLen]

		want := refXAES256GCMSeal(t, key, nonce, plain, aad)
		got := c.SealWithNonce(nil, nonce, plain, aad)
		if !bytes.Equal(got, want) {
			t.Fatalf("pLen=%d aLen=%d SealWithNonce != reference oracle", pLen, aLen)
		}
		opened, err := c.Open(nil, nonce, got, aad)
		if err != nil || !bytes.Equal(opened, plain) {
			t.Fatalf("pLen=%d aLen=%d Open failed: %v", pLen, aLen, err)
		}

		sealed, err := c.SealAppendNonce(nil, plain, aad, &ns)
		if err != nil {
			t.Fatal(err)
		}
		wantApp := refXAES256GCMSeal(t, key, ns[:], plain, aad)
		if !bytes.Equal(sealed[:len(sealed)-NonceSize], wantApp) || !bytes.Equal(sealed[len(sealed)-NonceSize:], ns[:]) {
			t.Fatalf("pLen=%d SealAppendNonce wire mismatch", pLen)
		}
		decApp, err := c.OpenSuffixNonce(nil, sealed, aad)
		if err != nil || !bytes.Equal(decApp, plain) {
			t.Fatalf("pLen=%d OpenSuffixNonce failed: %v", pLen, err)
		}
	}

	// Exhaustive consecutive AAD lengths [0, 260] paired with both <8B and >8B partial plaintexts.
	for _, pLen := range []int{0, 5, 8, 13, 128, 275} {
		plain := maxBuf[:pLen]
		for aLen := 0; aLen <= 260; aLen++ {
			aad := maxBuf[:aLen]
			want := refXAES256GCMSeal(t, key, nonce, plain, aad)
			got := c.SealWithNonce(nil, nonce, plain, aad)
			if !bytes.Equal(got, want) {
				t.Fatalf("pLen=%d aLen=%d AAD sweep mismatch", pLen, aLen)
			}
			dec, err := c.Open(nil, nonce, got, aad)
			if err != nil || !bytes.Equal(dec, plain) {
				t.Fatalf("pLen=%d aLen=%d AAD sweep Open failed: %v", pLen, aLen, err)
			}
		}
	}
}

// TestExhaustiveSingleBitFlipSensitivity flips every single bit of the 256-bit
// key, 192-bit nonce (N1 and N2), 128-bit authentication tag, multi-stride +
// partial-tail ciphertext, and multi-stride + partial-tail AAD, plus length
// truncation, zero-byte extension, and AAD/plaintext boundary shifts.
func TestExhaustiveSingleBitFlipSensitivity(t *testing.T) {
	key := make([]byte, KeySize)
	for i := range key {
		key[i] = byte(0x10 + i*3)
	}
	nonce := make([]byte, NonceSize)
	for i := range nonce {
		nonce[i] = byte(0xa0 + i*5)
	}
	// 275 = 256 + 16 + 3 (exercises 256B, 16B, and <8B partial tail).
	plain := make([]byte, 275)
	for i := range plain {
		plain[i] = byte(i*19 + 1)
	}
	// 141 = 128 + 13 (exercises 128B and >8B partial tail).
	aad := make([]byte, 141)
	for i := range aad {
		aad[i] = byte(i*37 + 9)
	}

	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}
	ct := c.SealWithNonce(nil, nonce, plain, aad)

	// 1. All 256 key bits.
	for bit := 0; bit < KeySize*8; bit++ {
		badKey := bytes.Clone(key)
		badKey[bit/8] ^= 1 << (bit % 8)
		cBad, cerr := New(badKey)
		if cerr != nil {
			t.Fatal(cerr)
		}
		if _, oerr := cBad.Open(nil, nonce, ct, aad); !errors.Is(oerr, ErrOpen) {
			t.Fatalf("key bit %d flip accepted: %v", bit, oerr)
		}
	}

	// 2. All 192 nonce bits (N1[0..95] and N2[96..191]).
	for bit := 0; bit < NonceSize*8; bit++ {
		badNonce := bytes.Clone(nonce)
		badNonce[bit/8] ^= 1 << (bit % 8)
		if _, oerr := c.Open(nil, badNonce, ct, aad); !errors.Is(oerr, ErrOpen) {
			t.Fatalf("nonce bit %d flip accepted: %v", bit, oerr)
		}
	}

	// 3. All ciphertext + 128-bit tag bits.
	for bit := 0; bit < len(ct)*8; bit++ {
		badCT := bytes.Clone(ct)
		badCT[bit/8] ^= 1 << (bit % 8)
		if _, oerr := c.Open(nil, nonce, badCT, aad); !errors.Is(oerr, ErrOpen) {
			t.Fatalf("ciphertext/tag bit %d (byte %d/%d) flip accepted: %v", bit, bit/8, len(ct), oerr)
		}
	}

	// 4. All AAD bits.
	for bit := 0; bit < len(aad)*8; bit++ {
		badAAD := bytes.Clone(aad)
		badAAD[bit/8] ^= 1 << (bit % 8)
		if _, oerr := c.Open(nil, nonce, ct, badAAD); !errors.Is(oerr, ErrOpen) {
			t.Fatalf("aad bit %d flip accepted: %v", bit, oerr)
		}
	}

	// 5. Length framing: 1-byte zero extension/truncation and AAD/ciphertext block boundary swap.
	if _, oerr := c.Open(nil, nonce, ct, aad[:len(aad)-1]); !errors.Is(oerr, ErrOpen) {
		t.Fatalf("truncated AAD accepted: %v", oerr)
	}
	if _, oerr := c.Open(nil, nonce, ct, append(bytes.Clone(aad), 0x00)); !errors.Is(oerr, ErrOpen) {
		t.Fatalf("0x00-extended AAD accepted: %v", oerr)
	}
	if _, oerr := c.Open(nil, nonce, ct[:len(ct)-1], aad); !errors.Is(oerr, ErrOpen) {
		t.Fatalf("truncated ciphertext accepted: %v", oerr)
	}
	if _, oerr := c.Open(nil, nonce, append(bytes.Clone(ct), 0x00), aad); !errors.Is(oerr, ErrOpen) {
		t.Fatalf("extended ciphertext accepted: %v", oerr)
	}

	// Zero-block length disambiguation: 16B AAD + 0B plain vs 0B AAD + 16B ciphertext.
	zero16 := make([]byte, 16)
	ctEmptyPlain := c.SealWithNonce(nil, nonce, nil, zero16)
	spliced := append(bytes.Clone(zero16), ctEmptyPlain...)
	if _, oerr := c.Open(nil, nonce, spliced, nil); !errors.Is(oerr, ErrOpen) {
		t.Fatalf("AAD->ciphertext block splice accepted: %v", oerr)
	}
}

func TestKeyAndNonceValidationAndIsolation(t *testing.T) {
	// Every key length in [0, 64]: only 32 is valid.
	for keyLen := 0; keyLen <= 64; keyLen++ {
		k := bytes.Repeat([]byte{0x5a}, keyLen)
		orig := bytes.Clone(k)
		c, err := New(k)
		if !bytes.Equal(k, orig) {
			t.Fatalf("New mutated caller key slice of len %d", keyLen)
		}
		if keyLen == KeySize {
			if err != nil || c == nil {
				t.Fatalf("len=%d: New = (%v, %v), want valid Cipher", keyLen, c, err)
			}
		} else {
			if !errors.Is(err, ErrInvalidKeySize) {
				t.Fatalf("len=%d: New err = %v, want ErrInvalidKeySize", keyLen, err)
			}
		}
	}

	// Zeroing the caller's key buffer after New must not affect the Cipher,
	// and newStdlibGCM must wipe its caller's subkey array in place.
	subkey := [KeySize]byte{1, 2, 3, 4, 5}
	_ = newStdlibGCM(&subkey)
	if subkey != ([KeySize]byte{}) {
		t.Fatalf("newStdlibGCM did not wipe subkey buffer: %x", subkey)
	}

	callerKey := bytes.Repeat([]byte{0x77}, KeySize)
	savedKey := bytes.Clone(callerKey)
	c, err := New(callerKey)
	if err != nil {
		t.Fatal(err)
	}
	clear(callerKey)

	cRef, err := New(savedKey)
	if err != nil {
		t.Fatal(err)
	}
	sealed, err := c.SealAppendNonce(nil, []byte("secret-payload"), []byte("aad"), nil)
	if err != nil {
		t.Fatal(err)
	}
	got, err := cRef.OpenSuffixNonce(nil, sealed, []byte("aad"))
	if err != nil || string(got) != "secret-payload" {
		t.Fatalf("OpenSuffixNonce after caller key clear = (%q, %v)", got, err)
	}

	// Every nonce length in [0, 48]: only 24 is valid.
	for nLen := 0; nLen <= 48; nLen++ {
		if nLen == NonceSize {
			continue
		}
		badNonce := make([]byte, nLen)
		if _, err := c.Open(nil, badNonce, make([]byte, TagSize), nil); !errors.Is(err, ErrInvalidNonceSize) {
			t.Fatalf("Open(nonceLen=%d) err = %v, want ErrInvalidNonceSize", nLen, err)
		}
		var panicVal any
		func() {
			defer func() {
				panicVal = recover()
			}()
			_ = c.SealWithNonce(nil, badNonce, []byte("x"), nil)
		}()
		if panicVal == nil || panicVal == "" {
			t.Fatalf("SealWithNonce(nonceLen=%d) panic = %v, want non-empty message", nLen, panicVal)
		}
	}

	// Every truncated OpenSuffixNonce length in [0, Overhead-1] returns ErrOpen.
	for sLen := 0; sLen < Overhead; sLen++ {
		if _, err := c.OpenSuffixNonce(nil, make([]byte, sLen), nil); !errors.Is(err, ErrOpen) {
			t.Fatalf("OpenSuffixNonce(len=%d) err = %v, want ErrOpen", sLen, err)
		}
	}
	// Empty plaintext (40-byte Overhead output) round-trips cleanly and rejects tamper.
	emptySealed, err := c.SealAppendNonce(nil, nil, []byte("empty-aad"), nil)
	if err != nil || len(emptySealed) != Overhead {
		t.Fatalf("empty SealAppendNonce = (len=%d, err=%v), want (%d, nil)", len(emptySealed), err, Overhead)
	}
	emptyOpen, err := c.OpenSuffixNonce(nil, emptySealed, []byte("empty-aad"))
	if err != nil || len(emptyOpen) != 0 {
		t.Fatalf("empty OpenSuffixNonce = (%x, %v), want empty", emptyOpen, err)
	}
	emptySealed[0] ^= 0x01
	if _, err := c.OpenSuffixNonce(nil, emptySealed, []byte("empty-aad")); !errors.Is(err, ErrOpen) {
		t.Fatalf("tampered 40-byte empty payload accepted: %v", err)
	}
}

func TestBufferAliasingCapacityAndZeroAlloc(t *testing.T) {
	key := bytes.Repeat([]byte{0x2b}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}

	const hdrLen = 13
	prefix := []byte("HDR_PREFIX_13")
	plain := []byte("in-place-plaintext-payload-for-zero-alloc-and-cap-matrix")
	aad := []byte("domain-aad-v1")

	// 1. Pre-sized in-place seal + in-place open: must preserve prefix and do 0 allocs.
	buf := make([]byte, hdrLen+len(plain), hdrLen+len(plain)+Overhead)
	var nonceScratch [NonceSize]byte

	allocs := testing.AllocsPerRun(100, func() {
		copy(buf[:hdrLen], prefix)
		copy(buf[hdrLen:hdrLen+len(plain)], plain)
		sealed, serr := c.SealAppendNonce(buf[:hdrLen], buf[hdrLen:hdrLen+len(plain)], aad, &nonceScratch)
		if serr != nil {
			t.Fatal(serr)
		}
		dec, oerr := c.OpenSuffixNonce(sealed[hdrLen:hdrLen], sealed[hdrLen:], aad)
		if oerr != nil || !bytes.Equal(dec, plain) {
			t.Fatalf("in-place OpenSuffixNonce = (%q, %v)", dec, oerr)
		}
		if !bytes.Equal(sealed[:hdrLen], prefix) {
			t.Fatalf("prefix clobbered: %q", sealed[:hdrLen])
		}
	})
	if allocs != 0 {
		t.Fatalf("in-place SealAppendNonce + OpenSuffixNonce allocated %v allocs/op, want 0", allocs)
	}

	// Allocating SealAppendNonce(nil, plain, aad, &nonceScratch) must make
	// exactly 1 slice allocation sized for plaintext + Overhead (never a second
	// reallocation when appending the 24-byte nonce trailer).
	allocsGrow := testing.AllocsPerRun(100, func() {
		_, serr := c.SealAppendNonce(nil, plain, aad, &nonceScratch)
		if serr != nil {
			t.Fatal(serr)
		}
	})
	if allocsGrow != 1 {
		t.Fatalf("SealAppendNonce(nil, ...) allocated %v allocs/op, want 1", allocsGrow)
	}

	// 2. Capacity boundary matrix around need = hdrLen + len(plain) + Overhead:
	//    exact-1 (must grow cleanly even when plain aliases tight[hdrLen:]), exact, and excess.
	need := hdrLen + len(plain) + Overhead
	for _, capBytes := range []int{hdrLen + len(plain), need - 1, need, need + 64} {
		backing := make([]byte, hdrLen+len(plain), capBytes)
		copy(backing[:hdrLen], prefix)
		copy(backing[hdrLen:], plain)
		var scPtr *[NonceSize]byte
		if capBytes >= need {
			scPtr = &nonceScratch
		}
		sealed, err := c.SealAppendNonce(backing[:hdrLen], backing[hdrLen:], aad, scPtr)
		if err != nil {
			t.Fatal(err)
		}
		if capBytes >= need && &sealed[0] != &backing[0] {
			t.Fatalf("cap=%d >= need=%d reallocated unexpectedly", capBytes, need)
		}
		if !bytes.Equal(sealed[:hdrLen], prefix) {
			t.Fatalf("cap=%d prefix mismatch", capBytes)
		}
		dec, err := c.OpenSuffixNonce(bytes.Clone(prefix), sealed[hdrLen:], aad)
		if err != nil || !bytes.Equal(dec[:hdrLen], prefix) || !bytes.Equal(dec[hdrLen:], plain) {
			t.Fatalf("cap=%d OpenSuffixNonce mismatch: %v", capBytes, err)
		}
	}
}

type failingReader struct {
	fail  atomic.Bool
	short atomic.Bool
}

func (f *failingReader) Read(p []byte) (int, error) {
	if f.fail.Load() {
		return 0, io.ErrUnexpectedEOF
	}
	if f.short.Load() && len(p) > 4 {
		n, _ := rand.Read(p[:4])
		return n, io.EOF
	}
	return rand.Read(p)
}

func TestEpochBoundaryRotationEntropyFaultsAndConcurrency(t *testing.T) {
	key := bytes.Repeat([]byte{0x91}, KeySize)

	// Verify exact deterministic 16-byte epoch seed layout (n1[0:12] || fixed[0:4] || seq_le64)
	// and initial openCache pre-warming from rotateSealEpoch.
	detSeed := []byte{
		0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b,
		0xf1, 0xf2, 0xf3, 0xf4,
	}
	cDet, err := newWithRand(key, bytes.NewReader(detSeed))
	if err != nil {
		t.Fatalf("newWithRand(16B deterministic seed) failed: %v", err)
	}
	var detNonce [NonceSize]byte
	detAEAD, err := cDet.NextNonce(&detNonce)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(detNonce[0:12], detSeed[0:12]) {
		t.Fatalf("NextNonce N1 = %x, want %x", detNonce[0:12], detSeed[0:12])
	}
	if !bytes.Equal(detNonce[12:16], detSeed[12:16]) {
		t.Fatalf("NextNonce fixed = %x, want %x", detNonce[12:16], detSeed[12:16])
	}
	if binary.LittleEndian.Uint64(detNonce[16:24]) != 1 {
		t.Fatalf("NextNonce seq = %d, want 1", binary.LittleEndian.Uint64(detNonce[16:24]))
	}
	detSlots := openSlotProbes([12]byte(detSeed[0:12]))
	if cached := cDet.openCache[detSlots[0]].Load(); cached == nil || cached.aead != detAEAD {
		t.Fatal("rotateSealEpoch did not pre-warm openCache with epoch AEAD")
	}

	fr := &failingReader{}
	fr.fail.Store(true)

	// Initial CSPRNG failure and short-read failure during New surface cleanly.
	if _, err := newWithRand(key, fr); err == nil {
		t.Fatal("newWithRand succeeded despite failing entropy source")
	}
	fr.fail.Store(false)
	fr.short.Store(true)
	if _, err := newWithRand(key, fr); err == nil {
		t.Fatal("newWithRand succeeded despite short entropy read")
	}
	fr.short.Store(false)

	c, err := newWithRand(key, fr)
	if err != nil {
		t.Fatal(err)
	}
	ep0 := c.sealCur.Load()

	// Exact boundary: seq == (1<<32)-1 -> next call is seq == 1<<32, which MUST
	// succeed in ep0 WITHOUT touching randReader even if entropy is currently down!
	ep0.seq.Store((1 << 32) - 1)
	fr.fail.Store(true)
	var ns [NonceSize]byte
	if _, err := c.NextNonce(&ns); err != nil {
		t.Fatalf("NextNonce at exact seq == 2^32 failed: %v", err)
	}
	if gotSeq := binary.LittleEndian.Uint64(ns[16:24]); gotSeq != 1<<32 {
		t.Fatalf("seq at 2^32 boundary = %d, want %d", gotSeq, uint64(1<<32))
	}
	if [12]byte(ns[0:12]) != ep0.n1 {
		t.Fatal("seq == 2^32 rotated prematurely")
	}

	// Next call (seq == 2^32 + 1) MUST rotate and surface the entropy error.
	if _, err := c.NextNonce(&ns); err == nil {
		t.Fatal("NextNonce succeeded past 2^32 despite failing entropy source")
	}
	if _, err := c.SealAppendNonce(nil, []byte("x"), nil, &ns); err == nil {
		t.Fatal("SealAppendNonce succeeded past 2^32 despite failing entropy source")
	}

	// Restore entropy: rotation succeeds and resets seq to 1 under a new epoch.
	fr.fail.Store(false)
	if _, err := c.NextNonce(&ns); err != nil {
		t.Fatalf("NextNonce recovery failed: %v", err)
	}
	ep1 := c.sealCur.Load()
	if ep1 == ep0 {
		t.Fatal("epoch did not rotate after 2^32")
	}
	if gotSeq := binary.LittleEndian.Uint64(ns[16:24]); gotSeq != 1 {
		t.Fatalf("first seq of new epoch = %d, want 1", gotSeq)
	}

	// Deterministic coalescing check: a loser caller arriving at rotateSealEpoch
	// with stale ep0 after ep1 is installed must no-op without touching randReader.
	fr.fail.Store(true)
	if err := c.rotateSealEpoch(ep0); err != nil {
		t.Fatalf("rotateSealEpoch(stale ep0) failed: %v", err)
	}
	if c.sealCur.Load() != ep1 {
		t.Fatal("rotateSealEpoch(stale ep0) replaced active epoch ep1")
	}
	fr.fail.Store(false)

	// Race 16 goroutines across another 2^32 rollover boundary.
	ep1.seq.Store((1 << 32) - 8)
	const workers = 16
	const perWorker = 64
	type sealedItem struct {
		aad  [8]byte
		data []byte
	}
	results := make([][]sealedItem, workers)
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			var scratch [NonceSize]byte
			items := make([]sealedItem, perWorker)
			for i := 0; i < perWorker; i++ {
				binary.LittleEndian.PutUint64(items[i].aad[:], uint64(wid*1000+i))
				out, serr := c.SealAppendNonce(nil, items[i].aad[:], items[i].aad[:], &scratch)
				if serr != nil {
					errCh <- serr
					return
				}
				items[i].data = out
			}
			results[wid] = items
		}(w)
	}
	wg.Wait()
	close(errCh)
	for gerr := range errCh {
		t.Fatal(gerr)
	}

	if c.sealCur.Load() == ep1 {
		t.Fatal("concurrent sealers across 2^32 boundary did not rotate epoch")
	}

	seenNonces := make(map[[NonceSize]byte]struct{}, workers*perWorker)
	prefixes := make(map[[12]byte]int)
	for w := 0; w < workers; w++ {
		for _, it := range results[w] {
			n := [NonceSize]byte(it.data[len(it.data)-NonceSize:])
			if _, dup := seenNonces[n]; dup {
				t.Fatalf("duplicate nonce minted: %x", n)
			}
			seenNonces[n] = struct{}{}
			prefixes[[12]byte(n[:12])]++

			plain, oerr := c.OpenSuffixNonce(nil, it.data, it.aad[:])
			if oerr != nil || !bytes.Equal(plain, it.aad[:]) {
				t.Fatalf("OpenSuffixNonce across rollover failed: (%x, %v)", plain, oerr)
			}
		}
	}
	if len(prefixes) < 2 {
		t.Fatalf("expected >= 2 distinct N1 prefixes across rollover, got %d", len(prefixes))
	}
}

// TestOpenCacheFourProbeBranchesAndConcurrency deterministically exercises every
// branch of openSlotProbes, cacheGCM, and gcmForPrefix (empty probe 0..3 fills,
// hits across probes 0..3, and full-probe parity eviction across indices 0..3),
// plus 512-stream concurrent -race access.
func TestOpenCacheFourProbeBranchesAndConcurrency(t *testing.T) {
	key := bytes.Repeat([]byte{0x3c}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}
	for i := range c.openCache {
		c.openCache[i].Store(nil)
	}

	const targetS0 = uint32(7)
	var probePrefixes [4][12]byte
	var evictPrefixes [4][12]byte
	var gotProbe [4]bool
	var gotEvict [4]bool

	for cand := uint64(1); ; cand++ {
		var p [12]byte
		binary.LittleEndian.PutUint64(p[0:8], cand)
		slots := openSlotProbes(p)
		for a := 0; a < 4; a++ {
			for b := a + 1; b < 4; b++ {
				if slots[a] == slots[b] {
					t.Fatalf("duplicate probe slots in %v", slots)
				}
			}
		}
		if slots[0] != targetS0 {
			continue
		}
		allDone := true
		for k := 0; k < 4; k++ {
			if !gotProbe[k] {
				probePrefixes[k] = p
				gotProbe[k] = true
				break
			}
			if int(p[0]&3) == k && !gotEvict[k] {
				evictPrefixes[k] = p
				gotEvict[k] = true
				break
			}
		}
		for k := 0; k < 4; k++ {
			if !gotProbe[k] || !gotEvict[k] {
				allDone = false
			}
		}
		if allDone {
			break
		}
	}

	// 1. Exercise probe 0..3 empty-slot placement and probe 0..3 hits.
	for k := 0; k < 4; k++ {
		for i := range c.openCache {
			c.openCache[i].Store(nil)
		}
		p := probePrefixes[k]
		slots := openSlotProbes(p)
		dummy := c.newGCM([12]byte{0xee})
		for pre := 0; pre < k; pre++ {
			c.openCache[slots[pre]].Store(&cachedGCM{n1: [12]byte{0xee, byte(pre)}, aead: dummy})
		}
		aead := c.gcmForPrefix(p)
		if got := c.openCache[slots[k]].Load(); got == nil || got.n1 != p {
			t.Fatalf("probe %d did not land in slots[%d]", k, k)
		}
		for rem := k + 1; rem < 4; rem++ {
			if c.openCache[slots[rem]].Load() != nil {
				t.Fatalf("probe %d unexpectedly populated later empty slot slots[%d]", k, rem)
			}
		}
		if c.gcmForPrefix(p) != aead {
			t.Fatalf("probe %d cache hit did not return cached AEAD", k)
		}
	}

	// 2. Exercise full-probe eviction across all 4 low-bit choices (p[0] & 3 == 0..3).
	for k := 0; k < 4; k++ {
		p := evictPrefixes[k]
		slots := openSlotProbes(p)
		dummy := c.newGCM([12]byte{0xdd})
		for i := 0; i < 4; i++ {
			c.openCache[slots[i]].Store(&cachedGCM{n1: [12]byte{0xdd, byte(i)}, aead: dummy})
		}
		_ = c.gcmForPrefix(p)
		if got := c.openCache[slots[k]].Load(); got == nil || got.n1 != p {
			t.Fatalf("eviction choice %d did not replace slots[%d]", k, k)
		}
		for other := 0; other < 4; other++ {
			if other != k && c.openCache[slots[other]].Load().n1 == p {
				t.Fatalf("eviction choice %d unexpectedly modified slots[%d]", k, other)
			}
		}
	}

	// 3. Sequential prefix spread + 512-stream concurrent -race hammer (> 256 slots).
	slots := make(map[uint32]struct{})
	const totalStreams = 512
	sealedByStream := make([][]byte, totalStreams)
	nonces := make([][NonceSize]byte, totalStreams)
	for i := 0; i < totalStreams; i++ {
		binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(i+1))
		binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i*7))
		binary.LittleEndian.PutUint64(nonces[i][16:24], 1)
		if i < 16 {
			s := openSlotProbes([12]byte(nonces[i][:12]))
			slots[s[0]] = struct{}{}
		}
		plain := []byte{byte(i), byte(i ^ 0xaa), byte(i + 3)}
		sealedByStream[i] = c.SealWithNonce(nil, nonces[i][:], plain, plain)
	}
	if len(slots) < 12 {
		t.Fatalf("poor openSlotProbes distribution on sequential prefixes: %d/16 distinct primary slots", len(slots))
	}
	// Verify all three 32-bit words (n1[0:4], n1[4:8], n1[8:12]) independently disperse
	// across both primary slot s0 and odd stride step.
	for wordOff := 0; wordOff < 12; wordOff += 4 {
		s0Set := make(map[uint32]struct{})
		stepSet := make(map[uint32]struct{})
		for v := uint32(1); v <= 32; v++ {
			var p [12]byte
			binary.LittleEndian.PutUint32(p[wordOff:wordOff+4], v)
			pr := openSlotProbes(p)
			s0Set[pr[0]] = struct{}{}
			stepSet[(pr[1]-pr[0])&(openCacheSlots-1)] = struct{}{}
		}
		if len(s0Set) < 20 || len(stepSet) < 16 {
			t.Fatalf("wordOff=%d poor avalanche: s0=%d/32, step=%d/32", wordOff, len(s0Set), len(stepSet))
		}
	}

	var wg sync.WaitGroup
	errCh := make(chan error, 16)
	for g := 0; g < 16; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			var dst [64]byte
			for iter := 0; iter < 256; iter++ {
				idx := (gid*17 + iter) % totalStreams
				want := []byte{byte(idx), byte(idx ^ 0xaa), byte(idx + 3)}
				got, oerr := c.Open(dst[:0], nonces[idx][:], sealedByStream[idx], want)
				if oerr != nil || !bytes.Equal(got, want) {
					errCh <- errors.New("concurrent multi-prefix Open mismatch")
					return
				}
			}
		}(g)
	}
	wg.Wait()
	close(errCh)
	for gerr := range errCh {
		t.Fatal(gerr)
	}
}

func TestOneShotCrossCompatCacheBypassAndValidation(t *testing.T) {
	key := bytes.Repeat([]byte{0x6d}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}

	maxBuf := make([]byte, 65537)
	for i := range maxBuf {
		maxBuf[i] = byte(i*41 + 13)
	}
	aad := maxBuf[:73]

	// 1. Cross-compatibility (SealWithNonce <-> OpenOneShot, SealOneShot <-> Open)
	//    and zero openCache population across empty openCache.
	for i := range c.openCache {
		c.openCache[i].Store(nil)
	}

	sizes := []int{0, 1, 7, 8, 15, 16, 31, 32, 64, 127, 128, 129, 255, 256, 257, 513, 4096, 65536, 65537}
	for idx, pLen := range sizes {
		var nonce [NonceSize]byte
		if _, rerr := rand.Read(nonce[:]); rerr != nil {
			t.Fatal(rerr)
		}
		plain := maxBuf[:pLen]
		want := refXAES256GCMSeal(t, key, nonce[:], plain, aad)

		gotOneShot := c.SealOneShot(nil, nonce[:], plain, aad)
		if !bytes.Equal(gotOneShot, want) {
			t.Fatalf("idx=%d pLen=%d SealOneShot != reference oracle", idx, pLen)
		}
		decOneShot, oerr := c.OpenOneShot(nil, nonce[:], gotOneShot, aad)
		if oerr != nil || !bytes.Equal(decOneShot, plain) {
			t.Fatalf("idx=%d pLen=%d OpenOneShot round-trip failed: %v", idx, pLen, oerr)
		}
		for s := range c.openCache {
			if c.openCache[s].Load() != nil {
				t.Fatalf("idx=%d pLen=%d SealOneShot/OpenOneShot populated openCache[%d]", idx, pLen, s)
			}
		}

		// Cross-check with cached SealWithNonce and Open on a separate Cipher so c's cache stays empty.
		cCached, cerr := New(key)
		if cerr != nil {
			t.Fatal(cerr)
		}
		decByOpen, oerr := cCached.Open(nil, nonce[:], gotOneShot, aad)
		if oerr != nil || !bytes.Equal(decByOpen, plain) {
			t.Fatalf("idx=%d pLen=%d SealOneShot -> Open failed: %v", idx, pLen, oerr)
		}
		ctCached := cCached.SealWithNonce(nil, nonce[:], plain, aad)
		decByOneShot, oerr := c.OpenOneShot(nil, nonce[:], ctCached, aad)
		if oerr != nil || !bytes.Equal(decByOneShot, plain) {
			t.Fatalf("idx=%d pLen=%d SealWithNonce -> OpenOneShot failed: %v", idx, pLen, oerr)
		}
	}

	// 2. Full 256-slot openCache non-eviction + poisoned cache-hit immunity proof:
	//    even when all 256 slots hold sentinel entries and the target N1's probe
	//    slots hold a wrong-key AEAD, SealOneShot and OpenOneShot neither evict
	//    any slot nor read the poisoned AEAD.
	cWrong, err := New(bytes.Repeat([]byte{0xfe}, KeySize))
	if err != nil {
		t.Fatal(err)
	}
	wrongAEAD := cWrong.newGCM([12]byte{0x99})
	var before [openCacheSlots]*cachedGCM
	for i := range c.openCache {
		entry := &cachedGCM{n1: [12]byte{byte(i), 0xaa}, aead: wrongAEAD}
		c.openCache[i].Store(entry)
		before[i] = entry
	}

	var poisonNonce [NonceSize]byte
	if _, err := rand.Read(poisonNonce[:]); err != nil {
		t.Fatal(err)
	}
	poisonN1 := [12]byte(poisonNonce[:12])
	poisonProbes := openSlotProbes(poisonN1)
	poisonEntry := &cachedGCM{n1: poisonN1, aead: wrongAEAD}
	c.openCache[poisonProbes[0]].Store(poisonEntry)
	before[poisonProbes[0]] = poisonEntry

	poisonPlain := maxBuf[:4096]
	poisonCT := c.SealOneShot(nil, poisonNonce[:], poisonPlain, aad)
	if !bytes.Equal(poisonCT, refXAES256GCMSeal(t, key, poisonNonce[:], poisonPlain, aad)) {
		t.Fatal("SealOneShot read poisoned openCache entry instead of deriving subkey")
	}
	// Confirm cached Open hits the poisoned entry and fails, proving the poison is active.
	if _, err := c.Open(nil, poisonNonce[:], poisonCT, aad); !errors.Is(err, ErrOpen) {
		t.Fatalf("expected poisoned Open to fail with ErrOpen, got %v", err)
	}
	// Confirm OpenOneShot ignores the poisoned entry and succeeds.
	poisonDec, err := c.OpenOneShot(nil, poisonNonce[:], poisonCT, aad)
	if err != nil || !bytes.Equal(poisonDec, poisonPlain) {
		t.Fatalf("OpenOneShot failed under poisoned openCache: %v", err)
	}

	for iter := 0; iter < 256; iter++ {
		var rn [NonceSize]byte
		if _, rerr := rand.Read(rn[:]); rerr != nil {
			t.Fatal(rerr)
		}
		ct := c.SealOneShot(nil, rn[:], maxBuf[:64], aad)
		dec, oerr := c.OpenOneShot(nil, rn[:], ct, aad)
		if oerr != nil || !bytes.Equal(dec, maxBuf[:64]) {
			t.Fatalf("iter %d OpenOneShot failed: %v", iter, oerr)
		}
	}
	for i := range c.openCache {
		if c.openCache[i].Load() != before[i] {
			t.Fatalf("SealOneShot/OpenOneShot modified openCache[%d]", i)
		}
	}

	// 3. Nonce length validation, short ciphertext, tamper sensitivity, output zeroing, and overlap panics.
	for nLen := 0; nLen <= 48; nLen++ {
		if nLen == NonceSize {
			continue
		}
		badNonce := make([]byte, nLen)
		if _, err := c.OpenOneShot(nil, badNonce, make([]byte, TagSize), nil); !errors.Is(err, ErrInvalidNonceSize) {
			t.Fatalf("OpenOneShot(nonceLen=%d) err = %v, want ErrInvalidNonceSize", nLen, err)
		}
		var panicVal any
		func() {
			defer func() { panicVal = recover() }()
			_ = c.SealOneShot(nil, badNonce, []byte("x"), nil)
		}()
		if panicVal == nil || panicVal == "" {
			t.Fatalf("SealOneShot(nonceLen=%d) panic = %v, want non-empty message", nLen, panicVal)
		}
	}
	validNonce := make([]byte, NonceSize)
	for sLen := 0; sLen < TagSize; sLen++ {
		if _, err := c.OpenOneShot(nil, validNonce, make([]byte, sLen), nil); !errors.Is(err, ErrOpen) {
			t.Fatalf("OpenOneShot(ctLen=%d) err = %v, want ErrOpen", sLen, err)
		}
	}

	// In-place SealOneShot + failed-OpenOneShot output zeroing + overlap panics.
	const hdrLen = 11
	hdr := bytes.Repeat([]byte{0x5c}, hdrLen)
	const bodyLen = 275
	frame := make([]byte, hdrLen+bodyLen, hdrLen+bodyLen+TagSize)
	copy(frame[:hdrLen], hdr)
	copy(frame[hdrLen:], maxBuf[:bodyLen])
	sealedFrame := c.SealOneShot(frame[:hdrLen], validNonce, frame[hdrLen:hdrLen+bodyLen], aad)

	tamperedFrame := bytes.Clone(sealedFrame)
	tamperedFrame[len(tamperedFrame)-1] ^= 0x01
	if _, err := c.OpenOneShot(tamperedFrame[:hdrLen], validNonce, tamperedFrame[hdrLen:], aad); !errors.Is(err, ErrOpen) {
		t.Fatalf("tampered in-place OpenOneShot err = %v, want ErrOpen", err)
	}
	if !bytes.Equal(tamperedFrame[:hdrLen], hdr) {
		t.Fatal("tampered OpenOneShot clobbered dst header prefix")
	}
	for z := 0; z < bodyLen; z++ {
		if tamperedFrame[hdrLen+z] != 0 {
			t.Fatalf("tampered OpenOneShot left non-zero byte at offset %d", z)
		}
	}
	cappedDst := bytes.Repeat([]byte{0xee}, 8)
	if _, err := c.OpenOneShot(cappedDst[:4:4], validNonce, tamperedFrame[hdrLen:], aad); !errors.Is(err, ErrOpen) {
		t.Fatalf("capped tampered OpenOneShot err = %v, want ErrOpen", err)
	}
	if !bytes.Equal(cappedDst, bytes.Repeat([]byte{0xee}, 8)) {
		t.Fatal("failed OpenOneShot mutated capped dst backing array")
	}

	openedFrame, err := c.OpenOneShot(sealedFrame[:hdrLen], validNonce, sealedFrame[hdrLen:], aad)
	if err != nil || !bytes.Equal(openedFrame[:hdrLen], hdr) || !bytes.Equal(openedFrame[hdrLen:], maxBuf[:bodyLen]) {
		t.Fatalf("in-place OpenOneShot failed: %v", err)
	}

	overlapBuf := make([]byte, 96)
	expectPanic := func(name string, fn func()) {
		t.Helper()
		var p any
		func() {
			defer func() { p = recover() }()
			fn()
		}()
		if p == nil {
			t.Fatalf("%s did not panic", name)
		}
	}
	expectPanic("SealOneShot inexact overlap +1", func() {
		_ = c.SealOneShot(overlapBuf[:0], validNonce, overlapBuf[1:33], nil)
	})
	expectPanic("SealOneShot inexact overlap -1", func() {
		_ = c.SealOneShot(overlapBuf[1:1], validNonce, overlapBuf[0:32], nil)
	})
	expectPanic("SealOneShot AAD overlap", func() {
		_ = c.SealOneShot(overlapBuf[:0], validNonce, overlapBuf[:16], overlapBuf[8:24])
	})
	sampleCT := c.SealOneShot(nil, validNonce, make([]byte, 32), nil)
	copy(overlapBuf[1:], sampleCT)
	expectPanic("OpenOneShot inexact overlap valid tag", func() {
		_, _ = c.OpenOneShot(overlapBuf[:0], validNonce, overlapBuf[1:1+len(sampleCT)], nil)
	})
	overlapBuf[1+len(sampleCT)-1] ^= 0xff
	expectPanic("OpenOneShot inexact overlap tampered tag", func() {
		_, _ = c.OpenOneShot(overlapBuf[:0], validNonce, overlapBuf[1:1+len(sampleCT)], nil)
	})
	expectPanic("OpenOneShot AAD overlap", func() {
		_, _ = c.OpenOneShot(overlapBuf[:0], validNonce, sampleCT, overlapBuf[8:24])
	})

	// dst-overlapping-nonce parity:
	// (a) out and plain/ct in separate buffers while out overwrites nonce[0:24] across all sizes,
	// (b) contiguous prefix-nonce wire frame nonce[24] || ct || tag[16] opened into frame[:0] for pLen <= 24.
	for _, pLen := range []int{0, 16, 24, 129, 513} {
		plain := bytes.Clone(maxBuf[:pLen])
		wantCT := refXAES256GCMSeal(t, key, validNonce, plain, aad)

		sealBuf := make([]byte, NonceSize, NonceSize+pLen+TagSize)
		copy(sealBuf, validNonce)
		gotOS := c.SealOneShot(sealBuf[:0], sealBuf[:NonceSize], plain, aad)
		if !bytes.Equal(gotOS, wantCT) {
			t.Fatalf("pLen=%d SealOneShot dst-overlapping-nonce corrupted output", pLen)
		}

		copy(sealBuf[:NonceSize], validNonce)
		gotSWN := c.SealWithNonce(sealBuf[:0], sealBuf[:NonceSize], plain, aad)
		if !bytes.Equal(gotSWN, wantCT) {
			t.Fatalf("pLen=%d SealWithNonce dst-overlapping-nonce corrupted output", pLen)
		}

		openBuf := make([]byte, NonceSize, NonceSize+pLen)
		copy(openBuf, validNonce)
		openedOS, err := c.OpenOneShot(openBuf[:0], openBuf[:NonceSize], wantCT, aad)
		if err != nil || !bytes.Equal(openedOS, plain) {
			t.Fatalf("pLen=%d OpenOneShot dst-overlapping-nonce failed: %v", pLen, err)
		}
		copy(openBuf[:NonceSize], validNonce)
		openedCached, err := c.Open(openBuf[:0], openBuf[:NonceSize], wantCT, aad)
		if err != nil || !bytes.Equal(openedCached, plain) {
			t.Fatalf("pLen=%d Open dst-overlapping-nonce failed: %v", pLen, err)
		}

		if pLen <= NonceSize {
			prefixFrame := append(bytes.Clone(validNonce), wantCT...)
			if dec, err := c.OpenOneShot(prefixFrame[:0], prefixFrame[:NonceSize], prefixFrame[NonceSize:], aad); err != nil || !bytes.Equal(dec, plain) {
				t.Fatalf("pLen=%d OpenOneShot prefix-nonce frame failed: %v", pLen, err)
			}
			prefixFrame2 := append(bytes.Clone(validNonce), wantCT...)
			if dec, err := c.Open(prefixFrame2[:0], prefixFrame2[:NonceSize], prefixFrame2[NonceSize:], aad); err != nil || !bytes.Equal(dec, plain) {
				t.Fatalf("pLen=%d Open prefix-nonce frame failed: %v", pLen, err)
			}
		}
	}
}

func TestZeroFailClosedIdempotenceAndConcurrentRace(t *testing.T) {
	key := bytes.Repeat([]byte{0x4e}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}

	nonce := make([]byte, NonceSize)
	plain := []byte("payload-before-zero")
	aad := []byte("aad")
	ct := c.SealWithNonce(nil, nonce, plain, aad)
	sealed, err := c.SealAppendNonce(nil, plain, aad, nil)
	if err != nil {
		t.Fatal(err)
	}
	// Populate multiple openCache slots before Zero.
	for i := 0; i < 32; i++ {
		var n [NonceSize]byte
		binary.LittleEndian.PutUint64(n[0:8], uint64(i+100))
		_ = c.SealWithNonce(nil, n[:], plain, aad)
	}
	staleAEAD := c.newGCM([12]byte{0x77})

	c.Zero()
	c.Zero() // idempotent

	// Direct post-Zero guards on cacheGCM and rotateSealEpoch must never repopulate state.
	c.cacheGCM([12]byte{0x77}, staleAEAD)
	if rerr := c.rotateSealEpoch(nil); !errors.Is(rerr, ErrZeroed) {
		t.Fatalf("rotateSealEpoch after Zero = %v, want ErrZeroed", rerr)
	}

	assertZeroedState := func(target *Cipher, checkRefs bool) {
		t.Helper()
		if checkRefs {
			if target.backend.Load() != nil {
				t.Fatal("backend not cleared after Zero")
			}
			if target.sealCur.Load() != nil {
				t.Fatal("sealCur not cleared after Zero")
			}
			for i := range target.openCache {
				if target.openCache[i].Load() != nil {
					t.Fatalf("openCache[%d] not nil after Zero", i)
				}
			}
		}
		var ns [NonceSize]byte
		if _, zerr := target.NextNonce(&ns); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("NextNonce after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.SealAppendNonce(nil, plain, aad, nil); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("SealAppendNonce(nil scratch) after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.SealAppendNonce(nil, plain, aad, &ns); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("SealAppendNonce(with scratch) after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.Open(nil, nonce, ct, aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("Open after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.Open(nil, []byte("short"), ct, aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("Open(short nonce) after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.OpenOneShot(nil, nonce, ct, aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("OpenOneShot after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.OpenOneShot(nil, []byte("short"), ct, aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("OpenOneShot(short nonce) after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.OpenSuffixNonce(nil, sealed, aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("OpenSuffixNonce after Zero = %v, want ErrZeroed", zerr)
		}
		if _, zerr := target.OpenSuffixNonce(nil, []byte("short"), aad); !errors.Is(zerr, ErrZeroed) {
			t.Fatalf("OpenSuffixNonce(short) after Zero = %v, want ErrZeroed", zerr)
		}
		for _, fn := range []struct {
			name string
			call func()
		}{
			{"SealWithNonce", func() { _ = target.SealWithNonce(nil, nonce, plain, aad) }},
			{"SealWithNonce(short)", func() { _ = target.SealWithNonce(nil, []byte("x"), plain, aad) }},
			{"SealOneShot", func() { _ = target.SealOneShot(nil, nonce, plain, aad) }},
			{"SealOneShot(short)", func() { _ = target.SealOneShot(nil, []byte("x"), plain, aad) }},
		} {
			var p any
			func() {
				defer func() { p = recover() }()
				fn.call()
			}()
			if p != ErrZeroed.Error() {
				t.Fatalf("%s panic = %v, want %q", fn.name, p, ErrZeroed.Error())
			}
		}
	}

	assertZeroedState(c, true)
	var uninit Cipher
	assertZeroedState(&uninit, true)

	// Concurrent -race hammer: race Zero() against cache-hitting Open, cache-missing
	// Open across 512 prefixes, OpenOneShot, SealWithNonce, SealOneShot, SealAppendNonce,
	// OpenSuffixNonce, and NextNonce across a 2^32 epoch rollover boundary.
	for round := 0; round < 8; round++ {
		cr, cerr := New(key)
		if cerr != nil {
			t.Fatal(cerr)
		}
		// Position sealCur right before 2^32 so NextNonce workers simultaneously trigger rotateSealEpoch.
		cr.sealCur.Load().seq.Store((1 << 32) - 4)

		const streams = 128
		nonces := make([][NonceSize]byte, streams)
		cts := make([][]byte, streams)
		for i := 0; i < streams; i++ {
			binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(round*1000+i+1))
			binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i*13+1))
			cts[i] = cr.SealOneShot(nil, nonces[i][:], plain, aad)
		}

		start := make(chan struct{})
		var wg sync.WaitGroup
		errCh := make(chan error, 32)

		// Readers: cache-miss Open + OpenOneShot + OpenSuffixNonce.
		for w := 0; w < 6; w++ {
			wg.Add(1)
			go func(wid int) {
				defer wg.Done()
				<-start
				var dst [64]byte
				for i := 0; i < 64; i++ {
					idx := (wid*19 + i) % streams
					out, oerr := cr.Open(dst[:0], nonces[idx][:], cts[idx], aad)
					if oerr != nil && !errors.Is(oerr, ErrZeroed) {
						errCh <- oerr
						return
					}
					if oerr == nil && !bytes.Equal(out, plain) {
						errCh <- errors.New("concurrent Open corrupted plaintext")
						return
					}
					outOS, oerr := cr.OpenOneShot(dst[:0], nonces[idx][:], cts[idx], aad)
					if oerr != nil && !errors.Is(oerr, ErrZeroed) {
						errCh <- oerr
						return
					}
					if oerr == nil && !bytes.Equal(outOS, plain) {
						errCh <- errors.New("concurrent OpenOneShot corrupted plaintext")
						return
					}
					outSuf, oerr := cr.OpenSuffixNonce(dst[:0], sealed, aad)
					if oerr != nil && !errors.Is(oerr, ErrZeroed) {
						errCh <- oerr
						return
					}
					if oerr == nil && !bytes.Equal(outSuf, plain) {
						errCh <- errors.New("concurrent OpenSuffixNonce corrupted plaintext")
						return
					}
				}
			}(w)
		}

		// Writers: NextNonce (+ direct aead.Seal), SealAppendNonce, SealWithNonce, SealOneShot.
		for w := 0; w < 6; w++ {
			wg.Add(1)
			go func(wid int) {
				defer wg.Done()
				<-start
				var ns [NonceSize]byte
				var dst [128]byte
				for i := 0; i < 64; i++ {
					aead, nerr := cr.NextNonce(&ns)
					if nerr != nil && !errors.Is(nerr, ErrZeroed) {
						errCh <- nerr
						return
					}
					if nerr == nil {
						got := aead.Seal(dst[:0], ns[12:24], plain, aad)
						if !bytes.Equal(got, refXAES256GCMSeal(t, key, ns[:], plain, aad)) {
							errCh <- errors.New("concurrent NextNonce+Seal mismatch")
							return
						}
					}
					if _, serr := cr.SealAppendNonce(dst[:0], plain, aad, &ns); serr != nil && !errors.Is(serr, ErrZeroed) {
						errCh <- serr
						return
					}
					idx := (wid*13 + i) % streams
					func() {
						defer func() {
							if p := recover(); p != nil && p != ErrZeroed.Error() {
								errCh <- errors.New("unexpected panic in SealWithNonce")
							}
						}()
						_ = cr.SealWithNonce(dst[:0], nonces[idx][:], plain, aad)
					}()
					func() {
						defer func() {
							if p := recover(); p != nil && p != ErrZeroed.Error() {
								errCh <- errors.New("unexpected panic in SealOneShot")
							}
						}()
						_ = cr.SealOneShot(dst[:0], nonces[idx][:], plain, aad)
					}()
				}
			}(w)
		}

		// Concurrent Zero callers firing mid-flight and immediately verifying
		// zero retained references while reader/writer goroutines are still active.
		for z := 0; z < 3; z++ {
			wg.Add(1)
			go func(zid int) {
				defer wg.Done()
				<-start
				for spin := 0; spin < zid*16; spin++ {
					_ = cr.backend.Load()
				}
				cr.Zero()
				if cr.backend.Load() != nil {
					errCh <- errors.New("backend non-nil immediately after Zero")
					return
				}
				if cr.sealCur.Load() != nil {
					errCh <- errors.New("sealCur non-nil immediately after Zero")
					return
				}
				for s := range cr.openCache {
					if cr.openCache[s].Load() != nil {
						errCh <- errors.New("openCache slot non-nil immediately after Zero")
						return
					}
				}
			}(z)
		}

		close(start)
		wg.Wait()
		close(errCh)
		for gerr := range errCh {
			t.Fatal(gerr)
		}

		// Once all in-flight callers and Zero() have completed, zero references may remain.
		assertZeroedState(cr, true)
	}
}

func FuzzXAESDifferentialAndUntrustedOpen(f *testing.F) {
	f.Add(bytes.Repeat([]byte{0x01}, KeySize), []byte("ABCDEFGHIJKLMNOPQRSTUVWX"), []byte("XAES-256-GCM"), []byte{}, []byte{})
	f.Add(bytes.Repeat([]byte{0x03}, KeySize), []byte("ABCDEFGHIJKLMNOPQRSTUVWX"), []byte("XAES-256-GCM"), []byte("c2sp.org/XAES-256-GCM"), []byte{1, 2, 3})

	f.Fuzz(func(t *testing.T, rawKey, rawNonce, plain, aad, untrusted []byte) {
		var key [KeySize]byte
		copy(key[:], rawKey)
		var nonce [NonceSize]byte
		copy(nonce[:], rawNonce)

		c, err := New(key[:])
		if err != nil {
			t.Fatal(err)
		}

		wantCT := refXAES256GCMSeal(t, key[:], nonce[:], plain, aad)
		gotCT := c.SealWithNonce(nil, nonce[:], plain, aad)
		if !bytes.Equal(gotCT, wantCT) {
			t.Fatalf("SealWithNonce != reference oracle:\ngot:  %x\nwant: %x", gotCT, wantCT)
		}

		gotPlain, err := c.Open(nil, nonce[:], gotCT, aad)
		if err != nil || !bytes.Equal(gotPlain, plain) {
			t.Fatalf("Open round-trip failed: (%x, %v), want %x", gotPlain, err, plain)
		}

		gotOneShotCT := c.SealOneShot(nil, nonce[:], plain, aad)
		if !bytes.Equal(gotOneShotCT, wantCT) {
			t.Fatalf("SealOneShot != reference oracle:\ngot:  %x\nwant: %x", gotOneShotCT, wantCT)
		}
		gotOneShotPlain, err := c.OpenOneShot(nil, nonce[:], gotOneShotCT, aad)
		if err != nil || !bytes.Equal(gotOneShotPlain, plain) {
			t.Fatalf("OpenOneShot round-trip failed: (%x, %v), want %x", gotOneShotPlain, err, plain)
		}

		tamperedCT := bytes.Clone(gotCT)
		tamperedCT[len(tamperedCT)-1] ^= 0x01
		if _, err := c.Open(nil, nonce[:], tamperedCT, aad); !errors.Is(err, ErrOpen) {
			t.Fatalf("tampered tag accepted: %v", err)
		}
		if _, err := c.OpenOneShot(nil, nonce[:], tamperedCT, aad); !errors.Is(err, ErrOpen) {
			t.Fatalf("OpenOneShot tampered tag accepted: %v", err)
		}
		tamperedNonce := nonce
		tamperedNonce[0] ^= 0x80
		if _, err := c.Open(nil, tamperedNonce[:], gotCT, aad); !errors.Is(err, ErrOpen) {
			t.Fatalf("tampered N1 accepted: %v", err)
		}
		tamperedNonce = nonce
		tamperedNonce[23] ^= 0x01
		if _, err := c.Open(nil, tamperedNonce[:], gotCT, aad); !errors.Is(err, ErrOpen) {
			t.Fatalf("tampered N2 accepted: %v", err)
		}
		if _, err := c.Open(nil, nonce[:], gotCT, append(bytes.Clone(aad), 0x00)); !errors.Is(err, ErrOpen) {
			t.Fatalf("extended AAD accepted: %v", err)
		}

		var ns [NonceSize]byte
		appended, err := c.SealAppendNonce(nil, plain, aad, &ns)
		if err != nil {
			t.Fatal(err)
		}
		gotApp, err := c.OpenSuffixNonce(nil, appended, aad)
		if err != nil || !bytes.Equal(gotApp, plain) {
			t.Fatalf("OpenSuffixNonce round-trip failed: (%x, %v)", gotApp, err)
		}

		_, _ = c.Open(nil, nonce[:], untrusted, aad)
		_, _ = c.OpenOneShot(nil, nonce[:], untrusted, aad)
		_, _ = c.OpenSuffixNonce(nil, untrusted, aad)

		aeadCached := c.AEAD()
		if got := aeadCached.Seal(nil, nonce[:], plain, aad); !bytes.Equal(got, wantCT) {
			t.Fatalf("AEAD().Seal != reference oracle")
		}
		if got, err := aeadCached.Open(nil, nonce[:], gotCT, aad); err != nil || !bytes.Equal(got, plain) {
			t.Fatalf("AEAD().Open round-trip failed: (%x, %v)", got, err)
		}
		_, _ = aeadCached.Open(nil, nonce[:], untrusted, aad)

		aeadOneShot := c.OneShotAEAD()
		if got := aeadOneShot.Seal(nil, nonce[:], plain, aad); !bytes.Equal(got, wantCT) {
			t.Fatalf("OneShotAEAD().Seal != reference oracle")
		}
		if got, err := aeadOneShot.Open(nil, nonce[:], gotCT, aad); err != nil || !bytes.Equal(got, plain) {
			t.Fatalf("OneShotAEAD().Open round-trip failed: (%x, %v)", got, err)
		}
		_, _ = aeadOneShot.Open(nil, nonce[:], untrusted, aad)
	})
}

func TestSentinelErrors(t *testing.T) {
	sentinels := []struct {
		err  Error
		want string
	}{
		{ErrInvalidKeySize, "xaes: invalid key size"},
		{ErrInvalidNonceSize, "xaes: invalid nonce size"},
		{ErrOpen, "xaes: message authentication failed"},
		{ErrZeroed, "xaes: cipher has been zeroed"},
	}
	for i, tc := range sentinels {
		var err error = tc.err
		if got := err.Error(); got != tc.want {
			t.Fatalf("Error() = %q, want %q", got, tc.want)
		}
		wrapped := fmt.Errorf("context: %w", tc.err)
		if !errors.Is(wrapped, tc.err) {
			t.Fatalf("errors.Is(wrapped, %v) = false", tc.err)
		}
		if errors.Is(errors.New(tc.want), tc.err) {
			t.Fatalf("errors.New(%q) unexpectedly matched sentinel %v", tc.want, tc.err)
		}
		for j, other := range sentinels {
			if i != j && errors.Is(tc.err, other.err) {
				t.Fatalf("distinct sentinels %v and %v matched", tc.err, other.err)
			}
		}
	}
}

func TestSealAppendNonceSuffixOverlapPanics(t *testing.T) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Zero()

	expectOverlapPanic := func(t *testing.T, name string, fn func()) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("%s: expected overlap panic, got none", name)
			}
		}()
		fn()
	}

	t.Run("aad-in-nonce-trailer", func(t *testing.T) {
		buf := make([]byte, 100)
		for i := range buf {
			buf[i] = byte(i + 1)
		}
		// plainLen=16 -> ct||tag occupies [0:32], trailing nonce occupies [32:56].
		aad := buf[32:56]
		origAAD := bytes.Clone(aad)
		plain := bytes.Repeat([]byte{0xaa}, 16)
		var ns [NonceSize]byte
		expectOverlapPanic(t, "aad-in-nonce-trailer", func() {
			_, _ = c.SealAppendNonce(buf[:0], plain, aad, &ns)
		})
		if !bytes.Equal(aad, origAAD) {
			t.Fatalf("aad was clobbered before overlap panic")
		}
	})

	t.Run("plaintext-in-nonce-trailer", func(t *testing.T) {
		buf := make([]byte, 100)
		for i := range buf {
			buf[i] = byte(i + 1)
		}
		// plainLen=16 -> ct||tag occupies [0:32], trailing nonce occupies [32:56].
		plain := buf[32:48]
		origPlain := bytes.Clone(plain)
		var ns [NonceSize]byte
		expectOverlapPanic(t, "plaintext-in-nonce-trailer", func() {
			_, _ = c.SealAppendNonce(buf[:0], plain, []byte("aad"), &ns)
		})
		if !bytes.Equal(plain, origPlain) {
			t.Fatalf("plaintext was clobbered before overlap panic")
		}
	})

	t.Run("prefixed-in-place-allowed", func(t *testing.T) {
		const hdr = 12
		buf := make([]byte, hdr+16+Overhead)
		copy(buf[:hdr], "header-12345")
		copy(buf[hdr:hdr+16], "0123456789abcdef")
		aad := buf[:hdr]
		var ns [NonceSize]byte
		out, err := c.SealAppendNonce(buf[:hdr], buf[hdr:hdr+16], aad, &ns)
		if err != nil {
			t.Fatal(err)
		}
		got, err := c.OpenSuffixNonce(nil, out[hdr:], aad)
		if err != nil {
			t.Fatal(err)
		}
		if string(got) != "0123456789abcdef" {
			t.Fatalf("got %q, want 0123456789abcdef", got)
		}
	})
}

func TestAEADAdapters(t *testing.T) {
	mustPanicMsg := func(t *testing.T, label, wantSubstr string, fn func()) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("%s: expected panic containing %q, got none", label, wantSubstr)
			}
			if wantSubstr != "" {
				s := fmt.Sprint(r)
				if !bytes.Contains([]byte(s), []byte(wantSubstr)) {
					t.Fatalf("%s: panic = %q, want substring %q", label, s, wantSubstr)
				}
			}
		}()
		fn()
	}

	var nilCipher *Cipher
	mustPanicMsg(t, "nil.AEAD", "xaes: nil Cipher", func() { _ = nilCipher.AEAD() })
	mustPanicMsg(t, "nil.OneShotAEAD", "xaes: nil Cipher", func() { _ = nilCipher.OneShotAEAD() })

	key := bytes.Repeat([]byte{0x5a}, KeySize)
	c, err := New(key)
	if err != nil {
		t.Fatal(err)
	}
	defer c.Zero()

	adapters := []struct {
		name  string
		build func(*Cipher) cipher.AEAD
		cache bool
	}{
		{"AEAD", (*Cipher).AEAD, true},
		{"OneShotAEAD", (*Cipher).OneShotAEAD, false},
	}

	for _, ad := range adapters {
		t.Run(ad.name, func(t *testing.T) {
			aead := ad.build(c)
			if got := aead.NonceSize(); got != NonceSize {
				t.Fatalf("NonceSize() = %d, want %d", got, NonceSize)
			}
			if got := aead.Overhead(); got != TagSize {
				t.Fatalf("Overhead() = %d, want %d (TagSize)", got, TagSize)
			}

			// Allocation audit: building the adapter and warm in-place Seal/Open do 0 heap allocations.
			var sink cipher.AEAD
			if allocs := testing.AllocsPerRun(100, func() {
				sink = ad.build(c)
			}); allocs != 0 {
				t.Fatalf("%s construction allocated %.2f objects/op, want 0", ad.name, allocs)
			}
			_ = sink

			var warmNonce [NonceSize]byte
			copy(warmNonce[:], "WarmPrefix12345678901234")
			warmAAD := []byte("warm-aad")
			warmPlain := make([]byte, 64)
			for i := range warmPlain {
				warmPlain[i] = byte(i)
			}
			warmBuf := make([]byte, 64+TagSize)
			copy(warmBuf[:64], warmPlain)
			sealedInPlace := aead.Seal(warmBuf[:0], warmNonce[:], warmBuf[:64], warmAAD)
			decInPlace, oerr := aead.Open(warmBuf[:0], warmNonce[:], sealedInPlace, warmAAD)
			if oerr != nil || !bytes.Equal(decInPlace, warmPlain) {
				t.Fatalf("in-place %s Seal+Open = (%x, %v), want %x", ad.name, decInPlace, oerr, warmPlain)
			}
			// Prefixed in-place Seal + Open (dst = buf[:hdr] with payload at buf[hdr:]).
			const hdrLen = 9
			prefBuf := make([]byte, hdrLen+64+TagSize)
			copy(prefBuf[:hdrLen], "hdr-00001")
			copy(prefBuf[hdrLen:hdrLen+64], warmPlain)
			prefSealed := aead.Seal(prefBuf[:hdrLen], warmNonce[:], prefBuf[hdrLen:hdrLen+64], prefBuf[:hdrLen])
			prefDec, perr := aead.Open(prefBuf[:hdrLen], warmNonce[:], prefSealed[hdrLen:], prefBuf[:hdrLen])
			if perr != nil || !bytes.Equal(prefDec[:hdrLen], []byte("hdr-00001")) || !bytes.Equal(prefDec[hdrLen:], warmPlain) {
				t.Fatalf("prefixed in-place %s Seal+Open failed: %v", ad.name, perr)
			}

			if ad.cache {
				if allocs := testing.AllocsPerRun(100, func() {
					copy(warmBuf[:64], warmPlain)
					out := aead.Seal(warmBuf[:0], warmNonce[:], warmBuf[:64], warmAAD)
					if _, oerr := aead.Open(warmBuf[:0], warmNonce[:], out, warmAAD); oerr != nil {
						t.Fatal(oerr)
					}
				}); allocs != 0 {
					t.Fatalf("warm in-place %s Seal+Open allocated %.2f objects/op, want 0", ad.name, allocs)
				}
			}

			// Roundtrip, reference oracle, non-empty dst prefix, immutability, and tampering matrix.
			sizes := []int{0, 1, 15, 16, 17, 127, 128, 129, 156, 4096, 8193}
			aadSizes := []int{0, 1, 16, 156}
			prefixes := [][]byte{nil, []byte("p"), bytes.Repeat([]byte{0xee}, 512)}

			for si, ptLen := range sizes {
				adLen := aadSizes[si%len(aadSizes)]
				var nonce [NonceSize]byte
				for j := range nonce {
					nonce[j] = byte(si*17 + j + 1)
				}
				plain := make([]byte, ptLen)
				for j := range plain {
					plain[j] = byte(j*31 + 7)
				}
				aad := make([]byte, adLen)
				for j := range aad {
					aad[j] = byte(j*13 + 3)
				}
				plainOrig := bytes.Clone(plain)
				aadOrig := bytes.Clone(aad)
				nonceOrig := nonce

				wantCT := refXAES256GCMSeal(t, key, nonce[:], plain, aad)

				for _, pfx := range prefixes {
					dst := bytes.Clone(pfx)
					out := aead.Seal(dst, nonce[:], plain, aad)
					if len(out)-len(pfx) != ptLen+aead.Overhead() {
						t.Fatalf("pt=%d: appended len = %d, want %d", ptLen, len(out)-len(pfx), ptLen+aead.Overhead())
					}
					if !bytes.Equal(out[:len(pfx)], pfx) {
						t.Fatalf("pt=%d: Seal altered dst prefix", ptLen)
					}
					ct := out[len(pfx):]
					if !bytes.Equal(ct, wantCT) {
						t.Fatalf("pt=%d: Seal mismatch against C2SP reference oracle", ptLen)
					}
					if !bytes.Equal(plain, plainOrig) || !bytes.Equal(aad, aadOrig) || nonce != nonceOrig {
						t.Fatalf("pt=%d: Seal mutated inputs", ptLen)
					}

					ctOrig := bytes.Clone(ct)
					openDst := bytes.Clone(pfx)
					decOut, oerr := aead.Open(openDst, nonce[:], ct, aad)
					if oerr != nil {
						t.Fatalf("pt=%d: Open failed: %v", ptLen, oerr)
					}
					if !bytes.Equal(decOut[:len(pfx)], pfx) {
						t.Fatalf("pt=%d: Open altered dst prefix", ptLen)
					}
					if !bytes.Equal(decOut[len(pfx):], plain) {
						t.Fatalf("pt=%d: Open plaintext mismatch", ptLen)
					}
					if !bytes.Equal(ct, ctOrig) {
						t.Fatalf("pt=%d: Open mutated ciphertext", ptLen)
					}
				}

				// Cross-open with the sibling adapter and direct Cipher methods.
				sibling := adapters[1]
				if !ad.cache {
					sibling = adapters[0]
				}
				if dec, oerr := sibling.build(c).Open(nil, nonce[:], wantCT, aad); oerr != nil || !bytes.Equal(dec, plain) {
					t.Fatalf("pt=%d: sibling Open failed: %v", ptLen, oerr)
				}

				// Wrong nonce byte, wrong AAD, and tampered ciphertext/tag must fail with ErrOpen.
				badNonce := nonce
				badNonce[0] ^= 0x01
				if _, oerr := aead.Open(nil, badNonce[:], wantCT, aad); !errors.Is(oerr, ErrOpen) {
					t.Fatalf("pt=%d: tampered N1 = %v, want ErrOpen", ptLen, oerr)
				}
				badNonce = nonce
				badNonce[NonceSize-1] ^= 0x01
				if _, oerr := aead.Open(nil, badNonce[:], wantCT, aad); !errors.Is(oerr, ErrOpen) {
					t.Fatalf("pt=%d: tampered N2 = %v, want ErrOpen", ptLen, oerr)
				}
				if _, oerr := aead.Open(nil, nonce[:], wantCT, append(bytes.Clone(aad), 0xff)); !errors.Is(oerr, ErrOpen) {
					t.Fatalf("pt=%d: tampered AAD = %v, want ErrOpen", ptLen, oerr)
				}
				badCT := bytes.Clone(wantCT)
				badCT[0] ^= 0x01
				if _, oerr := aead.Open(nil, nonce[:], badCT, aad); !errors.Is(oerr, ErrOpen) {
					t.Fatalf("pt=%d: tampered body/tag = %v, want ErrOpen", ptLen, oerr)
				}

				// Inexact buffer overlap panics on both Seal and Open when ptLen > 1.
				if ptLen > 1 {
					buf := make([]byte, ptLen+ptLen+aead.Overhead()+32)
					copy(buf[:ptLen], plain)
					mustPanicMsg(t, "Seal-inexact-overlap", "overlap", func() {
						_ = aead.Seal(buf[1:1], nonce[:], buf[:ptLen], aad)
					})
					mustPanicMsg(t, "Seal-aad-overlap", "overlap", func() {
						_ = aead.Seal(buf[:0], nonce[:], plain, buf[ptLen/2:ptLen])
					})

					copy(buf[:len(wantCT)], wantCT)
					mustPanicMsg(t, "Open-inexact-overlap", "overlap", func() {
						_, _ = aead.Open(buf[1:1], nonce[:], buf[:len(wantCT)], aad)
					})
					mustPanicMsg(t, "Open-aad-overlap", "overlap", func() {
						_, _ = aead.Open(buf[:0], nonce[:], wantCT, buf[0:1])
					})
				}
			}

			// Invalid nonce lengths: Seal panics, Open returns ErrInvalidNonceSize.
			for _, badLen := range []int{0, 1, 12, 23, 25, 48} {
				badN := make([]byte, badLen)
				mustPanicMsg(t, fmt.Sprintf("Seal-nonce-%d", badLen), "incorrect nonce length", func() {
					_ = aead.Seal(nil, badN, []byte("msg"), nil)
				})
				if _, oerr := aead.Open(nil, badN, make([]byte, TagSize), nil); !errors.Is(oerr, ErrInvalidNonceSize) {
					t.Fatalf("Open(nonce len %d) = %v, want ErrInvalidNonceSize", badLen, oerr)
				}
			}

			// Truncated ciphertexts (< TagSize) return ErrOpen.
			validN := make([]byte, NonceSize)
			for trunc := 0; trunc < TagSize; trunc++ {
				if _, oerr := aead.Open(nil, validN, make([]byte, trunc), nil); !errors.Is(oerr, ErrOpen) {
					t.Fatalf("Open(trunc %d) = %v, want ErrOpen", trunc, oerr)
				}
			}
		})
	}

	// Subkey cache isolation: OneShotAEAD must never populate or evict c.openCache,
	// whereas AEAD must populate c.openCache.
	t.Run("cache-isolation", func(t *testing.T) {
		cIso, err := New(key)
		if err != nil {
			t.Fatal(err)
		}
		defer cIso.Zero()

		snapshotCache := func() [openCacheSlots]*cachedGCM {
			var snap [openCacheSlots]*cachedGCM
			for i := range cIso.openCache {
				snap[i] = cIso.openCache[i].Load()
			}
			return snap
		}
		countCached := func() int {
			n := 0
			for i := range cIso.openCache {
				if cIso.openCache[i].Load() != nil {
					n++
				}
			}
			return n
		}
		// New() caches the initial sealEpoch prefix (1 slot). Seed one extra
		// cached prefix too, then verify 512 OneShotAEAD calls neither populate
		// new slots nor evict existing cached pointers.
		cached := cIso.AEAD()
		var nSeal [NonceSize]byte
		copy(nSeal[0:12], "UniqueSeal12")
		initial := countCached()
		_ = cached.Seal(nil, nSeal[:], []byte("seal-populates-cache"), nil)
		if got := countCached(); got != initial+1 {
			t.Fatalf("AEAD.Seal did not populate openCache: got %d slots, want %d", got, initial+1)
		}

		oneShot := cIso.OneShotAEAD()
		var nOpen [NonceSize]byte
		copy(nOpen[0:12], "UniqueOpen12")
		ctForOpen := oneShot.Seal(nil, nOpen[:], []byte("open-populates-cache"), nil)
		if got := countCached(); got != initial+1 {
			t.Fatalf("OneShotAEAD.Seal populated openCache: got %d slots, want %d", got, initial+1)
		}
		if _, err := cached.Open(nil, nOpen[:], ctForOpen, nil); err != nil {
			t.Fatal(err)
		}
		if got := countCached(); got != initial+2 {
			t.Fatalf("AEAD.Open did not populate openCache: got %d slots, want %d", got, initial+2)
		}

		beforeSnap := snapshotCache()
		for i := 0; i < 512; i++ {
			var n [NonceSize]byte
			binary.LittleEndian.PutUint64(n[0:8], uint64(i+1)*0x9e3779b97f4a7c15)
			ct := oneShot.Seal(nil, n[:], []byte("payload"), nil)
			if _, err := oneShot.Open(nil, n[:], ct, nil); err != nil {
				t.Fatal(err)
			}
		}
		if afterSnap := snapshotCache(); afterSnap != beforeSnap {
			t.Fatalf("OneShotAEAD mutated openCache slots")
		}
	})

	// Fail-closed post-Zero() and concurrent Zero() race safety on pre-obtained AEAD handles.
	t.Run("zero-lifecycle-and-race", func(t *testing.T) {
		cz, err := New(key)
		if err != nil {
			t.Fatal(err)
		}
		preCached := cz.AEAD()
		preOneShot := cz.OneShotAEAD()
		validN := bytes.Repeat([]byte{0x11}, NonceSize)
		ct := preCached.Seal(nil, validN, []byte("before-zero"), nil)

		cz.Zero()
		postCached := cz.AEAD()
		postOneShot := cz.OneShotAEAD()

		for label, a := range map[string]cipher.AEAD{
			"preCached":   preCached,
			"preOneShot":  preOneShot,
			"postCached":  postCached,
			"postOneShot": postOneShot,
		} {
			mustPanicMsg(t, label+".Seal", ErrZeroed.Error(), func() {
				_ = a.Seal(nil, validN, []byte("after-zero"), nil)
			})
			if _, zerr := a.Open(nil, validN, ct, nil); !errors.Is(zerr, ErrZeroed) {
				t.Fatalf("%s.Open after Zero = %v, want ErrZeroed", label, zerr)
			}
			if _, zerr := a.Open(nil, []byte("short"), ct, nil); !errors.Is(zerr, ErrZeroed) {
				t.Fatalf("%s.Open(short nonce) after Zero = %v, want ErrZeroed", label, zerr)
			}
		}

		// Concurrent race across AEAD, OneShotAEAD, and Zero.
		cr, err := New(key)
		if err != nil {
			t.Fatal(err)
		}
		a1 := cr.AEAD()
		a2 := cr.OneShotAEAD()
		start := make(chan struct{})
		var wg sync.WaitGroup
		for w := 0; w < 4; w++ {
			wg.Add(1)
			go func(id int) {
				defer wg.Done()
				<-start
				var n [NonceSize]byte
				n[0] = byte(id)
				for i := 0; i < 64; i++ {
					n[23] = byte(i)
					a := a1
					if i%2 == 1 {
						a = a2
					}
					func() {
						defer func() {
							if p := recover(); p != nil && p != ErrZeroed.Error() {
								t.Errorf("unexpected Seal panic: %v", p)
							}
						}()
						sealed := a.Seal(nil, n[:], []byte("race-msg"), []byte("aad"))
						dec, oerr := a.Open(nil, n[:], sealed, []byte("aad"))
						if oerr != nil {
							if !errors.Is(oerr, ErrZeroed) {
								t.Errorf("unexpected Open error: %v", oerr)
							}
							return
						}
						if !bytes.Equal(dec, []byte("race-msg")) {
							t.Errorf("unexpected Open plaintext: %q", dec)
						}
					}()
				}
			}(w)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			cr.Zero()
		}()
		close(start)
		wg.Wait()
	})
}
