//go:build goexperiment.simd && amd64

package xaes

import (
	"bytes"
	"crypto/aes"
	"crypto/cipher"
	"crypto/subtle"
	"encoding/binary"
	"simd"
	"simd/archsimd"
	"unsafe"
)

type simdTier uint8

const (
	tierScalar simdTier = iota
	tierAVX2
	tierAVX512
)

const (
	gcmNonceSize        = 12
	gcmMaxPlaintextSize = ((1 << 39) - 256) / 8
)

// Readonly shuffle masks and constants (.rodata) — never mutated after init.
var (
	// bswap16Mask / bswap32Mask / bswap64Mask reverse bytes within each 128-bit
	// lane to map between AES byte order and GHASH's bit-reflected domain.
	bswap16Mask = [16]int8{15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}
	bswap32Mask = [32]int8{
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
	}
	bswap64Mask = [64]int8{
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
		15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
	}

	// ctrSwap32Mask / ctrSwap64Mask reverse only the 32-bit counter word (bytes 12..15)
	// within each 128-bit lane while keeping nonce[0:12] in place.
	ctrSwap32Mask = [32]int8{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
	}
	ctrSwap64Mask = [64]int8{
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
		0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 15, 14, 13, 12,
	}

	// Key-expansion prefix-XOR byte shifts within 128-bit XMM lane.
	keyShl4Mask = [16]int8{-1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}
	keyShl8Mask = [16]int8{-1, -1, -1, -1, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 6, 7}

	// Counter lane increment constants.
	ctrInit01Y = [8]uint32{0, 0, 0, 0, 0, 0, 0, 1}
	ctrStep2Y  = [8]uint32{0, 0, 0, 2, 0, 0, 0, 2}

	gcmPolyArr    = [2]uint64{1, 0xc200000000000000}
	gcmPoly256Arr = [4]uint64{1, 0xc200000000000000, 1, 0xc200000000000000}
)

func selectSIMDTier(
	emulated, hasCLMUL bool,
	vecBits int,
	hasAVX512, hasAVX512VAES, hasAVX512VPCLMUL bool,
	hasAVX2, hasVAES bool,
) simdTier {
	if emulated || !hasCLMUL {
		return tierScalar
	}
	if vecBits >= 512 && hasAVX512 && hasAVX512VAES && hasAVX512VPCLMUL {
		return tierAVX512
	}
	if vecBits >= 256 && hasAVX2 && hasVAES {
		return tierAVX2
	}
	return tierScalar
}

func detectSIMDTier() simdTier {
	return selectSIMDTier(
		simd.Emulated(),
		simd.HasHardwareCarrylessMultiply(),
		simd.VectorBitSize(),
		archsimd.X86.AVX512(),
		archsimd.X86.AVX512VAES(),
		archsimd.X86.AVX512VPCLMULQDQ(),
		archsimd.X86.AVX2(),
		archsimd.X86.VAES(),
	)
}

type cipherBackend struct {
	tier     simdTier
	block    cipher.Block  // used when tier == tierScalar
	masterRK [15][4]uint32 // AES-256 round keys when tier != tierScalar
	k1       [16]byte
}

func (b *cipherBackend) initBackend(key *[KeySize]byte) {
	b.initBackendTier(key, detectSIMDTier())
}

func (b *cipherBackend) initBackendTier(key *[KeySize]byte, tier simdTier) {
	b.tier = tier
	if tier == tierScalar {
		block, _ := aes.NewCipher(key[:])
		b.block = block
		b.k1 = deriveK1FromBlock(block)
		return
	}
	expandKey256VAES(key, &b.masterRK)
	var zero, l [16]byte
	encryptBlock128(&b.masterRK, &zero, &l)
	archsimd.ClearAVXUpperBits()
	b.k1 = doubleBlockGF128(l)
}

func (b *cipherBackend) deriveSubkey(n1 [12]byte) [KeySize]byte {
	if b.tier == tierScalar {
		return deriveSubkeyScalar(b.block, b.k1, n1)
	}
	var kx [KeySize]byte
	deriveSubkey256VAES(&b.masterRK, &b.k1, n1, &kx)
	return kx
}

func (b *cipherBackend) newGCM(n1 [12]byte) cipher.AEAD {
	switch b.tier {
	case tierAVX512:
		var kx [KeySize]byte
		deriveSubkey256VAES(&b.masterRK, &b.k1, n1, &kx)
		aead := newVAESGCM512(&kx)
		clear(kx[:])
		archsimd.ClearAVXUpperBits()
		return aead
	case tierAVX2:
		var kx [KeySize]byte
		deriveSubkey256VAES(&b.masterRK, &b.k1, n1, &kx)
		aead := newVAESGCM256(&kx)
		clear(kx[:])
		archsimd.ClearAVXUpperBits()
		return aead
	default:
		kx := deriveSubkeyScalar(b.block, b.k1, n1)
		return newStdlibGCM(&kx)
	}
}

// sealOneShotScalar and openOneShotScalar clone slice inputs before invoking
// cipher.AEAD interface methods so Go's parameter escape summary never marks
// dst, nonce, plaintext/ciphertext, or additionalData as heap-escaping on
// (*Cipher).SealOneShot / (*Cipher).OpenOneShot for tierAVX2 and tierAVX512.
func sealOneShotScalar(block cipher.Block, k1 [16]byte, out []byte, nonce *[NonceSize]byte, plaintext, additionalData []byte) {
	gcm := newStdlibOneShotGCM(block, k1, [12]byte(nonce[:12]))
	var n2 [gcmNonceSize]byte
	copy(n2[:], nonce[12:24])
	ct := gcm.Seal(nil, n2[:], bytes.Clone(plaintext), bytes.Clone(additionalData))
	copy(out, ct)
}

func openOneShotScalar(block cipher.Block, k1 [16]byte, out []byte, nonce *[NonceSize]byte, ciphertext, additionalData []byte) error {
	gcm := newStdlibOneShotGCM(block, k1, [12]byte(nonce[:12]))
	var n2 [gcmNonceSize]byte
	copy(n2[:], nonce[12:24])
	plain, err := gcm.Open(nil, n2[:], bytes.Clone(ciphertext), bytes.Clone(additionalData))
	if err != nil {
		return ErrOpen
	}
	copy(out, plain)
	clear(plain)
	return nil
}

func (b *cipherBackend) sealOneShot(dst []byte, nonce *[NonceSize]byte, plaintext, additionalData []byte) []byte {
	checkGCMPlaintextSize(len(plaintext))
	ret, out := sliceForAppend(dst, len(plaintext)+TagSize)
	if inexactOverlap(out, plaintext) {
		panic("xaes: invalid buffer overlap")
	}
	if anyOverlap(out, additionalData) {
		panic("xaes: invalid buffer overlap")
	}
	switch b.tier {
	case tierAVX512:
		sealOneShot512(&b.masterRK, &b.k1, out[:len(plaintext)], (*[TagSize]byte)(out[len(plaintext):]), nonce, plaintext, additionalData)
	case tierAVX2:
		sealOneShot256(&b.masterRK, &b.k1, out[:len(plaintext)], (*[TagSize]byte)(out[len(plaintext):]), nonce, plaintext, additionalData)
	default:
		sealOneShotScalar(b.block, b.k1, out, nonce, plaintext, additionalData)
	}
	return ret
}

func (b *cipherBackend) openOneShot(dst []byte, nonce *[NonceSize]byte, ciphertext, additionalData []byte) ([]byte, error) {
	if !validGCMCiphertextSize(len(ciphertext)) {
		return nil, ErrOpen
	}
	plainLen := len(ciphertext) - TagSize
	checkOpenOverlap(dst, ciphertext, additionalData, plainLen)
	ret, out := sliceForAppend(dst, plainLen)
	if b.tier == tierScalar {
		if err := openOneShotScalar(b.block, b.k1, out, nonce, ciphertext, additionalData); err != nil {
			clear(out)
			return nil, err
		}
		return ret, nil
	}
	ctBody := ciphertext[:plainLen]
	tag := ciphertext[plainLen:]
	var expectedTag [TagSize]byte
	if b.tier == tierAVX512 {
		openOneShot512(&b.masterRK, &b.k1, out, &expectedTag, nonce, ctBody, additionalData)
	} else {
		openOneShot256(&b.masterRK, &b.k1, out, &expectedTag, nonce, ctBody, additionalData)
	}
	if subtle.ConstantTimeCompare(expectedTag[:], tag) != 1 {
		clear(out)
		return nil, ErrOpen
	}
	return ret, nil
}

func anyOverlap(x, y []byte) bool {
	return len(x) > 0 && len(y) > 0 &&
		uintptr(unsafe.Pointer(unsafe.SliceData(x))) <= uintptr(unsafe.Pointer(unsafe.SliceData(y)))+uintptr(len(y)-1) &&
		uintptr(unsafe.Pointer(unsafe.SliceData(y))) <= uintptr(unsafe.Pointer(unsafe.SliceData(x)))+uintptr(len(x)-1)
}

func inexactOverlap(x, y []byte) bool {
	if len(x) == 0 || len(y) == 0 || unsafe.SliceData(x) == unsafe.SliceData(y) {
		return false
	}
	return anyOverlap(x, y)
}

func sliceForAppend(in []byte, n int) (head, tail []byte) {
	if total := len(in) + n; cap(in) >= total {
		head = in[:total]
	} else {
		head = make([]byte, total)
		copy(head, in)
	}
	tail = head[len(in):]
	return head, tail
}

func checkOpenOverlap(dst, ciphertext, additionalData []byte, plainLen int) {
	if total := len(dst) + plainLen; cap(dst) >= total {
		out := dst[:total][len(dst):]
		if inexactOverlap(out, ciphertext) || anyOverlap(out, additionalData) {
			panic("xaes: invalid buffer overlap")
		}
	}
}

func checkGCMPlaintextSize(plainLen int) {
	if uint64(plainLen) > gcmMaxPlaintextSize {
		panic("xaes: message too large for GCM")
	}
}

func validGCMCiphertextSize(ctLen int) bool {
	return ctLen >= TagSize && uint64(ctLen) <= gcmMaxPlaintextSize+TagSize
}

func makeCtrVec256(nonce *[gcmNonceSize]byte, ctr uint32) archsimd.Uint32x8 {
	nLo := binary.LittleEndian.Uint64(nonce[0:8])
	nHi := uint64(binary.LittleEndian.Uint32(nonce[8:12])) | (uint64(ctr) << 32)
	return archsimd.BroadcastUint64x4(nLo).
		InterleaveLoGrouped(archsimd.BroadcastUint64x4(nHi)).
		AsUint32x8().
		Add(archsimd.LoadUint32x8Array(&ctrInit01Y))
}

func loadPartialVec256(data []byte) archsimd.Uint8x32 {
	var lo, hi uint64
	n := len(data)
	if n >= 8 {
		lo = binary.LittleEndian.Uint64(data[:8])
		for i := 8; i < n; i++ {
			hi |= uint64(data[i]) << ((i - 8) * 8)
		}
	} else {
		for i := 0; i < n; i++ {
			lo |= uint64(data[i]) << (i * 8)
		}
	}
	zero := archsimd.BroadcastUint64x4(0)
	pair := archsimd.BroadcastUint64x4(lo).InterleaveLoGrouped(archsimd.BroadcastUint64x4(hi))
	return pair.ConcatPermute128Scalars(0, 2, zero).AsUint8x32()
}

func prefixXor128(v archsimd.Uint32x4, shl4, shl8 archsimd.Int8x16) archsimd.Uint32x4 {
	b := v.AsUint8x16()
	s4 := b.PermuteOrZero(shl4)
	b = b.Xor(s4)
	s8 := b.PermuteOrZero(shl8)
	b = b.Xor(s8)
	return b.AsUint32x4()
}

//go:noinline
func expandKey256VAES(key *[KeySize]byte, rk *[15][4]uint32) {
	shl4 := archsimd.LoadInt8x16Array(&keyShl4Mask)
	shl8 := archsimd.LoadInt8x16Array(&keyShl8Mask)

	k0 := archsimd.LoadUint8x16(key[0:16]).AsUint32x4()
	k2 := archsimd.LoadUint8x16(key[16:32]).AsUint32x4()
	k0.StoreArray(&rk[0])
	k2.StoreArray(&rk[1])

	rcons := [7]uint8{0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40}
	for i := 0; i < 7; i++ {
		t := k2.AESRoundKeyGenAssist(rcons[i]).PermuteScalars(3, 3, 3, 3)
		k0 = prefixXor128(k0, shl4, shl8).Xor(t)
		k0.StoreArray(&rk[2*i+2])
		if i < 6 {
			t2 := k0.AESRoundKeyGenAssist(0).PermuteScalars(2, 2, 2, 2)
			k2 = prefixXor128(k2, shl4, shl8).Xor(t2)
			k2.StoreArray(&rk[2*i+3])
		}
	}
}

//go:noinline
func encryptBlock128(rk *[15][4]uint32, src, dst *[16]byte) {
	blk := archsimd.LoadUint8x16Array(src).Xor(archsimd.LoadUint32x4Array(&rk[0]).AsUint8x16())
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[1]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[2]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[3]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[4]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[5]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[6]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[7]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[8]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[9]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[10]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[11]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[12]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x4Array(&rk[13]))
	blk = blk.AESEncryptLastRound(archsimd.LoadUint32x4Array(&rk[14]))
	blk.StoreArray(dst)
}

// deriveSubkey256VAES derives the 256-bit subkey KX = AES_K(M1) || AES_K(M2)
// by encrypting both 128-bit blocks in parallel inside one 256-bit YMM register,
// storing directly into *kx and clearing upper AVX bits before returning so
// scalar callers never execute legacy SSE moves with dirty YMM state.
//
//go:noinline
func deriveSubkey256VAES(masterRK *[15][4]uint32, k1 *[16]byte, n1 [12]byte, kx *[KeySize]byte) {
	w0 := uint64(0x00580100) | (uint64(binary.LittleEndian.Uint32(n1[0:4])) << 32)
	w1 := binary.LittleEndian.Uint64(n1[4:12])
	w2 := uint64(0x00580200) | (uint64(binary.LittleEndian.Uint32(n1[0:4])) << 32)
	loVec := archsimd.BroadcastUint64x4(w0).InterleaveLoGrouped(archsimd.BroadcastUint64x4(w1))
	hiVec := archsimd.BroadcastUint64x4(w2).InterleaveLoGrouped(archsimd.BroadcastUint64x4(w1))
	mVec := loVec.ConcatPermute128Scalars(0, 2, hiVec).AsUint8x32()

	k1Lo := binary.LittleEndian.Uint64(k1[0:8])
	k1Hi := binary.LittleEndian.Uint64(k1[8:16])
	k1Pair := archsimd.BroadcastUint64x4(k1Lo).InterleaveLoGrouped(archsimd.BroadcastUint64x4(k1Hi)).AsUint8x32()

	blk := mVec.Xor(k1Pair)
	for r := 0; r < 15; r++ {
		rkLo := uint64(masterRK[r][0]) | (uint64(masterRK[r][1]) << 32)
		rkHi := uint64(masterRK[r][2]) | (uint64(masterRK[r][3]) << 32)
		rky := archsimd.BroadcastUint64x4(rkLo).InterleaveLoGrouped(archsimd.BroadcastUint64x4(rkHi)).AsUint32x8()
		if r == 0 {
			blk = blk.Xor(rky.AsUint8x32())
		} else if r < 14 {
			blk = blk.AESEncryptOneRound(rky)
		} else {
			blk = blk.AESEncryptLastRound(rky)
		}
	}

	blk.StoreArray(kx)
	archsimd.ClearAVXUpperBits()
}

func computeH1Shifted(hRaw *[16]byte) [2]uint64 {
	lo := binary.BigEndian.Uint64(hRaw[8:16])
	hi := binary.BigEndian.Uint64(hRaw[0:8])
	mask := -(hi >> 63)
	hi = ((hi << 1) | (lo >> 63)) ^ (mask & 0xc200000000000000)
	lo = (lo << 1) ^ (mask & 1)
	return [2]uint64{lo, hi}
}

// ghashReduce256 folds the two 128-bit Karatsuba accumulators in lo256/mid256/hi256
// and reduces modulo x^128 + x^127 + x^126 + x^121 + 1 purely in 256-bit YMM
// registers (so Go's SSA allocator never touches 128-bit XMM spill slots or
// emits legacy non-VEX MOVUPS instructions on Intel AVX2 CPUs), returning a
// Uint64x4 with the reduced GHASH state in lane 0 and zeros in lane 1.
func ghashReduce256(lo256, mid256, hi256, poly256, zero256 archsimd.Uint64x4) archsimd.Uint64x4 {
	lo := lo256.Xor(lo256.ConcatPermute128Scalars(1, 2, zero256))
	mid := mid256.Xor(mid256.ConcatPermute128Scalars(1, 2, zero256))
	hi := hi256.Xor(hi256.ConcatPermute128Scalars(1, 2, zero256))

	hi = hi.Xor(mid.InterleaveHiGrouped(zero256))
	lo = lo.Xor(zero256.InterleaveLoGrouped(mid))

	t1 := poly256.CarrylessMultiplyOddEven(lo)
	lo = lo.AsUint32x8().PermuteScalarsGrouped(2, 3, 0, 1).AsUint64x4().Xor(t1)

	t2 := poly256.CarrylessMultiplyOddEven(lo)
	lo = lo.AsUint32x8().PermuteScalarsGrouped(2, 3, 0, 1).AsUint64x4().Xor(t2)

	return lo.Xor(hi).ConcatPermute128Scalars(0, 2, zero256)
}

func ghashMul256Single(a256, h1256, poly256, zero256 archsimd.Uint64x4) archsimd.Uint64x4 {
	// a256 and h1256 both have zeros in their upper 128-bit lane, so folding
	// lane 1 into lane 0 inside ghashReduce256 is a no-op!
	lo := a256.CarrylessMultiplyEven(h1256)
	hi := a256.CarrylessMultiplyOdd(h1256)
	mid := a256.CarrylessMultiplyEvenOdd(h1256).Xor(a256.CarrylessMultiplyOddEven(h1256))
	return ghashReduce256(lo, mid, hi, poly256, zero256)
}

func ghashReduce128(lo, mid, hi, poly archsimd.Uint64x2) archsimd.Uint64x2 {
	zero := archsimd.BroadcastUint64x2(0)
	hi = hi.Xor(mid.InterleaveHi(zero))
	lo = lo.Xor(zero.InterleaveLo(mid))

	t1 := poly.CarrylessMultiplyOddEven(lo)
	loSwap1 := lo.AsUint32x4().PermuteScalars(2, 3, 0, 1).AsUint64x2()
	lo = loSwap1.Xor(t1)

	t2 := poly.CarrylessMultiplyOddEven(lo)
	loSwap2 := lo.AsUint32x4().PermuteScalars(2, 3, 0, 1).AsUint64x2()
	lo = loSwap2.Xor(t2)

	return lo.Xor(hi)
}

func ghashMul128(a, b, poly archsimd.Uint64x2) archsimd.Uint64x2 {
	lo := a.CarrylessMultiplyEven(b)
	hi := a.CarrylessMultiplyOdd(b)
	m1 := a.CarrylessMultiplyEvenOdd(b)
	m2 := a.CarrylessMultiplyOddEven(b)
	mid := m1.Xor(m2)
	return ghashReduce128(lo, mid, hi, poly)
}

func initGHASHPowersN(rk *[15][4]uint32, hPowers [][2]uint64) {
	var zero, hRaw [16]byte
	encryptBlock128(rk, &zero, &hRaw)
	h1Arr := computeH1Shifted(&hRaw)
	hPowers[0] = h1Arr

	poly := archsimd.LoadUint64x2Array(&gcmPolyArr)
	h1 := archsimd.LoadUint64x2Array(&h1Arr)
	cur := h1
	for i := 1; i < len(hPowers); i++ {
		cur = ghashMul128(cur, h1, poly)
		cur.StoreArray(&hPowers[i])
	}
}

// vaesGCM256 implements cipher.AEAD using 256-bit AVX2 + VAES + VPCLMULQDQ
// (single-pass software-pipelined 8-block / 128-byte 4x-YMM CTR + 8-way GHASH
// using strictly 256-bit YMM types in hot loops so zero legacy SSE or AVX-512
// instructions are emitted), targeting Intel Lunar Lake / Arrow Lake / Alder
// Lake and AVX2 VAES processors.
type vaesGCM256 struct {
	rk128 [15][4]uint32
	rk256 [15][8]uint32
	h128  [8][2]uint64 // h128[0] = H^1*2, ..., h128[7] = H^8*2
	h1YMM [4]uint64    // [H^1*2, 0]
	hPair [4][4]uint64 // [H^8, H^7], [H^6, H^5], [H^4, H^3], [H^2, H^1]
}

//go:noinline
func initVAESGCM256(g *vaesGCM256, kx *[KeySize]byte) {
	expandKey256VAES(kx, &g.rk128)
	for r := 0; r < 15; r++ {
		copy(g.rk256[r][0:4], g.rk128[r][:])
		copy(g.rk256[r][4:8], g.rk128[r][:])
	}
	initGHASHPowersN(&g.rk128, g.h128[:])
	copy(g.h1YMM[0:2], g.h128[0][:])
	for p := 0; p < 4; p++ {
		hiIdx := 7 - 2*p
		loIdx := 6 - 2*p
		copy(g.hPair[p][0:2], g.h128[hiIdx][:])
		copy(g.hPair[p][2:4], g.h128[loIdx][:])
	}
}

//go:noinline
func newVAESGCM256(kx *[KeySize]byte) *vaesGCM256 {
	g := &vaesGCM256{}
	initVAESGCM256(g, kx)
	return g
}

//go:noinline
func wipeOneShot256(g *vaesGCM256, kx *[KeySize]byte) {
	*kx = [KeySize]byte{}
	*g = vaesGCM256{}
}

//go:noinline
func sealOneShot256(masterRK *[15][4]uint32, k1 *[16]byte, dst []byte, outTag *[TagSize]byte, nonce *[NonceSize]byte, plain, aad []byte) {
	var kx [KeySize]byte
	var g vaesGCM256
	n2 := [gcmNonceSize]byte(nonce[12:24])
	deriveSubkey256VAES(masterRK, k1, [12]byte(nonce[:12]), &kx)
	initVAESGCM256(&g, &kx)
	g.seal256(dst, outTag, &n2, plain, aad)
	archsimd.ClearAVXUpperBits()
	wipeOneShot256(&g, &kx)
}

//go:noinline
func openOneShot256(masterRK *[15][4]uint32, k1 *[16]byte, dst []byte, outTag *[TagSize]byte, nonce *[NonceSize]byte, ct, aad []byte) {
	var kx [KeySize]byte
	var g vaesGCM256
	n2 := [gcmNonceSize]byte(nonce[12:24])
	deriveSubkey256VAES(masterRK, k1, [12]byte(nonce[:12]), &kx)
	initVAESGCM256(&g, &kx)
	g.open256(dst, outTag, &n2, ct, aad)
	archsimd.ClearAVXUpperBits()
	wipeOneShot256(&g, &kx)
}

func (g *vaesGCM256) NonceSize() int { return gcmNonceSize }
func (g *vaesGCM256) Overhead() int  { return TagSize }

func (g *vaesGCM256) Seal(dst, nonce, plaintext, additionalData []byte) []byte {
	if len(nonce) != gcmNonceSize {
		panic("xaes: incorrect nonce length given to GCM")
	}
	checkGCMPlaintextSize(len(plaintext))
	ret, out := sliceForAppend(dst, len(plaintext)+TagSize)
	if inexactOverlap(out, plaintext) {
		panic("xaes: invalid buffer overlap")
	}
	if anyOverlap(out, additionalData) {
		panic("xaes: invalid buffer overlap")
	}
	n2 := [gcmNonceSize]byte(nonce)
	g.seal256(out[:len(plaintext)], (*[TagSize]byte)(out[len(plaintext):]), &n2, plaintext, additionalData)
	archsimd.ClearAVXUpperBits()
	return ret
}

func (g *vaesGCM256) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	if len(nonce) != gcmNonceSize {
		panic("xaes: incorrect nonce length given to GCM")
	}
	if !validGCMCiphertextSize(len(ciphertext)) {
		return nil, ErrOpen
	}
	plainLen := len(ciphertext) - TagSize
	checkOpenOverlap(dst, ciphertext, additionalData, plainLen)
	ctBody := ciphertext[:plainLen]
	tag := ciphertext[plainLen:]
	n2 := [gcmNonceSize]byte(nonce)

	ret, out := sliceForAppend(dst, plainLen)
	var expectedTag [TagSize]byte
	g.open256(out, &expectedTag, &n2, ctBody, additionalData)
	archsimd.ClearAVXUpperBits()

	if subtle.ConstantTimeCompare(expectedTag[:], tag) != 1 {
		clear(out)
		return nil, ErrOpen
	}
	return ret, nil
}

// ghash8Blocks256 hashes 128 bytes (8 AES blocks) into y using 256-bit
// VPCLMULQDQ. Initializing on pair 0 and accumulating pairs 1..3 in a loop
// bounds each basic block to a single data YMM and a single key-power YMM (~8
// live YMMs total), staying well within VEX-encoded Y0..Y14 so Go's
// OpAMD64VPCLMULQDQ256 w21 register mask never allocates EVEX Y16+ registers on
// AVX2+VAES CPUs without AVX-512.
func ghash8Blocks256(g *vaesGCM256, y archsimd.Uint64x4, data *[128]byte) archsimd.Uint64x4 {
	bswap32 := archsimd.LoadInt8x32Array(&bswap32Mask)
	d0 := archsimd.LoadUint8x32(data[0:32]).PermuteOrZeroGrouped(bswap32).AsUint64x4().Xor(y)
	hp0 := archsimd.LoadUint64x4Array(&g.hPair[0])
	lo := d0.CarrylessMultiplyEven(hp0)
	hi := d0.CarrylessMultiplyOdd(hp0)
	mid := d0.CarrylessMultiplyEvenOdd(hp0).Xor(d0.CarrylessMultiplyOddEven(hp0))

	for p := 1; p < 4; p++ {
		d := archsimd.LoadUint8x32(data[p*32 : p*32+32]).PermuteOrZeroGrouped(bswap32).AsUint64x4()
		hp := archsimd.LoadUint64x4Array(&g.hPair[p])
		lo = lo.Xor(d.CarrylessMultiplyEven(hp))
		hi = hi.Xor(d.CarrylessMultiplyOdd(hp))
		mid = mid.Xor(d.CarrylessMultiplyEvenOdd(hp)).Xor(d.CarrylessMultiplyOddEven(hp))
	}

	return ghashReduce256(lo, mid, hi, archsimd.LoadUint64x4Array(&gcmPoly256Arr), archsimd.BroadcastUint64x4(0))
}

//go:noinline
func ghashBlocks256(g *vaesGCM256, yState *[4]uint64, data []byte) {
	y := archsimd.LoadUint64x4Array(yState)

	for len(data) >= 128 {
		y = ghash8Blocks256(g, y, (*[128]byte)(data[:128]))
		data = data[128:]
	}

	if len(data) > 0 {
		bswap32 := archsimd.LoadInt8x32Array(&bswap32Mask)
		poly := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
		zero := archsimd.BroadcastUint64x4(0)

		if len(data) >= 64 {
			d0 := archsimd.LoadUint8x32(data[0:32]).PermuteOrZeroGrouped(bswap32).AsUint64x4().Xor(y)
			d1 := archsimd.LoadUint8x32(data[32:64]).PermuteOrZeroGrouped(bswap32).AsUint64x4()
			hp2 := archsimd.LoadUint64x4Array(&g.hPair[2])
			hp3 := archsimd.LoadUint64x4Array(&g.hPair[3])
			lo := d0.CarrylessMultiplyEven(hp2).Xor(d1.CarrylessMultiplyEven(hp3))
			hi := d0.CarrylessMultiplyOdd(hp2).Xor(d1.CarrylessMultiplyOdd(hp3))
			mid := d0.CarrylessMultiplyEvenOdd(hp2).Xor(d0.CarrylessMultiplyOddEven(hp2)).
				Xor(d1.CarrylessMultiplyEvenOdd(hp3)).Xor(d1.CarrylessMultiplyOddEven(hp3))
			y = ghashReduce256(lo, mid, hi, poly, zero)
			data = data[64:]
		}

		if len(data) >= 32 {
			d0 := archsimd.LoadUint8x32(data[0:32]).PermuteOrZeroGrouped(bswap32).AsUint64x4().Xor(y)
			hp3 := archsimd.LoadUint64x4Array(&g.hPair[3])
			lo := d0.CarrylessMultiplyEven(hp3)
			hi := d0.CarrylessMultiplyOdd(hp3)
			mid := d0.CarrylessMultiplyEvenOdd(hp3).Xor(d0.CarrylessMultiplyOddEven(hp3))
			y = ghashReduce256(lo, mid, hi, poly, zero)
			data = data[32:]
		}

		if len(data) >= 16 {
			h1 := archsimd.LoadUint64x4Array(&g.h1YMM)
			lo64 := binary.LittleEndian.Uint64(data[0:8])
			hi64 := binary.LittleEndian.Uint64(data[8:16])
			pair := archsimd.BroadcastUint64x4(lo64).InterleaveLoGrouped(archsimd.BroadcastUint64x4(hi64))
			blk := pair.ConcatPermute128Scalars(0, 2, zero).AsUint8x32().PermuteOrZeroGrouped(bswap32).AsUint64x4()
			y = ghashMul256Single(y.Xor(blk), h1, poly, zero)
			data = data[16:]
		}
		if len(data) > 0 {
			h1 := archsimd.LoadUint64x4Array(&g.h1YMM)
			blk := loadPartialVec256(data).PermuteOrZeroGrouped(bswap32).AsUint64x4()
			y = ghashMul256Single(y.Xor(blk), h1, poly, zero)
		}
	}
	y.StoreArray(yState)
}

func encrypt4Blocks256(g *vaesGCM256, nonce *[gcmNonceSize]byte, ctr uint32) (archsimd.Uint8x32, archsimd.Uint8x32, archsimd.Uint8x32, archsimd.Uint8x32) {
	cVec0 := makeCtrVec256(nonce, ctr)
	step2 := archsimd.LoadUint32x8Array(&ctrStep2Y)
	ctrSwap32 := archsimd.LoadInt8x32Array(&ctrSwap32Mask)
	cVec1 := cVec0.Add(step2)
	cVec2 := cVec1.Add(step2)
	cVec3 := cVec2.Add(step2)
	rk0 := archsimd.LoadUint32x8Array(&g.rk256[0]).AsUint8x32()
	b0 := cVec0.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(rk0)
	b1 := cVec1.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(rk0)
	b2 := cVec2.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(rk0)
	b3 := cVec3.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(rk0)

	rk := archsimd.LoadUint32x8Array(&g.rk256[1])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[2])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[3])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[4])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[5])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[6])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[7])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[8])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[9])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[10])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[11])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[12])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[13])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x8Array(&g.rk256[14])
	b0, b1, b2, b3 = b0.AESEncryptLastRound(rk), b1.AESEncryptLastRound(rk), b2.AESEncryptLastRound(rk), b3.AESEncryptLastRound(rk)
	return b0, b1, b2, b3
}

func computeJ0AndFinalize256(g *vaesGCM256, yState *[4]uint64, nonce *[gcmNonceSize]byte, aadLen, plainLen int, outTag *[TagSize]byte) {
	zero := archsimd.BroadcastUint64x4(0)
	poly := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
	h1 := archsimd.LoadUint64x4Array(&g.h1YMM)
	bswap32 := archsimd.LoadInt8x32Array(&bswap32Mask)

	lenVec := archsimd.BroadcastUint64x4(uint64(plainLen)*8).
		InterleaveLoGrouped(archsimd.BroadcastUint64x4(uint64(aadLen)*8)).
		ConcatPermute128Scalars(0, 2, zero)
	y := ghashMul256Single(archsimd.LoadUint64x4Array(yState).Xor(lenVec), h1, poly, zero)
	yBytes := y.AsUint8x32().PermuteOrZeroGrouped(bswap32)

	// Encrypt J0 = nonce || 0x00000001 in lane 0 of YMM.
	nLo := binary.LittleEndian.Uint64(nonce[0:8])
	nHi := uint64(binary.LittleEndian.Uint32(nonce[8:12])) | (uint64(1) << 56)
	j0 := archsimd.BroadcastUint64x4(nLo).InterleaveLoGrouped(archsimd.BroadcastUint64x4(nHi)).AsUint8x32()
	blk := j0.Xor(archsimd.LoadUint32x8Array(&g.rk256[0]).AsUint8x32())
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[1]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[2]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[3]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[4]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[5]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[6]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[7]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[8]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[9]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[10]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[11]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[12]))
	blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&g.rk256[13]))
	blk = blk.AESEncryptLastRound(archsimd.LoadUint32x8Array(&g.rk256[14]))

	var tagPair [4]uint64
	yBytes.Xor(blk).AsUint64x4().StoreArray(&tagPair)
	binary.LittleEndian.PutUint64(outTag[0:8], tagPair[0])
	binary.LittleEndian.PutUint64(outTag[8:16], tagPair[1])
}

//go:noinline
func (g *vaesGCM256) seal256(dst []byte, outTag *[TagSize]byte, nonce *[gcmNonceSize]byte, plain, aad []byte) {
	var yState [4]uint64
	if len(aad) > 0 {
		ghashBlocks256(g, &yState, aad)
	}
	if len(plain) > 0 {
		g.sealAndHash256(dst, plain, nonce, &yState)
	}
	computeJ0AndFinalize256(g, &yState, nonce, len(aad), len(plain), outTag)
}

//go:noinline
func (g *vaesGCM256) open256(dst []byte, outTag *[TagSize]byte, nonce *[gcmNonceSize]byte, ct, aad []byte) {
	var yState [4]uint64
	if len(aad) > 0 {
		ghashBlocks256(g, &yState, aad)
	}
	if len(ct) > 0 {
		g.openAndHash256(dst, ct, nonce, &yState)
	}
	computeJ0AndFinalize256(g, &yState, nonce, len(aad), len(ct), outTag)
}

//go:noinline
func (g *vaesGCM256) sealAndHash256(dst, plain []byte, nonce *[gcmNonceSize]byte, yState *[4]uint64) {
	ctr := uint32(2)
	off := 0

	if len(plain) >= 128 {
		y := archsimd.LoadUint64x4Array(yState)

		for len(plain)-off >= 128 {
			src128 := (*[128]byte)(plain[off : off+128])
			dst128 := (*[128]byte)(dst[off : off+128])

			b0, b1, b2, b3 := encrypt4Blocks256(g, nonce, ctr)
			ctr += 8

			b0.Xor(archsimd.LoadUint8x32(src128[0:32])).Store(dst128[0:32])
			b1.Xor(archsimd.LoadUint8x32(src128[32:64])).Store(dst128[32:64])
			b2.Xor(archsimd.LoadUint8x32(src128[64:96])).Store(dst128[64:96])
			b3.Xor(archsimd.LoadUint8x32(src128[96:128])).Store(dst128[96:128])

			y = ghash8Blocks256(g, y, dst128)
			off += 128
		}
		y.StoreArray(yState)
	}

	if off < len(plain) {
		ctrTail256(&g.rk256, dst[off:], plain[off:], nonce, ctr)
		ghashBlocks256(g, yState, dst[off:])
	}
}

//go:noinline
func (g *vaesGCM256) openAndHash256(dst, ct []byte, nonce *[gcmNonceSize]byte, yState *[4]uint64) {
	ctr := uint32(2)
	off := 0

	if len(ct) >= 128 {
		y := archsimd.LoadUint64x4Array(yState)

		for len(ct)-off >= 128 {
			ct128 := (*[128]byte)(ct[off : off+128])
			dst128 := (*[128]byte)(dst[off : off+128])

			y = ghash8Blocks256(g, y, ct128)

			b0, b1, b2, b3 := encrypt4Blocks256(g, nonce, ctr)
			ctr += 8

			b0.Xor(archsimd.LoadUint8x32(ct128[0:32])).Store(dst128[0:32])
			b1.Xor(archsimd.LoadUint8x32(ct128[32:64])).Store(dst128[32:64])
			b2.Xor(archsimd.LoadUint8x32(ct128[64:96])).Store(dst128[64:96])
			b3.Xor(archsimd.LoadUint8x32(ct128[96:128])).Store(dst128[96:128])
			off += 128
		}
		y.StoreArray(yState)
	}

	if off < len(ct) {
		ghashBlocks256(g, yState, ct[off:])
		ctrTail256(&g.rk256, dst[off:], ct[off:], nonce, ctr)
	}
}

//go:noinline
func ctrTail256(rk256 *[15][8]uint32, dst, src []byte, nonce *[gcmNonceSize]byte, ctr uint32) {
	ctrSwap32 := archsimd.LoadInt8x32Array(&ctrSwap32Mask)
	step2 := archsimd.LoadUint32x8Array(&ctrStep2Y)
	cVec := makeCtrVec256(nonce, ctr)

	off := 0
	for len(src)-off >= 32 {
		blk := cVec.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(archsimd.LoadUint32x8Array(&rk256[0]).AsUint8x32())
		cVec = cVec.Add(step2)
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[1]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[2]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[3]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[4]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[5]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[6]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[7]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[8]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[9]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[10]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[11]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[12]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[13]))
		blk = blk.AESEncryptLastRound(archsimd.LoadUint32x8Array(&rk256[14]))
		blk.Xor(archsimd.LoadUint8x32(src[off : off+32])).Store(dst[off : off+32])
		off += 32
	}

	if rem := len(src) - off; rem > 0 {
		// Encrypt up to 2 remaining blocks (1..31 bytes) in one 256-bit YMM VAES pass!
		blk := cVec.AsUint8x32().PermuteOrZeroGrouped(ctrSwap32).Xor(archsimd.LoadUint32x8Array(&rk256[0]).AsUint8x32())
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[1]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[2]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[3]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[4]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[5]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[6]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[7]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[8]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[9]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[10]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[11]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[12]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x8Array(&rk256[13]))
		blk = blk.AESEncryptLastRound(archsimd.LoadUint32x8Array(&rk256[14]))
		var ks [32]byte
		blk.StoreArray(&ks)
		for i := 0; i < rem; i++ {
			dst[off+i] = src[off+i] ^ ks[i]
		}
	}
}
