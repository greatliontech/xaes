//go:build goexperiment.simd && amd64

package xaes

import (
	"crypto/subtle"
	"encoding/binary"
	"simd/archsimd"
)

var (
	ctrInit0123Z = [16]uint32{
		0, 0, 0, 0,
		0, 0, 0, 1,
		0, 0, 0, 2,
		0, 0, 0, 3,
	}
	ctrStep4Z  = [16]uint32{0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4, 0, 0, 0, 4}
	ctrStep16Z = [16]uint32{0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16, 0, 0, 0, 16}
)

func makeCtrVec512(nonce *[gcmNonceSize]byte, ctr uint32) archsimd.Uint32x16 {
	nLo := binary.LittleEndian.Uint64(nonce[0:8])
	nHi := uint64(binary.LittleEndian.Uint32(nonce[8:12])) | (uint64(ctr) << 32)
	return archsimd.BroadcastUint64x8(nLo).
		InterleaveLoGrouped(archsimd.BroadcastUint64x8(nHi)).
		AsUint32x16().
		Add(archsimd.LoadUint32x16Array(&ctrInit0123Z))
}

// vaesGCM512 implements cipher.AEAD using 512-bit AVX-512 VAES + VPCLMULQDQ
// (single-pass unrolled 16-block / 256-byte 4x-ZMM stitched CTR + 16-lane ZMM
// VPCLMULQDQ GHASH). Every method is //go:noinline so ZMM/EVEX instructions
// remain strictly isolated to this leaf type and never spill into AVX2 or
// dispatch code paths.
type vaesGCM512 struct {
	rk128 [15][4]uint32
	rk256 [15][8]uint32
	rk512 [15][16]uint32
	h128  [16][2]uint64
	h1YMM [4]uint64
	hZMM  [4][8]uint64 // [H^16..H^13], [H^12..H^9], [H^8..H^5], [H^4..H^1]
}

//go:noinline
func initVAESGCM512(g *vaesGCM512, kx *[KeySize]byte) {
	expandKey256VAES(kx, &g.rk128)
	for r := 0; r < 15; r++ {
		copy(g.rk256[r][0:4], g.rk128[r][:])
		copy(g.rk256[r][4:8], g.rk128[r][:])
		for lane := 0; lane < 4; lane++ {
			copy(g.rk512[r][lane*4:(lane+1)*4], g.rk128[r][:])
		}
	}
	initGHASHPowersN(&g.rk128, g.h128[:])
	copy(g.h1YMM[0:2], g.h128[0][:])
	for z := 0; z < 4; z++ {
		for lane := 0; lane < 4; lane++ {
			pIdx := 15 - (z*4 + lane)
			copy(g.hZMM[z][lane*2:(lane+1)*2], g.h128[pIdx][:])
		}
	}
}

//go:noinline
func newVAESGCM512(kx *[KeySize]byte) *vaesGCM512 {
	g := &vaesGCM512{}
	initVAESGCM512(g, kx)
	return g
}

//go:noinline
func wipeOneShot512(g *vaesGCM512, kx *[KeySize]byte) {
	*kx = [KeySize]byte{}
	*g = vaesGCM512{}
}

//go:noinline
func sealOneShot512(masterRK *[15][4]uint32, k1 *[16]byte, dst []byte, outTag *[TagSize]byte, nonce *[NonceSize]byte, plain, aad []byte) {
	var kx [KeySize]byte
	var g vaesGCM512
	n2 := [gcmNonceSize]byte(nonce[12:24])
	deriveSubkey256VAES(masterRK, k1, [12]byte(nonce[:12]), &kx)
	initVAESGCM512(&g, &kx)
	g.seal512(dst, outTag, &n2, plain, aad)
	archsimd.ClearAVXUpperBits()
	wipeOneShot512(&g, &kx)
}

//go:noinline
func openOneShot512(masterRK *[15][4]uint32, k1 *[16]byte, dst []byte, outTag *[TagSize]byte, nonce *[NonceSize]byte, ct, aad []byte) {
	var kx [KeySize]byte
	var g vaesGCM512
	n2 := [gcmNonceSize]byte(nonce[12:24])
	deriveSubkey256VAES(masterRK, k1, [12]byte(nonce[:12]), &kx)
	initVAESGCM512(&g, &kx)
	g.open512(dst, outTag, &n2, ct, aad)
	archsimd.ClearAVXUpperBits()
	wipeOneShot512(&g, &kx)
}

func (g *vaesGCM512) NonceSize() int { return gcmNonceSize }
func (g *vaesGCM512) Overhead() int  { return TagSize }

//go:noinline
func (g *vaesGCM512) Seal(dst, nonce, plaintext, additionalData []byte) []byte {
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
	g.seal512(out[:len(plaintext)], (*[TagSize]byte)(out[len(plaintext):]), &n2, plaintext, additionalData)
	archsimd.ClearAVXUpperBits()
	return ret
}

//go:noinline
func (g *vaesGCM512) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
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
	g.open512(out, &expectedTag, &n2, ctBody, additionalData)
	archsimd.ClearAVXUpperBits()

	if subtle.ConstantTimeCompare(expectedTag[:], tag) != 1 {
		clear(out)
		return nil, ErrOpen
	}
	return ret, nil
}

//go:noinline
func ghashBlocks512(g *vaesGCM512, yState *[4]uint64, data []byte) {
	y256 := archsimd.LoadUint64x4Array(yState)
	bswap64 := archsimd.LoadInt8x64Array(&bswap64Mask)
	poly256 := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
	zero256 := archsimd.BroadcastUint64x4(0)

	for len(data) >= 256 {
		var yCarry archsimd.Uint64x8
		yCarry = yCarry.SetLo(y256).SetHi(zero256)

		d0 := archsimd.LoadUint8x64(data[0:64]).PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
		d1 := archsimd.LoadUint8x64(data[64:128]).PermuteOrZeroGrouped(bswap64).AsUint64x8()
		d2 := archsimd.LoadUint8x64(data[128:192]).PermuteOrZeroGrouped(bswap64).AsUint64x8()
		d3 := archsimd.LoadUint8x64(data[192:256]).PermuteOrZeroGrouped(bswap64).AsUint64x8()

		hp0 := archsimd.LoadUint64x8Array(&g.hZMM[0])
		hp1 := archsimd.LoadUint64x8Array(&g.hZMM[1])
		hp2 := archsimd.LoadUint64x8Array(&g.hZMM[2])
		hp3 := archsimd.LoadUint64x8Array(&g.hZMM[3])

		lo := d0.CarrylessMultiplyEven(hp0).Xor(d1.CarrylessMultiplyEven(hp1)).
			Xor(d2.CarrylessMultiplyEven(hp2).Xor(d3.CarrylessMultiplyEven(hp3)))
		hi := d0.CarrylessMultiplyOdd(hp0).Xor(d1.CarrylessMultiplyOdd(hp1)).
			Xor(d2.CarrylessMultiplyOdd(hp2).Xor(d3.CarrylessMultiplyOdd(hp3)))
		m0 := d0.CarrylessMultiplyEvenOdd(hp0).Xor(d0.CarrylessMultiplyOddEven(hp0))
		m1 := d1.CarrylessMultiplyEvenOdd(hp1).Xor(d1.CarrylessMultiplyOddEven(hp1))
		m2 := d2.CarrylessMultiplyEvenOdd(hp2).Xor(d2.CarrylessMultiplyOddEven(hp2))
		m3 := d3.CarrylessMultiplyEvenOdd(hp3).Xor(d3.CarrylessMultiplyOddEven(hp3))
		mid := m0.Xor(m1).Xor(m2.Xor(m3))

		y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
		data = data[256:]
	}

	if len(data) >= 128 {
		var yCarry archsimd.Uint64x8
		yCarry = yCarry.SetLo(y256).SetHi(zero256)

		d0 := archsimd.LoadUint8x64(data[0:64]).PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
		d1 := archsimd.LoadUint8x64(data[64:128]).PermuteOrZeroGrouped(bswap64).AsUint64x8()
		hp2 := archsimd.LoadUint64x8Array(&g.hZMM[2])
		hp3 := archsimd.LoadUint64x8Array(&g.hZMM[3])

		lo := d0.CarrylessMultiplyEven(hp2).Xor(d1.CarrylessMultiplyEven(hp3))
		hi := d0.CarrylessMultiplyOdd(hp2).Xor(d1.CarrylessMultiplyOdd(hp3))
		mid := d0.CarrylessMultiplyEvenOdd(hp2).Xor(d0.CarrylessMultiplyOddEven(hp2)).
			Xor(d1.CarrylessMultiplyEvenOdd(hp3)).Xor(d1.CarrylessMultiplyOddEven(hp3))

		y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
		data = data[128:]
	}

	if len(data) >= 64 {
		var yCarry archsimd.Uint64x8
		yCarry = yCarry.SetLo(y256).SetHi(zero256)

		d0 := archsimd.LoadUint8x64(data[0:64]).PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
		hp3 := archsimd.LoadUint64x8Array(&g.hZMM[3])
		lo := d0.CarrylessMultiplyEven(hp3)
		hi := d0.CarrylessMultiplyOdd(hp3)
		mid := d0.CarrylessMultiplyEvenOdd(hp3).Xor(d0.CarrylessMultiplyOddEven(hp3))

		y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
		data = data[64:]
	}

	bswap32 := archsimd.LoadInt8x32Array(&bswap32Mask)
	h1 := archsimd.LoadUint64x4Array(&g.h1YMM)
	for len(data) >= 16 {
		lo64 := binary.LittleEndian.Uint64(data[0:8])
		hi64 := binary.LittleEndian.Uint64(data[8:16])
		pair := archsimd.BroadcastUint64x4(lo64).InterleaveLoGrouped(archsimd.BroadcastUint64x4(hi64))
		blk := pair.ConcatPermute128Scalars(0, 2, zero256).AsUint8x32().PermuteOrZeroGrouped(bswap32).AsUint64x4()
		y256 = ghashMul256Single(y256.Xor(blk), h1, poly256, zero256)
		data = data[16:]
	}
	if len(data) > 0 {
		blk := loadPartialVec256(data).PermuteOrZeroGrouped(bswap32).AsUint64x4()
		y256 = ghashMul256Single(y256.Xor(blk), h1, poly256, zero256)
	}
	y256.StoreArray(yState)
}

func computeJ0AndFinalize512(g *vaesGCM512, yState *[4]uint64, nonce *[gcmNonceSize]byte, aadLen, plainLen int, outTag *[TagSize]byte) {
	zero256 := archsimd.BroadcastUint64x4(0)
	poly256 := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
	h1 := archsimd.LoadUint64x4Array(&g.h1YMM)
	bswap32 := archsimd.LoadInt8x32Array(&bswap32Mask)

	lenVec := archsimd.BroadcastUint64x4(uint64(plainLen)*8).
		InterleaveLoGrouped(archsimd.BroadcastUint64x4(uint64(aadLen)*8)).
		ConcatPermute128Scalars(0, 2, zero256)
	y := ghashMul256Single(archsimd.LoadUint64x4Array(yState).Xor(lenVec), h1, poly256, zero256)
	yBytes := y.AsUint8x32().PermuteOrZeroGrouped(bswap32)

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
func (g *vaesGCM512) seal512(dst []byte, outTag *[TagSize]byte, nonce *[gcmNonceSize]byte, plain, aad []byte) {
	var yState [4]uint64
	if len(aad) > 0 {
		ghashBlocks512(g, &yState, aad)
	}
	if len(plain) > 0 {
		g.sealAndHash512(dst, plain, nonce, &yState)
	}
	computeJ0AndFinalize512(g, &yState, nonce, len(aad), len(plain), outTag)
}

//go:noinline
func (g *vaesGCM512) open512(dst []byte, outTag *[TagSize]byte, nonce *[gcmNonceSize]byte, ct, aad []byte) {
	var yState [4]uint64
	if len(aad) > 0 {
		ghashBlocks512(g, &yState, aad)
	}
	if len(ct) > 0 {
		g.openAndHash512(dst, ct, nonce, &yState)
	}
	computeJ0AndFinalize512(g, &yState, nonce, len(aad), len(ct), outTag)
}

func encrypt4ZMM(g *vaesGCM512, cVec0, cVec1, cVec2, cVec3 archsimd.Uint32x16, ctrSwap64 archsimd.Int8x64) (archsimd.Uint8x64, archsimd.Uint8x64, archsimd.Uint8x64, archsimd.Uint8x64) {
	rk0 := archsimd.LoadUint32x16Array(&g.rk512[0]).AsUint8x64()
	b0 := cVec0.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(rk0)
	b1 := cVec1.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(rk0)
	b2 := cVec2.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(rk0)
	b3 := cVec3.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(rk0)

	rk := archsimd.LoadUint32x16Array(&g.rk512[1])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[2])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[3])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[4])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[5])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[6])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[7])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[8])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[9])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[10])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[11])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[12])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[13])
	b0, b1, b2, b3 = b0.AESEncryptOneRound(rk), b1.AESEncryptOneRound(rk), b2.AESEncryptOneRound(rk), b3.AESEncryptOneRound(rk)
	rk = archsimd.LoadUint32x16Array(&g.rk512[14])
	b0, b1, b2, b3 = b0.AESEncryptLastRound(rk), b1.AESEncryptLastRound(rk), b2.AESEncryptLastRound(rk), b3.AESEncryptLastRound(rk)
	return b0, b1, b2, b3
}

//go:noinline
func (g *vaesGCM512) sealAndHash512(dst, plain []byte, nonce *[gcmNonceSize]byte, yState *[4]uint64) {
	ctrSwap64 := archsimd.LoadInt8x64Array(&ctrSwap64Mask)
	ctr := uint32(2)
	off := 0

	if len(plain) >= 256 {
		y256 := archsimd.LoadUint64x4Array(yState)
		bswap64 := archsimd.LoadInt8x64Array(&bswap64Mask)
		poly256 := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
		zero256 := archsimd.BroadcastUint64x4(0)
		hp0 := archsimd.LoadUint64x8Array(&g.hZMM[0])
		hp1 := archsimd.LoadUint64x8Array(&g.hZMM[1])
		hp2 := archsimd.LoadUint64x8Array(&g.hZMM[2])
		hp3 := archsimd.LoadUint64x8Array(&g.hZMM[3])

		cVec0 := makeCtrVec512(nonce, ctr)
		step4 := archsimd.LoadUint32x16Array(&ctrStep4Z)
		step16 := archsimd.LoadUint32x16Array(&ctrStep16Z)
		cVec1 := cVec0.Add(step4)
		cVec2 := cVec1.Add(step4)
		cVec3 := cVec2.Add(step4)

		// Prologue: encrypt first 256 bytes so main loop overlaps VAES(k) + VPCLMULQDQ(k-1).
		b0, b1, b2, b3 := encrypt4ZMM(g, cVec0, cVec1, cVec2, cVec3, ctrSwap64)
		cVec0, cVec1, cVec2, cVec3 = cVec0.Add(step16), cVec1.Add(step16), cVec2.Add(step16), cVec3.Add(step16)
		ctr += 16

		prev0 := b0.Xor(archsimd.LoadUint8x64(plain[0:64]))
		prev1 := b1.Xor(archsimd.LoadUint8x64(plain[64:128]))
		prev2 := b2.Xor(archsimd.LoadUint8x64(plain[128:192]))
		prev3 := b3.Xor(archsimd.LoadUint8x64(plain[192:256]))
		prev0.Store(dst[0:64])
		prev1.Store(dst[64:128])
		prev2.Store(dst[128:192])
		prev3.Store(dst[192:256])
		off = 256

		for len(plain)-off >= 256 {
			var yCarry archsimd.Uint64x8
			yCarry = yCarry.SetLo(y256).SetHi(zero256)
			d0 := prev0.PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
			d1 := prev1.PermuteOrZeroGrouped(bswap64).AsUint64x8()
			d2 := prev2.PermuteOrZeroGrouped(bswap64).AsUint64x8()
			d3 := prev3.PermuteOrZeroGrouped(bswap64).AsUint64x8()

			nb0, nb1, nb2, nb3 := encrypt4ZMM(g, cVec0, cVec1, cVec2, cVec3, ctrSwap64)
			cVec0, cVec1, cVec2, cVec3 = cVec0.Add(step16), cVec1.Add(step16), cVec2.Add(step16), cVec3.Add(step16)
			ctr += 16

			lo := d0.CarrylessMultiplyEven(hp0).Xor(d1.CarrylessMultiplyEven(hp1)).
				Xor(d2.CarrylessMultiplyEven(hp2).Xor(d3.CarrylessMultiplyEven(hp3)))
			hi := d0.CarrylessMultiplyOdd(hp0).Xor(d1.CarrylessMultiplyOdd(hp1)).
				Xor(d2.CarrylessMultiplyOdd(hp2).Xor(d3.CarrylessMultiplyOdd(hp3)))
			m0 := d0.CarrylessMultiplyEvenOdd(hp0).Xor(d0.CarrylessMultiplyOddEven(hp0))
			m1 := d1.CarrylessMultiplyEvenOdd(hp1).Xor(d1.CarrylessMultiplyOddEven(hp1))
			m2 := d2.CarrylessMultiplyEvenOdd(hp2).Xor(d2.CarrylessMultiplyOddEven(hp2))
			m3 := d3.CarrylessMultiplyEvenOdd(hp3).Xor(d3.CarrylessMultiplyOddEven(hp3))
			mid := m0.Xor(m1).Xor(m2.Xor(m3))

			prev0 = nb0.Xor(archsimd.LoadUint8x64(plain[off : off+64]))
			prev1 = nb1.Xor(archsimd.LoadUint8x64(plain[off+64 : off+128]))
			prev2 = nb2.Xor(archsimd.LoadUint8x64(plain[off+128 : off+192]))
			prev3 = nb3.Xor(archsimd.LoadUint8x64(plain[off+192 : off+256]))
			prev0.Store(dst[off : off+64])
			prev1.Store(dst[off+64 : off+128])
			prev2.Store(dst[off+128 : off+192])
			prev3.Store(dst[off+192 : off+256])

			y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
			off += 256
		}

		var yCarry archsimd.Uint64x8
		yCarry = yCarry.SetLo(y256).SetHi(zero256)
		d0 := prev0.PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
		d1 := prev1.PermuteOrZeroGrouped(bswap64).AsUint64x8()
		d2 := prev2.PermuteOrZeroGrouped(bswap64).AsUint64x8()
		d3 := prev3.PermuteOrZeroGrouped(bswap64).AsUint64x8()
		lo := d0.CarrylessMultiplyEven(hp0).Xor(d1.CarrylessMultiplyEven(hp1)).
			Xor(d2.CarrylessMultiplyEven(hp2).Xor(d3.CarrylessMultiplyEven(hp3)))
		hi := d0.CarrylessMultiplyOdd(hp0).Xor(d1.CarrylessMultiplyOdd(hp1)).
			Xor(d2.CarrylessMultiplyOdd(hp2).Xor(d3.CarrylessMultiplyOdd(hp3)))
		m0 := d0.CarrylessMultiplyEvenOdd(hp0).Xor(d0.CarrylessMultiplyOddEven(hp0))
		m1 := d1.CarrylessMultiplyEvenOdd(hp1).Xor(d1.CarrylessMultiplyOddEven(hp1))
		m2 := d2.CarrylessMultiplyEvenOdd(hp2).Xor(d2.CarrylessMultiplyOddEven(hp2))
		m3 := d3.CarrylessMultiplyEvenOdd(hp3).Xor(d3.CarrylessMultiplyOddEven(hp3))
		mid := m0.Xor(m1).Xor(m2.Xor(m3))
		y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
		y256.StoreArray(yState)
	}

	tailStart := off
	for len(plain)-off >= 64 {
		cVec := makeCtrVec512(nonce, ctr)
		ctr += 4
		blk := cVec.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(archsimd.LoadUint32x16Array(&g.rk512[0]).AsUint8x64())
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[1]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[2]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[3]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[4]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[5]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[6]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[7]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[8]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[9]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[10]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[11]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[12]))
		blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[13]))
		blk = blk.AESEncryptLastRound(archsimd.LoadUint32x16Array(&g.rk512[14]))
		blk.Xor(archsimd.LoadUint8x64(plain[off : off+64])).Store(dst[off : off+64])
		off += 64
	}
	if off < len(plain) {
		ctrTail256(&g.rk256, dst[off:], plain[off:], nonce, ctr)
	}
	if tailStart < len(plain) {
		ghashBlocks512(g, yState, dst[tailStart:])
	}
}

//go:noinline
func (g *vaesGCM512) openAndHash512(dst, ct []byte, nonce *[gcmNonceSize]byte, yState *[4]uint64) {
	ctrSwap64 := archsimd.LoadInt8x64Array(&ctrSwap64Mask)
	ctr := uint32(2)
	off := 0

	if len(ct) >= 256 {
		y256 := archsimd.LoadUint64x4Array(yState)
		bswap64 := archsimd.LoadInt8x64Array(&bswap64Mask)
		poly256 := archsimd.LoadUint64x4Array(&gcmPoly256Arr)
		zero256 := archsimd.BroadcastUint64x4(0)
		hp0 := archsimd.LoadUint64x8Array(&g.hZMM[0])
		hp1 := archsimd.LoadUint64x8Array(&g.hZMM[1])
		hp2 := archsimd.LoadUint64x8Array(&g.hZMM[2])
		hp3 := archsimd.LoadUint64x8Array(&g.hZMM[3])

		cVec0 := makeCtrVec512(nonce, ctr)
		step4 := archsimd.LoadUint32x16Array(&ctrStep4Z)
		step16 := archsimd.LoadUint32x16Array(&ctrStep16Z)
		cVec1 := cVec0.Add(step4)
		cVec2 := cVec1.Add(step4)
		cVec3 := cVec2.Add(step4)

		for len(ct)-off >= 256 {
			ct0 := archsimd.LoadUint8x64(ct[off : off+64])
			ct1 := archsimd.LoadUint8x64(ct[off+64 : off+128])
			ct2 := archsimd.LoadUint8x64(ct[off+128 : off+192])
			ct3 := archsimd.LoadUint8x64(ct[off+192 : off+256])

			var yCarry archsimd.Uint64x8
			yCarry = yCarry.SetLo(y256).SetHi(zero256)
			d0 := ct0.PermuteOrZeroGrouped(bswap64).AsUint64x8().Xor(yCarry)
			d1 := ct1.PermuteOrZeroGrouped(bswap64).AsUint64x8()
			d2 := ct2.PermuteOrZeroGrouped(bswap64).AsUint64x8()
			d3 := ct3.PermuteOrZeroGrouped(bswap64).AsUint64x8()

			b0, b1, b2, b3 := encrypt4ZMM(g, cVec0, cVec1, cVec2, cVec3, ctrSwap64)
			cVec0, cVec1, cVec2, cVec3 = cVec0.Add(step16), cVec1.Add(step16), cVec2.Add(step16), cVec3.Add(step16)
			ctr += 16

			lo := d0.CarrylessMultiplyEven(hp0).Xor(d1.CarrylessMultiplyEven(hp1)).
				Xor(d2.CarrylessMultiplyEven(hp2).Xor(d3.CarrylessMultiplyEven(hp3)))
			hi := d0.CarrylessMultiplyOdd(hp0).Xor(d1.CarrylessMultiplyOdd(hp1)).
				Xor(d2.CarrylessMultiplyOdd(hp2).Xor(d3.CarrylessMultiplyOdd(hp3)))
			m0 := d0.CarrylessMultiplyEvenOdd(hp0).Xor(d0.CarrylessMultiplyOddEven(hp0))
			m1 := d1.CarrylessMultiplyEvenOdd(hp1).Xor(d1.CarrylessMultiplyOddEven(hp1))
			m2 := d2.CarrylessMultiplyEvenOdd(hp2).Xor(d2.CarrylessMultiplyOddEven(hp2))
			m3 := d3.CarrylessMultiplyEvenOdd(hp3).Xor(d3.CarrylessMultiplyOddEven(hp3))
			mid := m0.Xor(m1).Xor(m2.Xor(m3))

			b0.Xor(ct0).Store(dst[off : off+64])
			b1.Xor(ct1).Store(dst[off+64 : off+128])
			b2.Xor(ct2).Store(dst[off+128 : off+192])
			b3.Xor(ct3).Store(dst[off+192 : off+256])

			y256 = ghashReduce256(lo.GetLo().Xor(lo.GetHi()), mid.GetLo().Xor(mid.GetHi()), hi.GetLo().Xor(hi.GetHi()), poly256, zero256)
			off += 256
		}
		y256.StoreArray(yState)
	}

	if off < len(ct) {
		ghashBlocks512(g, yState, ct[off:])
		for len(ct)-off >= 64 {
			cVec := makeCtrVec512(nonce, ctr)
			ctr += 4
			blk := cVec.AsUint8x64().PermuteOrZeroGrouped(ctrSwap64).Xor(archsimd.LoadUint32x16Array(&g.rk512[0]).AsUint8x64())
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[1]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[2]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[3]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[4]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[5]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[6]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[7]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[8]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[9]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[10]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[11]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[12]))
			blk = blk.AESEncryptOneRound(archsimd.LoadUint32x16Array(&g.rk512[13]))
			blk = blk.AESEncryptLastRound(archsimd.LoadUint32x16Array(&g.rk512[14]))
			blk.Xor(archsimd.LoadUint8x64(ct[off : off+64])).Store(dst[off : off+64])
			off += 64
		}
		if off < len(ct) {
			ctrTail256(&g.rk256, dst[off:], ct[off:], nonce, ctr)
		}
	}
}
