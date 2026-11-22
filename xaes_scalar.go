//go:build !goexperiment.simd || !amd64

package xaes

import (
	"crypto/aes"
	"crypto/cipher"
)

type cipherBackend struct {
	block cipher.Block
	k1    [16]byte
}

func (b *cipherBackend) initBackend(key *[KeySize]byte) {
	block, _ := aes.NewCipher(key[:])
	b.block = block
	b.k1 = deriveK1FromBlock(block)
}

func (b *cipherBackend) deriveSubkey(n1 [12]byte) [KeySize]byte {
	return deriveSubkeyScalar(b.block, b.k1, n1)
}

func (b *cipherBackend) newGCM(n1 [12]byte) cipher.AEAD {
	kx := b.deriveSubkey(n1)
	return newStdlibGCM(&kx)
}
