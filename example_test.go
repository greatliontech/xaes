package xaes_test

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"

	"github.com/greatliontech/xaes"
)

func ExampleNew() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	aad := []byte("example-v1")
	var scratch [xaes.NonceSize]byte
	sealed, err := c.SealAppendNonce(nil, []byte("secret payload"), aad, &scratch)
	if err != nil {
		panic(err)
	}

	plain, err := c.OpenSuffixNonce(nil, sealed, aad)
	if err != nil {
		panic(err)
	}
	fmt.Println(string(plain))
	// Output:
	// secret payload
}

func ExampleCipher_NextNonce() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	// NextNonce returns a fresh 24-byte nonce and the pre-expanded AES-GCM
	// instance for its 12-byte N1 prefix, enabling custom wire layouts.
	var nonce [xaes.NonceSize]byte
	aead, err := c.NextNonce(&nonce)
	if err != nil {
		panic(err)
	}

	aad := []byte("frame-header")
	ct := aead.Seal(nil, nonce[12:24], []byte("frame body"), aad)

	plain, err := c.Open(nil, nonce[:], ct, aad)
	if err != nil {
		panic(err)
	}
	fmt.Println(string(plain))
	// Output:
	// frame body
}

func ExampleCipher_SealWithNonce() {
	// Official C2SP XAES-256-GCM test vector #1.
	key := make([]byte, xaes.KeySize)
	for i := range key {
		key[i] = 0x01
	}
	nonce := []byte("ABCDEFGHIJKLMNOPQRSTUVWX")
	plaintext := []byte("XAES-256-GCM")

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	ct := c.SealWithNonce(nil, nonce, plaintext, nil)
	plain, err := c.Open(nil, nonce, ct, nil)
	if err != nil {
		panic(err)
	}

	fmt.Println(hex.EncodeToString(ct))
	fmt.Println(string(plain))
	// Output:
	// ce546ef63c9cc60765923609b33a9a1974e96e52daf2fcf7075e2271
	// XAES-256-GCM
}

func ExampleCipher_SealOneShot() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	// Single-use random 192-bit nonce: bypasses the subkey cache.
	nonce := make([]byte, xaes.NonceSize)
	if _, err := rand.Read(nonce); err != nil {
		panic(err)
	}

	aad := []byte("chunk-0")
	ct := c.SealOneShot(nil, nonce, []byte("one-shot stream chunk"), aad)
	plain, err := c.OpenOneShot(nil, nonce, ct, aad)
	if err != nil {
		panic(err)
	}
	fmt.Println(string(plain))
	// Output:
	// one-shot stream chunk
}

func ExampleCipher_Zero() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}

	c.Zero()

	var scratch [xaes.NonceSize]byte
	_, err = c.SealAppendNonce(nil, []byte("data"), nil, &scratch)
	fmt.Println(errors.Is(err, xaes.ErrZeroed))
	// Output:
	// true
}
