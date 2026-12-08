package xaes_test

import (
	"crypto/cipher"
	"crypto/rand"
	"encoding/binary"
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

	// Custom binary record: [version(1) | seq_be64(8) | nonce(24) | ciphertext(N) | tag(16)].
	// NextNonce returns a fresh 24-byte nonce and the pre-expanded 12-byte-nonce
	// AES-GCM instance for N1 = nonce[0:12], avoiding per-record subkey setup.
	const hdrSize = 1 + 8
	payload := []byte("frame body")
	frame := make([]byte, hdrSize+xaes.NonceSize, hdrSize+xaes.NonceSize+len(payload)+xaes.TagSize)
	frame[0] = 1
	binary.BigEndian.PutUint64(frame[1:9], 42)

	var nonce [xaes.NonceSize]byte
	innerAEAD, err := c.NextNonce(&nonce)
	if err != nil {
		panic(err)
	}
	copy(frame[hdrSize:], nonce[:])
	frame = innerAEAD.Seal(frame, nonce[12:24], payload, frame[:hdrSize])

	plain, err := c.Open(nil, frame[hdrSize:hdrSize+xaes.NonceSize], frame[hdrSize+xaes.NonceSize:], frame[:hdrSize])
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

func ExampleCipher_SealWithNonce_chunkedStream() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	// Draw a random 16-byte stream ID (fixing N1 = streamID[0:12] so subkey
	// derivation runs once for the entire stream) and pack (chunkIndex<<1 | final)
	// into nonce[16:24] so all 192 nonce bits are used.
	var streamID [16]byte
	if _, err := rand.Read(streamID[:]); err != nil {
		panic(err)
	}
	chunkNonce := func(index uint64, final bool) [xaes.NonceSize]byte {
		var n [xaes.NonceSize]byte
		copy(n[0:16], streamID[:])
		word := index << 1
		if final {
			word |= 1
		}
		binary.BigEndian.PutUint64(n[16:24], word)
		return n
	}

	aad := []byte("stream-v1")
	sealStream := func(chunks []string) [][]byte {
		if len(chunks) == 0 {
			chunks = []string{""}
		}
		frames := make([][]byte, len(chunks))
		for i, part := range chunks {
			final := i == len(chunks)-1
			hdr := byte(0)
			if final {
				hdr = 1
			}
			n := chunkNonce(uint64(i), final)
			// Frame wire format: [finalFlag(1) | ciphertext || tag(16)].
			// Flipping finalFlag fails AEAD authentication under chunkNonce.
			frames[i] = c.SealWithNonce([]byte{hdr}, n[:], []byte(part), aad)
		}
		return frames
	}

	openStream := func(frames [][]byte) ([]byte, error) {
		var out []byte
		sawFinal := false
		for i, frame := range frames {
			if sawFinal || len(frame) < 1+xaes.TagSize || frame[0] > 1 {
				return nil, xaes.ErrOpen
			}
			final := frame[0] == 1
			n := chunkNonce(uint64(i), final)
			var oerr error
			out, oerr = c.Open(out, n[:], frame[1:], aad)
			if oerr != nil {
				return nil, oerr
			}
			sawFinal = final
		}
		if !sawFinal {
			return nil, xaes.ErrOpen
		}
		return out, nil
	}

	frames := sealStream([]string{"first ", "second ", "final"})
	out, err := openStream(frames)
	if err != nil {
		panic(err)
	}
	// Truncating the final chunk is rejected because sawFinal stays false.
	_, truncErr := openStream(frames[:2])
	fmt.Printf("%s (truncatedRejected=%v)\n", out, errors.Is(truncErr, xaes.ErrOpen))
	// Output:
	// first second final (truncatedRejected=true)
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

func ExampleCipher_AEAD() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	// Pass c.AEAD() to code typed against crypto/cipher.AEAD when messages
	// share a 12-byte N1 prefix (such as a session prefix + counter).
	var aead cipher.AEAD = c.AEAD()
	var nonce [xaes.NonceSize]byte
	if _, err := rand.Read(nonce[0:12]); err != nil {
		panic(err)
	}
	binary.BigEndian.PutUint64(nonce[16:24], 1)

	aad := []byte("session-1")
	ct := aead.Seal(nil, nonce[:], []byte("hello cipher.AEAD"), aad)
	plain, err := aead.Open(nil, nonce[:], ct, aad)
	if err != nil {
		panic(err)
	}
	fmt.Printf("%d/%d %s\n", aead.NonceSize(), aead.Overhead(), plain)
	// Output:
	// 24/16 hello cipher.AEAD
}

func ExampleCipher_OneShotAEAD() {
	key := make([]byte, xaes.KeySize)
	if _, err := rand.Read(key); err != nil {
		panic(err)
	}

	c, err := xaes.New(key)
	if err != nil {
		panic(err)
	}
	defer c.Zero()

	// Pass c.OneShotAEAD() to code typed against crypto/cipher.AEAD when each
	// message uses an independent random 24-byte nonce.
	aead := c.OneShotAEAD()
	nonce := make([]byte, aead.NonceSize())
	if _, err := rand.Read(nonce); err != nil {
		panic(err)
	}

	// Prepend nonce[24] ahead of ciphertext || tag[16].
	packet := aead.Seal(nonce, nonce, []byte("random-nonce packet"), []byte("pkt-v1"))
	plain, err := aead.Open(nil, packet[:aead.NonceSize()], packet[aead.NonceSize():], []byte("pkt-v1"))
	if err != nil {
		panic(err)
	}
	fmt.Println(string(plain))
	// Output:
	// random-nonce packet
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
