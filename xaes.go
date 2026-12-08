// Package xaes implements C2SP XAES-256-GCM (https://c2sp.org/XAES-256-GCM)
// extended-nonce authenticated encryption in pure Go with zero external
// dependencies.
//
// Each [Cipher] wraps a 256-bit master key and provides:
//
//   - [Cipher.SealAppendNonce] and [Cipher.OpenSuffixNonce] for automatic
//     192-bit nonce generation and a self-contained ciphertext || tag || nonce
//     wire format.
//   - [Cipher.NextNonce] for zero-allocation encryption into custom wire
//     layouts via the returned 12-byte-nonce [cipher.AEAD].
//   - [Cipher.SealWithNonce] and [Cipher.Open] for explicit 24-byte nonces
//     backed by a per-Cipher 256-slot lock-free subkey cache.
//   - [Cipher.SealOneShot] and [Cipher.OpenOneShot] for single-use random
//     nonces that bypass the subkey cache.
//   - [Cipher.AEAD] and [Cipher.OneShotAEAD] for adapting a Cipher to standard
//     library [cipher.AEAD] consumers (24-byte nonce, 16-byte tag).
//   - [Cipher.Zero] for concurrency-safe, fail-closed teardown.
//
// When built with GOEXPERIMENT=simd on amd64, xaes accelerates subkey
// derivation and AES-256-GCM bulk encryption/decryption with runtime-dispatched
// AVX-512 and AVX2 (VAES + VPCLMULQDQ) kernels, falling back automatically to
// Go's standard library crypto/aes + crypto/cipher implementation when built
// without GOEXPERIMENT=simd, under GODEBUG=simd=0, or on CPUs without VAES and
// VPCLMULQDQ.
//
// Applications supply their own wire framing and domain-separated additional
// authenticated data (AAD). Because XAES-256-GCM (like AES-GCM) is not
// key-committing on its own, protocols that require key commitment should
// authenticate an explicit key-commitment value alongside their ciphertext.
package xaes

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/rand"
	"encoding/binary"
	"fmt"
	"io"
	"sync"
	"sync/atomic"
	"unsafe"
)

const (
	// KeySize is the required byte length of an XAES-256-GCM master key (256 bits).
	KeySize = 32

	// NonceSize is the byte length of an XAES-256-GCM nonce (192 bits:
	// 96-bit subkey derivation prefix N1 || 96-bit AES-GCM nonce N2).
	NonceSize = 24

	// TagSize is the byte length of the AES-GCM authentication tag (128 bits).
	TagSize = 16

	// Overhead is the combined byte length of TagSize + NonceSize (40 bytes)
	// for wire formats that store ciphertext || tag[16] || nonce[24].
	Overhead = TagSize + NonceSize

	openCacheSlots = 256
)

// Error is an immutable sentinel error returned by package xaes.
type Error string

// Error implements the error interface.
func (e Error) Error() string { return string(e) }

const (
	// ErrInvalidKeySize reports a master key whose length is not KeySize (32 bytes).
	ErrInvalidKeySize Error = "xaes: invalid key size"

	// ErrInvalidNonceSize reports a nonce whose length is not NonceSize (24 bytes).
	ErrInvalidNonceSize Error = "xaes: invalid nonce size"

	// ErrOpen reports ciphertext authentication failure or truncated trailer input.
	ErrOpen Error = "xaes: message authentication failed"

	// ErrZeroed reports an operation attempted on a Cipher after Zero.
	ErrZeroed Error = "xaes: cipher has been zeroed"
)

type cachedGCM struct {
	n1   [12]byte
	aead cipher.AEAD
}

type sealEpoch struct {
	n1    [12]byte
	fixed [4]byte
	aead  cipher.AEAD
	seq   atomic.Uint64
}

// Cipher is a concurrent-safe XAES-256-GCM instance keyed by one 256-bit
// master key. All mutable subkey-cache and nonce-epoch state is scoped to the
// Cipher value (zero mutable package-level globals).
type Cipher struct {
	backend    atomic.Pointer[cipherBackend]
	randReader io.Reader

	sealMu    sync.Mutex
	sealCur   atomic.Pointer[sealEpoch]
	openCache [openCacheSlots]atomic.Pointer[cachedGCM]
}

// New constructs an XAES-256-GCM Cipher from a 32-byte master key, deriving
// the CMAC subkey K1 in constant time and initializing the first CSPRNG seal
// epoch. The caller's key slice is never mutated or retained, and the temporary
// master-key buffer is zeroed after key schedule expansion.
func New(key []byte) (*Cipher, error) {
	return newWithRand(key, rand.Reader)
}

func newWithRand(key []byte, rr io.Reader) (*Cipher, error) {
	if len(key) != KeySize {
		return nil, fmt.Errorf("%w: got %d bytes, want %d", ErrInvalidKeySize, len(key), KeySize)
	}
	var keyCopy [KeySize]byte
	copy(keyCopy[:], key)
	defer clear(keyCopy[:])

	c := &Cipher{randReader: rr}
	b := &cipherBackend{}
	b.initBackend(&keyCopy)
	c.backend.Store(b)
	if err := c.rotateSealEpoch(nil); err != nil {
		return nil, err
	}
	return c, nil
}

func (c *Cipher) deriveSubkey(n1 [12]byte) [KeySize]byte {
	return c.backend.Load().deriveSubkey(n1)
}

func (c *Cipher) newGCM(n1 [12]byte) cipher.AEAD {
	return c.backend.Load().newGCM(n1)
}

func doubleBlockGF128(l [16]byte) [16]byte {
	var k1 [16]byte
	var carry byte
	for i := 15; i >= 0; i-- {
		b := l[i]
		k1[i] = (b << 1) | carry
		carry = b >> 7
	}
	k1[15] ^= carry * 0x87
	return k1
}

func deriveK1FromBlock(block cipher.Block) [16]byte {
	var l [16]byte
	block.Encrypt(l[:], l[:])
	return doubleBlockGF128(l)
}

func deriveSubkeyScalar(block cipher.Block, k1 [16]byte, n1 [12]byte) [KeySize]byte {
	var buf [64]byte // [0:16]=m1, [16:32]=m2, [32:64]=kx
	buf[1] = 0x01
	buf[2] = 'X'
	copy(buf[4:16], n1[:])
	buf[16+1] = 0x02
	buf[16+2] = 'X'
	copy(buf[16+4:16+16], n1[:])
	for i := 0; i < 16; i++ {
		buf[i] ^= k1[i]
		buf[16+i] ^= k1[i]
	}
	block.Encrypt(buf[32:48], buf[0:16])
	block.Encrypt(buf[48:64], buf[16:32])
	kx := [KeySize]byte(buf[32:64])
	clear(buf[:])
	return kx
}

type stdlibAEAD struct {
	cipher.AEAD
}

func (s *stdlibAEAD) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	out, err := s.AEAD.Open(dst, nonce, ciphertext, additionalData)
	if err != nil {
		return nil, ErrOpen
	}
	return out, nil
}

// newStdlibGCM expands a 256-bit subkey into a standard-library AES-256-GCM
// instance and wipes kx. Because kx has static type *[32]byte, aes.NewCipher
// cannot fail with KeySizeError. cipher.NewGCM only fails if GODEBUG=fips140=only
// forbids caller-supplied nonces, in which case nil dereference at first use
// surfaces immediately without dead error branches.
func newStdlibGCM(kx *[KeySize]byte) cipher.AEAD {
	sub, _ := aes.NewCipher(kx[:])
	clear(kx[:])
	gcm, _ := cipher.NewGCM(sub)
	return &stdlibAEAD{AEAD: gcm}
}

func newStdlibOneShotGCM(block cipher.Block, k1 [16]byte, n1 [12]byte) cipher.AEAD {
	kx := deriveSubkeyScalar(block, k1, n1)
	sub, _ := aes.NewCipher(kx[:])
	clear(kx[:])
	gcm, _ := cipher.NewGCM(sub)
	return gcm
}

func openSlotProbes(n1 [12]byte) [4]uint32 {
	w0 := binary.LittleEndian.Uint32(n1[0:4])
	w1 := binary.LittleEndian.Uint32(n1[4:8])
	w2 := binary.LittleEndian.Uint32(n1[8:12])
	h := w0 ^ (w1 * 0x9e3779b1) ^ (w2 * 0x85ebca6b)
	h ^= h >> 16
	h *= 0x7feb352d
	h ^= h >> 15
	s0 := h & (openCacheSlots - 1)
	// Odd step is coprime to power-of-two openCacheSlots, guaranteeing 4 distinct slots.
	step := ((h >> 8) | 1) & (openCacheSlots - 1)
	s1 := (s0 + step) & (openCacheSlots - 1)
	s2 := (s1 + step) & (openCacheSlots - 1)
	s3 := (s2 + step) & (openCacheSlots - 1)
	return [4]uint32{s0, s1, s2, s3}
}

func (c *Cipher) cacheGCM(prefix [12]byte, aead cipher.AEAD) {
	c.sealMu.Lock()
	defer c.sealMu.Unlock()
	c.cacheGCMLocked(prefix, aead)
}

func (c *Cipher) cacheGCMLocked(prefix [12]byte, aead cipher.AEAD) {
	if c.backend.Load() == nil {
		return
	}
	slots := openSlotProbes(prefix)
	entry := &cachedGCM{n1: prefix, aead: aead}
	target := slots[prefix[0]&3]
	for _, s := range slots {
		if c.openCache[s].Load() == nil {
			target = s
			break
		}
	}
	c.openCache[target].Store(entry)
}

func (c *Cipher) rotateSealEpoch(prev *sealEpoch) error {
	c.sealMu.Lock()
	defer c.sealMu.Unlock()
	b := c.backend.Load()
	if b == nil {
		return ErrZeroed
	}
	if cur := c.sealCur.Load(); cur != prev {
		return nil
	}
	var rnd [16]byte
	if _, err := io.ReadFull(c.randReader, rnd[:]); err != nil {
		return fmt.Errorf("xaes: generate nonce epoch: %w", err)
	}
	ep := &sealEpoch{}
	copy(ep.n1[:], rnd[0:12])
	copy(ep.fixed[:], rnd[12:16])
	ep.aead = b.newGCM(ep.n1)
	c.sealCur.Store(ep)
	c.cacheGCMLocked(ep.n1, ep.aead)
	return nil
}

// Zero permanently disables c, atomically detaching its master key schedule,
// active nonce-epoch sealer, and all 256 cached subkey schedules so c retains
// no references to key material. Zero is idempotent and safe for concurrent
// use with all Cipher methods: subsequent calls to Open, OpenOneShot,
// OpenSuffixNonce, NextNonce, SealAppendNonce, and the Open method of AEAD or
// OneShotAEAD return ErrZeroed, while subsequent calls to SealWithNonce,
// SealOneShot, and the Seal method of AEAD or OneShotAEAD panic.
func (c *Cipher) Zero() {
	c.sealMu.Lock()
	defer c.sealMu.Unlock()
	c.sealCur.Store(nil)
	c.backend.Store(nil)
	for i := range c.openCache {
		c.openCache[i].Store(nil)
	}
}

// NextNonce mints a fresh, collision-free 192-bit XAES-256-GCM nonce into *dst
// (96-bit CSPRNG subkey prefix N1 || 32-bit CSPRNG fixed IV prefix || 64-bit
// strictly increasing per-epoch counter in [1, 2^32], rotating (N1, fixed)
// automatically after 2^32 invocations) and returns the pre-expanded AES-GCM
// instance for N1 so callers with custom wire layouts can invoke
// aead.Seal(dst, nonce[12:24], plaintext, aad) with zero allocations.
// It returns ErrZeroed if c has been zeroed.
func (c *Cipher) NextNonce(dst *[NonceSize]byte) (cipher.AEAD, error) {
	for {
		ep := c.sealCur.Load()
		if ep == nil {
			return nil, ErrZeroed
		}
		seq := ep.seq.Add(1)
		if seq <= 1<<32 {
			copy(dst[0:12], ep.n1[:])
			copy(dst[12:16], ep.fixed[:])
			binary.LittleEndian.PutUint64(dst[16:24], seq)
			return ep.aead, nil
		}
		if err := c.rotateSealEpoch(ep); err != nil {
			return nil, err
		}
	}
}

func (c *Cipher) gcmForPrefix(prefix [12]byte) cipher.AEAD {
	return c.gcmForPrefixWithBackend(c.backend.Load(), prefix)
}

func (c *Cipher) gcmForPrefixWithBackend(b *cipherBackend, prefix [12]byte) cipher.AEAD {
	slots := openSlotProbes(prefix)
	for _, s := range slots {
		if cur := c.openCache[s].Load(); cur != nil && cur.n1 == prefix {
			return cur.aead
		}
	}
	aead := b.newGCM(prefix)
	c.cacheGCM(prefix, aead)
	return aead
}

// SealWithNonce encrypts and authenticates plaintext with an explicit 24-byte
// nonce per C2SP XAES-256-GCM, appending ciphertext || tag[16] to dst and
// returning the updated slice. Like cipher.AEAD.Seal, SealWithNonce panics if
// len(nonce) != NonceSize, if c has been zeroed, or if dst has sufficient
// capacity and the appended output invalidly overlaps plaintext or overlaps
// additionalData. To reuse plaintext's storage for the encrypted output, pass
// plaintext[:0] as dst (or dst = buf[:hdr] with plaintext at buf[hdr:]).
// Otherwise dst's remaining capacity must not overlap plaintext or
// additionalData.
func (c *Cipher) SealWithNonce(dst, nonce, plaintext, additionalData []byte) []byte {
	b := c.backend.Load()
	if b == nil {
		panic(ErrZeroed.Error())
	}
	if len(nonce) != NonceSize {
		panic("xaes: incorrect nonce length given to SealWithNonce")
	}
	gcm := c.gcmForPrefixWithBackend(b, [12]byte(nonce))
	return gcm.Seal(dst, nonce[12:24], plaintext, additionalData)
}

// Open authenticates and decrypts ciphertext (carrying a trailing 16-byte GCM
// tag) using the 24-byte XAES-256-GCM nonce and additionalData, appending the
// plaintext to dst. To reuse ciphertext's storage for the decrypted output,
// pass ciphertext[:0] as dst (or dst = buf[:hdr] with ciphertext at buf[hdr:]).
// Otherwise dst's remaining capacity must not overlap ciphertext or
// additionalData (invalid overlap with the written output panics). Even if Open
// fails with ErrOpen, dst's remaining capacity up to the plaintext length may
// be overwritten and zeroed. It returns ErrZeroed if c has been zeroed,
// ErrInvalidNonceSize if len(nonce) != NonceSize, and ErrOpen if authentication
// fails.
func (c *Cipher) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	b := c.backend.Load()
	if b == nil {
		return nil, ErrZeroed
	}
	if len(nonce) != NonceSize {
		return nil, ErrInvalidNonceSize
	}
	gcm := c.gcmForPrefixWithBackend(b, [12]byte(nonce))
	out, err := gcm.Open(dst, nonce[12:24], ciphertext, additionalData)
	if err != nil {
		return nil, ErrOpen
	}
	return out, nil
}

// SealOneShot encrypts and authenticates plaintext with an explicit 24-byte
// nonce per C2SP XAES-256-GCM, appending ciphertext || tag[16] to dst and
// returning the updated slice without reading or populating the subkey cache.
// Like SealWithNonce, SealOneShot panics if c has been zeroed, if
// len(nonce) != NonceSize, or if dst has sufficient capacity and the appended
// output invalidly overlaps plaintext or overlaps additionalData. To reuse
// plaintext's storage for the encrypted output, pass plaintext[:0] as dst (or
// dst = buf[:hdr] with plaintext at buf[hdr:]). Otherwise dst's remaining
// capacity must not overlap plaintext or additionalData.
//
// SealOneShot is intended for single-use-nonce payloads (such as large stream
// frames with random 192-bit nonces) whose 96-bit N1 prefix will not repeat and
// would otherwise evict reusable entries from the subkey cache.
func (c *Cipher) SealOneShot(dst, nonce, plaintext, additionalData []byte) []byte {
	b := c.backend.Load()
	if b == nil {
		panic(ErrZeroed.Error())
	}
	if len(nonce) != NonceSize {
		panic("xaes: incorrect nonce length given to SealOneShot")
	}
	return b.sealOneShot(dst, (*[NonceSize]byte)(nonce), plaintext, additionalData)
}

// OpenOneShot authenticates and decrypts ciphertext (carrying a trailing
// 16-byte GCM tag) using the 24-byte XAES-256-GCM nonce and additionalData,
// appending the plaintext to dst without reading or populating the subkey
// cache. To reuse ciphertext's storage for the decrypted output, pass
// ciphertext[:0] as dst (or dst = buf[:hdr] with ciphertext at buf[hdr:]).
// Otherwise dst's remaining capacity must not overlap ciphertext or
// additionalData (invalid overlap with the written output panics). Even if
// OpenOneShot fails with ErrOpen, dst's remaining capacity up to the plaintext
// length may be overwritten and zeroed. It returns ErrZeroed if c has been
// zeroed, ErrInvalidNonceSize if len(nonce) != NonceSize, and ErrOpen if
// authentication fails.
func (c *Cipher) OpenOneShot(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	b := c.backend.Load()
	if b == nil {
		return nil, ErrZeroed
	}
	if len(nonce) != NonceSize {
		return nil, ErrInvalidNonceSize
	}
	return b.openOneShot(dst, (*[NonceSize]byte)(nonce), ciphertext, additionalData)
}

type cachedAEAD struct{ c *Cipher }

func (a cachedAEAD) NonceSize() int { return NonceSize }
func (a cachedAEAD) Overhead() int  { return TagSize }
func (a cachedAEAD) Seal(dst, nonce, plaintext, additionalData []byte) []byte {
	return a.c.SealWithNonce(dst, nonce, plaintext, additionalData)
}
func (a cachedAEAD) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	return a.c.Open(dst, nonce, ciphertext, additionalData)
}

type oneShotAEAD struct{ c *Cipher }

func (a oneShotAEAD) NonceSize() int { return NonceSize }
func (a oneShotAEAD) Overhead() int  { return TagSize }
func (a oneShotAEAD) Seal(dst, nonce, plaintext, additionalData []byte) []byte {
	return a.c.SealOneShot(dst, nonce, plaintext, additionalData)
}
func (a oneShotAEAD) Open(dst, nonce, ciphertext, additionalData []byte) ([]byte, error) {
	return a.c.OpenOneShot(dst, nonce, ciphertext, additionalData)
}

// AEAD returns a standard [cipher.AEAD] view of c with NonceSize() == 24 and
// Overhead() == 16 (TagSize), delegating Seal and Open to [Cipher.SealWithNonce]
// and [Cipher.Open].
//
// Use AEAD when integrating with APIs typed against [cipher.AEAD] whose 24-byte
// nonces reuse 96-bit N1 prefixes across messages (such as a per-stream prefix
// paired with a message counter) so subkey derivation is amortized through c's
// 256-slot cache. For independent random 24-byte nonces per message, prefer
// [Cipher.OneShotAEAD] so single-use prefixes do not evict cached subkeys.
// Panics if c is nil.
func (c *Cipher) AEAD() cipher.AEAD {
	if c == nil {
		panic("xaes: nil Cipher")
	}
	return cachedAEAD{c: c}
}

// OneShotAEAD returns a standard [cipher.AEAD] view of c with NonceSize() == 24
// and Overhead() == 16 (TagSize), delegating Seal and Open to
// [Cipher.SealOneShot] and [Cipher.OpenOneShot] without reading or populating
// c's subkey cache.
//
// Use OneShotAEAD when integrating with APIs typed against [cipher.AEAD] that
// generate a fresh random 24-byte nonce for every message. Panics if c is nil.
func (c *Cipher) OneShotAEAD() cipher.AEAD {
	if c == nil {
		panic("xaes: nil Cipher")
	}
	return oneShotAEAD{c: c}
}

// SealAppendNonce mints a fresh 24-byte nonce via NextNonce, seals plaintext
// with additionalData, and appends ciphertext[len(plaintext)] || tag[16] ||
// nonce[24] onto dst. Passing a non-nil caller-owned nonceScratch avoids
// escaping a 24-byte nonce buffer across the cipher.AEAD interface call, while
// passing nil is valid and allocates temporary scratch. When nonceScratch !=
// nil, cap(dst)-len(dst) >= len(plaintext)+Overhead, and plaintext aliases
// dst[len(dst):], encryption executes in place with zero allocations. Otherwise
// dst's remaining capacity must not overlap plaintext or additionalData: when
// dst has sufficient capacity, invalid overlap with the appended output
// (including the trailing 24-byte nonce) panics. Returns ErrZeroed if c has
// been zeroed.
func (c *Cipher) SealAppendNonce(dst, plaintext, additionalData []byte, nonceScratch *[NonceSize]byte) ([]byte, error) {
	if c.sealCur.Load() == nil {
		return nil, ErrZeroed
	}
	avail := cap(dst) - len(dst)
	hasCap := avail >= Overhead && avail-Overhead >= len(plaintext)
	if hasCap {
		outFull := dst[len(dst) : len(dst)+len(plaintext)+Overhead]
		if inexactOverlap(outFull, plaintext) || anyOverlap(outFull, additionalData) {
			panic("xaes: invalid buffer overlap")
		}
	}
	ns := nonceScratch
	if ns == nil {
		ns = new([NonceSize]byte)
	}
	gcm, err := c.NextNonce(ns)
	if err != nil {
		return nil, err
	}
	if !hasCap {
		need := len(dst) + len(plaintext) + Overhead
		grown := make([]byte, len(dst), need)
		copy(grown, dst)
		dst = grown
	}
	out := gcm.Seal(dst, ns[12:24], plaintext, additionalData)
	out = append(out, ns[:]...)
	return out, nil
}

// OpenSuffixNonce authenticates and decrypts sealed (formatted as
// ciphertext || tag[16] || nonce[24]) with additionalData and appends the
// plaintext onto dst. Passing dst = sealed[:0] (or dst = buf[:hdr] with sealed
// at buf[hdr:]) decrypts in place with zero allocations. Otherwise dst's
// remaining capacity must not overlap sealed's ciphertext||tag prefix or
// additionalData (invalid overlap with the written output panics). Even if
// OpenSuffixNonce fails with ErrOpen, dst's remaining capacity up to the
// plaintext length may be overwritten and zeroed. Returns ErrZeroed if c has
// been zeroed, or ErrOpen on truncated input or authentication failure.
func (c *Cipher) OpenSuffixNonce(dst, sealed, additionalData []byte) ([]byte, error) {
	if c.backend.Load() == nil {
		return nil, ErrZeroed
	}
	if len(sealed) < Overhead {
		return nil, ErrOpen
	}
	ctEnd := len(sealed) - NonceSize
	return c.Open(dst, sealed[ctEnd:], sealed[:ctEnd], additionalData)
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
