package xaes

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"testing"
)

var benchSizes = []struct {
	name  string
	bytes int
}{
	{"0B", 0},
	{"48B", 48},    // pando encrypted meta slot state
	{"64B", 64},    // Raft small command entry
	{"512B", 512},  // typical medium log record
	{"4KiB", 4096}, // pando page / 4 KiB block
	{"64KiB", 65536},
	{"1MiB", 1 << 20}, // OLAP / varve batch
}

//gofresh:pure
func BenchmarkNew(b *testing.B) {
	key := bytes.Repeat([]byte{0x42}, KeySize)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := New(key); err != nil {
			b.Fatal(err)
		}
	}
}

// BenchmarkColdSubkey exercises worst-case N1 subkey cache misses on both
// SealWithNonce and Open by cycling through 1024 distinct N1 prefixes (> 256-slot
// openCache capacity).
//
//gofresh:pure
func BenchmarkColdSubkey(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	const ring = 1024
	const payloadSize = 64
	aad := make([]byte, 36)
	plain := make([]byte, payloadSize)
	nonces := make([][NonceSize]byte, ring)
	cts := make([][]byte, ring)
	for i := 0; i < ring; i++ {
		binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(i+1)*0x9e3779b97f4a7c15)
		binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i+1))
		binary.LittleEndian.PutUint64(nonces[i][16:24], 1)
		cts[i] = c.SealWithNonce(nil, nonces[i][:], plain, aad)
	}

	b.Run("seal/64B", func(b *testing.B) {
		dst := make([]byte, 0, payloadSize+TagSize)
		b.SetBytes(payloadSize)
		b.ReportAllocs()
		for i := 0; b.Loop(); i++ {
			idx := i % ring
			dst = c.SealWithNonce(dst[:0], nonces[idx][:], plain, aad)
		}
	})

	b.Run("open/64B", func(b *testing.B) {
		dst := make([]byte, 0, payloadSize)
		b.SetBytes(payloadSize)
		b.ReportAllocs()
		for i := 0; b.Loop(); i++ {
			idx := i % ring
			if _, err := c.Open(dst[:0], nonces[idx][:], cts[idx], aad); err != nil {
				b.Fatal(err)
			}
		}
	})
}

// BenchmarkNextNonceDirectAEAD benchmarks the zero-copy NextNonce + cipher.AEAD
// caller pattern used by custom frame/meta layouts (e.g. pando).
//
//gofresh:pure
func BenchmarkNextNonceDirectAEAD(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	aad := make([]byte, 42)
	for _, sz := range benchSizes {
		b.Run(sz.name, func(b *testing.B) {
			plain := make([]byte, sz.bytes)
			dst := make([]byte, 0, sz.bytes+TagSize)
			var ns [NonceSize]byte
			if sz.bytes > 0 {
				b.SetBytes(int64(sz.bytes))
			}
			b.ReportAllocs()
			for b.Loop() {
				aead, err := c.NextNonce(&ns)
				if err != nil {
					b.Fatal(err)
				}
				_ = aead.Seal(dst[:0], ns[12:24], plain, aad)
			}
		})
	}
}

//gofresh:pure
func BenchmarkSealAppendNonce(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	aad := make([]byte, 36)

	b.Run("in-place", func(b *testing.B) {
		for _, sz := range benchSizes {
			b.Run(sz.name, func(b *testing.B) {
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
		}
	})

	b.Run("out-of-place", func(b *testing.B) {
		for _, sz := range benchSizes {
			b.Run(sz.name, func(b *testing.B) {
				plain := make([]byte, sz.bytes)
				dst := make([]byte, 0, sz.bytes+Overhead)
				var ns [NonceSize]byte
				if sz.bytes > 0 {
					b.SetBytes(int64(sz.bytes))
				}
				b.ReportAllocs()
				for b.Loop() {
					if _, err := c.SealAppendNonce(dst[:0], plain, aad, &ns); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	})
}

//gofresh:pure
func BenchmarkOpenSuffixNonce(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	aad := make([]byte, 36)

	b.Run("out-of-place", func(b *testing.B) {
		for _, sz := range benchSizes {
			b.Run(sz.name, func(b *testing.B) {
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

	b.Run("in-place", func(b *testing.B) {
		for _, sz := range benchSizes {
			b.Run(sz.name, func(b *testing.B) {
				plain := make([]byte, sz.bytes)
				var ns [NonceSize]byte
				template, err := c.SealAppendNonce(nil, plain, aad, &ns)
				if err != nil {
					b.Fatal(err)
				}
				work := make([]byte, len(template))
				if sz.bytes > 0 {
					b.SetBytes(int64(sz.bytes))
				}
				b.ReportAllocs()
				for b.Loop() {
					copy(work, template)
					if _, err := c.OpenSuffixNonce(work[:0], work, aad); err != nil {
						b.Fatal(err)
					}
				}
			})
		}
	})
}

// BenchmarkOpenMultiPrefix sweeps active N1 prefix counts across and past the
// 256-slot 4-probe openCache capacity knee (1, 8, 32, 64, 128, 256, 512).
//
//gofresh:pure
func BenchmarkOpenMultiPrefix(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	const payloadSize = 512
	aad := make([]byte, 36)
	plain := make([]byte, payloadSize)

	for _, prefixes := range []int{1, 8, 32, 64, 128, 256, 512} {
		b.Run(fmt.Sprintf("prefixes-%d", prefixes), func(b *testing.B) {
			nonces := make([][NonceSize]byte, prefixes)
			cts := make([][]byte, prefixes)
			for i := 0; i < prefixes; i++ {
				binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(i+1)*0x9e3779b97f4a7c15)
				binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i+1))
				binary.LittleEndian.PutUint64(nonces[i][16:24], 1)
				cts[i] = c.SealWithNonce(nil, nonces[i][:], plain, aad)
			}
			dst := make([]byte, 0, payloadSize)
			b.SetBytes(payloadSize)
			b.ReportAllocs()
			for i := 0; b.Loop(); i++ {
				idx := i % prefixes
				if _, err := c.Open(dst[:0], nonces[idx][:], cts[idx], aad); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// BenchmarkParallelScaling verifies lock-free multi-core throughput for
// concurrent SealAppendNonce (atomic sealEpoch counter) and concurrent
// multi-prefix Open (256-slot atomic.Pointer openCache).
//
//gofresh:pure
func BenchmarkParallelScaling(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	aad := make([]byte, 36)

	for _, sz := range []struct {
		name  string
		bytes int
	}{
		{"512B", 512},
		{"4KiB", 4096},
	} {
		b.Run(fmt.Sprintf("seal/%s", sz.name), func(b *testing.B) {
			b.SetBytes(int64(sz.bytes))
			b.ReportAllocs()
			b.RunParallel(func(pb *testing.PB) {
				buf := make([]byte, sz.bytes, sz.bytes+Overhead)
				var ns [NonceSize]byte
				for pb.Next() {
					if _, err := c.SealAppendNonce(buf[:0], buf[:sz.bytes], aad, &ns); err != nil {
						b.Fatal(err)
					}
				}
			})
		})

		b.Run(fmt.Sprintf("open-32prefixes/%s", sz.name), func(b *testing.B) {
			const prefixes = 32
			plain := make([]byte, sz.bytes)
			nonces := make([][NonceSize]byte, prefixes)
			cts := make([][]byte, prefixes)
			for i := 0; i < prefixes; i++ {
				binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(i+1)*0x9e3779b97f4a7c15)
				binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i+1))
				binary.LittleEndian.PutUint64(nonces[i][16:24], 1)
				cts[i] = c.SealWithNonce(nil, nonces[i][:], plain, aad)
			}
			b.SetBytes(int64(sz.bytes))
			b.ReportAllocs()
			b.RunParallel(func(pb *testing.PB) {
				dst := make([]byte, 0, sz.bytes)
				for i := 0; pb.Next(); i++ {
					idx := i & (prefixes - 1)
					if _, err := c.Open(dst[:0], nonces[idx][:], cts[idx], aad); err != nil {
						b.Fatal(err)
					}
				}
			})
		})
	}
}

// BenchmarkSealOneShot benchmarks cache-bypassing one-shot encryption of 64 KiB
// payloads under unique N1 prefixes on every invocation.
//
//gofresh:pure
func BenchmarkSealOneShot(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	const payloadSize = 64 << 10
	aad := make([]byte, 36)
	plain := make([]byte, payloadSize)
	dst := make([]byte, 0, payloadSize+TagSize)
	var nonce [NonceSize]byte
	b.SetBytes(payloadSize)
	b.ReportAllocs()
	for i := uint64(1); b.Loop(); i++ {
		binary.LittleEndian.PutUint64(nonce[0:8], i*0x9e3779b97f4a7c15)
		binary.LittleEndian.PutUint32(nonce[8:12], uint32(i))
		binary.LittleEndian.PutUint64(nonce[16:24], i)
		dst = c.SealOneShot(dst[:0], nonce[:], plain, aad)
	}
}

// BenchmarkOpenOneShot benchmarks cache-bypassing one-shot authenticated
// decryption of 64 KiB payloads under unique N1 prefixes.
//
//gofresh:pure
func BenchmarkOpenOneShot(b *testing.B) {
	c, err := New(bytes.Repeat([]byte{0x42}, KeySize))
	if err != nil {
		b.Fatal(err)
	}
	const ring = 8
	const payloadSize = 64 << 10
	aad := make([]byte, 36)
	plain := make([]byte, payloadSize)
	nonces := make([][NonceSize]byte, ring)
	cts := make([][]byte, ring)
	for i := 0; i < ring; i++ {
		binary.LittleEndian.PutUint64(nonces[i][0:8], uint64(i+1)*0x9e3779b97f4a7c15)
		binary.LittleEndian.PutUint32(nonces[i][8:12], uint32(i+1))
		binary.LittleEndian.PutUint64(nonces[i][16:24], 1)
		cts[i] = c.SealOneShot(nil, nonces[i][:], plain, aad)
	}
	dst := make([]byte, 0, payloadSize)
	b.SetBytes(payloadSize)
	b.ReportAllocs()
	for i := 0; b.Loop(); i++ {
		idx := i & (ring - 1)
		if _, err := c.OpenOneShot(dst[:0], nonces[idx][:], cts[idx], aad); err != nil {
			b.Fatal(err)
		}
	}
}
