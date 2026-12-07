# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in `xaes` — especially issues involving:

- C2SP XAES-256-GCM subkey derivation, nonce-epoch generation/rotation, or GCM authentication
- AVX2 / AVX-512 `GOEXPERIMENT=simd` kernel correctness, register cleanup, or buffer-overlap handling
- Lifecycle teardown (`Zero`) or key-material retention

please report it privately via **GitHub Security Advisories** ("Report a vulnerability" in the repository's Security tab) rather than opening a public issue.

Please include:

- A clear description of the issue and its security impact
- Minimal reproduction steps, a Go test, or a fuzz corpus input
- Affected version / commit SHA, CPU architecture, `GOEXPERIMENT` settings, and Go version

We will acknowledge receipt promptly, coordinate a fix and regression test, and credit reporters if desired once the fix is released.

## Supported Versions

During pre-`v1.0` development (`v0.x`), security fixes are applied to the `main` branch and released in the next `v0.x` tag.
