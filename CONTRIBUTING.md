# Contributing to `xaes`

Thank you for considering contributing to `xaes`.

## Prerequisites

- Go `1.27` or newer. `xaes` is pure Go with zero external dependencies, so it builds and tests with `CGO_ENABLED=0` (running `go test -race` requires `CGO_ENABLED=1` and a C compiler).

## Running Checks Locally

```sh
# Format and module tidiness
gofmt -l .
go mod tidy -diff

# Vet across common OS/arch targets
for os in linux darwin freebsd windows; do
  for arch in amd64 arm64; do
    CGO_ENABLED=0 GOOS=$os GOARCH=$arch go vet ./...
  done
done

# Default build tests + race detector
go test -race -count=1 ./...

# Optional amd64 SIMD build (requires amd64 host for execution)
GOEXPERIMENT=simd go vet ./...
GOEXPERIMENT=simd go test -race -count=1 ./...

# Fuzz smoke check
go test -run=^$ -fuzz=FuzzXAESDifferentialAndUntrustedOpen -fuzztime=10s .
```

## Pull Requests

- Keep changes focused and well-tested. Cryptographic and SIMD kernel changes must maintain exact conformance with the C2SP XAES-256-GCM test vectors and independent reference oracle tests.
- Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, `chore:`) so automated releases stay accurate.
- Keep `xaes` free of external dependencies (`go.mod` must remain standard-library only).
- Keep all package-level sentinel errors as immutable string-backed `const` values of type `Error`, and avoid mutable package-level globals.
