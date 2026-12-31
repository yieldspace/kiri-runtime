# Contributing to kiri-runtime

Thank you for your interest in contributing to `kiri-runtime`!

## Prerequisites

Depending on which components you modify, install the following toolchains:

- **C / C++ core**: CMake >= 3.18 and a C++20 compiler (Clang, GCC, or MSVC).
  On Linux, `libopenblas-dev` and `pkg-config` are recommended for BLAS-3 acceleration.
- **Rust bindings**: Rust stable toolchain (`cargo`, `rustfmt`, `clippy`).
- **Python bindings**: Python >= 3.10 and `numpy>=1.24` (plus optional `torch>=2.2`,
  `safetensors>=0.4`, and `pytest>=7.4` for full tests).
- **Web / WASM bindings**: Node.js >= 20 (for packaging checks), a modern browser
  (for `browser_test.html`), and LLVM `clang++` + `wasm-ld` with `wasm32` target
  (to rebuild `bindings/web/dist/kiri_runtime.wasm`).

## Building & Testing Locally

### 1. C / C++ Core

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

To enable x86_64 AVX2/FMA/F16C instructions for local tuning (disabled by default for
portable distribution binaries):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKIRI_ENABLE_AVX2=ON
```

To verify install rules:

```bash
cmake --install build --prefix /tmp/kiri-install-test
```

### 2. Rust Workspace

```bash
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

### 3. Python Package

Editable install (fast local iteration):

```bash
pip install --no-build-isolation --no-deps -e bindings/python
```

Run tests (lightweight zero-PyTorch suite, full PyTorch suite, and bundle v2 suite):

```bash
python3 bindings/python/tests/test_no_torch.py
python3 bindings/python/tests/test_python_runtime.py
python3 bindings/python/tests/test_bundle_v2.py
```

Build a platform-specific wheel:

```bash
python3 -m build --wheel bindings/python
```

### 4. Web / WASM Package

Rebuild the freestanding `WASM32+SIMD128` binary after modifying C++ core files:

```bash
python3 bindings/web/scripts/build_wasm.py
```

Keep `bindings/web/src/` strictly browser-only (no Node.js or Deno imports/APIs).

### 5. Cross-Language Examples

```bash
python3 examples/generate_tiny_model.py
python3 examples/python/run_tiny.py
cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny
```

## Vendor & License Sync Rule

To guarantee standalone `crates.io` packaging and per-package Apache 2.0 license
compliance, `bindings/rust/kiri-runtime-sys/vendor/` and per-binding `LICENSE` files
are kept synchronized with the canonical root sources via `scripts/sync_vendor.py`.

Whenever you modify any file in `include/`, `core/`, or the root `LICENSE`, run:

```bash
python3 scripts/sync_vendor.py
```

CI enforces synchronization with:

```bash
python3 scripts/sync_vendor.py --check
```

## Pull Request Checklist

- [ ] Code builds cleanly and all relevant C++, Rust, Python, and Web tests pass
- [ ] `python3 scripts/sync_vendor.py --check` passes
- [ ] If C++ core files changed, `bindings/web/dist/kiri_runtime.wasm` is rebuilt (if applicable)
- [ ] `cargo fmt --all -- --check` and `cargo clippy --workspace --all-targets -- -D warnings` pass
- [ ] `bindings/web/src/` contains zero Node.js or Deno APIs
- [ ] Documentation and examples are updated for any public API changes
- [ ] No temporary build artifacts, large weight files, or secrets are staged

## License

By contributing to `kiri-runtime`, you agree that your contributions will be licensed
under the [Apache License, Version 2.0](LICENSE).
