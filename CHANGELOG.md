# Changelog

All notable changes to `kiri-runtime` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-31

### Added

- **C / C++20 Core (`include/kiri_runtime.h`, `core/`)**:
  - Stable C11/C++20 ABI (v1) for running KIRI-family quantized models.
  - Static-arena Graph IR executor with zero heap allocations during `kiri_session_run()`.
  - Zero-copy `mmap` loading for `.safetensors` weights and in-memory session loading.
  - Stateful session reset (`kiri_session_reset_state`) and dynamic symbolic shape binding.
  - Cross-platform CPU SIMD acceleration (Apple Silicon NEON, optional x86-64 AVX2/FMA/F16C, scalar fallback) with Apple Accelerate / OpenBLAS support.
  - Optional CUDA (`libkiri_runtime_cuda`) and Apple Metal (`kiri_metal_kernels.metallib`) backends.
  - CMake `GNUInstallDirs` install rules and `find_package(kiri_runtime CONFIG)` package config support.
- **Rust Bindings (`bindings/rust/`)**:
  - `kiri-runtime-sys`: self-contained FFI crate with vendored C++ core sources for standalone builds.
  - `kiri-runtime`: safe, ergonomic Rust API (`KiriSession`, arena stats, dynamic shapes, direct kernel helpers).
- **Python Bindings (`bindings/python/`)**:
  - Platform-tagged wheel distribution bundling native `libkiri_runtime`.
  - Zero-PyTorch runtime (`NativeSession`, `BundleSession`, `plan_static_arena`) requiring only NumPy.
  - Optional `[torch]` extra for PyTorch checkpoint loading, quantized layers, GPU dispatch, and Graph IR export.
- **Web Bindings (`bindings/web/`, `@yieldspace/kiri-runtime`)**:
  - Pure browser ES module package supporting Core WGSL WebGPU and automatic fallback to a freestanding zero-import `WASM32+SIMD128` binary.
  - Single-graph (`KiriWebSession`) and multi-function bundle (`KiriBundleSession`) sessions with TypeScript declarations.
- **Examples & Governance**:
  - Cross-language runnable `examples/` (Python, C11, and Rust) with a pure-NumPy tiny model generator.
  - Apache License 2.0, `SECURITY.md`, `CONTRIBUTING.md`, GitHub issue/PR templates, and CI/release workflows.
