# Changelog

All notable changes to `kiri-runtime` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.5.0] - 2027-01-02

### Added

- **5-Backend Lossless Self-Speculative Decoding (CPU, Metal, CUDA, WASM, WebGPU)**:
  - Hardware-accelerated batched verification (`M=2..8`) across Apple Metal (`simdgroup_float8x8` AMX `kiri_w4_gemm_m8`), ARM64 NEON CPU (`unpack_w4_tile` + inline scale loading), NVIDIA CUDA (`uint4`-packed `kiri_cuda_w4_vector_gemv_mn`), freestanding WASM32+SIMD128 (`kiri_session_generate_speculative` + `kiri_session_kv_truncate`), and Core WebGPU (`_kvTruncateWebGPU` + `_generateSpeculativeAsync`).
  - Adaptive N-gram gating and rolling neural draft EMA/cooldown controller in `core/kiri_graph_executor.cpp` and `bindings/web/src/graph_session.mjs`.
- **4K Context & Quantized Paged KV Cache Across Samples & Python `Session`**:
  - Added `max_context_length` and `prefill_chunk_size` runtime context rewriting to `Session.load` / `Session.from_memory`, upgraded `examples/qwen3/run_qwen3.py` and the interactive Web demo (`site/`) to 4,096 context (up to 3,072 generated tokens) with INT8/INT4 Paged KV selector.
- Export `ZipfMixedEmbedding` as two compressed `zipf_embedding` lookups with a shared row map. Fuse their sum when the partial results are private.
- Support optional `KIRI_TRELLIS_INT8=1` activation quantization for single-row ih4 projections on compatible native CPUs.

### Changed

- **Fast Single-Slab WebGPU Paged / Quantized KV (`bindings/web/src/paged_kv.mjs`, `webgpu_graph.mjs`)**:
  - Replaced per-page `GPUBuffer` fragmentation with power-of-two growing single-slab KV pools (1 SDPA dispatch per layer at all context lengths up to 4K+).
  - Vectorized `u32`-word coalesced INT8 (4 elems/word) and INT4 (16-elem group per lane) KV decoding in `sdpa_decode_op` with zero per-element divisions.
  - Enabled full `DECODE_INLINE` fusion (`Q/K RMSNorm + RoPE + INT8/INT4 KV Commit + SDPA` in one kernel) up to 4,032 tokens, making 2,000-token Chrome WebGPU decoding **1.20×–1.27× faster than FP32 Dense** (`63.8 tok/s` INT8 / `60.0 tok/s` INT4 vs `50.2 tok/s` FP32) while using **7.8×–10.7× less VRAM**.
- Share Trellis rotations and group compatible projections. Pack code streams for coalesced CUDA loads, specialize Metal kernels by bit width and vectorize CPU and WASM decoding.
- Keep Trellis rotations in FP32. Apply embedded low-rank and sparse corrections before the activation and residual on CPU and CUDA.
- Run ih4 Trellis projections on WebGPU and split weights and temporary buffers at device binding limits. Reduce WASM code size by optimizing graph loading for size.

### Fixed

- Normalized function subgraphs inside Graph IR v2 bundles (`bindings/web/src/bundle_session.mjs`, `bindings/python/kiri_runtime/ir/session.py`) so stale inner `version: 1` stamps no longer fail WASM/C++ loading, and updated the Web site Self-Test graph to `version: 2` and Laya demo to the new `147 MB` (5.5×) bundle.
- Export low-rank corrections with FP16 factors and FP32 inputs using the same dtype conversion as the layer.

## [0.4.0] - 2027-01-02

### Breaking Changes

- **Single Canonical `Session` & Graph IR**: Unified `NativeSession` and `BundleSession` into a single `kiri_runtime.Session`, removed legacy `kiri_structure.json` / `io/checkpoint.py` / `io/vault.py`, and retired single-function Graph IR v1 in favor of the canonical multi-function Graph IR format (`kiri_graph.json` + `model.safetensors`).

### Added

- **Native Graph IR Export for Loop-Folded Models (`kiri_runtime.ir.exporter`)**:
  - Added first-class leaf tracing for `QuantizedLowRankLinear` (packed INT4 → `w4_linear`, INT8 → `w8_linear`, single or causal 2-anchor multi-base) and `DiagonalAdaptedLoopLinear` (`mul`/`add` double-sided diagonal scaling), plus seamless tracing of `SharedLoopBlock` / `SharedLoopSubBlock`.
  - Uses existing runtime ops with zero new opcodes and automatic pointer-based base weight deduplication in `model.safetensors`.

### Fixed

- **`CrossResidualLinear.dequantize_weight()`**: Preserved `base` weight device when dequantizing on CUDA/MPS instead of raising a `cuda:0` vs `cpu` device mismatch error.
- **Versioned Naming Cleanup**: Renamed `test_bundle_v2.py` → `test_bundle.py` and cleaned versioned identifiers across C++ core, Rust vendor sync, Python tests, and docs.

## [0.3.1] - 2027-01-01

### Added

- **Metal `simdgroup_float8x8` Trellis GEMM (`kiri_trellis_gemm_mma`)**: Accelerated `trellis_linear` (`ih4`) for `M >= 16` (`(tile_n & 31) == 0`), cutting `4096×1024 M=64` latency on Apple M4 from `1.984 ms` to `1.372–1.428 ms` (~1.4× speedup) with `0.000e+00` Graph IR parity (`Test N.3` `M=16`).
- **CUDA Warp-Level Split-K Tensor Core Trellis GEMM (`kiri_cuda_trellis_gemm_mma`)**: Replaced shared-memory `BM=16, BN=64, BK=16` with warp-level split-K `BM=16, BN=16, BK=16` (zero K-loop `__syncthreads()`, zero weight shared memory, `__shfl_sync` redistribution, `float4`/`uint2` vector loads, and `__byte_perm`/`__hsub2` unpack). On RTX 5090 (`M=64`), `1024×1024` dropped to **`0.103 ms`** (vs E8 `0.131 ms`, **0.79×**, `err=1.97e-06`) and `4096×1024` dropped to **`0.212 ms`** (vs E8 `0.238 ms`, **0.89×**, `err=2.15e-06`).

### Changed

- **CPU `kiri_cpu_kernels.cpp`**: Removed unused `#if KIRI_AVX2` `use_m1_q15` block and kept the faster direct FP32 `vfmaq_f32` path on ARM64 NEON.

### Fixed

- **`tests/test_c_api.cpp` (`Test N.3`)**: Passed explicit `KIRI_BACKEND_CPU` session options for `s_cpu` so CPU-vs-direct parity tests never accidentally select Metal/CUDA.

## [0.3.0] - 2027-01-01

### Added

- **KIRI-Trellis v1 Multi-Backend Runtime (`trellis_linear`)**:
  - Portable procedural codebook & bitstream decoder (`core/kiri_trellis_decode.hpp`) supporting `ih4` (0-byte inline ALU) and `gauss_inv` (Acklam Φ⁻¹), `L ∈ {10, 11, 12, 14}`, `k_bits ∈ {2..6}`, `tile_n`, `uint8_row`/`f16` scales, FWHT rotation, and CSR sparse outliers.
  - Added `KIRI_DTYPE_U16 = 9` and C ABI entrypoints `kiri_cpu_trellis_dequant_rows`, `kiri_cpu_trellis_linear`, and `kiri_cpu_fwht_trellis_linear`.
  - **CPU NEON/AVX2 Optimizations**: Contiguous column-major tile dequantization + `CblasNoTrans` SGEMM for `M >= 16` (**14.5× speedup** at `1024×1024 M=64` on Apple M4) and zero-heap register-resident `M=1` GEMV with compact `int8_t` LUT (**3.42× speedup** on ARM64 NEON, `0.038 ms` on Linux x86_64 AVX2).
  - **Metal & CUDA Split-K K-Parallel Kernels**: Added `gemv_kpar` (`M <= 4`) and shared-memory `sx[8][64]` `gemm_kpar` (`M > 4`) across both Apple Silicon Metal (**1.75–2.28× faster**) and NVIDIA CUDA SM 120 (**up to 8.25× faster** on RTX 5090 `M=1` at `0.040 ms`, `0.000e+00` CPU vs GPU parity).
  - Added WebGPU/WASM `trellis_linear` support and Python exporter/backend bindings.
  - Added portable multi-backend benchmark `tools/bench_trellis_backends.py` and expanded `Test N` in `tests/test_c_api.cpp` (golden vectors + non-divisible shapes + CPU/Metal/CUDA Graph IR parity for `M=1/4/16`).

### Fixed

- **CUDA `kiri_cuda_executor.cu`**: Removed misplaced duplicate `case OpKind::TrellisLinear` inside `can_execute()`, switched `apply_act_dev` → `apply_act_d`, and fixed `__CUDA_ARCH__` guards inside `__host__ __device__` helpers in `kiri_trellis_decode.hpp`.
- **Packaging & Vendoring**: Added `core/kiri_trellis_decode.hpp` to `scripts/sync_vendor.py`, Python `setup.py` / `cpu_backend.py`, and Rust `kiri-runtime-sys/build.rs`.

## [0.2.2] - 2027-01-01

### Added

- **WebGPU Long-Context & Paged KV Cache**: Split graph loading and tiled attention across bounded buffers (`webgpu_graph.mjs`, `paged_kv.mjs`, `graph_common.mjs`, `context.mjs`) with a smaller staged browser package (`build_package.mjs`).
- **CPU Optimizations**: Overlap-save `Conv1d(K=7)`, BLAS-3 pointwise `Conv1d`/`Conv2d`, Winograd/polyphase `ConvTranspose1d`, automatic L2-resident temporal chunking, and NEON/AVX2 `Snake1d`.
- **Interactive Demos**: Added Laya Typed-Decisions (`choice`/`score`/`noul`) alongside Qwen3-0.6B in the redesigned GitHub Pages demo.

### Fixed

- **WASM32 64-bit `naive_bytes`**: Allow diagnostic `naive_bytes` above 4 GiB when the planned static arena fits in WASM32 memory.
- **macOS Rust Builds**: Disable ARM64 SME streaming codegen for `-nodefaultlibs` Rust static source builds (Apple Accelerate handles AMX/SME BLAS-3), linking `libclang_rt.osx` only when reusing prebuilt SME archives.
- **Security Policy**: Standardized `SECURITY.md` on private GitHub Security Advisories.

## [0.2.1] - 2027-01-01

### Fixed

- **Windows MSVC Build**: Matched `KIRI_EXPORT` DLL export/import linkage with `KIRI_RT_API` on `_WIN32`, added `<malloc.h>` for `_aligned_malloc` / `_aligned_free`, and printed CMake `stdout` alongside `stderr` on failure in `bindings/python/setup.py`.
- **Release Pipeline**: Switched macOS jobs to `macos-latest`, targeted `manylinux_2_28` (skipping 32-bit `manylinux_i686`), packaged Rust crates with `cargo package --workspace --no-verify`, and added index-propagation retries when publishing `kiri-runtime` after `kiri-runtime-sys`.

## [0.2.0] - 2027-01-01

### Breaking Changes

- **C ABI v2 (`KIRI_RUNTIME_ABI_VERSION == 2`)**: Unified device selection (`cpu` / `cuda` / `metal`), expanded session stats, and native `generate()` API across C, Rust, Python, and Web bindings.

### Added

- **Native GPU Backends**:
  - Apple Silicon Metal Graph Executor with native E8 (`k=2..6`), `e8_embedding`, `snake1d`, `concat`, `pad`, and `constant` kernels.
  - NVIDIA CUDA Graph Executor (`sm_120` CUDA 13.2 verified on RTX 5090; Qwen3-0.6B `2,556 tok/s`, `0` fallbacks, `0` runtime allocations).
- **Quantized & Graph Ops**:
  - E8 `k=5/6` zero-LUT decode and `uint8_row` (`scale_row`) per-row scales across CPU, Metal, and CUDA.
  - Native `e8_embedding`, `snake1d`, `pad` (all 4 modes), `sin`/`cos`, and `constant` ops, plus dynamic reshape, `>8`-input concat, and static slice-1 fixes.
- **Performance & Tooling**:
  - SSA load-time fusion & arena replan, quantized weight sharing across backends, batched CBLAS FP32 `Conv1d`, fused WebGPU graph ops with streaming bundle weights, and updated `WASM32+SIMD128` binary.
  - LLM kernel optimization harness (`benchmarks/bench_llm_kernels.py`) and PyPI Trusted Publishing.

### Fixed

- Unified Python, Rust, and Web/WASM bindings (including C11 example) on ABI v2.
- Fixed Metal BF16 scales, alignment, zero-scale root-shell handling, partial E8 blocks, integer KV data, orthogonal broadcasts, and fused epilogue ordering (`fused_act` before `fused_res` with `res_alpha`).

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
