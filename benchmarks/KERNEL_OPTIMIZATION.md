# Kernel Optimization Guide (`kiri-runtime` v2)

This guide defines the **file boundaries, verification contract, reproducible benchmark commands, and baseline numbers** so an engineer or autonomous coding agent can optimize CUDA / Metal / CPU kernels safely without touching the v2 C ABI, fusion passes, or language bindings.

---

## 1. File Boundaries

### Safe to Edit (Kernel & Backend Execution Only)
- **NVIDIA CUDA (`sm_75+` / Blackwell `sm_120`)**:
  - `core/backends/cuda/kiri_cuda_kernels_graph.cuh` — CUDA C++17 kernels (`W4`/`W8`/`Dense`/`E8` GEMV & GEMM, Split-K, FWHT, Res+RMS, SwiGLU, RoPE, KV-cache, SDPA, GPU argmax)
  - `core/backends/cuda/kiri_cuda_executor.cu` — `CudaGraphBackend`: load-time GPU weight repacking, L2 persistence pinning, grid/block/Split-K heuristics, `cudaGraph_t` capture/replay, GPU-only `generate()`
- **Apple Silicon Metal (runtime MSL)**:
  - `core/backends/metal/kiri_metal_kernels_src.hpp` — MSL kernel source string (compiled at runtime via `newLibraryWithSource:`)
  - `core/backends/metal/kiri_metal_executor.mm` — `MetalGraphBackend`: zero-copy Unified Memory dispatch, single `MTLCommandBuffer` / `MTLComputeCommandEncoder`
- **CPU (NEON / AVX2 / WASM-SIMD128)**:
  - `core/kiri_cpu_kernels.cpp`

### Do NOT Modify (Unless Fixing a Proven Bug)
- `include/kiri_runtime.h` (frozen v2 C ABI: `KIRI_RUNTIME_ABI_VERSION == 2`)
- `core/graph/kiri_runtime_fusion.hpp` (shared SSA load-time fusion + arena re-plan)
- `bindings/{python,rust,web}/`

---

## 2. Verification Contract (Must Pass After Every Change)

1. **C++ Unit & Parity Tests (`ctest`)**:
   - All applicable tests pass (`Tests A–J` everywhere, `Test K` on macOS Metal, `Test L` on NVIDIA CUDA).
   - `cpu_fallback_ops == 0`, `gpu_ops_dispatched > 0`, `run_alloc_count == 0`.
   - `reset_state()` replay matches step 0 (`< 1e-6`).
   - `kiri_session_generate()` greedy tokens match CPU 100%.
2. **Benchmark Harness (`benchmarks/bench_llm_kernels.py --verify`)**:
   - Exits with code `0` (`BENCH HARNESS OK`).
   - Verifies CPU parity (`max_abs_diff` and `rel_l2`), `cpu_fallback_ops == 0`, `run_alloc_count == 0`, and `generate(16)` exact token match on synthetic 4L LLM and real models.
3. **No Runtime Heap Allocations**:
   - All repacked weights, Split-K partials, and scratch buffers must be allocated once inside `compile()`, never during `run()` or `generate()`.

---

## 3. Build, Verify & Benchmark Commands

### NVIDIA CUDA / RTX 5090 (`sm_120`, CUDA 13.2+)
```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DKIRI_ENABLE_CUDA=ON \
  -DKIRI_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-cuda -j

# 1. C++ parity & CUDA Graph / generate() verification
ctest --test-dir build-cuda --output-on-failure

# 2. Fixed micro + 4L LLM + optional real model benchmark (with JSON report)
PYTHONPATH=bindings/python KIRI_RUNTIME_LIB=build-cuda/libkiri_runtime.so \
  python3 benchmarks/bench_llm_kernels.py \
  --device cuda --suite all \
  --model-dir /path/to/qwen3_0.6b_bundle \
  --warmup 10 --iters 50 \
  --json-out /tmp/bench_cuda.json
```

### Apple Silicon Metal (macOS)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DKIRI_BUILD_TESTS=ON
cmake --build build -j
cp build/libkiri_runtime.dylib bindings/python/kiri_runtime/_lib/libkiri_runtime.dylib

# 1. C++ parity (Tests A-K)
./build/test_kiri_c_api

# 2. Fixed micro + 4L LLM benchmark
python3 benchmarks/bench_llm_kernels.py \
  --device metal --suite all \
  --warmup 5 --iters 20 \
  --json-out /tmp/bench_metal.json
```

---

## 4. Baseline Numbers (2027-01-01, commit `63a5bc2`)

Measured with `benchmarks/bench_llm_kernels.py --dtype f32 --verify`:

### Hardware
- **CUDA**: `NVIDIA GeForce RTX 5090` (`sm_120`, 32,607 MiB, 1,792 GB/s peak DRAM, 96 MB L2, CUDA `13.2.1` / `nvcc 13.2.78`, Docker `mitsume-v0:cu132`)
- **Metal**: `Apple M4` (10-core, 32 GB Unified Memory, ~120 GB/s peak DRAM)

### Isolated Microbenchmarks (`--suite micro`)

| Kernel | Shape (Qwen3-0.6B) | RTX 5090 Med (us) | RTX 5090 GB/s / GF/s | M4 Metal Med (us) | M4 Metal GB/s / GF/s |
|---|---|---:|---:|---:|---:|
| `w4_gemv_qkv` | `1×4096×1024 gs=128` | `21.4` | `105.0 GB/s` / `391.8` | `362.9` | `6.2 GB/s` / `23.1` |
| `w4_gemv_oproj` | `1×1024×2048 gs=128` | `27.7` | `40.7 GB/s` / `151.7` | `449.9` | `2.5 GB/s` / `9.3` |
| `w4_gemv_gateup` | `1×6144×1024 gs=128` | `22.6` | `149.3 GB/s` / `557.2` | `248.4` | `13.6 GB/s` / `50.7` |
| `w4_gemv_down` | `1×1024×3072 gs=128` | `28.4` | `59.4 GB/s` / `221.6` | `390.3` | `4.3 GB/s` / `16.1` |
| `w4_gemv_lmhead` | `1×151936×1024 gs=128` | `158.9` | **`523.9 GB/s`** / `1958.0` | `1038.5` | **`80.2 GB/s`** / `299.6` |
| `w4_gemm_gateup_m64` | `64×6144×1024 gs=128` | `385.9` | `13.4 GB/s` / `2086.8` | `1941.2` | `2.7 GB/s` / `414.8` |
| `w4_gemm_down_m64` | `64×1024×3072 gs=128` | `437.9` | `6.2 GB/s` / `919.5` | `1144.9` | `2.4 GB/s` / `351.7` |
| `w8_gemv_gateup` | `1×6144×1024 gs=128` | `23.1` | `282.0 GB/s` / `544.5` | `257.1` | `25.3 GB/s` / `48.9` |
| `w8_gemm_gateup_m64` | `64×6144×1024 gs=128` | `393.3` | `21.2 GB/s` / `2047.6` | `1960.5` | `4.2 GB/s` / `410.8` |
| `fused_res_rms_m1` | `1×1024` | `30.9` | `0.5 GB/s` | `197.7` | `0.1 GB/s` |
| `fused_res_rms_m64` | `64×1024` | `142.3` | `5.6 GB/s` | `229.5` | `3.4 GB/s` |
| `fused_swiglu_m1` | `1×3072` | `21.9` | `1.7 GB/s` | `180.0` | `0.2 GB/s` |
| `fused_swiglu_m64` | `64×3072` | `247.1` | `9.5 GB/s` | `280.2` | `8.4 GB/s` |
| `gqa_sdpa_kv128` | `H=16 H_kv=8 Dh=128 kv=128` | `113.8` | `9.4 GB/s` | `305.1` | `3.5 GB/s` |
| `gqa_sdpa_kv1024` | `H=16 H_kv=8 Dh=128 kv=1024` | `568.5` | `14.8 GB/s` | `914.5` | `9.2 GB/s` |

*(Note: Single-op microbenchmarks include host Python/C++ dispatch + sync latency of ~20 us on CUDA and ~180 us on Metal; always judge end-to-end wins using `--suite llm` and `--suite model`.)*

### End-to-End Suites

| Suite | Backend | `ops` | `step_loop` med / min | `generate` | `max_diff` | `allocs` |
|---|---|---:|---:|---:|---:|---:|
| Synthetic 4L Qwen3-geom W4 | RTX 5090 CUDA | `107→67` | **`0.288 ms`** / `0.216 ms` (`3,468.9 tok/s`) | **`8.20 ms`** / 32 tok (`3,903.4 tok/s`, `0.234 ms/step`) | `1.34e-5` | `0` |
| Synthetic 4L Qwen3-geom W4 | Apple M4 Metal | `107→67` | `1.223 ms` / `1.028 ms` (`817.4 tok/s`) | `39.01 ms` / 32 tok (`820.2 tok/s`, `1.115 ms/step`) | `7.63e-6` | `0` |
| `Qwen3-0.6B` (`qwen3_0.6b_bundle`) | RTX 5090 CUDA | `878→586` | **`3.134 ms`** / `1.988 ms` (`319.1 tok/s`) | **`175.05 ms`** / 64 tok (`365.6 tok/s`, `2.613 ms/step`) | `1.16e-4` | `0` |

---

## 5. Highest-Leverage Optimization Roadmap

### RTX 5090 / CUDA (`core/backends/cuda/`)
1. **Load-time GPU weight repacking in `CudaGraphBackend::compile()`** (currently `repacked_bytes = 536.6 MB` on `Qwen3-0.6B` vs `309 MB` safetensors — check deduplication of horizontal-fused vs raw weights first, then repack W4 weights into warp-coalesced / bit-interleaved layout for 128-bit `uint4` loads without nibble-shuffle stalls).
2. **W4/W8 GEMV (`M == 1`) → 60–80% DRAM bandwidth (target `w4_gemv_lmhead` 524 → 1,200+ GB/s)**:
   - Use `lop3` / FP16x2 fast INT4→FP16/FP32 dequant (e.g., Marlin / ExLlamaV2 trick with `0x64006400` magic bias).
   - Process 2–4 output rows per warp to reuse `x` in registers and avoid extra `splitk_reduce` kernel launches on small `N`.
   - Use `cp.async` or L1/shared-memory caching for `x` across warps; keep `split_k == 1` when `N` saturates 170 SMs.
3. **Eliminate per-step host sync & reduce `step_loop` overhead on `Qwen3-0.6B`**:
   - Avoid copying the entire 608 KB `logits` tensor D2H on every step when only argmax is needed, or use pinned host staging (`cudaHostAlloc`).
   - Fuse `kv_cache_update` + `rope` or eliminate redundant intermediate sync/memcopies inside `cudaGraph_t`.
4. **W4/W8 GEMM (`M >= 16`)**:
   - Upgrade from `wmma` 16×16×16 (`~2 TFLOP/s` on `M=64`) to multi-stage `cp.async` + `mma.sync.aligned.m16n8k16` (or Blackwell `sm_120` tensor ops) with register-level dequant.
5. **Elementwise / Norm / SDPA**:
   - Vectorize `kiri_cuda_fused_swiglu` (`float4`) and `kiri_cuda_fused_residual_rms_norm` (`float4`, fewer blocks/barriers) — currently `5.6–9.5 GB/s` at `M=64`.
   - Tune `kiri_cuda_sdpa_splitkv` / online softmax (`kv_len=1024` is currently `568.5 us / 14.8 GB/s`) with vectorized `float4` loads across `Dh=128`.

### Apple Silicon Metal (`core/backends/metal/`)
1. **GQA SDPA (`kv_len=1024`: `914.5 us / 9.2 GB/s`)**: split-KV online softmax + `float4`/`half4` loads.
2. **W4/W8 GEMM (`M=64`: `1,941 us / 415 GF/s`)**: `simdgroup_half8x8` / `simdgroup_float8x8` tiled kernels with on-the-fly dequant in threadgroup memory.
3. **W4/W8 GEMV (`M=1`)**: `uchar4`/`uint4` coalesced loads + multiple rows per simdgroup (currently `w4_gemv_lmhead` is `80.2 GB/s` / 67% peak — good baseline for smaller matrices too).
