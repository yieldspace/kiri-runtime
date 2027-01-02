# kiri-runtime

**English** | [日本語](README_JA.md)

[![Live Demo: GitHub Pages](https://img.shields.io/badge/Live%20Demo-WebGPU%20Playground-6366f1.svg)](https://yieldspace.github.io/kiri-runtime/#demo)
[![PyPI: kiri-runtime](https://img.shields.io/badge/PyPI-kiri--runtime-3776ab.svg)](https://pypi.org/project/kiri-runtime/)
[![WASM: 0 Imports](https://img.shields.io/badge/WASM32%2BSIMD128-0%20Imports-emerald.svg)](bindings/web/dist/kiri_runtime.wasm)
[![WebGPU: Core WGSL](https://img.shields.io/badge/WebGPU-Core%20WGSL%20(No%20Extensions)-38bdf8.svg)](bindings/web/src/kernels.wgsl)
[![Static arena](https://img.shields.io/badge/Memory-Static%20arena-brightgreen.svg)](#why-kiri-runtime)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Zero-dependency, static-arena inference runtime for KIRI-compressed models — running LLMs, streaming ASR, and neural TTS across C/C++20, CUDA, Apple Metal, Rust, NumPy-only Python, and Web browsers (Core WebGPU + 0-import WASM32+SIMD128).**

> **Live Browser Playground (0 install, 100% local):**
> Try **Qwen3-0.6B** shrunk from **1.2 GB FP16 → 309 MB (3.9× smaller)** with Thinking Mode (`/think` ↔ `/no_think`), live telemetry HUD (`0` heap allocs), WebGPU ↔ WASM switching, and offline Cache API support at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)**.

<!-- Tip: Replace this comment with a 10–15s GIF or screenshot of the browser WebGPU playground HUD (309 MB · ~100 tok/s · 0 allocs). -->

---

## Verified Benchmarks

Measured on NVIDIA RTX 5090 (Native CUDA Graph, `sm_120`, CUDA 13.2) and Chrome on Apple Silicon M4 (Core WebGPU + 0-import WASM, zero server round-trips):

| Workload | Model Bundle | Backends | Speed | Static Arena | `run()` Heap Allocs |
|---|---|---|---|---:|---:|
| **Autoregressive LLM** | **Qwen3-0.6B** (`1.2 GB FP16 → 309 MB`, **3.9× smaller** · 151,936 vocab · [HF Bundle](https://huggingface.co/yieldspace/qwen3-0.6b-kiri)) | Native CUDA (`RTX 5090`) / Core WebGPU (Browser) | **2,556 tok/s** (RTX 5090 CUDA Graph, `0.374 ms/step`) · **~100 tok/s** (Chrome WebGPU) | `28.0 MB` | **`0`** |
| **Streaming Speech ASR** | **Haas-ja v1.5** (Japanese & JA/EN code-switching) | Chrome Hybrid WebGPU Encoder + WASM Decoder (`Apple M4`) | **RTF 0.360×** (2.78× real-time · `415 ms/chunk`) | `47.1 MB` | **`0`** |

---

## Try It in 30 Seconds

### 1. In Your Browser (Zero Install)

Open **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)** and click **Load Model**, or serve [`site/`](site/index.html) locally:

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/site/#demo
```

### 2. Locally in Python (NumPy Only, Zero PyTorch)

Run the same 28-layer, 151,936-vocab **Qwen3-0.6B** bundle (`yieldspace/qwen3-0.6b-kiri`, ~309 MB, auto-downloaded on first run) with token-by-token streaming — see [examples/qwen3/](examples/qwen3/):

```bash
pip install kiri-runtime   # NumPy only (or from checkout: pip install ./bindings/python)

# Fast answer (no thinking)
python3 examples/qwen3/run_qwen3.py --no-think --prompt "Which is larger: 9.11 or 9.9? Explain concisely."

# Enable Thinking Mode (<think>...</think>) or interactive chat
python3 examples/qwen3/run_qwen3.py --prompt "Write a concise Rust dot product function."
python3 examples/qwen3/run_qwen3.py --interactive
```

---

## How `kiri` and `kiri-runtime` Fit Together

```text
  PyTorch Model ──► [ kiri ] (compress, quantize, loop-fold, C++23 IR opt)
                       │
                       ▼  kiri_graph.json + model.safetensors
                    [ kiri-runtime ] (this repo: C++20 / CUDA / Metal / Rust / Python / WebGPU / WASM)
```

- Want to **compress, quantize, or compile** your own PyTorch model into a KIRI bundle? Start with **[`yieldspace/kiri`](https://github.com/yieldspace/kiri)**.
- Want to **embed or run** KIRI bundles with minimal memory and zero framework overhead? **You are in the right place.**

---

## Why `kiri-runtime`?

Most inference stacks ship gigabytes of framework dependencies, allocate dynamic tensors on every forward pass, or rely on browser-specific WebGPU extensions. **`kiri-runtime`** takes the opposite approach:

- **Static activation arena & predictable memory reuse**: Sessions reserve an activation arena and kernel scratch space on load. `scratch_bytes` reports temporary buffer capacity outside the arena, and `run_alloc_count` counts native kernel buffer growths, WASM allocator calls, or WebGPU buffer allocations during the last `run()` (Python/JS host objects and driver-internal allocations are outside its scope).
- **Freestanding WASM (0 Host Imports) + Core WebGPU**: Runs natively on browser GPUs using pure Core WGSL (`requiredFeatures: []`, including 3D workgroup tiling for 150k+ vocabulary LLMs) and falls back automatically to a single `WASM32+SIMD128` binary compiled directly from the C++20 core — zero external JS dependencies, zero host imports, and zero bytes sent to a server.
- **One Bundle, Multi-Function & Multi-Modal**: A single `kiri_graph.json` + zero-copy `model.safetensors` bundle (with automatic shared-weight deduplication) powers autoregressive LLMs, streaming ASR, neural TTS vocoders, and vision models — routing each function to its best backend (e.g., WebGPU for heavy encoders, WASM for low-latency decoders).
- **No Framework Lock-In**: Embed one C++20 core through a stable C11 ABI (`include/kiri_runtime.h`), safe Rust crates (`bindings/rust`), lightweight **NumPy-only Python** (`bindings/python`, PyTorch optional), or zero-dependency browser ES modules (`@yieldspace/kiri-runtime`), with bit-consistent outputs across targets.
- **Reproducible & Auditable**: The checked-in WASM binary rebuilds bit-for-bit deterministically from source (`bindings/web/scripts/build_wasm.py`) with zero private dependencies.

### Cross-Platform Backends

| Target | Backends | Requirements |
|---|---|---|
| **Web (Browser)** | Core WGSL WebGPU (`requiredFeatures: []`) + freestanding `WASM32+SIMD128` fallback | Modern browser with WebGPU and/or WASM SIMD128 (Chrome, Edge, Safari, Firefox) |
| **Python** | Native C ABI via `ctypes` (optional PyTorch CUDA / Metal kernels & Graph IR exporter) | Python ≥ 3.10, NumPy ≥ 1.24 (optional `[torch]`: PyTorch ≥ 2.2, `safetensors` ≥ 0.4) |
| **Rust** | Safe wrapper over the C++20 static-arena core (`kiri-runtime` + `kiri-runtime-sys`) | Rust toolchain (`cargo`), CMake or C++20 compiler |
| **C / C++20** | SIMD (Apple NEON, x86-64 AVX2/FMA/F16C) + Apple Accelerate / OpenBLAS, CUDA, Metal | CMake ≥ 3.18, C++20 compiler (Clang / GCC / MSVC) |

---

## Integration Guides

### Web (Browser WebGPU & WASM32+SIMD128)

`@yieldspace/kiri-runtime` (`bindings/web`) is a pure browser ES module package using standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).

```js
import { KiriBundleSession, KiriWebSession } from "@yieldspace/kiri-runtime";

// Multi-function Graph IR bundle (e.g., Qwen3-0.6B or streaming ASR)
const bundle = await KiriBundleSession.load(
  "model/kiri_graph.json",
  "model/model.safetensors",
  { backend: "auto" } // Core WebGPU with automatic 0-import WASM fallback
);
await bundle.runPipeline(
  { input_ids: { data: BigInt64Array.from(promptIds, BigInt), shape: [1, promptIds.length] } },
  { maxTokens: 160, onToken: (id, stats) => console.log(id, `${stats.tokPerSec.toFixed(1)} tok/s`) }
);
bundle.destroy();

// Run only the default function of a bundle
const manifest = await (await fetch("model/kiri_graph.json")).json();
const graphJson = manifest.functions[manifest.default_function];
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();
const session = await KiriWebSession.load(graphJson, weightsBuf, { backend: "auto" });
session.setInput("x", inputFloat32Array, [1, 16, 1024]);
await session.run();
const output = await session.getOutput("y");
session.destroy();
```

<details>
<summary>Rebuild WASM bit-for-bit & run browser verification suite</summary>

```bash
python3 bindings/web/scripts/build_wasm.py
python3 -m http.server 8080
# Open http://127.0.0.1:8080/bindings/web/tests/browser_test.html in Chrome/Edge/Safari/Firefox
```

</details>

### Python (NumPy-Only Runtime + Optional PyTorch Exporter)

```bash
pip install kiri-runtime            # Lightweight runtime (NumPy only)
# or from source:
pip install ./bindings/python
```

```python
import kiri_runtime as kr

# Single-function bundle
with kr.Session.load("model/kiri_graph.json", "model/model.safetensors") as sess:
    outputs = sess.run({"x": input_np})
    print(sess.arena_stats())

# Multi-function Graph IR bundle (LLMs, streaming ASR, TTS)
with kr.Session.load("bundle/kiri_graph.json") as bundle:
    result = bundle.run_pipeline({"input_ids": prompt_ids}, max_tokens=128)
```

Pass all inputs to `Session.run` (or `reuse_inputs=True` to reuse inputs from the last successful run). Use separate sessions for concurrent requests, and call `reset_state()` after a failure that modified the KV cache.

<details>
<summary>Exporting a PyTorch model directly with <code>kiri-runtime[torch]</code></summary>

```bash
pip install "kiri-runtime[torch]"   # or: pip install "./bindings/python[torch]"
```

```python
import kiri_runtime as kr

kr.export_kiri_bundle(
    {"main": {"model": model.eval(), "example_inputs": (example_input,)}},
    out_dir="exported",
)
```

</details>

### Rust

Add `kiri-runtime` as a git/workspace dependency or test locally from the repository root (`cargo test --workspace`):

```rust
use kiri_runtime::Session;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sess = Session::load("model/kiri_graph.json", "model/model.safetensors")?;
    let input_data = vec![0.5f32, -0.25, 1.0, -0.75];
    sess.set_input_f32("x", &input_data, &[1, 4])?;
    sess.run()?;

    let (output, shape) = sess.output_f32("y")?;
    println!("output shape={:?}, len={}", shape, output.len());
    Ok(())
}
```

Direct low-level kernel functions and stateful session control (`reset_state`, `output_i64`) are also exported from the `kiri_runtime` crate.

### C / C++20

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

<details>
<summary>C11 API example &amp; CPU/BLAS build flags</summary>

On x86-64, `KIRI_ENABLE_AVX2=AUTO` checks CPU and OS support at runtime (`ON` requires AVX2, FMA, and F16C; `OFF` disables those kernels). CMake enables a linkable CBLAS by default (`-DKIRI_ENABLE_BLAS=OFF` to disable). Check `kiri_cpu_features()` for the active implementation. Existing build directories keep their cached AVX2 setting; reconfigure with `-DKIRI_ENABLE_AVX2=AUTO` and rebuild to adopt runtime dispatch. For a two-core starting point, try `KIRI_CPU_THREADS=2 OPENBLAS_NUM_THREADS=1 ./build/bench_native` and divide cores across processes.

```c
#include "kiri_runtime.h"
#include <stddef.h>
#include <stdio.h>

int main(void) {
    KiriSession* sess = kiri_session_load("model/kiri_graph.json", "model/model.safetensors");
    if (!sess) return 1;

    static const float input_data[4] = {0.5f, -0.25f, 1.0f, -0.75f};
    const int64_t shape[] = {1, 4};
    if (kiri_session_set_input_f32(sess, "x", input_data, shape, 2) != KIRI_OK) {
        kiri_session_free(sess);
        return 1;
    }
    if (kiri_session_run(sess) != KIRI_OK) {
        kiri_session_free(sess);
        return 1;
    }

    const float* out_ptr = NULL;
    int64_t out_shape[KIRI_MAX_RANK];
    int out_ndim = 0;
    if (kiri_session_get_output_f32(sess, "y", &out_ptr, out_shape, &out_ndim) == KIRI_OK) {
        printf("output[0] = %.6f\n", out_ptr[0]);
    }

    kiri_session_free(sess);
    return 0;
}
```

</details>

---

## Model Bundles & Examples

Sessions accept two files:

- **`model.safetensors`**: Standard `safetensors` weight file for a KIRI-family model (with automatic pointer-based shared-weight deduplication).
- **`kiri_graph.json`**: KIRI Graph IR manifest (`functions`, `default_function`, `pipeline`, `metadata`) describing model inputs, outputs, and execution graphs.

### Cross-Language Tiny Parity Example (Python, C11, Rust)

For a zero-download offline parity check across all native bindings (also verified in CI):

```bash
python3 examples/generate_tiny_model.py
python3 examples/python/run_tiny.py
cc -std=c11 -O2 -Iinclude examples/c/run_tiny.c -Lbuild -lkiri_runtime -Wl,-rpath,"$(pwd)/build" -o /tmp/run_tiny_c && /tmp/run_tiny_c examples/tiny_model
cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny -- examples/tiny_model
```

<details>
<summary>Advanced: Trellis projections, Zipf embeddings &amp; kernel benchmarks</summary>

Use `export_kiri_bundle` with a `TrellisVQLinear` or `ZipfMixedEmbedding` from [KIRI](https://github.com/yieldspace/kiri). Zipf graphs require a runtime with `zipf_embedding` support; older runtimes reject the operator at load time.

- Projections with the same input and rotation can share one FP32 Walsh–Hadamard transform. CPU, WASM, and CUDA can also group compatible projections into a single dispatch. Sparse outliers and embedded low-rank corrections use the original input.
- Zipf stores two compressed tables and one `int32[V]` row map: a nonnegative entry selects a hot row, and a negative entry selects cold row `~entry`. When only the sum is needed, the two lookups write to disjoint rows with no dense vocabulary matrix.
- WebGPU runs `ih4` projections, including sparse outliers. With `backend: "auto"`, graphs that use `gauss_inv` or embed low-rank weights directly in `trellis_linear` use WASM. Exported low-rank branches can run as separate linear operations on WebGPU.
- Native CPU inference uses floating-point activations by default. Set `KIRI_TRELLIS_INT8=1` before the first run to opt into **approximate** per-group activation quantization for eligible single-row `ih4` projections on Arm dot-product or x86 AVX-VNNI CPUs (this can change tokens; verify quality on your own inputs).

With PyTorch and KIRI installed, compare single-row and batched inference against reference outputs:

```bash
python3 tools/bench_trellis_backends.py --devices cpu,cuda --ms 1,64
# On Apple Silicon:
python3 tools/bench_trellis_backends.py --devices cpu,metal --ms 1,64
```

</details>

---

## Running All Tests

```bash
# C / C++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure

# Rust
cargo test --workspace

# Python (lightweight without PyTorch + full with PyTorch + multi-function bundles)
PYTHONPATH=bindings/python python3 bindings/python/tests/test_no_torch.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_python_runtime.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_bundle.py

# Web Browser (open http://127.0.0.1:8080/bindings/web/tests/browser_test.html)
python3 -m http.server 8080
```

## Contributing & Security

- See [CONTRIBUTING.md](CONTRIBUTING.md) for development workflow and pull request guidelines.
- See [SECURITY.md](SECURITY.md) for vulnerability reporting and security guidance when handling untrusted model bundles.
- See [CHANGELOG.md](CHANGELOG.md) for release notes.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).

<sub>*KIRI stands for **K**eep **I**nvariant **R**otated **I**ntervention.*</sub>
