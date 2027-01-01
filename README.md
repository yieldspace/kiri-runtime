# kiri-runtime

**English** | [日本語](README_JA.md)

[![Live Demo: GitHub Pages](https://img.shields.io/badge/Live%20Demo-WebGPU%20Playground-6366f1.svg)](https://yieldspace.github.io/kiri-runtime/#demo)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![WASM: 0 Imports](https://img.shields.io/badge/WASM32%2BSIMD128-0%20Imports-emerald.svg)](bindings/web/dist/kiri_runtime.wasm)
[![WebGPU: Core WGSL](https://img.shields.io/badge/WebGPU-Core%20WGSL%20(No%20Extensions)-38bdf8.svg)](bindings/web/src/kernels.wgsl)
[![Static arena](https://img.shields.io/badge/Memory-Static%20arena-brightgreen.svg)](#why-kiri-runtime)

**KIRI** (**K**eep **I**nvariant **R**otated **I**ntervention) — the standalone inference runtime with a static activation arena for **KIRI-family quantized models**, running seamlessly across **C/C++20**, **Rust**, **Python**, and **Web browsers (Core WebGPU & zero-import WASM32+SIMD128)**.

> **Live Browser Playground**: Try **Qwen3-0.6B** shrunk from **1.2 GB FP16 → 309 MB (3.9× smaller)** with Thinking Mode (`/think` ↔ `/no_think`), live telemetry HUD, WebGPU ↔ WASM switching, and offline Cache API support — 100% locally in your browser at **[https://yieldspace.github.io/kiri-runtime/](https://yieldspace.github.io/kiri-runtime/)**. To preview locally:
> ```bash
> python3 -m http.server 8000
> # Open http://127.0.0.1:8000/site/
> ```

---

## Why `kiri-runtime`?

Most inference stacks ship gigabytes of framework dependencies, allocate dynamic tensors every forward pass, or rely on browser-specific WebGPU extensions. **`kiri-runtime`** takes the opposite approach:

- **Memory reuse**. Sessions reserve an activation arena and kernel scratch space on load. `scratch_bytes` measures temporary buffer capacity outside the arena. `run_alloc_count` counts native kernel buffer growths, WASM allocator calls, or WebGPU buffer allocations in the last run. Python and JavaScript objects and driver allocations are outside its scope.
- **Freestanding WASM (0 Host Imports) + Core WebGPU**: Runs natively on browser GPUs using pure Core WGSL (`requiredFeatures: []`, including 3D workgroup tiling for 150k+ vocabulary LLMs) and falls back automatically to a single `WASM32+SIMD128` binary compiled directly from the C++20 core — zero external JS dependencies, zero host imports, and zero bytes sent to a server.
- **One Bundle, Multi-Function & Multi-Modal**: A single `kiri_graph.json` (Multi-Function Graph IR v2) + zero-copy `model.safetensors` bundle (with automatic shared-weight deduplication) powers autoregressive LLMs, streaming speech recognition (ASR), neural TTS vocoders, and vision models — routing each function to its optimal backend (e.g., WebGPU for heavy encoders, WASM for low-latency decoders).
- **No Framework Lock-In**: Embed one C++20 core through a stable C11 ABI (`include/kiri_runtime.h`), safe Rust crates (`bindings/rust`), lightweight **NumPy-only Python** (`bindings/python`, PyTorch optional), or zero-dependency browser ES modules (`bindings/web`), with bit-consistent outputs across targets.
- **Reproducible & Auditable**: The checked-in WASM binary rebuilds bit-for-bit deterministically from source (`bindings/web/scripts/build_wasm.py`), with zero private or undocumented dependencies.

---

## Verified Benchmarks

Measured on NVIDIA RTX 5090 (Native CUDA Graph, `sm_120`, CUDA 13.2) and Chrome on Apple Silicon M4 (Core WebGPU + 0-import WASM, zero server round-trips):

| Workload | Model Bundle | Backends | Speed | Static Arena | `run()` Heap Allocs |
|---|---|---|---|---:|---:|
| **Autoregressive LLM** | **Qwen3-0.6B** (`1.2 GB FP16 → 309 MB`, **3.9× smaller** · 151,936 vocab · [HF Bundle](https://huggingface.co/yieldspace/qwen3-0.6b-kiri)) | Native CUDA (`RTX 5090`) / Core WebGPU (Browser) | **2,556 tok/s** (RTX 5090 CUDA Graph, `0.374 ms/step`) · **~100 tok/s** (Chrome WebGPU) | `28.0 MB` | **`0`** |
| **Streaming Speech ASR** | **Haas-ja v1.5** (Japanese & JA/EN code-switching) | Chrome Hybrid WebGPU Encoder + WASM Decoder (`Apple M4`) | **RTF 0.360×** (2.78× real-time · 415 ms/chunk) | `47.1 MB` | **`0`** |

---

## Cross-Platform Backends & Requirements

| Target | Backends | Requirements |
|---|---|---|
| **C / C++20** | SIMD (Apple NEON, x86-64 AVX2/FMA/F16C) + Apple Accelerate / OpenBLAS, CUDA, Metal | CMake ≥ 3.18, C++20 compiler (Clang / GCC / MSVC) |
| **Rust** | Safe wrapper over the C++20 static-arena core (`kiri-runtime` + `kiri-runtime-sys`) | Rust toolchain (`cargo`), CMake or C++20 compiler |
| **Python** | Native C ABI via `ctypes` (optional PyTorch CUDA / Metal kernels & Graph IR exporter) | Python ≥ 3.10, NumPy ≥ 1.24 (optional `[torch]`: PyTorch ≥ 2.2, `safetensors` ≥ 0.4) |
| **Web (Browser)** | Core WGSL WebGPU + automatic freestanding `WASM32+SIMD128` fallback | Modern browser with WebGPU and/or WASM SIMD128 (Chrome, Edge, Safari, Firefox) |

---

## Installation & Quick Start

### C / C++

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

On x86-64, `KIRI_ENABLE_AVX2=AUTO` checks CPU and OS support at runtime. `ON` requires AVX2, FMA and F16C. `OFF` disables those kernels. CMake enables a linkable CBLAS by default. Pass `-DKIRI_ENABLE_BLAS=OFF` to disable it. Check `kiri_cpu_features()` for the active implementation.

Existing build directories keep their cached AVX2 setting. To adopt runtime dispatch, configure with `-DKIRI_ENABLE_AVX2=AUTO` and rebuild. For a two-core starting point, try `KIRI_CPU_THREADS=2 OPENBLAS_NUM_THREADS=1 ./build/bench_native`. Measure single-token and longer inputs separately. If you run multiple processes, divide the available cores among them.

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

### Rust

Add `kiri-runtime` as a git/workspace dependency or test locally from the repository root:

```bash
cargo test --workspace
```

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

### Python

Install the lightweight runtime (**NumPy only**, no PyTorch required):

```bash
pip install ./bindings/python
```

```python
import kiri_runtime as kr

# Single-function Graph IR v1 session
with kr.Session.load("model/kiri_graph.json", "model/model.safetensors") as sess:
    outputs = sess.run({"x": input_np})
    print(sess.arena_stats())

# Multi-Function Graph IR v2 bundle (LLMs, streaming ASR, TTS)
with kr.Session.load("bundle/kiri_graph.json") as bundle:
    result = bundle.run_pipeline({"input_ids": prompt_ids}, max_tokens=128)
```

Pass all inputs to `Session.run`. To reuse inputs from the last successful run, pass `reuse_inputs=True`. Use separate sessions for concurrent requests. Call `reset_state()` after a failure that modified the KV cache.

Or install with optional PyTorch support for checkpoint loading, GPU kernels (CUDA / Metal), and graph export:

```bash
pip install "./bindings/python[torch]"
```

```python
import kiri_runtime as kr

model = kr.load("path/to/checkpoint", device="cpu", model_fn=build_model)
kr.export_kiri_graph(model, (example_input,), out_dir="exported")
```

### Web (Browser WebGPU & WASM32+SIMD128)

`@yieldspace/kiri-runtime` (`bindings/web`) is a pure browser ES module package using standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).

```js
import { KiriBundleSession, KiriWebSession } from "@yieldspace/kiri-runtime";

// Multi-Function Graph IR v2 bundle (e.g., Qwen3-0.6B or streaming ASR)
const bundle = await KiriBundleSession.load(
  "model/kiri_graph.json",
  "model/model.safetensors",
  { backend: "auto" } // Core WebGPU with automatic WASM fallback
);
await bundle.runPipeline(
  { input_ids: { data: BigInt64Array.from(promptIds, BigInt), shape: [1, promptIds.length] } },
  { maxTokens: 160, onToken: (id, stats) => console.log(id, `${stats.tokPerSec.toFixed(1)} tok/s`) }
);
bundle.destroy();

// Or single-function Graph IR v1 session
const graphJson = await (await fetch("model/kiri_graph.json")).json();
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();
const session = await KiriWebSession.load(graphJson, weightsBuf, { backend: "auto" });
session.setInput("x", inputFloat32Array, [1, 16, 1024]);
await session.run();
const output = await session.getOutput("y");
session.destroy();
```

To rebuild the WebAssembly binary from the C++20 core (requires Clang with `wasm32` target) or open the browser verification suite:

```bash
python3 bindings/web/scripts/build_wasm.py
python3 -m http.server 8080
# Open http://127.0.0.1:8080/bindings/web/tests/browser_test.html in Chrome/Edge/Safari/Firefox
```

---

## Examples

### Qwen3-0.6B Local Chat (`yieldspace/qwen3-0.6b-kiri`)

Run a real 28-layer, 151,936-vocab **Qwen3-0.6B** bundle shrunk from **1.2 GB FP16 → 309 MB (3.9× smaller, no PyTorch required)** with token-by-token streaming. See the [Qwen3 example](examples/qwen3/).

```bash
pip install ./bindings/python   # NumPy only (optional: `pip install tokenizers` for faster tokenization)

# Auto-downloads yieldspace/qwen3-0.6b-kiri on first run (~309 MB)
python3 examples/qwen3/run_qwen3.py --no-think --prompt "Which is larger: 9.11 or 9.9? Explain concisely."

# Enable Thinking Mode (<think>...</think>) or start interactive chat
python3 examples/qwen3/run_qwen3.py --prompt "Write a concise Rust dot product function."
python3 examples/qwen3/run_qwen3.py --interactive
```

Or run the exact same Hugging Face bundle in your **Web browser (Core WebGPU / WASM)** at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)** (or preview locally from [`site/`](site/index.html)):

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/site/#demo and click "Load Model"
```

### Cross-Language Tiny Parity Example (Python, C11, Rust)

For a zero-download offline parity check across all native bindings (also verified in CI):

```bash
python3 examples/generate_tiny_model.py
python3 examples/python/run_tiny.py
cc -std=c11 -O2 -Iinclude examples/c/run_tiny.c -Lbuild -lkiri_runtime -Wl,-rpath,"$(pwd)/build" -o /tmp/run_tiny_c && /tmp/run_tiny_c examples/tiny_model
cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny -- examples/tiny_model
```

## Model Files

Sessions accept two files:

- **`model.safetensors`**: Standard `safetensors` weight file for a KIRI-family model.
- **`kiri_graph.json`**: KIRI Graph IR manifest (`functions`, `default_function`, `pipeline`, `metadata`) describing model inputs, outputs, and execution graphs.

### Trellis projections and Zipf embeddings

Use `export_kiri_graph` or `export_kiri_bundle` with a `TrellisVQLinear` or `ZipfMixedEmbedding` from [KIRI](https://github.com/yieldspace/kiri). Export and run with matching versions of the runtime. Older readers can miss the signed row map on Zipf embeddings.

- Projections with the same input and rotation can share one FP32 Walsh–Hadamard transform. CPU, WASM and CUDA can also group compatible projections into a single dispatch. Sparse outliers and embedded low-rank corrections use the original input.
- Zipf stores the two compressed tables and one `int32[V]` row map. A nonnegative entry selects a hot row, and a negative entry selects cold row `~entry`. When only the sum is needed, the two lookups write to disjoint rows of the result. No dense vocabulary matrix is needed.
- WebGPU runs `ih4` projections, including sparse outliers. With `backend: "auto"`, graphs that use `gauss_inv` or embed low-rank weights directly in `trellis_linear` use WASM. Exported low-rank branches can run as separate linear operations on WebGPU.
- Native CPU inference uses floating-point activations by default. Set `KIRI_TRELLIS_INT8=1` before the first run to opt into **approximate** per-group activation quantization for eligible single-row ih4 projections on Arm dot-product or x86 AVX-VNNI CPUs. This can change tokens. Check quality with your own inputs. Unsupported shapes keep the floating-point path.

With PyTorch and KIRI 0.9 installed, run `python tools/bench_trellis_backends.py --devices cpu,cuda --ms 1,64` to compare single-row and batched inference with reference outputs. Use `--devices cpu,metal` on Apple Silicon. Timings include the host input and output copies.

## Running All Tests

```bash
# C / C++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure

# Rust
cargo test --workspace

# Python (lightweight without PyTorch + full with PyTorch + v2 bundles)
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

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
