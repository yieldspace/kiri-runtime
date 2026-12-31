# kiri-runtime

A lightweight, high-performance inference runtime for **KIRI-family quantized models** with bindings for **C/C++**, **Rust**, **Python**, and **Web browsers (WebGPU / WASM32+SIMD128)**.

> **Live Browser Playground (GitHub Pages)**: Try **Qwen3-0.6B** (with Thinking Mode `/think` ↔ `/no_think`, live telemetry, and WebGPU ↔ WASM switching) 100% locally in your browser from [`site/`](./site/index.html) (auto-deployed via [`.github/workflows/pages.yml`](./.github/workflows/pages.yml)). To preview locally:
> ```bash
> python3 -m http.server 8000
> # Open http://127.0.0.1:8000/site/
> ```

## Features

- **Model Support**: Runs any **KIRI-family quantized model** (`kiri_structure.json` / `kiri_graph.json` + `model.safetensors`), covering Transformers, autoregressive LLMs (with stateful KV-cache), speech/Conformer encoders (STFT/iSTFT, relative-position shift), TTS vocoders (variable-length frame regulation, transposed convolutions), and CNN/vision models.
- **Low Memory Footprint**: Static activation arena planning (FP32 and FP16) with zero heap allocations during `run()`, plus zero-copy `mmap` loading for `.safetensors` weights.
- **Cross-Platform Backends**:
  - **CPU**: C++20 SIMD (Apple Silicon NEON, x86-64 AVX2/FMA/F16C) with Apple Accelerate / OpenBLAS acceleration and multithreaded execution
  - **GPU**: CUDA, Apple Metal, and Core WGSL WebGPU (no optional WebGPU extensions required)
  - **Browser WebAssembly**: Single freestanding `WASM32+SIMD128` binary (~523 KiB, zero host imports) compiled directly from the C++20 core, with automatic WebGPU → WASM fallback
- **Language Bindings**: Stable C11/C++20 ABI (`include/kiri_runtime.h`), safe Rust crate (`bindings/rust`), lightweight Python package with optional PyTorch support (`bindings/python`), and browser-native ES module package (`bindings/web`).

## Requirements

| Target | Requirements |
|---|---|
| **C / C++** | CMake ≥ 3.18, C++20 compiler (Clang / GCC / MSVC) |
| **Rust** | Rust toolchain (`cargo`), CMake or C++20 compiler |
| **Python** | Python ≥ 3.10, NumPy ≥ 1.24 (optional `[torch]`: PyTorch ≥ 2.2, `safetensors` ≥ 0.4) |
| **Web (Browser)** | Modern browser with WebGPU and/or WebAssembly SIMD128 (Chrome, Edge, Safari, Firefox) |

## Installation & Quick Start

### C / C++

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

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
    if (kiri_session_run(sess) != KIRI_OK) {  // zero heap allocations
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

Install the lightweight runtime (NumPy only, no PyTorch required):

```bash
pip install ./bindings/python
```

```python
import kiri_runtime as kr

with kr.NativeSession.load("model/kiri_graph.json", "model/model.safetensors") as sess:
    outputs = sess.run({"x": input_np})
    print(sess.arena_stats())
```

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
import { KiriWebSession } from "@yieldspace/kiri-runtime";

const graphJson = await (await fetch("model/kiri_graph.json")).json();
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();

// Uses WebGPU when available, falling back automatically to the C++20 WASM core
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

## Examples

Self-contained runnable examples are available in [`examples/`](examples/):

```bash
# 1. Generate a deterministic tiny 2-layer MLP (pure NumPy, no PyTorch required)
python3 examples/generate_tiny_model.py

# 2. Run in Python (NumPy only)
python3 examples/python/run_tiny.py

# 3. Run in C11 (after building libkiri_runtime with CMake)
cc -std=c11 -O2 -Iinclude examples/c/run_tiny.c -Lbuild -lkiri_runtime -Wl,-rpath,"$(pwd)/build" -o /tmp/run_tiny_c
/tmp/run_tiny_c examples/tiny_model

# 4. Run in Rust
cargo run --manifest-path bindings/rust/kiri-runtime/Cargo.toml --example run_tiny
```

All three bindings execute the same static-arena Graph IR model and produce identical outputs.

## Model Files

Sessions accept two files:

- **`model.safetensors`**: Standard `safetensors` weight file for a KIRI-family model.
- **`kiri_graph.json`**: JSON graph manifest describing model inputs, outputs, and execution graph.

For PyTorch checkpoint loading via `kiri_runtime.load()`, pass a directory containing `kiri_structure.json` and `model.safetensors`.

## Running All Tests

```bash
# C / C++
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build --output-on-failure

# Rust
cargo test --workspace

# Python (lightweight without PyTorch + full with PyTorch + v2 bundles)
PYTHONPATH=bindings/python python3 bindings/python/tests/test_no_torch.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_python_runtime.py
PYTHONPATH=bindings/python python3 bindings/python/tests/test_bundle_v2.py

# Web Browser (open http://127.0.0.1:8080/bindings/web/tests/browser_test.html)
python3 -m http.server 8080
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
