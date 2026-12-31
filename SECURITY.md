# Security Policy

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 0.1.x   | :white_check_mark: |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues.

Instead, report vulnerabilities privately using either:

1. **GitHub Security Advisories** (preferred): open a private advisory at
   <https://github.com/yieldspace/kiri-runtime/security/advisories/new>.
2. **Email**: send details to `security@yieldspace.ai` with the subject
   `[SECURITY] kiri-runtime: <brief summary>`.

Please include:

- A clear description of the vulnerability and its potential impact
- Affected component(s) (C/C++ core, Rust crate, Python package, or Web/WASM runtime)
- Steps to reproduce or a minimal proof-of-concept input (e.g., malformed `kiri_graph.json` or `.safetensors` file)
- Version / commit hash, OS, and compiler/runtime details

We aim to acknowledge reports within **3 business days** and provide an initial
remediation plan or timeline within **10 business days**.

## Security Model & Threat Assumptions

`kiri-runtime` is a native C++20 inference engine with C, Rust, Python, and browser
WebAssembly/WebGPU bindings. When deploying `kiri-runtime` in production, please keep
the following threat boundaries in mind:

- **Untrusted model artifacts (`kiri_graph.json`, `model.safetensors`, `kiri_structure.json`)**:
  The runtime validates safetensors header lengths, byte offsets, tensor dtypes,
  shapes, and Graph IR tensor/op references before allocating the static activation
  arena. However, native C/C++ parsing and memory-mapped (`mmap`) execution of
  untrusted model files still carries inherent risk (including crafted graphs
  requesting very large activation arenas or causing denial-of-service). Verify model
  provenance and cryptographic checksums before loading third-party artifacts, or
  isolate untrusted models inside an OS sandbox or WebAssembly linear-memory boundary.
- **Memory-mapped files (`mmap`)**:
  On POSIX platforms, `kiri_session_load` maps `model.safetensors` read-only via
  `mmap`. Modifying or truncating a mapped weight file concurrently from another
  process can raise `SIGBUS`. Use `kiri_session_load_memory(..., copy_weights=1)` if
  the backing file is not immutable on local storage.
- **Web / Browser execution**:
  `@yieldspace/kiri-runtime` runs entirely inside the browser sandbox (WebGPU and a
  zero-import WASM32 linear memory module) and performs no network requests or host
  filesystem access on its own.
- **Optional PyTorch checkpoint loader (`kiri-runtime[torch]`)**:
  Checkpoint loading reads `.safetensors` weight tensors and JSON metadata only; it
  does not execute `pickle`.
