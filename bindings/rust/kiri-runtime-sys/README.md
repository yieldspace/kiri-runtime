# kiri-runtime-sys

Low-level C11/C++20 FFI bindings to `libkiri_runtime` (`kiri_runtime.h`, ABI v1).

Most users should depend on the safe, ergonomic [`kiri-runtime`](https://crates.io/crates/kiri-runtime) crate instead.

## Build Configuration

`build.rs` compiles the bundled C++20 static library automatically with no external build tools required beyond a C++20 compiler.

Optional environment variables:

- `KIRI_RUNTIME_LIB_DIR`: Path to a directory containing a prebuilt `libkiri_runtime.a` / `kiri_runtime.lib`.
- `KIRI_FORCE_BUILD_FROM_SOURCE=1`: Always compile the C++20 core from source.
- On `x86_64`, `KIRI_ENABLE_AVX2=auto` checks AVX2, FMA and F16C support at runtime. This is the default unless the Cargo target already requires all three features. Use `1` to require them or `0` to disable the specialized kernels.
- `CXX`: Override the C++ compiler binary on Unix platforms.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
