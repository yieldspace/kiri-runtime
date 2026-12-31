# kiri-runtime-sys

Low-level C11/C++20 FFI bindings to `libkiri_runtime` (`kiri_runtime.h`, ABI v1).

Most users should depend on the safe, ergonomic [`kiri-runtime`](https://crates.io/crates/kiri-runtime) crate instead.

## Build Configuration

`build.rs` compiles the bundled C++20 static library automatically with no external build tools required beyond a C++20 compiler.

Optional environment variables:

- `KIRI_RUNTIME_LIB_DIR`: Path to a directory containing a prebuilt `libkiri_runtime.a` / `kiri_runtime.lib`.
- `KIRI_FORCE_BUILD_FROM_SOURCE=1`: Always compile the C++20 core from source.
- `KIRI_ENABLE_AVX2=1`: Enable AVX2/FMA/F16C instructions on `x86_64` (disabled by default for portable distribution binaries).
- `CXX`: Override the C++ compiler binary on Unix platforms.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
