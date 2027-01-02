# kiri-runtime (Python)

Lightweight inference runtime for KIRI-family models.

- **Zero-PyTorch Core (`pip install kiri-runtime`)**: Runs compiled single-function and multi-function Graph IR bundles via the unified `Session` using only NumPy and the native C++20 static-arena library (`libkiri_runtime`).
- **Optional PyTorch Integration (`pip install kiri-runtime[torch]`)**: Provides quantized/structured PyTorch layers, fused CPU/CUDA/Metal kernel dispatch, and the KIRI Graph IR exporter (`export_kiri_bundle`).
