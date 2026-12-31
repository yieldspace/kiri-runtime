# kiri-runtime (Python)

Lightweight inference runtime for KIRI-family models.

- **Zero-PyTorch Core (`pip install kiri-runtime`)**: Runs compiled single-function (`NativeSession`) and multi-function (`BundleSession`) graphs using only NumPy and the native C++20 static-arena library (`libkiri_runtime`).
- **Optional PyTorch Integration (`pip install kiri-runtime[torch]`)**: Provides quantized/structured PyTorch layers, checkpoint loading, fused CPU/CUDA/Metal kernel dispatch, and Graph IR exporters (`export_kiri_graph`, `export_kiri_bundle`).
