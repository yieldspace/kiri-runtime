# Qwen3-0.6B Example (`yieldspace/qwen3-0.6b-kiri`)

Run **Qwen3-0.6B** compressed from **1.2 GB FP16 → 309 MB (3.9× smaller)** (151,936 vocabulary, Thinking Mode) locally without PyTorch. The sample extends context length at load time to **4,096 tokens** (supporting **3,000+ generated tokens** per turn) with **INT8 / INT4 Paged KV Cache quantization** and bounded prefill chunks (`prefillChunkSize=64`) to keep activation memory small.

## 1. Python (NumPy only — zero PyTorch required)

```bash
pip install ./bindings/python   # optional: `pip install tokenizers` for faster tokenization

# Single prompt with INT8 quantized paged KV cache (default: 4,096 ctx, up to 3,000+ tokens)
python3 examples/qwen3/run_qwen3.py --no-think --max-tokens 3000 --kv-cache int8 --prompt "Which is larger: 9.11 or 9.9? Explain thoroughly."

# Ultra-compact INT4 paged KV cache (~6.4x smaller KV memory than FP32)
python3 examples/qwen3/run_qwen3.py --max-tokens 3000 --kv-cache int4 --prompt "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets?"

# Full-speed GPU (Metal / CUDA) with dense KV cache
python3 examples/qwen3/run_qwen3.py --kv-cache auto --device auto --max-tokens 3000 --prompt "Write a Rust dot product function."

# Interactive multi-turn chat
python3 examples/qwen3/run_qwen3.py --interactive --max-tokens 2048

# Or point to a local exported bundle directory
python3 examples/qwen3/run_qwen3.py --model-dir /path/to/qwen3_0.6b_bundle --no-think --max-tokens 3000 --prompt "Hello!"
```

The CLI stores `kiri_graph.json`, `model.safetensors` and `tokenizer.json` together under `~/.cache/kiri-runtime/qwen3-0.6b-kiri/`, keyed by `--repo` and `--revision` (default `main`). A complete snapshot is reused on subsequent runs. To select a specific version, pass a commit hash to `--revision`. Use `--model-dir` to load an existing local bundle directly.

## 2. Browser (Core WebGPU / WASM SIMD128)

Try it directly on GitHub Pages at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)**, or open the built-in interactive site locally:

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/site/#demo
```

Click **Load Model** to fetch `https://huggingface.co/yieldspace/qwen3-0.6b-kiri/resolve/main`. Both **WebGPU** and **WASM SIMD128** run with **4,096-token context** (Max tokens slider up to **3,072 tok**) and selectable **Paged KV Cache quantization (`INT8` default / `INT4` / `FP32`)**. **Model Cached** appears after the browser saves and reads back all three files. The open page can then reload that snapshot offline. Switching backends or KV cache quantization reloads cleanly from cache.
