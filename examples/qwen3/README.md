# Qwen3-0.6B Example (`yieldspace/qwen3-0.6b-kiri`)

Run **Qwen3-0.6B** compressed from **1.2 GB FP16 → 309 MB (3.9× smaller)** (151,936 vocabulary, Thinking Mode) locally with **zero PyTorch dependency** and **zero runtime heap allocations**.

## 1. Python (NumPy only — zero PyTorch required)

```bash
pip install ./bindings/python   # optional: `pip install tokenizers` for faster tokenization

# Single prompt (auto-downloads yieldspace/qwen3-0.6b-kiri on first run)
python3 examples/qwen3/run_qwen3.py --no-think --prompt "Which is larger: 9.11 or 9.9? Explain concisely."

# With Thinking Mode (<think>...</think>)
python3 examples/qwen3/run_qwen3.py --prompt "If 5 machines take 5 minutes to make 5 widgets, how long would 100 machines take to make 100 widgets?"

# Interactive multi-turn chat
python3 examples/qwen3/run_qwen3.py --interactive

# Or point to a local exported bundle directory
python3 examples/qwen3/run_qwen3.py --model-dir /path/to/qwen3_0.6b_bundle --no-think --prompt "Hello!"
```

## 2. Browser (Core WebGPU / 526 KB WASM)

Try it directly on GitHub Pages at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)**, or open the built-in interactive site locally:

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/site/#demo
```

Click **Load Model** to fetch `https://huggingface.co/yieldspace/qwen3-0.6b-kiri/resolve/main` directly into your browser's WebGPU engine (cached locally via the Cache API for offline use).
