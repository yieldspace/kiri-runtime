# Qwen3-0.6B Example (`yieldspace/qwen3-0.6b-kiri`)

Run **Qwen3-0.6B** compressed from **1.2 GB FP16 → 309 MB (3.9× smaller)** (151,936 vocabulary, Thinking Mode) locally without PyTorch. The native runtime reuses its scratch buffers across inference steps.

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

The CLI stores `kiri_graph.json`, `model.safetensors` and `tokenizer.json` together under `~/.cache/kiri-runtime/qwen3-0.6b-kiri/`, keyed by `--repo` and `--revision` (default `main`). A complete snapshot is reused on subsequent runs. To select a specific version, pass a commit hash to `--revision`. Use `--model-dir` to load an existing local bundle directly.

## 2. Browser (Core WebGPU / WASM SIMD128)

Try it directly on GitHub Pages at **[https://yieldspace.github.io/kiri-runtime/#demo](https://yieldspace.github.io/kiri-runtime/#demo)**, or open the built-in interactive site locally:

```bash
python3 -m http.server 8000
# Open http://127.0.0.1:8000/site/#demo
```

Click **Load Model** to fetch `https://huggingface.co/yieldspace/qwen3-0.6b-kiri/resolve/main`. **Model Cached** appears after the browser saves and reads back all three files. The open page can then reload that snapshot offline. Switching backends reads the model again from the browser cache, the selected folder or the original URL if necessary.
