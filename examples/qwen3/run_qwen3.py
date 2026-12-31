#!/usr/bin/env python3
"""Run Qwen3-0.6B locally with kiri-runtime (NumPy-only, zero PyTorch required).

Automatically downloads the compact Graph IR v2 bundle from Hugging Face
(`yieldspace/qwen3-0.6b-kiri`, ~309 MB) on first run, or loads a local bundle
directory via `--model-dir`.

Usage:
    python3 examples/qwen3/run_qwen3.py --prompt "Which is larger: 9.11 or 9.9?"
    python3 examples/qwen3/run_qwen3.py --no-think --prompt "Write a Rust dot product function."
    python3 examples/qwen3/run_qwen3.py --interactive
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
import urllib.request
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Allow running directly from a source checkout without installing
_REPO = Path(__file__).resolve().parents[2]
_PY_BINDING = _REPO / "bindings" / "python"
if _PY_BINDING.is_dir() and str(_PY_BINDING) not in sys.path:
    sys.path.insert(0, str(_PY_BINDING))

from kiri_runtime import BundleSession  # noqa: E402

DEFAULT_REPO = "yieldspace/qwen3-0.6b-kiri"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "kiri-runtime" / "qwen3-0.6b-kiri"
BUNDLE_FILES = ("kiri_graph.json", "model.safetensors", "tokenizer.json")


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kiri-runtime-example/0.1"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp, tmp.open("wb") as fh:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = 100.0 * done / total
                mb_s = (done / 1e6) / max(time.perf_counter() - t0, 1e-3)
                print(
                    f"\r  downloading {dest.name}: {done / 1e6:6.1f} / {total / 1e6:5.1f} MB ({pct:5.1f}%, {mb_s:4.1f} MB/s)",
                    end="",
                    flush=True,
                )
    if total > 0:
        print("", flush=True)
    tmp.replace(dest)


def ensure_bundle(model_dir: Path | None, repo_id: str) -> Path:
    if model_dir is not None:
        p = model_dir.expanduser().resolve()
        missing = [f for f in BUNDLE_FILES if not (p / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {missing} in {p}")
        return p

    cache_dir = DEFAULT_CACHE_DIR
    base_url = f"https://huggingface.co/{repo_id}/resolve/main"
    for fname in BUNDLE_FILES:
        target = cache_dir / fname
        if not target.is_file():
            print(f"[kiri-runtime] Fetching {repo_id}/{fname} -> {target}", flush=True)
            _download_file(f"{base_url}/{fname}", target)
    return cache_dir


class _PurePythonBPE:
    """Zero-dependency fallback Hugging Face `tokenizer.json` Byte-Level BPE tokenizer."""

    _PRETOKEN_RE = re.compile(
        r"'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])"
        r"|[^\r\nA-Za-z0-9]?(?:[A-Za-z]+|[\u3040-\u30ff\u3400-\u9fff\uff00-\uffef]+)"
        r"|[0-9]| ?[^\sA-Za-z0-9\u3040-\u30ff\u3400-\u9fff]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )

    def __init__(self, path: Path) -> None:
        doc = json.loads(path.read_text(encoding="utf-8"))
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self._b2c = {b: chr(c) for b, c in zip(bs, cs)}
        self._c2b = {chr(c): b for b, c in zip(bs, cs)}

        self._enc: Dict[str, int] = {k: int(v) for k, v in doc["model"]["vocab"].items()}
        self._dec: Dict[int, str] = {int(v): k for k, v in doc["model"]["vocab"].items()}
        self._special_ids = set()
        special_strs: List[str] = []
        for entry in doc.get("added_tokens", []):
            content = entry.get("content")
            if isinstance(content, str):
                tid = int(entry["id"])
                self._enc[content] = tid
                self._dec[tid] = content
                special_strs.append(content)
                if entry.get("special"):
                    self._special_ids.add(tid)
        special_strs.sort(key=len, reverse=True)
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in special_strs) + ")") if special_strs else None

        self._ranks: Dict[Tuple[str, str], int] = {}
        for idx, m in enumerate(doc["model"].get("merges", [])):
            a, b = (m[0], m[1]) if isinstance(m, list) else m.split(" ", 1)
            self._ranks[(a, b)] = idx
        self._cache: Dict[str, List[str]] = {}

    def _bpe(self, token: str) -> List[str]:
        if token in self._cache:
            return self._cache[token]
        word = list(token)
        while len(word) > 1:
            best_rank = 1 << 60
            best_pair = None
            for i in range(len(word) - 1):
                r = self._ranks.get((word[i], word[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (word[i], word[i + 1])
            if best_pair is None:
                break
            nxt: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i + 1] == best_pair[1]:
                    nxt.append(best_pair[0] + best_pair[1])
                    i += 2
                else:
                    nxt.append(word[i])
                    i += 1
            word = nxt
        self._cache[token] = word
        return word

    def encode(self, text: str):
        ids: List[int] = []
        parts = self._special_re.split(text) if self._special_re else [text]
        for part in parts:
            if not part:
                continue
            if self._special_re and part in self._enc and self._special_re.fullmatch(part):
                ids.append(self._enc[part])
                continue
            for piece in self._PRETOKEN_RE.findall(part):
                bstr = "".join(self._b2c[b] for b in piece.encode("utf-8"))
                for bt in self._bpe(bstr):
                    tid = self._enc.get(bt)
                    if tid is not None:
                        ids.append(tid)

        class _Enc:
            def __init__(self, x: List[int]) -> None:
                self.ids = x

        return _Enc(ids)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        out: List[str] = []
        buf = bytearray()
        for raw_id in ids:
            tid = int(raw_id)
            tok = self._dec.get(tid)
            if tok is None:
                continue
            if tid in self._special_ids:
                if not skip_special_tokens:
                    if buf:
                        out.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    out.append(tok)
                continue
            bs = [self._c2b[ch] for ch in tok if ch in self._c2b]
            if bs:
                buf.extend(bs)
            else:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                out.append(tok)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def _load_tokenizer(path: Path):
    try:
        from tokenizers import Tokenizer

        return Tokenizer.from_file(str(path))
    except ImportError:
        return _PurePythonBPE(path)


def format_qwen3_chatml(messages: Sequence[Dict[str, str]], *, thinking: bool) -> str:
    parts: List[str] = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>\n")
    if thinking:
        parts.append("<|im_start|>assistant\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


def run_turn(
    sess: BundleSession,
    tokenizer,
    messages: Sequence[Dict[str, str]],
    *,
    thinking: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    prompt_str = format_qwen3_chatml(messages, thinking=thinking)
    prompt_ids = tokenizer.encode(prompt_str).ids
    stop_ids = {151645, 151643}

    emitted_ids: List[int] = []
    prev_text = ""
    t0 = time.perf_counter()
    first_tok_ms: float | None = None
    last_tps = 0.0

    def on_token(tok_id: int, info: Dict[str, object]) -> None:
        nonlocal prev_text, first_tok_ms, last_tps
        if tok_id in stop_ids:
            return
        if first_tok_ms is None:
            first_tok_ms = (time.perf_counter() - t0) * 1000.0
        tps = info.get("tok_per_sec")
        if isinstance(tps, (int, float)) and tps > 0:
            last_tps = float(tps)
        emitted_ids.append(int(tok_id))
        cur_text = tokenizer.decode(emitted_ids, skip_special_tokens=False)
        # Wait for multi-byte UTF-8 sequences split across BPE tokens before flushing
        if cur_text.endswith("\ufffd"):
            return
        delta = cur_text[len(prev_text) :]
        if delta:
            print(delta, end="", flush=True)
            prev_text = cur_text

    sess.run_pipeline(
        {"input_ids": np.asarray([prompt_ids], dtype=np.int64)},
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        top_k=top_k if temperature > 0 else 0,
        stop_ids=list(stop_ids),
        on_token=on_token,
    )
    print("", flush=True)

    stats = sess.arena_stats()
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    avg_tps = last_tps if last_tps > 0 else len(emitted_ids) / elapsed_s
    ttft_str = f"{first_tok_ms:.0f} ms" if first_tok_ms is not None else "—"
    print(
        f"[stats] {len(emitted_ids)} tok | {avg_tps:.1f} tok/s | TTFT {ttft_str} | "
        f"arena={stats['total_arena_bytes'] / 1e6:.2f} MB | run_allocs={stats['total_run_alloc_count']}",
        file=sys.stderr,
    )
    return tokenizer.decode(emitted_ids, skip_special_tokens=True).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Qwen3-0.6B locally with kiri-runtime (no PyTorch required)")
    ap.add_argument("--model-dir", type=Path, default=None, help="Local bundle directory (optional; auto-downloads from HF if omitted)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_REPO})")
    ap.add_argument("--prompt", default="Which is larger: 9.11 or 9.9? Explain concisely.", help="Single-turn prompt")
    ap.add_argument("--interactive", action="store_true", help="Start an interactive multi-turn chat loop")
    ap.add_argument("--no-think", action="store_true", help="Disable Qwen3 <think> reasoning trace for instant replies")
    ap.add_argument("-n", "--max-tokens", type=int, default=128, help="Max new tokens per turn")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    bundle_dir = ensure_bundle(args.model_dir, args.repo)
    tokenizer = _load_tokenizer(bundle_dir / "tokenizer.json")

    t_load = time.perf_counter()
    with BundleSession.load(bundle_dir / "kiri_graph.json") as sess:
        load_ms = (time.perf_counter() - t_load) * 1000.0
        st = sess.arena_stats()
        print(
            f"[kiri-runtime] Loaded {bundle_dir.name} in {load_ms:.0f} ms "
            f"(arena={st['total_arena_bytes'] / 1e6:.2f} MB, run_allocs={st['total_run_alloc_count']})",
            file=sys.stderr,
        )

        if not args.interactive:
            run_turn(
                sess,
                tokenizer,
                [{"role": "user", "content": args.prompt}],
                thinking=not args.no_think,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
            return 0

        history: List[Dict[str, str]] = []
        print("Interactive Qwen3-0.6B chat (Ctrl-D or 'exit' to quit, '/reset' to clear):\n")
        while True:
            try:
                user_text = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text.lower() in {"exit", "quit"}:
                break
            if user_text == "/reset":
                history.clear()
                sess.reset_state()
                print("(conversation cleared)\n")
                continue
            history.append({"role": "user", "content": user_text})
            print("Qwen3> ", end="", flush=True)
            reply = run_turn(
                sess,
                tokenizer,
                history[-6:],
                thinking=not args.no_think,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
            history.append({"role": "assistant", "content": reply})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
