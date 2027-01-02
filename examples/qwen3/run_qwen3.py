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
import codecs
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import unicodedata
import urllib.parse
import urllib.request
from typing import Dict, List, Sequence, Tuple

import numpy as np

# Allow running directly from a source checkout without installing
_REPO = Path(__file__).resolve().parents[2]
_PY_BINDING = _REPO / "bindings" / "python"
if _PY_BINDING.is_dir() and str(_PY_BINDING) not in sys.path:
    sys.path.insert(0, str(_PY_BINDING))

from kiri_runtime import Session  # noqa: E402

DEFAULT_REPO = "yieldspace/qwen3-0.6b-kiri"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "kiri-runtime" / "qwen3-0.6b-kiri"
BUNDLE_FILES = ("kiri_graph.json", "model.safetensors", "tokenizer.json")


def _download_file(url: str, dest: Path) -> str | None:
    req = urllib.request.Request(url, headers={"User-Agent": "kiri-runtime-example/0.1"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req) as resp, dest.open("wb") as fh:
        commit = resp.headers.get("X-Repo-Commit")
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
        if done != total:
            raise IOError(f"Incomplete download of {dest.name}: {done}/{total} bytes")
    if not done:
        raise IOError(f"Empty download of {dest.name}")
    return commit


def _bundle_manifest(directory: Path, repo: str, revision: str) -> dict:
    files = {}
    for name in BUNDLE_FILES:
        info = (directory / name).stat()
        if not info.st_size or not (directory / name).is_file():
            raise IOError(f"Missing or empty {name}")
        files[name] = [info.st_size, info.st_mtime_ns]
    return {"repo": repo, "revision": revision, "files": files}


def ensure_bundle(model_dir: Path | None, repo_id: str, revision: str = "main") -> Path:
    if model_dir is not None:
        p = model_dir.expanduser().resolve()
        missing = [f for f in BUNDLE_FILES if not (p / f).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {missing} in {p}")
        return p

    if revision in ("", ".", "..") or any(p in ("", ".", "..") for p in repo_id.split("/")):
        raise ValueError("Expected a Hugging Face repo ID and revision")
    key = hashlib.sha256(json.dumps([repo_id, revision]).encode()).hexdigest()
    cache_dir = DEFAULT_CACHE_DIR / key

    def complete() -> bool:
        try:
            saved = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
            return saved == _bundle_manifest(cache_dir, repo_id, revision)
        except (OSError, ValueError):
            return False

    if complete():
        return cache_dir

    # Stage the entire snapshot privately. Readers never see a mix of old
    # and new files, even if a transfer fails or another process wins.
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEFAULT_CACHE_DIR) as tmp:
        stage = Path(tmp) / "bundle"
        stage.mkdir()
        commit = None
        for name in BUNDLE_FILES:
            ref = urllib.parse.quote(commit or revision, safe="")
            url = f"https://huggingface.co/{urllib.parse.quote(repo_id)}/resolve/{ref}/{name}"
            print(f"[kiri-runtime] Fetching {repo_id}@{revision}/{name}", flush=True)
            resolved = _download_file(url, stage / name)
            if resolved and commit and resolved != commit:
                raise IOError(f"Inconsistent Hugging Face revision for {name}")
            commit = resolved or commit
        manifest = _bundle_manifest(stage, repo_id, revision)
        (stage / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        try:
            if cache_dir.exists():
                if complete():
                    return cache_dir
                cache_dir.rename(Path(tmp) / "incomplete")
            stage.rename(cache_dir)
        except OSError:
            if not complete():
                raise
    return cache_dir


# ByteLevel maps all 256 bytes to printable Unicode characters before BPE.
_BYTE_TO_CHAR = {b: chr(b) for b in (*range(33, 127), *range(161, 173), *range(174, 256))}
_HIDDEN = [b for b in range(256) if b not in _BYTE_TO_CHAR]
_BYTE_TO_CHAR.update({b: chr(256 + i) for i, b in enumerate(_HIDDEN)})
_CHAR_TO_BYTE = {char: b for b, char in _BYTE_TO_CHAR.items()}

_QWEN_SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


def _validate_tokenizer(doc: dict) -> None:
    model = doc["model"]
    if (model.get("type", "BPE") != "BPE" or model.get("dropout") or model.get("byte_fallback")
            or model.get("continuing_subword_prefix") or model.get("end_of_word_suffix")
            or model.get("ignore_merges") or (doc.get("decoder") or {}).get("type", "ByteLevel") != "ByteLevel"):
        raise ValueError("Expected a Qwen ByteLevel BPE tokenizer")
    if doc.get("normalizer") is not None and doc["normalizer"] != {"type": "NFC"}:
        raise ValueError("Only NFC or no normalization is supported")
    # Small vocab-only fixtures use the Qwen split by default.
    if "pre_tokenizer" in doc:
        pre = doc["pre_tokenizer"] or {}
        steps = pre.get("pretokenizers", [])
        if pre.get("type") != "Sequence" or len(steps) != 2:
            raise ValueError("Expected Qwen Split + ByteLevel pre_tokenizer")
        split, byte = steps
        pattern = split.get("pattern", {}).get("Regex", "")
        pattern = pattern.replace("?+", "?").replace("++", "+").replace(r"\s*[\r\n]|", r"\s*[\r\n]+|")
        if (split.get("type") != "Split" or split.get("behavior") != "Isolated" or split.get("invert")
                or pattern != _QWEN_SPLIT or byte.get("type") != "ByteLevel"
                or byte.get("add_prefix_space", True) or byte.get("use_regex", True)):
            raise ValueError("Unsupported Qwen pre_tokenizer settings")


def _token_bytes(tokenizer, tid: int) -> bytes:
    token = tokenizer.id_to_token(int(tid))
    if token is None:
        raise ValueError(f"Unknown token ID {tid}")
    try:
        return bytes(_CHAR_TO_BYTE[ch] for ch in token)
    except KeyError:
        # ByteLevel decodes tokens outside the byte alphabet as literal UTF-8.
        return token.encode("utf-8")


def _pretoken_class(ch: str) -> str:
    # Python re has no \p{L} or \p{N}. Match an equal-length class string
    # and slice the original by offsets, preserving apostrophe contractions.
    if ch.isascii():
        return "!" if "\x1c" <= ch <= "\x1f" else ch
    category = unicodedata.category(ch)[0]
    return "a" if category == "L" else "0" if category == "N" else ch


class _PurePythonBPE:
    """Zero-dependency fallback for the Qwen Hugging Face tokenizer.json."""

    _b2c = _BYTE_TO_CHAR
    _PRETOKEN_RE = re.compile(
        _QWEN_SPLIT.replace(r"\p{L}\p{N}", "A-Za-z0-9")
        .replace(r"\p{L}", "[A-Za-z]").replace(r"\p{N}", "[0-9]")
    )

    def __init__(self, path: Path) -> None:
        doc = json.loads(path.read_text(encoding="utf-8"))
        _validate_tokenizer(doc)
        self._nfc = doc.get("normalizer") is not None

        self._enc: Dict[str, int] = {k: int(v) for k, v in doc["model"]["vocab"].items()}
        self._dec: Dict[int, str] = {int(v): k for k, v in doc["model"]["vocab"].items()}
        self._special_ids = set()
        special_strs: List[str] = []
        for entry in doc.get("added_tokens", []):
            content = entry.get("content")
            if not isinstance(content, str) or not content or any(entry.get(k) for k in ("lstrip", "rstrip", "single_word")):
                raise ValueError("Unsupported added token")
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
        if len(self._cache) < 65536:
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
            if self._nfc:
                part = unicodedata.normalize("NFC", part)
            classes = "".join(map(_pretoken_class, part))
            for match in self._PRETOKEN_RE.finditer(classes):
                piece = part[match.start():match.end()]
                bstr = "".join(self._b2c[b] for b in piece.encode("utf-8"))
                for bt in self._bpe(bstr):
                    tid = self._enc.get(bt)
                    if tid is None:
                        raise ValueError(f"BPE token missing from vocabulary: {bt!r}")
                    ids.append(tid)

        class _Enc:
            def __init__(self, x: List[int]) -> None:
                self.ids = x

        return _Enc(ids)

    def id_to_token(self, tid: int) -> str | None:
        return self._dec.get(tid)

    def token_to_id(self, token: str) -> int | None:
        return self._enc.get(token)

    def decode(self, ids: Sequence[int], skip_special_tokens: bool = True) -> str:
        return b"".join(
            _token_bytes(self, tid) for tid in ids
            if not skip_special_tokens or tid not in self._special_ids
        ).decode("utf-8", errors="replace")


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


class _PromptError(ValueError):
    pass


def _fit_prompt(tokenizer, messages, thinking, max_tokens, max_seq_len):
    if max_tokens <= 0 or max_seq_len <= 0:
        raise _PromptError("max_tokens and max_seq_len must be positive")
    if not messages or messages[-1]["role"] != "user":
        raise _PromptError("Expected a user message")
    system = messages[:1] if messages[0]["role"] == "system" else []
    recent = list(messages[len(system):][-5:])  # Two complete turns and the current question
    if recent[0]["role"] == "assistant":
        recent.pop(0)
    while True:
        prompt = format_qwen3_chatml([*system, *recent], thinking=thinking)
        ids = tokenizer.encode(prompt).ids
        room = max_seq_len - len(ids)
        if room >= max_tokens or len(recent) <= 1:
            if room <= 0:
                raise _PromptError(
                    f"Prompt needs {len(ids)} tokens including chat markers. "
                    f"Shorten it to leave room for a reply in the {max_seq_len}-token context."
                )
            return ids, min(max_tokens, room)
        recent = recent[2:]


_KV_DTYPE_LABELS = {0: "f32", 1: "f16", 2: "bf16", 3: "int8", 7: "int4", 8: "paged"}


def _kv_dtype_label(kv_stats: Dict[str, object], fallback: str = "auto") -> str:
    raw = kv_stats.get("kv_cache_dtype")
    if isinstance(raw, int):
        return _KV_DTYPE_LABELS.get(raw, fallback)
    return str(kv_stats.get("dtype") or fallback)


def run_turn(
    sess: Session,
    tokenizer,
    messages: Sequence[Dict[str, str]],
    *,
    thinking: bool,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> str:
    prompt_ids, max_tokens = _fit_prompt(
        tokenizer, messages, thinking, max_tokens, int(sess.metadata.get("max_seq_len", 512))
    )
    stop_ids = {
        tokenizer.token_to_id("<|im_end|>"),
        tokenizer.token_to_id("<|endoftext|>"),
    } - {None}
    emitted_ids: List[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    t0 = time.perf_counter()
    first_tok_ms: float | None = None
    last_tps = 0.0

    def on_token(tok_id: int, info: Dict[str, object]) -> None:
        nonlocal first_tok_ms, last_tps
        if tok_id in stop_ids:
            return
        if first_tok_ms is None:
            first_tok_ms = (time.perf_counter() - t0) * 1000.0
        tps = info.get("tok_per_sec")
        if emitted_ids and isinstance(tps, (int, float)) and tps > 0:
            last_tps = float(tps)
        emitted_ids.append(int(tok_id))
        delta = decoder.decode(_token_bytes(tokenizer, tok_id))
        if delta:
            print(delta, end="", flush=True)

    sess.run_pipeline(
        {"input_ids": np.asarray([prompt_ids], dtype=np.int64)},
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p if temperature > 0 else 1.0,
        top_k=top_k if temperature > 0 else 0,
        stop_ids=list(stop_ids),
        on_token=on_token,
    )
    print(decoder.decode(b"", final=True), flush=True)

    stats = sess.arena_stats()
    kv_stats = sess.kv_cache_stats()
    elapsed_s = max(time.perf_counter() - t0, 1e-6)
    avg_tps = last_tps if last_tps > 0 else len(emitted_ids) / elapsed_s
    ttft_str = f"{first_tok_ms:.0f} ms" if first_tok_ms is not None else "—"
    kv_info = ""
    if kv_stats.get("capacity_bytes", 0) > 0:
        kv_dt = _kv_dtype_label(kv_stats)
        kv_info = (
            f" | kv={kv_stats['live_bytes'] / 1e6:.1f}/{kv_stats['capacity_bytes'] / 1e6:.1f} MB ({kv_dt})"
        )
    print(
        f"[stats] {len(emitted_ids)} tok | {avg_tps:.1f} tok/s | TTFT {ttft_str} | "
        f"arena={stats['total_arena_bytes'] / 1e6:.2f} MB{kv_info} | run_allocs={stats['total_run_alloc_count']}",
        file=sys.stderr,
    )
    return tokenizer.decode(emitted_ids, skip_special_tokens=True).strip()


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Qwen3-0.6B locally with kiri-runtime (no PyTorch required)")
    ap.add_argument("--model-dir", type=Path, default=None, help="Local bundle directory (optional; auto-downloads from HF if omitted)")
    ap.add_argument("--repo", default=DEFAULT_REPO, help=f"Hugging Face repo ID (default: {DEFAULT_REPO})")
    ap.add_argument("--revision", default="main", help="Hugging Face branch, tag or commit (default: main)")
    ap.add_argument("--prompt", default="Which is larger: 9.11 or 9.9? Explain concisely.", help="Single-turn prompt")
    ap.add_argument("--interactive", action="store_true", help="Start an interactive multi-turn chat loop")
    ap.add_argument("--no-think", action="store_true", help="Disable Qwen3 <think> reasoning trace for instant replies")
    ap.add_argument("-n", "--max-tokens", type=int, default=512, help="Max new tokens per turn (supports up to ~3000+ with 4K context)")
    ap.add_argument("--max-context", type=int, default=4096, help="Total KV context length in tokens (default: 4096)")
    ap.add_argument("--prefill-chunk", type=int, default=64, help="Max prompt chunk size to bound static arena memory (default: 64)")
    ap.add_argument(
        "--kv-cache",
        choices=("int8", "int4", "paged", "auto"),
        default="int8",
        help="KV cache quantization/paging mode: int8 (default, ~4x smaller paged KV), int4 (~6.4x smaller), paged (FP32 paged), or auto (dense GPU/CPU KV)",
    )
    ap.add_argument(
        "--device",
        choices=("auto", "cpu", "metal", "cuda"),
        default="auto",
        help="Execution device (note: quantized int8/int4 paged KV runs on CPU; use --kv-cache auto for Metal/CUDA)",
    )
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (0.0 = greedy)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()
    if args.max_tokens <= 0:
        ap.error("--max-tokens must be positive")
    if args.max_context <= 0:
        ap.error("--max-context must be positive")
    if args.prefill_chunk <= 0:
        ap.error("--prefill-chunk must be positive")

    kv_dtype = None if args.kv_cache == "auto" else args.kv_cache
    eff_device = args.device
    if kv_dtype is not None and eff_device in ("metal", "cuda"):
        print(
            f"[kiri-runtime] Note: quantized/paged KV ({kv_dtype}) runs on CPU; "
            f"pass --kv-cache auto to use {eff_device}. Falling back to cpu.",
            file=sys.stderr,
        )
        eff_device = "cpu"

    bundle_dir = ensure_bundle(args.model_dir, args.repo, args.revision)
    tokenizer = _load_tokenizer(bundle_dir / "tokenizer.json")

    t_load = time.perf_counter()
    with Session.load(
        bundle_dir / "kiri_graph.json",
        device=eff_device,
        kv_cache_dtype=kv_dtype,
        max_context_length=args.max_context,
        prefill_chunk_size=args.prefill_chunk,
    ) as sess:
        load_ms = (time.perf_counter() - t_load) * 1000.0
        st = sess.arena_stats()
        kv_st = sess.kv_cache_stats()
        kv_desc = f"{_kv_dtype_label(kv_st, args.kv_cache)} ({kv_st.get('capacity_bytes', 0) / 1e6:.1f} MB max)"
        print(
            f"[kiri-runtime] Loaded {bundle_dir.name} on {sess.backend} in {load_ms:.0f} ms "
            f"(ctx={args.max_context}, kv={kv_desc}, arena={st['total_arena_bytes'] / 1e6:.2f} MB, "
            f"run_allocs={st['total_run_alloc_count']})",
            file=sys.stderr,
        )

        def reply_to(messages):
            return run_turn(
                sess,
                tokenizer,
                messages,
                thinking=not args.no_think,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )

        if not args.interactive:
            try:
                reply_to([{"role": "user", "content": args.prompt}])
            except _PromptError as exc:
                print(exc, file=sys.stderr)
                return 2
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
            user = {"role": "user", "content": user_text}
            print("Qwen3> ", end="", flush=True)
            try:
                reply = reply_to([*history, user])
            except _PromptError as exc:
                print(exc)
                continue
            history.extend([user, {"role": "assistant", "content": reply}])
            history = history[-4:]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
