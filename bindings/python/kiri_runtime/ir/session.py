"""Zero-PyTorch Unified Graph IR `Session` and generic pipeline drivers.

Requires only NumPy and the Python standard library (`mmap`, `json`, `pathlib`).
Never imports `torch` or `safetensors`.
"""

from __future__ import annotations

import json
import mmap
import struct
import threading
import time
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import numpy as np

from kiri_runtime.ir._native import _NativeSession, _exclusive

_IR_TO_NP_DTYPE: Dict[str, Any] = {
    "f32": np.float32,
    "float32": np.float32,
    "f16": np.float16,
    "float16": np.float16,
    "i8": np.int8,
    "int8": np.int8,
    "u8": np.uint8,
    "uint8": np.uint8,
    "i32": np.int32,
    "int32": np.int32,
    "i64": np.int64,
    "int64": np.int64,
}


def _normalize_bundle_doc(doc: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize a KIRI Graph IR `kiri_graph.json` dict."""
    if not isinstance(doc, Mapping):
        raise ValueError("Graph IR document must be a JSON object")

    raw_ver = doc.get("version")
    if raw_ver is not None and int(raw_ver) != 2:
        raise ValueError(f"Unsupported Graph IR version {raw_ver!r} (expected version 2)")

    raw_fns = doc.get("functions")
    if not isinstance(raw_fns, Mapping) or not raw_fns:
        raise ValueError("Graph IR document must contain a non-empty 'functions' mapping")
    functions: Dict[str, Dict[str, Any]] = {}
    for k, v in raw_fns.items():
        fn_copy = dict(v)
        if "version" in fn_copy and fn_copy["version"] != 2:
            fn_copy.pop("version", None)
        functions[str(k)] = fn_copy
    default_fn = str(doc.get("default_function") or next(iter(functions.keys())))
    if default_fn not in functions:
        raise ValueError(
            f"default_function={default_fn!r} not found in Graph IR functions {list(functions.keys())}"
        )
    pipeline = (
        dict(doc["pipeline"])
        if isinstance(doc.get("pipeline"), Mapping)
        else {"type": "single", "function": default_fn}
    )
    metadata = dict(doc["metadata"]) if isinstance(doc.get("metadata"), Mapping) else {}
    return {
        "format": str(doc.get("format", "kiri_graph_ir")),
        "version": 2,
        "name": str(doc.get("name", "bundle")),
        "default_function": default_fn,
        "functions": functions,
        "pipeline": pipeline,
        "metadata": metadata,
    }


def _extract_fn_input_specs(fn_doc: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    by_id = {td["id"]: td for td in fn_doc.get("tensors", ())}
    dims = fn_doc.get("max_dims", {})
    specs: Dict[str, Dict[str, Any]] = {}
    for item in fn_doc.get("inputs", ()):
        inline = item if isinstance(item, Mapping) else {}
        tid = inline["id"] if inline else item
        td = by_id.get(tid, inline)
        name = str(td.get("name", f"t{tid}"))
        sym_shape = td.get("sym_shape") or inline.get("sym_shape")
        shape = td.get("shape")
        if shape is None:
            shape = [dims[d] if isinstance(d, str) else d for d in sym_shape or ()]
        dt = str(td.get("dtype", "f32")).lower()
        specs[name] = {"name": name, "dtype": dt, "shape": shape, "sym_shape": sym_shape}
    return specs


def _make_zero_tensor(spec: Mapping[str, Any]) -> np.ndarray:
    np_dt = _IR_TO_NP_DTYPE.get(str(spec.get("dtype", "f32")).lower(), np.float32)
    shape = tuple(int(d) for d in spec.get("shape", ()))
    return np.zeros(shape, dtype=np_dt)


def _format_token_array(token_id: int, spec: Optional[Mapping[str, Any]]) -> np.ndarray:
    if spec is None:
        return np.array([[int(token_id)]], dtype=np.int64)
    np_dt = _IR_TO_NP_DTYPE.get(str(spec.get("dtype", "i64")).lower(), np.int64)
    shape = spec.get("shape") or []
    rank = len(shape)
    if rank == 0:
        return np.array(int(token_id), dtype=np_dt)
    return np.full((1,) * rank, int(token_id), dtype=np_dt)


def _format_prompt_array(prompt_ids: Sequence[int], spec: Optional[Mapping[str, Any]]) -> np.ndarray:
    np_dt = _IR_TO_NP_DTYPE.get(str(spec.get("dtype", "i64")).lower(), np.int64) if spec is not None else np.int64
    rank = len(spec["shape"]) if spec is not None else 2
    shape = (1,) * (rank - 1) + (len(prompt_ids),) if rank else ()
    return np.asarray(prompt_ids, dtype=np_dt).reshape(shape)


def _format_pos_array(pos_val: int, spec: Optional[Mapping[str, Any]]) -> np.ndarray:
    if spec is None:
        return np.array([int(pos_val)], dtype=np.int64)
    np_dt = _IR_TO_NP_DTYPE.get(str(spec.get("dtype", "i64")).lower(), np.int64)
    shape = spec.get("shape", [1])
    rank = len(shape)
    if rank == 0:
        return np.array(int(pos_val), dtype=np_dt)
    return np.full((1,) * rank, int(pos_val), dtype=np_dt)


def _last_step_logits(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    return arr.reshape(-1, int(arr.shape[-1]))[-1]


def _sample_next_token(
    logits: np.ndarray,
    *,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    repetition_penalty: float = 1.0,
    seen_tokens: Optional[Set[int]] = None,
    rng: Optional[np.random.Generator] = None,
) -> int:
    last = _last_step_logits(logits)
    has_rep = repetition_penalty != 1.0 and repetition_penalty > 0.0 and bool(seen_tokens)
    if temperature <= 0.0 and not has_rep:
        return int(np.argmax(last))

    scores = np.array(last, dtype=np.float64, copy=True)
    vocab = int(scores.shape[0])
    if has_rep and seen_tokens is not None:
        for tid in seen_tokens:
            if 0 <= tid < vocab:
                if scores[tid] > 0.0:
                    scores[tid] /= repetition_penalty
                else:
                    scores[tid] *= repetition_penalty

    if temperature <= 0.0:
        return int(np.argmax(scores))

    scores /= float(temperature)
    if top_k > 0 and top_k < vocab:
        top_idx = np.argpartition(scores, -top_k)[-top_k:]
        cand_scores = scores[top_idx]
    else:
        max_s = float(np.max(scores))
        mask = scores >= (max_s - 20.0)
        top_idx = np.flatnonzero(mask)
        if top_idx.size == 0:
            return int(np.argmax(scores))
        cand_scores = scores[top_idx]

    order = np.argsort(cand_scores)[::-1]
    top_idx = top_idx[order]
    cand_scores = cand_scores[order]

    cand_scores = cand_scores - float(cand_scores[0])
    probs = np.exp(cand_scores)
    probs /= float(np.sum(probs))

    if 0.0 < top_p < 1.0:
        cumsum = np.cumsum(probs)
        cutoff = int(np.searchsorted(cumsum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, int(probs.size)))
        top_idx = top_idx[:cutoff]
        probs = probs[:cutoff]
        probs /= float(np.sum(probs))

    gen = rng if rng is not None else np.random.default_rng()
    u = float(gen.random())
    pick = int(np.searchsorted(np.cumsum(probs), u, side="right"))
    pick = min(pick, int(top_idx.size) - 1)
    return int(top_idx[pick])


def _extract_enc_frame(
    enc_frames: np.ndarray,
    t: int,
    target_spec: Optional[Mapping[str, Any]],
) -> np.ndarray:
    if enc_frames.ndim == 3:
        frame = enc_frames[:, t : t + 1, :]
    elif enc_frames.ndim == 2:
        frame = enc_frames[t : t + 1, :]
    else:
        raise ValueError(
            f"Expected 2D [T, D] or 3D [B, T, D] encoder frames, got shape {enc_frames.shape}"
        )
    if target_spec is not None:
        t_shape = tuple(int(d) for d in target_spec.get("shape", ()))
        if t_shape and int(np.prod(t_shape)) == int(frame.size) and frame.shape != t_shape:
            frame = frame.reshape(t_shape)
    return np.ascontiguousarray(frame)


def _align_tensor_shape(arr: np.ndarray, target_spec: Optional[Mapping[str, Any]]) -> np.ndarray:
    if target_spec is None:
        return arr
    t_shape = tuple(int(d) for d in target_spec.get("shape", ()))
    if t_shape and int(np.prod(t_shape)) == int(arr.size) and arr.shape != t_shape:
        return np.ascontiguousarray(arr.reshape(t_shape))
    return arr


def _num_time_frames(enc_frames: np.ndarray) -> int:
    if enc_frames.ndim == 3:
        if enc_frames.shape[0] != 1:
            raise ValueError("TDT / RNN-T decoding requires batch size 1")
        return int(enc_frames.shape[1])
    if enc_frames.ndim == 2:
        return int(enc_frames.shape[0])
    raise ValueError(f"Expected 2D [T, D] or 3D [B, T, D] encoder frames, got shape {enc_frames.shape}")


def _slice_leading_frames(enc_frames: np.ndarray, count: int) -> np.ndarray:
    if enc_frames.ndim == 3:
        return enc_frames[:, :count, :]
    if enc_frames.ndim == 2:
        return enc_frames[:count, :]
    return enc_frames[:count]


def _configure_context_doc(
    bundle_doc: Dict[str, Any],
    *,
    max_context_length: Optional[int] = None,
    prefill_chunk_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Rewrite KV cache capacity (`max_context_length`) and dynamic working sequence
    (`prefill_chunk_size`) in-memory, matching `bindings/web/src/context.mjs`."""
    if max_context_length is None and prefill_chunk_size is None:
        return bundle_doc
    if max_context_length is not None and int(max_context_length) < 1:
        raise ValueError(f"max_context_length must be >= 1, got {max_context_length}")
    if prefill_chunk_size is not None and int(prefill_chunk_size) < 1:
        raise ValueError(f"prefill_chunk_size must be >= 1, got {prefill_chunk_size}")

    dtype_bytes = {
        "f32": 4, "float32": 4, "f16": 2, "float16": 2, "bf16": 2, "bfloat16": 2,
        "i8": 1, "int8": 1, "u8": 1, "uint8": 1, "i16": 2, "u16": 2,
        "i32": 4, "int32": 4, "i64": 8, "int64": 8,
    }

    def _eval_sym_expr(expr: Any, dims: Mapping[str, int]) -> Optional[int]:
        if isinstance(expr, int):
            return expr
        if not isinstance(expr, str):
            return None
        s = expr.strip()
        if s in dims:
            return int(dims[s])
        try:
            return int(s)
        except ValueError:
            pass
        # Simple safe integer arithmetic (e.g. "S", "S+1", "2*S")
        import re
        if not re.fullmatch(r"[A-Za-z0-9_+\-*/() ]+", s):
            return None
        env = {k: int(v) for k, v in dims.items()}
        try:
            val = eval(s, {"__builtins__": {}}, env)
            return int(val)
        except Exception:
            return None

    new_funcs: Dict[str, Any] = {}
    for fn_name, fn_doc in bundle_doc["functions"].items():
        if not isinstance(fn_doc, Mapping):
            new_funcs[fn_name] = fn_doc
            continue
        ops = fn_doc.get("ops") or []
        kv_ops = [op for op in ops if isinstance(op, Mapping) and op.get("op") == "kv_cache_update"]
        if not kv_ops:
            new_funcs[fn_name] = fn_doc
            continue

        tensors_raw = fn_doc.get("tensors")
        is_list = isinstance(tensors_raw, list)
        by_id: Dict[int, Dict[str, Any]] = {}
        by_name: Dict[str, Dict[str, Any]] = {}
        if is_list:
            tensors_copy = [dict(t) if isinstance(t, Mapping) else t for t in tensors_raw]
            for idx, t in enumerate(tensors_copy):
                if isinstance(t, dict):
                    tid = t.get("id", idx)
                    by_id[int(tid)] = t
                    if t.get("name"):
                        by_name[str(t["name"])] = t
        elif isinstance(tensors_raw, Mapping):
            tensors_copy = {k: (dict(v) if isinstance(v, Mapping) else v) for k, v in tensors_raw.items()}
            for k, t in tensors_copy.items():
                if isinstance(t, dict):
                    by_name[str(k)] = t
                    if "id" in t:
                        by_id[int(t["id"])] = t
        else:
            new_funcs[fn_name] = fn_doc
            continue

        def _resolve_t(ref: Any) -> Optional[Dict[str, Any]]:
            if isinstance(ref, int):
                return by_id.get(ref)
            if isinstance(ref, str):
                return by_name.get(ref)
            if isinstance(ref, Mapping):
                if "id" in ref and int(ref["id"]) in by_id:
                    return by_id[int(ref["id"])]
                if ref.get("name") and str(ref["name"]) in by_name:
                    return by_name[str(ref["name"])]
            return None

        kv_axes: Dict[int, int] = {}
        kv_names: Dict[str, int] = {}
        for op in kv_ops:
            outs = op.get("outputs") or []
            if not outs:
                continue
            t = _resolve_t(outs[0])
            if t is None:
                continue
            sh = t.get("shape") or t.get("max_shape") or []
            attrs = op.get("attrs") or {}
            ax = int(attrs.get("axis", op.get("axis", 2)))
            if ax < 0:
                ax += len(sh)
            if 0 <= ax < len(sh):
                if "id" in t:
                    kv_axes[int(t["id"])] = ax
                if t.get("name"):
                    kv_names[str(t["name"])] = ax

        max_dims = dict(fn_doc.get("max_dims") or {})
        seq_sym: Optional[str] = None
        if prefill_chunk_size is not None:
            for ref in fn_doc.get("inputs") or []:
                t = _resolve_t(ref)
                if not t:
                    continue
                dt = str(t.get("dtype", "")).lower()
                sh = t.get("shape") or t.get("max_shape") or []
                ss = t.get("sym_shape") or []
                if dt in ("i64", "int64", "i32", "int32") and sh and len(ss) == len(sh):
                    if isinstance(ss[-1], str) and ss[-1].isidentifier() and int(sh[-1]) > int(prefill_chunk_size):
                        seq_sym = ss[-1]
                        max_dims[seq_sym] = int(prefill_chunk_size)
                        break

        new_ops = []
        for op in ops:
            if isinstance(op, Mapping) and op.get("op") == "kv_cache_update" and max_context_length is not None:
                op_c = dict(op)
                attrs_c = dict(op_c.get("attrs") or {})
                attrs_c["max_len"] = int(max_context_length)
                op_c["attrs"] = attrs_c
                new_ops.append(op_c)
            else:
                new_ops.append(op)

        def _resize_tensor_dict(t: Dict[str, Any]) -> None:
            sh = t.get("shape") or t.get("max_shape")
            if not isinstance(sh, list):
                return
            ss = t.get("sym_shape")
            ax = kv_axes.get(int(t["id"])) if "id" in t else None
            if ax is None and t.get("name"):
                ax = kv_names.get(str(t["name"]))
            new_sh = list(sh)
            new_ss = list(ss) if isinstance(ss, list) else None
            changed = False
            for i, dim in enumerate(sh):
                if ax is not None and i == ax and max_context_length is not None:
                    new_sh[i] = int(max_context_length)
                    if new_ss is not None and i < len(new_ss):
                        new_ss[i] = int(max_context_length)
                    changed = True
                elif seq_sym is not None and new_ss is not None and i < len(new_ss) and isinstance(new_ss[i], str):
                    if seq_sym in new_ss[i]:
                        val = _eval_sym_expr(new_ss[i], max_dims)
                        if val is not None and val > 0:
                            new_sh[i] = val
                            changed = True
            if changed:
                if "shape" in t:
                    t["shape"] = new_sh
                if "max_shape" in t:
                    t["max_shape"] = new_sh
                if new_ss is not None:
                    t["sym_shape"] = new_ss
                t.pop("arena_offset", None)
                eb = dtype_bytes.get(str(t.get("dtype", "f32")).lower(), 4)
                numel = 1
                for d in new_sh:
                    numel *= int(d)
                t["bytes"] = numel * eb

        for t in (tensors_copy if is_list else tensors_copy.values()):
            if isinstance(t, dict):
                _resize_tensor_dict(t)

        fn_copy = dict(fn_doc)
        fn_copy["ops"] = new_ops
        fn_copy["tensors"] = tensors_copy
        fn_copy["max_dims"] = max_dims
        fn_copy["arena_bytes"] = 0
        fn_copy["naive_bytes"] = 0
        fn_copy["num_slots"] = 0
        new_funcs[fn_name] = fn_copy

    out_doc = dict(bundle_doc)
    out_doc["functions"] = new_funcs
    if max_context_length is not None:
        meta = dict(out_doc.get("metadata") or {})
        meta["max_seq_len"] = int(max_context_length)
        out_doc["metadata"] = meta
    return out_doc


class Session:
    """Zero-PyTorch Unified Graph IR execution session (single-function v1 & multi-function v2).

    Memory-maps `model.safetensors` ONCE and shares it zero-copy across all function
    graphs via `libkiri_runtime`. Supports direct `run(inputs)` on the default function,
    named `call(fn_name, inputs)`, native autoregressive `generate(...)`, and dynamic
    pipelines (`run_pipeline`, `step_chunk`, `tdt_decode_frames`).
    """

    def __init__(
        self,
        bundle_doc: Dict[str, Any],
        sessions: Dict[str, _NativeSession],
        *,
        mmap_obj: Optional[mmap.mmap] = None,
        file_obj: Optional[BinaryIO] = None,
        pinned_weights: Optional[Any] = None,
    ) -> None:
        # A pipeline calls other public methods while owning the whole step.
        self._lock = threading.RLock()
        self._doc = bundle_doc
        self._sessions: Dict[str, _NativeSession] = sessions
        self._mmap: Optional[mmap.mmap] = mmap_obj
        self._file: Optional[BinaryIO] = file_obj
        self._pinned_weights: Optional[Any] = pinned_weights
        self._fn_docs: Dict[str, Dict[str, Any]] = dict(bundle_doc["functions"])
        self._input_specs: Dict[str, Dict[str, Dict[str, Any]]] = {
            fn_name: _extract_fn_input_specs(fn_doc)
            for fn_name, fn_doc in self._fn_docs.items()
        }
        self._streaming_states: Optional[Dict[str, np.ndarray]] = None
        self._streaming_tdt_state: Optional[Dict[str, Any]] = None
        self._decode_state: Dict[str, Tuple[int, Dict[str, np.ndarray]]] = {}

    @classmethod
    def is_available(cls, lib_path: Optional[Union[str, Path]] = None) -> bool:
        """Return True if the native `libkiri_runtime` shared library can be loaded."""
        return _NativeSession.is_available(lib_path)

    @classmethod
    def available_backends(cls, lib_path: Optional[Union[str, Path]] = None) -> List[str]:
        """Return compiled & available hardware backends (e.g. ['cpu', 'metal', 'cuda'])."""
        return _NativeSession.available_backends(lib_path)

    @classmethod
    def device_name_for(cls, device: str, lib_path: Optional[Union[str, Path]] = None) -> str:
        """Return human-readable hardware device name for a backend selector."""
        return _NativeSession.device_name_for(device, lib_path)

    @classmethod
    def load(
        cls,
        graph_path: Union[str, Path],
        weights_path: Optional[Union[str, Path]] = None,
        *,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        max_context_length: Optional[int] = None,
        prefill_chunk_size: Optional[int] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "Session":
        """Load a v1 or v2 KIRI Graph IR bundle from disk with a single shared mmap."""
        gp = Path(graph_path)
        if gp.is_dir():
            wp = Path(weights_path) if weights_path is not None else (gp / "model.safetensors")
            gp = gp / "kiri_graph.json"
        else:
            wp = Path(weights_path) if weights_path is not None else (gp.parent / "model.safetensors")

        if not gp.is_file():
            raise FileNotFoundError(f"Missing kiri_graph.json: {gp}")
        if not wp.is_file():
            raise FileNotFoundError(f"Missing model.safetensors: {wp}")

        raw_doc = json.loads(gp.read_text(encoding="utf-8"))
        bundle_doc = _configure_context_doc(
            _normalize_bundle_doc(raw_doc),
            max_context_length=max_context_length,
            prefill_chunk_size=prefill_chunk_size,
        )

        file_obj = open(wp, "rb")
        mmap_obj: Optional[mmap.mmap] = None
        sessions: Dict[str, _NativeSession] = {}
        try:
            mmap_obj = mmap.mmap(file_obj.fileno(), 0, access=mmap.ACCESS_READ)
            for fn_name, fn_doc in bundle_doc["functions"].items():
                fn_json_bytes = json.dumps(fn_doc, separators=(",", ":")).encode("utf-8")
                sessions[fn_name] = _NativeSession.from_memory(
                    fn_json_bytes,
                    mmap_obj,
                    copy_weights=False,
                    device=device,
                    device_id=device_id,
                    enable_fusion=enable_fusion,
                    enable_repack=enable_repack,
                    enable_graph_capture=enable_graph_capture,
                    enable_l2_pin=enable_l2_pin,
                    kv_cache_dtype=kv_cache_dtype,
                    num_threads=num_threads,
                    lib_path=lib_path,
                )
        except Exception:
            for s in sessions.values():
                s.close()
            sessions.clear()
            if mmap_obj is not None:
                try:
                    mmap_obj.close()
                except BufferError:
                    pass
            file_obj.close()
            raise

        return cls(bundle_doc, sessions, mmap_obj=mmap_obj, file_obj=file_obj)

    @classmethod
    def from_memory(
        cls,
        graph_json: Union[bytes, bytearray, memoryview, str, Mapping[str, Any]],
        weights_buf: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = False,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        max_context_length: Optional[int] = None,
        prefill_chunk_size: Optional[int] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "Session":
        """Load a v1 or v2 KIRI Graph IR session directly from in-memory buffers."""
        if isinstance(graph_json, Mapping):
            raw_doc = graph_json
        elif isinstance(graph_json, str):
            raw_doc = json.loads(graph_json)
        else:
            raw_doc = json.loads(bytes(graph_json).decode("utf-8"))

        bundle_doc = _configure_context_doc(
            _normalize_bundle_doc(raw_doc),
            max_context_length=max_context_length,
            prefill_chunk_size=prefill_chunk_size,
        )
        sessions: Dict[str, _NativeSession] = {}
        try:
            for fn_name, fn_doc in bundle_doc["functions"].items():
                fn_json_bytes = json.dumps(fn_doc, separators=(",", ":")).encode("utf-8")
                sessions[fn_name] = _NativeSession.from_memory(
                    fn_json_bytes,
                    weights_buf,
                    copy_weights=copy_weights,
                    device=device,
                    device_id=device_id,
                    enable_fusion=enable_fusion,
                    enable_repack=enable_repack,
                    enable_graph_capture=enable_graph_capture,
                    enable_l2_pin=enable_l2_pin,
                    kv_cache_dtype=kv_cache_dtype,
                    num_threads=num_threads,
                    lib_path=lib_path,
                )
        except Exception:
            for s in sessions.values():
                s.close()
            sessions.clear()
            raise

        return cls(bundle_doc, sessions, pinned_weights=None if copy_weights else weights_buf)

    @classmethod
    def load_memory(
        cls,
        graph_json: Union[bytes, bytearray, memoryview, str, Mapping[str, Any]],
        weights_bytes: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = True,
        device: str = "auto",
        device_id: int = 0,
        enable_fusion: bool = True,
        enable_repack: bool = True,
        enable_graph_capture: bool = True,
        enable_l2_pin: bool = True,
        kv_cache_dtype: Optional[Union[str, int]] = None,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "Session":
        """Convenience wrapper around `from_memory(..., copy_weights=True)`."""
        return cls.from_memory(
            graph_json,
            weights_bytes,
            copy_weights=copy_weights,
            device=device,
            device_id=device_id,
            enable_fusion=enable_fusion,
            enable_repack=enable_repack,
            enable_graph_capture=enable_graph_capture,
            enable_l2_pin=enable_l2_pin,
            kv_cache_dtype=kv_cache_dtype,
            num_threads=num_threads,
            lib_path=lib_path,
        )

    # ------------------------------------------------------------------
    # Properties & Introspection
    # ------------------------------------------------------------------

    @property
    def abi_version(self) -> int:
        return self.get_session(self.default_function).abi_version

    @property
    def function_names(self) -> List[str]:
        return list(self._sessions.keys())

    @property
    def default_function(self) -> str:
        return str(self._doc["default_function"])

    @property
    def input_names(self) -> List[str]:
        return self.get_session(self.default_function).input_names

    @property
    def output_names(self) -> List[str]:
        return self.get_session(self.default_function).output_names

    @property
    def input_dtypes(self) -> Dict[str, str]:
        return self.get_session(self.default_function).input_dtypes

    @property
    def output_dtypes(self) -> Dict[str, str]:
        return self.get_session(self.default_function).output_dtypes

    @property
    def backend(self) -> str:
        return self.get_session(self.default_function).backend

    @property
    def backends(self) -> Dict[str, str]:
        return {fn_name: sess.backend for fn_name, sess in self._sessions.items()}

    @property
    def device_name(self) -> str:
        return self.get_session(self.default_function).device_name

    @property
    def pipeline(self) -> Dict[str, Any]:
        return dict(self._doc["pipeline"])

    @property
    def metadata(self) -> Dict[str, Any]:
        return dict(self._doc["metadata"])

    def get_session(self, fn_name: str) -> _NativeSession:
        if fn_name not in self._sessions:
            raise KeyError(
                f"Unknown session function {fn_name!r}; available: {list(self._sessions.keys())}"
            )
        return self._sessions[fn_name]

    @_exclusive
    def kv_cache_stats(self, fn_name: Optional[str] = None) -> Dict[str, int]:
        """Return committed KV payload and page counts for `fn_name` (defaults to `default_function`)."""
        return self.get_session(fn_name or self.default_function).kv_cache_stats()

    @_exclusive
    def fusion_stats(self, fn_name: Optional[str] = None) -> Dict[str, int]:
        """Return runtime graph fusion statistics for `fn_name` (defaults to `default_function`)."""
        return self.get_session(fn_name or self.default_function).fusion_stats()

    @_exclusive
    def stats(self) -> Dict[str, Any]:
        per_fn: Dict[str, Dict[str, Any]] = {}
        total_arena = 0
        total_naive = 0
        total_repacked = 0
        total_ops_before = 0
        total_ops_after = 0
        total_gpu_ops = 0
        total_cpu_fallback = 0
        total_allocs = 0
        weight_mmap_bytes = 0
        for fn_name, sess in self._sessions.items():
            st = sess.stats()
            per_fn[fn_name] = st
            total_arena += int(st["arena_bytes"])
            total_naive += int(st["naive_bytes"])
            total_repacked += int(st["repacked_bytes"])
            total_ops_before += int(st["ops_before"])
            total_ops_after += int(st["ops_after"])
            total_gpu_ops += int(st["gpu_ops_dispatched"])
            total_cpu_fallback += int(st["cpu_fallback_ops"])
            total_allocs += int(st["run_alloc_count"])
            weight_mmap_bytes = max(weight_mmap_bytes, int(st["weight_mmap_bytes"]))
        def_st = per_fn.get(self.default_function, {})
        return {
            "backend": self.backend,
            "device_name": self.device_name,
            "arena_bytes": int(def_st.get("arena_bytes", total_arena)),
            "naive_bytes": int(def_st.get("naive_bytes", total_naive)),
            "repacked_bytes": int(def_st.get("repacked_bytes", total_repacked)),
            "scratch_bytes": int(def_st.get("scratch_bytes", 0)),
            "num_tensors": int(def_st.get("num_tensors", 0)),
            "num_slots": int(def_st.get("num_slots", 0)),
            "ops_before": int(def_st.get("ops_before", total_ops_before)),
            "ops_after": int(def_st.get("ops_after", total_ops_after)),
            "num_ops": int(def_st.get("num_ops", total_ops_after)),
            "zero_copy_reshapes": int(def_st.get("zero_copy_reshapes", 0)),
            "fused_residual_rms": int(def_st.get("fused_residual_rms", 0)),
            "fused_swiglu": int(def_st.get("fused_swiglu", 0)),
            "fused_horiz_linears": int(def_st.get("fused_horiz_linears", 0)),
            "gpu_ops_dispatched": int(def_st.get("gpu_ops_dispatched", total_gpu_ops)),
            "cpu_fallback_ops": int(def_st.get("cpu_fallback_ops", total_cpu_fallback)),
            "run_alloc_count": int(def_st.get("run_alloc_count", total_allocs)),
            "total_arena_bytes": total_arena,
            "total_naive_bytes": total_naive,
            "weight_mmap_bytes": weight_mmap_bytes,
            "total_repacked_bytes": total_repacked,
            "total_ops_before": total_ops_before,
            "total_ops_after": total_ops_after,
            "total_gpu_ops_dispatched": total_gpu_ops,
            "total_cpu_fallback_ops": total_cpu_fallback,
            "total_run_alloc_count": total_allocs,
            "functions": per_fn,
        }

    @_exclusive
    def arena_stats(self) -> Dict[str, Any]:
        per_fn: Dict[str, Dict[str, int]] = {}
        total_arena = 0
        total_naive = 0
        total_ops = 0
        total_allocs = 0
        weight_mmap_bytes = 0
        for fn_name, sess in self._sessions.items():
            st = sess.arena_stats()
            per_fn[fn_name] = st
            total_arena += int(st["arena_bytes"])
            total_naive += int(st["naive_bytes"])
            total_ops += int(st["num_ops"])
            total_allocs += int(st["run_alloc_count"])
            weight_mmap_bytes = max(weight_mmap_bytes, int(st["weight_mmap_bytes"]))
        def_st = per_fn.get(self.default_function, {})
        return {
            "arena_bytes": int(def_st.get("arena_bytes", total_arena)),
            "naive_bytes": int(def_st.get("naive_bytes", total_naive)),
            "num_ops": int(def_st.get("num_ops", total_ops)),
            "num_tensors": int(def_st.get("num_tensors", 0)),
            "num_slots": int(def_st.get("num_slots", 0)),
            "run_alloc_count": int(def_st.get("run_alloc_count", total_allocs)),
            "gpu_ops_dispatched": int(def_st.get("gpu_ops_dispatched", 0)),
            "cpu_fallback_ops": int(def_st.get("cpu_fallback_ops", 0)),
            "total_arena_bytes": total_arena,
            "total_naive_bytes": total_naive,
            "weight_mmap_bytes": weight_mmap_bytes,
            "total_num_ops": total_ops,
            "total_run_alloc_count": total_allocs,
            "functions": per_fn,
        }

    # ------------------------------------------------------------------
    # Execution & State Reset
    # ------------------------------------------------------------------

    @_exclusive
    def run(
        self,
        inputs: Mapping[str, Any],
        *,
        fn_name: Optional[str] = None,
        as_torch: bool = False,
        reuse_inputs: bool = False,
    ) -> Dict[str, Any]:
        """Execute `fn_name` (defaults to `default_function`) and return outputs."""
        sess = self.get_session(fn_name or self.default_function)
        return sess.run(dict(inputs), as_torch=as_torch, reuse_inputs=reuse_inputs)

    @_exclusive
    def call(
        self,
        fn_name: str,
        inputs: Mapping[str, Any],
        *,
        as_torch: bool = False,
        reuse_inputs: bool = False,
    ) -> Dict[str, Any]:
        """Execute a single named function in the session and return outputs."""
        sess = self.get_session(fn_name)
        return sess.run(dict(inputs), as_torch=as_torch, reuse_inputs=reuse_inputs)

    @_exclusive
    def reset_state(self) -> None:
        """Reset all function stateful buffers (KV-cache, LICM) and streaming pipeline states."""
        for sess in self._sessions.values():
            try:
                sess.reset_state()
            except NotImplementedError:
                pass
        self._streaming_states = None
        self._streaming_tdt_state = None
        self._decode_state.clear()

    @_exclusive
    def kv_truncate(self, new_len: int, *, fn_name: Optional[str] = None) -> None:
        """Truncate KV-cache length to `new_len` (zero-alloc rollback for speculative decoding)."""
        if fn_name is not None:
            self.get_session(fn_name).kv_truncate(int(new_len))
        else:
            for sess in self._sessions.values():
                sess.kv_truncate(int(new_len))

    def _read_safetensors_i32(self, key: str) -> Optional[np.ndarray]:
        buf = self._mmap
        if buf is None or len(buf) < 8:
            return None
        hdr_len = struct.unpack_from("<Q", buf, 0)[0]
        if 8 + hdr_len > len(buf):
            return None
        hdr = json.loads(bytes(buf[8 : 8 + hdr_len]).decode("utf-8"))
        meta = hdr.get(key)
        if not isinstance(meta, dict):
            return None
        off0, off1 = meta["data_offsets"]
        raw = bytes(buf[8 + hdr_len + off0 : 8 + hdr_len + off1])
        return np.frombuffer(raw, dtype=np.int32).copy()

    # ------------------------------------------------------------------
    # TDT / RNN-T Incremental Greedy Decoder Helpers
    # ------------------------------------------------------------------

    def _resolve_tdt_config(self, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        if config is not None:
            return dict(config)
        pipe = self._doc["pipeline"]
        if pipe.get("type") == "streaming_cached" and isinstance(pipe.get("decoder"), Mapping):
            return dict(pipe["decoder"])
        return dict(pipe)

    @_exclusive
    def init_tdt_state(self, config: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Initialize TDT / RNN-T greedy decoder state by priming `prednet_step` with `blank_id`."""
        cfg = self._resolve_tdt_config(config)
        pred_fn = str(cfg.get("prednet_function", "prednet_step"))
        pred_tok_in = str(cfg.get("pred_token_input", "token"))
        pred_out_name = str(cfg.get("pred_output", "pred_proj"))
        blank_id = int(cfg["blank_id"])
        pred_state_pairs: List[Tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in (cfg.get("pred_state_pairs") or ())
        ]

        pred_specs = self._input_specs.get(pred_fn, {})
        states: Dict[str, np.ndarray] = {}
        for in_name, _out_name in pred_state_pairs:
            if in_name not in pred_specs:
                raise KeyError(f"pred_state_pairs input {in_name!r} not found in function {pred_fn!r}")
            states[in_name] = _make_zero_tensor(pred_specs[in_name])

        tok_arr = _format_token_array(blank_id, pred_specs.get(pred_tok_in))
        pred_in: Dict[str, Any] = {pred_tok_in: tok_arr, **states}
        pred_out = self.call(pred_fn, pred_in)
        pred_proj = pred_out[pred_out_name]
        for in_name, out_name in pred_state_pairs:
            states[in_name] = pred_out[out_name]

        return {
            "pred_proj": pred_proj,
            "states": states,
            "last_token": blank_id,
            "time_offset": 0,
            "skip_frames": 0,
            "symbols_on_frame": 0,
            "tokens": [],
            "timestamps": [],
        }

    @_exclusive
    def tdt_decode_frames(
        self,
        enc_frames: np.ndarray,
        state: Optional[Dict[str, Any]] = None,
        *,
        config: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run exact TDT / RNN-T greedy decoding over encoder frames, updating `state` incrementally."""
        cfg = self._resolve_tdt_config(config)
        if state is None:
            state = self.init_tdt_state(cfg)

        pipe_type = str(cfg.get("type", "tdt_greedy")).lower()
        pred_fn = str(cfg.get("prednet_function", "prednet_step"))
        joint_fn = str(cfg.get("joint_function", "joint_step"))
        blank_id = int(cfg["blank_id"])
        raw_durations = cfg.get("durations")
        if raw_durations is None:
            durations = [1] if pipe_type == "rnnt_greedy" else [0, 1, 2, 3, 4]
        else:
            durations = [int(d) for d in raw_durations]
        max_symbols = int(cfg.get("max_symbols", 10))

        pred_tok_in = str(cfg.get("pred_token_input", "token"))
        pred_out_name = str(cfg.get("pred_output", "pred_proj"))
        joint_enc_in = str(cfg.get("joint_enc_input", "enc_proj"))
        joint_pred_in = str(cfg.get("joint_pred_input", "pred_proj"))
        joint_out_name = str(cfg.get("joint_output", "logits"))
        pred_state_pairs: List[Tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in (cfg.get("pred_state_pairs") or ())
        ]

        pred_specs = self._input_specs.get(pred_fn, {})
        joint_specs = self._input_specs.get(joint_fn, {})
        joint_enc_spec = joint_specs.get(joint_enc_in)
        joint_pred_spec = joint_specs.get(joint_pred_in)
        pred_tok_spec = pred_specs.get(pred_tok_in)

        enc_arr = np.asarray(enc_frames)
        total_t = _num_time_frames(enc_arr)
        t = int(state.get("skip_frames", 0))
        state["skip_frames"] = 0
        time_offset = int(state.get("time_offset", 0))
        symbols_on_frame = int(state.get("symbols_on_frame", 0))
        pred_proj = state["pred_proj"]
        states: Dict[str, np.ndarray] = state["states"]

        new_tokens: List[int] = []
        new_timestamps: List[int] = []

        use_tdt_durations = len(durations) > 1
        vocab_end = blank_id + 1

        while t < total_t:
            enc_t = _extract_enc_frame(enc_arr, t, joint_enc_spec)
            pred_t = _align_tensor_shape(pred_proj, joint_pred_spec)
            joint_out = self.call(joint_fn, {joint_enc_in: enc_t, joint_pred_in: pred_t})
            logits = np.asarray(joint_out[joint_out_name]).reshape(-1)

            label_logits = logits[:vocab_end]
            label = int(np.argmax(label_logits))

            if use_tdt_durations:
                dur_logits = logits[vocab_end : vocab_end + len(durations)]
                dur = int(durations[int(np.argmax(dur_logits))])
            else:
                # Plain RNN-T: blank advances by durations[0] (default 1); non-blank stays on frame (dur=0)
                if label == blank_id:
                    dur = int(durations[0]) if durations else 1
                else:
                    dur = 0

            if label == blank_id:
                if dur == 0:
                    dur = 1
                t += dur
                symbols_on_frame = 0
            else:
                new_tokens.append(label)
                new_timestamps.append(time_offset + t)

                tok_arr = _format_token_array(label, pred_tok_spec)
                pred_in: Dict[str, Any] = {pred_tok_in: tok_arr, **states}
                pred_out = self.call(pred_fn, pred_in)
                pred_proj = pred_out[pred_out_name]
                for in_name, out_name in pred_state_pairs:
                    states[in_name] = pred_out[out_name]
                state["last_token"] = label

                if dur == 0:
                    symbols_on_frame += 1
                    if symbols_on_frame >= max_symbols:
                        t += 1
                        symbols_on_frame = 0
                else:
                    t += dur
                    symbols_on_frame = 0

        state["pred_proj"] = pred_proj
        state["states"] = states
        state["time_offset"] = time_offset + total_t
        state["skip_frames"] = max(0, t - total_t)
        state["symbols_on_frame"] = symbols_on_frame
        state["tokens"].extend(new_tokens)
        state["timestamps"].extend(new_timestamps)

        return {
            "tokens": new_tokens,
            "timestamps": new_timestamps,
            "state": state,
        }

    # ------------------------------------------------------------------
    # Streaming Cached Chunk Step
    # ------------------------------------------------------------------

    @_exclusive
    def step_chunk(
        self,
        inputs: Mapping[str, Any],
        *,
        reset: bool = False,
        config: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute one stateful streaming chunk (with optional incremental TDT/RNN-T decoding)."""
        if reset:
            self.reset_state()

        cfg = dict(config) if config is not None else dict(self._doc["pipeline"])
        chunk_fn = str(cfg.get("chunk_function", "encoder_chunk"))
        state_pairs: List[Tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in (cfg.get("state_pairs") or ())
        ]
        chunk_specs = self._input_specs.get(chunk_fn, {})

        if self._streaming_states is None:
            self._streaming_states = {}
            for in_name, _out_name in state_pairs:
                if in_name not in chunk_specs:
                    raise KeyError(
                        f"streaming_cached state_pairs input {in_name!r} not found in function {chunk_fn!r}"
                    )
                self._streaming_states[in_name] = _make_zero_tensor(chunk_specs[in_name])

        call_inputs: Dict[str, Any] = dict(self._streaming_states)
        call_inputs.update(inputs)
        chunk_out = self.call(chunk_fn, call_inputs)

        for in_name, out_name in state_pairs:
            self._streaming_states[in_name] = chunk_out[out_name]

        decoder_cfg = cfg.get("decoder")
        if isinstance(decoder_cfg, Mapping):
            dec_type = str(decoder_cfg.get("type", "tdt_greedy")).lower()
            if dec_type not in ("tdt_greedy", "rnnt_greedy"):
                raise ValueError(f"Unsupported streaming_cached decoder type: {dec_type!r}")
            if self._streaming_tdt_state is None:
                self._streaming_tdt_state = self.init_tdt_state(decoder_cfg)
            enc_out_key = str(
                cfg.get("chunk_output") or decoder_cfg.get("encoder_output", "enc_proj")
            )
            frames = chunk_out[enc_out_key]
            commit_frames = cfg.get("commit_frames")
            if commit_frames is not None:
                frames = _slice_leading_frames(frames, int(commit_frames))
            dec_res = self.tdt_decode_frames(
                frames,
                self._streaming_tdt_state,
                config=decoder_cfg,
            )
            return {
                "outputs": chunk_out,
                "tokens": dec_res["tokens"],
                "timestamps": dec_res["timestamps"],
                "all_tokens": list(self._streaming_tdt_state["tokens"]),
            }

        return {"outputs": chunk_out}

    # ------------------------------------------------------------------
    # Generic Dynamic Pipeline Runner
    # ------------------------------------------------------------------

    def _run_autoregressive(
        self,
        inputs: Mapping[str, Any],
        cfg: Mapping[str, Any],
    ) -> Dict[str, Any]:
        prefill_fn = cfg.get("prefill_function")
        step_fn = str(
            cfg.get("step_function")
            or ("decode_step" if "decode_step" in self._sessions else self.default_function)
        )
        token_input = str(cfg.get("token_input", "input_ids"))
        pos_input_raw = cfg.get("pos_input")
        pos_input = str(pos_input_raw) if pos_input_raw else None
        logits_output = str(cfg.get("logits_output", "logits"))
        bos_id = cfg.get("bos_id")
        eos_id = cfg.get("eos_id")
        stop_ids_set: Set[int] = set()
        if eos_id is not None:
            stop_ids_set.add(int(eos_id))
        raw_stop_ids = cfg.get("stop_ids")
        if raw_stop_ids is not None:
            for sid in raw_stop_ids:
                stop_ids_set.add(int(sid))

        max_tokens = int(cfg.get("max_tokens", 64))
        temperature = float(cfg.get("temperature", 0.0))
        top_p = float(cfg.get("top_p", 1.0))
        top_k = int(cfg.get("top_k", 0))
        repetition_penalty = float(cfg.get("repetition_penalty", 1.0))
        seed = cfg.get("seed")
        rng = np.random.default_rng(int(seed)) if seed is not None else None
        on_token: Optional[Callable[[int, Dict[str, Any]], Any]] = cfg.get("on_token") or cfg.get("onToken")

        state_pairs: List[Tuple[str, str]] = [
            (str(pair[0]), str(pair[1])) for pair in (cfg.get("state_pairs") or ())
        ]
        do_reset = bool(cfg.get("reset", True))
        if do_reset:
            self.reset_state()

        step_specs = self._input_specs.get(step_fn, {})
        step_tok_spec = step_specs.get(token_input)
        step_pos_spec = step_specs.get(pos_input) if pos_input is not None else None
        state_in_names = {in_name for in_name, _ in state_pairs}

        # Record only tokens submitted to the graph. The last sampled token
        # has not been fed back yet, and a ring's live length may be smaller.
        start_pos, previous = self._decode_state.get(step_fn, (0, {}))
        if pos_input is not None and pos_input in inputs:
            supplied = np.asarray(inputs[pos_input])
            if supplied.size != 1 or supplied.dtype.kind not in "iu" or int(supplied.item()) < 0:
                raise ValueError("Position input must contain a single nonnegative integer")
            start_pos = int(supplied.item())
        states = {name: previous[name] for name in state_in_names if name in previous}
        for in_name, _out_name in state_pairs:
            if in_name in inputs:
                states[in_name] = np.asarray(inputs[in_name])
            elif in_name not in states:
                init_spec = (
                    self._input_specs.get(str(prefill_fn), {}).get(in_name)
                    if prefill_fn
                    else None
                ) or step_specs.get(in_name)
                if init_spec is None:
                    raise KeyError(f"state_pairs input {in_name!r} not found in graph IR")
                states[in_name] = _make_zero_tensor(init_spec)

        extra_inputs = {
            k: v
            for k, v in inputs.items()
            if k != token_input and k != pos_input and k not in state_in_names
        }

        # Resolve prompt token sequence
        if token_input in inputs:
            prompt_raw = np.asarray(inputs[token_input], dtype=np.int64)
            prompt_ids = [int(v) for v in prompt_raw.reshape(-1)]
        elif bos_id is not None:
            prompt_ids = [int(bos_id)]
        else:
            raise ValueError(
                f"autoregressive pipeline requires input {token_input!r} or config 'bos_id'"
            )

        if not prompt_ids:
            raise ValueError("autoregressive pipeline requires at least 1 prompt or BOS token")

        def _filter_inputs_for(fn_name: str, base_in: Dict[str, Any]) -> Dict[str, Any]:
            fn_specs = self._input_specs.get(fn_name)
            if not fn_specs:
                return base_in
            return {k: v for k, v in base_in.items() if k in fn_specs}

        def _consume(out: Dict[str, np.ndarray], count: int) -> np.ndarray:
            for in_name, out_name in state_pairs:
                if out_name in out:
                    states[in_name] = out[out_name]
            self._decode_state[step_fn] = start_pos + count, states
            return out[logits_output]

        seen_tokens: Optional[Set[int]] = set(prompt_ids) if repetition_penalty != 1.0 else None
        t_start = time.perf_counter()

        # 1. Prefill phase
        last_logits: Optional[np.ndarray] = None
        if prefill_fn is not None:
            pf_name = str(prefill_fn)
            pf_specs = self._input_specs.get(pf_name, {})
            pf_tok_spec = pf_specs.get(token_input)
            pf_pos_spec = pf_specs.get(pos_input) if pos_input is not None else None
            pf_tok_arr = _format_prompt_array(prompt_ids, pf_tok_spec)
            pf_base: Dict[str, Any] = {**extra_inputs, **states, token_input: pf_tok_arr}
            if pos_input is not None:
                pf_base[pos_input] = _format_pos_array(start_pos, pf_pos_spec)
            pf_in = _filter_inputs_for(pf_name, pf_base)
            pf_out = self.call(pf_name, pf_in)
            last_logits = _consume(pf_out, len(prompt_ids))
        else:
            # Determine chunk capacity for multi-token prompt prefill
            chunk_cap = 1
            if len(prompt_ids) == 1:
                chunk_cap = 1
            elif step_tok_spec is not None:
                sym_shape = step_tok_spec.get("sym_shape")
                has_sym = sym_shape and isinstance(sym_shape[-1], str) and sym_shape[-1]
                max_seq = int(step_tok_spec["shape"][-1]) if step_tok_spec["shape"] else 1
                if has_sym and max_seq > 1:
                    chunk_cap = max_seq

            if chunk_cap >= len(prompt_ids):
                p_arr = _format_prompt_array(prompt_ids, step_tok_spec)
                base_in: Dict[str, Any] = {**extra_inputs, **states, token_input: p_arr}
                if pos_input is not None:
                    base_in[pos_input] = _format_pos_array(start_pos, step_pos_spec)
                out = self.call(step_fn, _filter_inputs_for(step_fn, base_in))
                last_logits = _consume(out, len(prompt_ids))
            elif chunk_cap > 1:
                for p_idx in range(0, len(prompt_ids), chunk_cap):
                    chunk = prompt_ids[p_idx : p_idx + chunk_cap]
                    p_arr = _format_prompt_array(chunk, step_tok_spec)
                    base_in = {**extra_inputs, **states, token_input: p_arr}
                    if pos_input is not None:
                        base_in[pos_input] = _format_pos_array(start_pos + p_idx, step_pos_spec)
                    out = self.call(step_fn, _filter_inputs_for(step_fn, base_in))
                    last_logits = _consume(out, p_idx + len(chunk))
            else:
                for p_idx, tok in enumerate(prompt_ids):
                    tok_arr = _format_token_array(tok, step_tok_spec)
                    base_in = {**extra_inputs, **states, token_input: tok_arr}
                    if pos_input is not None:
                        base_in[pos_input] = _format_pos_array(start_pos + p_idx, step_pos_spec)
                    out = self.call(step_fn, _filter_inputs_for(step_fn, base_in))
                    last_logits = _consume(out, p_idx + 1)

        assert last_logits is not None
        t_decode_start = time.perf_counter()
        next_tok = _sample_next_token(
            last_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seen_tokens=seen_tokens,
            rng=rng,
        )
        generated: List[int] = []

        if max_tokens <= 0:
            return {"tokens": generated, "logits": last_logits}

        prompt_len = len(prompt_ids)
        step = 0

        # 2. Autoregressive decode loop
        while True:
            if next_tok in stop_ids_set:
                break
            generated.append(next_tok)
            if seen_tokens is not None:
                seen_tokens.add(next_tok)

            if on_token is not None:
                now = time.perf_counter()
                elapsed_ms = max(0.0, (now - t_start) * 1000.0)
                is_prefill = step == 0
                decode_elapsed_s = max(0.0, now - t_decode_start)
                tok_per_sec = (
                    (prompt_len / (elapsed_ms / 1000.0))
                    if is_prefill and elapsed_ms > 0.0
                    else ((step / decode_elapsed_s) if (not is_prefill and decode_elapsed_s > 0.0) else 0.0)
                )
                on_token(
                    next_tok,
                    {
                        "step": step,
                        "elapsed_ms": elapsed_ms,
                        "elapsedMs": elapsed_ms,
                        "tok_per_sec": tok_per_sec,
                        "tokPerSec": tok_per_sec,
                        "is_prefill": is_prefill,
                        "isPrefill": is_prefill,
                    },
                )

            if len(generated) >= max_tokens:
                break

            tok_arr = _format_token_array(next_tok, step_tok_spec)
            step_base: Dict[str, Any] = {**extra_inputs, **states, token_input: tok_arr}
            if pos_input is not None:
                step_base[pos_input] = _format_pos_array(start_pos + prompt_len + step, step_pos_spec)
            step_in = _filter_inputs_for(step_fn, step_base)
            step_out = self.call(step_fn, step_in)
            last_logits = _consume(step_out, prompt_len + step + 1)
            next_tok = _sample_next_token(
                last_logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                seen_tokens=seen_tokens,
                rng=rng,
            )
            step += 1

        return {"tokens": generated, "logits": last_logits}

    @_exclusive
    def generate(
        self,
        prompt_ids: Sequence[int],
        *,
        token_input: Optional[str] = None,
        pos_input: Optional[str] = None,
        logits_output: Optional[str] = None,
        stop_ids: Optional[Sequence[int]] = None,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
        reset: bool = True,
    ) -> List[int]:
        """Unified autoregressive token generation using the native fast path when eligible."""
        pipe = self._doc["pipeline"]
        prefill_fn = pipe.get("prefill_function")
        state_pairs = pipe.get("state_pairs") or ()
        step_fn = str(
            pipe.get("step_function")
            or ("decode_step" if "decode_step" in self._sessions else self.default_function)
        )
        eff_tok_in = str(token_input if token_input is not None else pipe.get("token_input", "input_ids"))
        eff_pos_raw = pos_input if pos_input is not None else pipe.get("pos_input", "pos_offset")
        eff_log_out = str(logits_output if logits_output is not None else pipe.get("logits_output", "logits"))
        eff_stop = list(stop_ids) if stop_ids is not None else list(pipe.get("stop_ids") or ())
        if stop_ids is None and pipe.get("eos_id") is not None:
            eos_val = int(pipe["eos_id"])
            if eos_val not in eff_stop:
                eff_stop.append(eos_val)

        step_sess = self.get_session(step_fn)
        eff_pos_in: Optional[str] = None
        if eff_pos_raw and str(eff_pos_raw) in step_sess.input_names:
            eff_pos_in = str(eff_pos_raw)

        if not prefill_fn and not state_pairs and float(repetition_penalty) == 1.0:
            if reset:
                self.reset_state()
            return step_sess.generate(
                [int(t) for t in prompt_ids],
                token_input=eff_tok_in,
                pos_input=eff_pos_in,
                logits_output=eff_log_out,
                stop_ids=eff_stop or None,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                seed=int(seed),
            )

        cfg = dict(pipe)
        cfg.update(
            {
                "type": "autoregressive",
                "token_input": eff_tok_in,
                "pos_input": eff_pos_in,
                "logits_output": eff_log_out,
                "stop_ids": eff_stop,
                "max_tokens": int(max_new_tokens),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "top_k": int(top_k),
                "repetition_penalty": float(repetition_penalty),
                "seed": int(seed),
                "reset": bool(reset),
            }
        )
        res = self._run_autoregressive({eff_tok_in: [int(t) for t in prompt_ids]}, cfg)
        return [int(t) for t in res["tokens"]]

    def generate_greedy(
        self,
        prompt_ids: Sequence[int],
        *,
        token_input: Optional[str] = None,
        pos_input: Optional[str] = None,
        logits_output: Optional[str] = None,
        stop_ids: Optional[Sequence[int]] = None,
        max_new_tokens: int = 64,
        reset: bool = True,
    ) -> List[int]:
        """Greedy autoregressive token generation (`temperature=0.0`)."""
        return self.generate(
            prompt_ids,
            token_input=token_input,
            pos_input=pos_input,
            logits_output=logits_output,
            stop_ids=stop_ids,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            reset=reset,
        )

    @_exclusive
    def generate_speculative(
        self,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        draft_tokens: int = 4,
        ngram_max: int = 4,
        stop_ids: Optional[Sequence[int]] = None,
        verify_fn: Optional[str] = None,
        draft_fn: Optional[str] = None,
        use_draft: bool = True,
        token_input: Optional[str] = None,
        pos_input: Optional[str] = None,
        logits_output: Optional[str] = None,
        shortlist_ids: Optional[np.ndarray] = None,
        reset: bool = True,
    ) -> Dict[str, Any]:
        """Lossless C++20 native speculative decoding (Prompt/N-gram Lookup + Self-Speculative Draft + Batched Verify).

        Guaranteed bit-identical greedy output to `generate_greedy(...)`.
        """
        pipe = self._doc["pipeline"]
        spec_meta = pipe.get("speculative") if isinstance(pipe.get("speculative"), Mapping) else {}
        eff_verify = verify_fn or spec_meta.get("verify_function") or pipe.get("step_function") or self.default_function
        eff_draft = (
            (draft_fn or spec_meta.get("draft_function"))
            if use_draft
            else None
        )
        if eff_draft is not None and eff_draft not in self._sessions:
            eff_draft = None

        eff_tok_in = token_input or str(pipe.get("token_input", "input_ids"))
        eff_pos_in = pos_input if pos_input is not None else pipe.get("pos_input", "pos_offset")
        eff_log_out = logits_output or str(pipe.get("logits_output", "logits"))
        if stop_ids is None:
            raw_stop = list(pipe.get("stop_ids") or ())
            if pipe.get("eos_id") is not None and int(pipe["eos_id"]) not in raw_stop:
                raw_stop.append(int(pipe["eos_id"]))
            eff_stop = [int(x) for x in raw_stop]
        else:
            eff_stop = [int(x) for x in stop_ids]

        eff_shortlist = shortlist_ids
        if eff_shortlist is None and eff_draft is not None:
            sl_key = spec_meta.get("shortlist_ids_weight")
            if isinstance(sl_key, str) and sl_key:
                eff_shortlist = self._read_safetensors_i32(sl_key)

        target_s = self.get_session(str(eff_verify))
        draft_s = self.get_session(str(eff_draft)) if eff_draft is not None else None
        tokens, stats = target_s.generate_speculative(
            draft_s,
            [int(t) for t in prompt_ids],
            max_new_tokens=int(max_new_tokens),
            draft_tokens=int(draft_tokens),
            ngram_max=int(ngram_max),
            reset_state=bool(reset),
            stop_ids=eff_stop,
            token_input=eff_tok_in,
            pos_input=str(eff_pos_in) if eff_pos_in else None,
            logits_output=eff_log_out,
            shortlist_ids=eff_shortlist,
        )
        return {"tokens": tokens, "stats": stats}

    @_exclusive
    def run_pipeline(
        self,
        inputs: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute the bundle's configured dynamic pipeline driver."""
        cfg = dict(self._doc["pipeline"])
        cfg.update(kwargs)
        pipe_type = str(cfg.get("type", "single")).lower()

        if pipe_type == "single":
            if not isinstance(inputs, Mapping):
                raise TypeError("single pipeline expects a dict of inputs")
            fn_name = str(cfg.get("function") or self.default_function)
            return self.call(fn_name, inputs)

        if pipe_type == "autoregressive":
            if not isinstance(inputs, Mapping):
                raise TypeError("autoregressive pipeline expects a dict of inputs")
            return self._run_autoregressive(inputs, cfg)

        if pipe_type in ("tdt_greedy", "rnnt_greedy"):
            if not isinstance(inputs, Mapping):
                raise TypeError(f"{pipe_type} pipeline expects a dict of inputs")
            enc_fn = str(cfg.get("encoder_function", "encoder"))
            enc_out_key = str(cfg.get("encoder_output", "enc_proj"))
            enc_out = self.call(enc_fn, inputs)
            enc_frames = enc_out[enc_out_key]
            state = self.init_tdt_state(cfg)
            dec = self.tdt_decode_frames(enc_frames, state, config=cfg)
            return {
                "tokens": dec["tokens"],
                "timestamps": dec["timestamps"],
                "encoder_outputs": enc_out,
            }

        if pipe_type == "streaming_cached":
            do_reset = bool(cfg.get("reset", True))
            if do_reset:
                self.reset_state()
            chunks: List[Mapping[str, Any]]
            if isinstance(inputs, Mapping):
                if "chunks" in inputs and isinstance(inputs["chunks"], (list, tuple)):
                    chunks = list(inputs["chunks"])
                else:
                    chunks = [inputs]
            else:
                chunks = list(inputs)

            has_decoder = isinstance(cfg.get("decoder"), Mapping)
            chunk_outputs: List[Dict[str, np.ndarray]] = []
            all_tokens: List[int] = []
            all_timestamps: List[int] = []
            for ch in chunks:
                res = self.step_chunk(ch, reset=False, config=cfg)
                chunk_outputs.append(res["outputs"])
                if has_decoder:
                    all_tokens.extend(res["tokens"])
                    all_timestamps.extend(res["timestamps"])

            if has_decoder:
                return {
                    "tokens": all_tokens,
                    "timestamps": all_timestamps,
                    "chunk_outputs": chunk_outputs,
                }
            return {
                "chunk_outputs": chunk_outputs,
                "outputs": chunk_outputs[-1] if chunk_outputs else {},
            }

        raise ValueError(
            f"Unsupported pipeline type {pipe_type!r}; expected one of "
            "'single', 'autoregressive', 'tdt_greedy', 'rnnt_greedy', 'streaming_cached'"
        )

    # ------------------------------------------------------------------
    # Lifecycle Management
    # ------------------------------------------------------------------

    @_exclusive
    def close(self) -> None:
        """Close all function native handles before releasing the shared mmap."""
        for sess in self._sessions.values():
            sess.close()
        self._sessions.clear()
        self._streaming_states = None
        self._streaming_tdt_state = None
        self._decode_state.clear()
        self._pinned_weights = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["Session"]
