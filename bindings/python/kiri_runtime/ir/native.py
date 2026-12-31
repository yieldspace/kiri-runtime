"""Clean ctypes `NativeSession` wrapper around `libkiri_runtime.{dylib,so,dll}` (`include/kiri_runtime.h`)."""

from __future__ import annotations

import ctypes
import json
import threading
from functools import wraps
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from kiri_runtime.kernels._build import find_native_runtime_lib

KIRI_MAX_RANK = 8
KIRI_OK = 0

_BACKEND_NAME_TO_ID = {"auto": 0, "cpu": 1, "cuda": 2, "metal": 3, "webgpu": 4}
_BACKEND_ID_TO_NAME = {v: k for k, v in _BACKEND_NAME_TO_ID.items()}


class _KiriArenaStats(ctypes.Structure):
    _fields_ = [
        ("arena_bytes", ctypes.c_size_t),
        ("naive_bytes", ctypes.c_size_t),
        ("weight_mmap_bytes", ctypes.c_size_t),
        ("num_ops", ctypes.c_uint32),
        ("num_tensors", ctypes.c_uint32),
        ("num_slots", ctypes.c_uint32),
        ("run_alloc_count", ctypes.c_uint64),
    ]


class _KiriSessionOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("backend", ctypes.c_int),
        ("device_id", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("enable_fusion", ctypes.c_int32),
        ("enable_repack", ctypes.c_int32),
        ("enable_graph_capture", ctypes.c_int32),
        ("kv_cache_dtype", ctypes.c_int32),
        ("enable_l2_pin", ctypes.c_int32),
    ]


class _KiriFusionStats(ctypes.Structure):
    _fields_ = [
        ("ops_before", ctypes.c_uint32),
        ("ops_after", ctypes.c_uint32),
        ("zero_copy_reshapes", ctypes.c_uint32),
        ("fused_residual_rms", ctypes.c_uint32),
        ("fused_swiglu", ctypes.c_uint32),
        ("fused_horiz_linears", ctypes.c_uint32),
        ("repacked_bytes", ctypes.c_size_t),
    ]


_BOUND_LIBS: Dict[str, ctypes.CDLL] = {}
_DTYPE_IDS = {"f32": 0, "f16": 1, "bf16": 2, "i8": 3, "u8": 4, "i32": 5, "i64": 6}
_ABI_TYPES = {
    "f32": ctypes.c_float, "f16": ctypes.c_uint16, "bf16": ctypes.c_uint16,
    "i64": ctypes.c_int64, "i32": ctypes.c_int32, "i8": ctypes.c_int8, "u8": ctypes.c_uint8,
}


def _load_native_lib(lib_path: Optional[Union[str, Path]] = None) -> ctypes.CDLL:
    resolved = Path(lib_path).resolve() if lib_path is not None else find_native_runtime_lib()
    if resolved is None or not resolved.is_file():
        raise FileNotFoundError(
            "Could not locate libkiri_runtime shared library. Build with CMake (`build/libkiri_runtime.dylib`/`.so`) "
            "or set the `KIRI_RUNTIME_LIB` environment variable."
        )
    key = str(resolved)
    if key in _BOUND_LIBS:
        return _BOUND_LIBS[key]

    lib = ctypes.CDLL(key)

    lib.kiri_runtime_abi_version.argtypes = []
    lib.kiri_runtime_abi_version.restype = ctypes.c_int

    lib.kiri_session_load.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
    lib.kiri_session_load.restype = ctypes.c_void_p

    lib.kiri_session_load_memory.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]
    lib.kiri_session_load_memory.restype = ctypes.c_void_p

    lib.kiri_session_free.argtypes = [ctypes.c_void_p]
    lib.kiri_session_free.restype = None

    lib.kiri_session_arena_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KiriArenaStats)]
    lib.kiri_session_arena_stats.restype = ctypes.c_int
    if hasattr(lib, "kiri_session_scratch_bytes"):
        lib.kiri_session_scratch_bytes.argtypes = [ctypes.c_void_p]
        lib.kiri_session_scratch_bytes.restype = ctypes.c_size_t

    lib.kiri_session_num_inputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_inputs.restype = ctypes.c_int

    lib.kiri_session_num_outputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_outputs.restype = ctypes.c_int

    lib.kiri_session_input_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kiri_session_input_name.restype = ctypes.c_char_p

    lib.kiri_session_output_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kiri_session_output_name.restype = ctypes.c_char_p

    if hasattr(lib, "kiri_session_copy_output"):
        lib.kiri_session_copy_output.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
        ]
        lib.kiri_session_copy_output.restype = ctypes.c_int

    for dtype, ctype in _ABI_TYPES.items():
        setter = getattr(lib, f"kiri_session_set_input_{dtype}", None)
        if setter is not None:
            setter.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctype),
                ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
            ]
            setter.restype = ctypes.c_int
        getter = getattr(lib, f"kiri_session_get_output_{dtype}", None)
        if getter is not None:
            getter.argtypes = [
                ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(ctypes.POINTER(ctype)),
                ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
            ]
            getter.restype = ctypes.c_int
    lib.kiri_session_run.argtypes = [ctypes.c_void_p]
    lib.kiri_session_run.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_reset_state"):
        lib.kiri_session_reset_state.argtypes = [ctypes.c_void_p]
        lib.kiri_session_reset_state.restype = ctypes.c_int

    lib.kiri_session_last_error.argtypes = [ctypes.c_void_p]
    lib.kiri_session_last_error.restype = ctypes.c_char_p

    # Runtime v2 extensions (optional for older prebuilt libraries)
    if hasattr(lib, "kiri_session_options_default"):
        lib.kiri_session_options_default.argtypes = [ctypes.POINTER(_KiriSessionOptions)]
        lib.kiri_session_options_default.restype = None
    if hasattr(lib, "kiri_available_backends"):
        lib.kiri_available_backends.argtypes = []
        lib.kiri_available_backends.restype = ctypes.c_uint32
    if hasattr(lib, "kiri_session_backend"):
        lib.kiri_session_backend.argtypes = [ctypes.c_void_p]
        lib.kiri_session_backend.restype = ctypes.c_int
    if hasattr(lib, "kiri_session_load_ex"):
        lib.kiri_session_load_ex.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(_KiriSessionOptions)]
        lib.kiri_session_load_ex.restype = ctypes.c_void_p
    if hasattr(lib, "kiri_session_load_memory_ex"):
        lib.kiri_session_load_memory_ex.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_int, ctypes.POINTER(_KiriSessionOptions),
        ]
        lib.kiri_session_load_memory_ex.restype = ctypes.c_void_p
    if hasattr(lib, "kiri_session_fusion_stats"):
        lib.kiri_session_fusion_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_KiriFusionStats)]
        lib.kiri_session_fusion_stats.restype = ctypes.c_int
    if hasattr(lib, "kiri_session_generate_greedy"):
        lib.kiri_session_generate_greedy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64), ctypes.POINTER(ctypes.c_int),
        ]
        lib.kiri_session_generate_greedy.restype = ctypes.c_int

    _BOUND_LIBS[key] = lib
    return lib


def _build_session_options(
    lib: ctypes.CDLL,
    *,
    device: str = "auto",
    enable_fusion: bool = True,
    enable_repack: bool = True,
    num_threads: int = 0,
) -> Optional[_KiriSessionOptions]:
    if not hasattr(lib, "kiri_session_options_default"):
        return None
    opts = _KiriSessionOptions()
    lib.kiri_session_options_default(ctypes.byref(opts))
    dev_key = str(device or "auto").lower()
    if dev_key not in _BACKEND_NAME_TO_ID:
        raise ValueError(f"Unsupported device={device!r}; expected one of {tuple(_BACKEND_NAME_TO_ID)}")
    opts.backend = _BACKEND_NAME_TO_ID[dev_key]
    opts.num_threads = int(num_threads)
    opts.enable_fusion = 1 if enable_fusion else 0
    opts.enable_repack = 1 if enable_repack else 0
    return opts


_DTYPE_ALIASES: Dict[str, str] = {
    "f32": "f32",
    "float32": "f32",
    "f16": "f16",
    "float16": "f16",
    "bf16": "bf16",
    "bfloat16": "bf16",
    "i8": "i8",
    "int8": "i8",
    "u8": "u8",
    "uint8": "u8",
    "i32": "i32",
    "int32": "i32",
    "i64": "i64",
    "int64": "i64",
}


def _extract_io_dtypes(graph_json_bytes: bytes) -> Tuple[Dict[str, str], Dict[str, str]]:
    doc = json.loads(graph_json_bytes.decode("utf-8"))
    by_id = {t["id"]: t for t in doc.get("tensors", [])}

    def collect(key: str) -> Dict[str, str]:
        dtypes = {}
        for item in doc.get(key, []):
            tid = item["id"] if isinstance(item, dict) else item
            td = by_id.get(tid, item if isinstance(item, dict) else {})
            name = str(td.get("name", f"t{tid}"))
            dtype = str(td.get("dtype", "f32")).lower()
            if dtype not in _DTYPE_ALIASES:
                raise ValueError(f"Unsupported {key} dtype {dtype!r} for {name!r}")
            dtypes[name] = _DTYPE_ALIASES[dtype]
        return dtypes

    return collect("inputs"), collect("outputs")


def _exclusive(fn):
    @wraps(fn)
    def guarded(self, *args, **kwargs):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError(f"{type(self).__name__} is busy. Use a separate session for concurrent inference")
        try:
            return fn(self, *args, **kwargs)
        finally:
            self._lock.release()
    return guarded


def _load_error(lib: ctypes.CDLL) -> str:
    return (lib.kiri_session_last_error(None) or b"unknown load error").decode("utf-8", errors="replace")


class NativeSession:
    """Zero-allocation C++20 Static-Arena Graph IR execution session via `libkiri_runtime`."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        *,
        pinned_buffers: Optional[List[Any]] = None,
        input_dtypes: Optional[Dict[str, str]] = None,
        output_dtypes: Optional[Dict[str, str]] = None,
    ) -> None:
        self._handle: Optional[int] = None
        self._lib = lib
        self._lock = threading.Lock()
        self._can_reuse_inputs = False
        self._pinned = pinned_buffers or []
        self._input_dtypes: Dict[str, str] = dict(input_dtypes or {})
        self._output_dtypes: Dict[str, str] = dict(output_dtypes or {})
        self._input_names = tuple(lib.kiri_session_input_name(handle, i).decode("utf-8")
                                  for i in range(lib.kiri_session_num_inputs(handle)))
        self._output_names = tuple(lib.kiri_session_output_name(handle, i).decode("utf-8")
                                   for i in range(lib.kiri_session_num_outputs(handle)))
        self._handle = int(handle)

    @classmethod
    def _adopt(cls, lib, handle, **kwargs) -> "NativeSession":
        try:
            return cls(lib, handle, **kwargs)
        except BaseException:
            lib.kiri_session_free(handle)
            raise

    @classmethod
    def is_available(cls, lib_path: Optional[Union[str, Path]] = None) -> bool:
        try:
            _load_native_lib(lib_path)
            return True
        except Exception:
            return False

    @classmethod
    def load(
        cls,
        graph_json: str | Path,
        weights_st: Optional[str | Path] = None,
        *,
        device: str = "auto",
        enable_fusion: bool = True,
        enable_repack: bool = True,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "NativeSession":
        """Load a KIRI Graph IR model from disk (`kiri_graph.json` + zero-copy mmap `model.safetensors`)."""
        gp = Path(graph_json)
        if gp.is_dir():
            wp = Path(weights_st) if weights_st is not None else (gp / "model.safetensors")
            gp = gp / "kiri_graph.json"
        else:
            wp = Path(weights_st) if weights_st is not None else (gp.parent / "model.safetensors")
        if not gp.is_file():
            raise FileNotFoundError(f"Missing kiri_graph.json: {gp}")
        if not wp.is_file():
            raise FileNotFoundError(f"Missing model.safetensors: {wp}")

        lib = _load_native_lib(lib_path)
        in_dtypes, out_dtypes = _extract_io_dtypes(gp.read_bytes())
        opts = _build_session_options(
            lib, device=device, enable_fusion=enable_fusion, enable_repack=enable_repack, num_threads=num_threads
        )
        if opts is not None and hasattr(lib, "kiri_session_load_ex"):
            handle = lib.kiri_session_load_ex(str(gp).encode("utf-8"), str(wp).encode("utf-8"), ctypes.byref(opts))
        else:
            handle = lib.kiri_session_load(str(gp).encode("utf-8"), str(wp).encode("utf-8"))
        if not handle:
            raise RuntimeError(f"kiri_session_load failed for graph={gp}, weights={wp}: {_load_error(lib)}")
        return cls._adopt(lib, handle, input_dtypes=in_dtypes, output_dtypes=out_dtypes)

    @classmethod
    def from_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_buf: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = False,
        device: str = "auto",
        enable_fusion: bool = True,
        enable_repack: bool = True,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "NativeSession":
        """Load a KIRI Graph IR session zero-copy from in-memory buffers (including `mmap.mmap`)."""
        lib = _load_native_lib(lib_path)
        gb = graph_json_bytes.encode("utf-8") if isinstance(graph_json_bytes, str) else bytes(graph_json_bytes)
        in_dtypes, out_dtypes = _extract_io_dtypes(gb)
        g_arr = np.frombuffer(gb, dtype=np.uint8)
        if isinstance(weights_buf, np.ndarray):
            w_arr = np.ascontiguousarray(weights_buf).view(np.uint8).reshape(-1)
        else:
            w_arr = np.frombuffer(weights_buf, dtype=np.uint8)
        opts = _build_session_options(
            lib, device=device, enable_fusion=enable_fusion, enable_repack=enable_repack, num_threads=num_threads
        )
        if opts is not None and hasattr(lib, "kiri_session_load_memory_ex"):
            handle = lib.kiri_session_load_memory_ex(
                ctypes.c_void_p(int(g_arr.ctypes.data)) if g_arr.nbytes > 0 else None,
                int(g_arr.nbytes),
                ctypes.c_void_p(int(w_arr.ctypes.data)) if w_arr.nbytes > 0 else None,
                int(w_arr.nbytes),
                1 if copy_weights else 0,
                ctypes.byref(opts),
            )
        else:
            handle = lib.kiri_session_load_memory(
                ctypes.c_void_p(int(g_arr.ctypes.data)) if g_arr.nbytes > 0 else None,
                int(g_arr.nbytes),
                ctypes.c_void_p(int(w_arr.ctypes.data)) if w_arr.nbytes > 0 else None,
                int(w_arr.nbytes),
                1 if copy_weights else 0,
            )
        if not handle:
            del w_arr
            del g_arr
            raise RuntimeError(f"kiri_session_load_memory failed: {_load_error(lib)}")
        pinned: List[Any] = [] if copy_weights else [w_arr, weights_buf]
        return cls._adopt(lib, handle, pinned_buffers=pinned, input_dtypes=in_dtypes, output_dtypes=out_dtypes)

    @classmethod
    def load_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_bytes: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = True,
        device: str = "auto",
        enable_fusion: bool = True,
        enable_repack: bool = True,
        num_threads: int = 0,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "NativeSession":
        """Load a KIRI Graph IR session directly from in-memory buffers."""
        return cls.from_memory(
            graph_json_bytes,
            weights_bytes,
            copy_weights=copy_weights,
            device=device,
            enable_fusion=enable_fusion,
            enable_repack=enable_repack,
            num_threads=num_threads,
            lib_path=lib_path,
        )

    def _require_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("NativeSession is closed")
        return self._handle

    def _last_error(self) -> str:
        if not self._handle:
            return "session closed"
        msg = self._lib.kiri_session_last_error(self._handle)
        return msg.decode("utf-8", errors="replace") if msg else ""

    @property
    def abi_version(self) -> int:
        return int(self._lib.kiri_runtime_abi_version())

    @property
    def input_names(self) -> List[str]:
        self._require_handle()
        return list(self._input_names)

    @property
    def output_names(self) -> List[str]:
        self._require_handle()
        return list(self._output_names)

    @property
    def input_dtypes(self) -> Dict[str, str]:
        return dict(self._input_dtypes)

    @property
    def output_dtypes(self) -> Dict[str, str]:
        return dict(self._output_dtypes)

    @property
    def backend(self) -> str:
        h = self._require_handle()
        fn = getattr(self._lib, "kiri_session_backend", None)
        if fn is None:
            return "cpu"
        return _BACKEND_ID_TO_NAME.get(int(fn(h)), "cpu")

    def fusion_stats(self) -> Dict[str, int]:
        h = self._require_handle()
        fn = getattr(self._lib, "kiri_session_fusion_stats", None)
        if fn is None:
            return {}
        st = _KiriFusionStats()
        rc = int(fn(h, ctypes.byref(st)))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_fusion_stats failed (rc={rc})")
        return {
            "ops_before": int(st.ops_before),
            "ops_after": int(st.ops_after),
            "zero_copy_reshapes": int(st.zero_copy_reshapes),
            "fused_residual_rms": int(st.fused_residual_rms),
            "fused_swiglu": int(st.fused_swiglu),
            "fused_horiz_linears": int(st.fused_horiz_linears),
            "repacked_bytes": int(st.repacked_bytes),
        }

    @_exclusive
    def generate_greedy(
        self,
        prompt_ids: List[int],
        *,
        token_input: str = "input_ids",
        pos_input: Optional[str] = "pos_offset",
        logits_output: str = "logits",
        stop_ids: Optional[List[int]] = None,
        max_new_tokens: int = 64,
    ) -> List[int]:
        h = self._require_handle()
        fn = getattr(self._lib, "kiri_session_generate_greedy", None)
        if fn is None:
            raise NotImplementedError("Rebuild libkiri_runtime for kiri_session_generate_greedy support")
        p_arr = np.ascontiguousarray(prompt_ids, dtype=np.int64)
        s_list = list(stop_ids or ())
        s_arr = np.ascontiguousarray(s_list, dtype=np.int64) if s_list else None
        out_arr = np.empty((max(1, int(max_new_tokens)),), dtype=np.int64)
        out_n = ctypes.c_int(0)
        rc = int(
            fn(
                h,
                token_input.encode("utf-8"),
                pos_input.encode("utf-8") if pos_input else None,
                logits_output.encode("utf-8"),
                p_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                int(p_arr.size),
                s_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)) if s_arr is not None else None,
                int(len(s_list)),
                int(max_new_tokens),
                out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.byref(out_n),
            )
        )
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_generate_greedy failed (rc={rc}): {self._last_error()}")
        return [int(x) for x in out_arr[: int(out_n.value)]]

    @_exclusive
    def reset_state(self) -> None:
        """Reset stateful graph buffers (e.g. KV caches and LICM caches) to initial state."""
        h = self._require_handle()
        self._can_reuse_inputs = False
        fn = getattr(self._lib, "kiri_session_reset_state", None)
        if fn is None:
            raise NotImplementedError(
                "Loaded libkiri_runtime does not export `kiri_session_reset_state`; rebuild libkiri_runtime."
            )
        rc = int(fn(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_reset_state failed (rc={rc}): {self._last_error()}")

    @_exclusive
    def arena_stats(self) -> Dict[str, int]:
        h = self._require_handle()
        st = _KiriArenaStats()
        rc = int(self._lib.kiri_session_arena_stats(h, ctypes.byref(st)))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_arena_stats failed (rc={rc}): {self._last_error()}")
        stats = {
            "arena_bytes": int(st.arena_bytes),
            "naive_bytes": int(st.naive_bytes),
            "weight_mmap_bytes": int(st.weight_mmap_bytes),
            "num_ops": int(st.num_ops),
            "num_tensors": int(st.num_tensors),
            "num_slots": int(st.num_slots),
            "run_alloc_count": int(st.run_alloc_count),
        }
        if hasattr(self._lib, "kiri_session_scratch_bytes"):
            stats["scratch_bytes"] = int(self._lib.kiri_session_scratch_bytes(h))
        return stats

    @_exclusive
    def run(
        self,
        inputs: Dict[str, Any],
        *,
        as_torch: bool = False,
        reuse_inputs: bool = False,
    ) -> Dict[str, Any]:
        """Run once. All inputs are required unless reusing a successful prior call explicitly."""
        h = self._require_handle()
        reusable = self._can_reuse_inputs and reuse_inputs
        self._can_reuse_inputs = False
        missing = set(self._input_names).difference(inputs)
        unknown = set(inputs).difference(self._input_names)
        if (missing and not reusable) or unknown:
            raise ValueError(f"Invalid session inputs. Missing {sorted(missing)}, unexpected {sorted(unknown)}")

        for name, val in inputs.items():
            dtype = self._input_dtypes[name]
            if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
                val = val.detach().cpu()
                if str(val.dtype) == "torch.bfloat16":
                    val = val.float()
                val = val.numpy()
            arr = np.asarray(val)
            if dtype == "i32" and not hasattr(self._lib, "kiri_session_set_input_i32"):
                dtype = "i64"
            setter = getattr(self._lib, f"kiri_session_set_input_{dtype}", None)
            if setter is None:
                raise NotImplementedError(f"Rebuild libkiri_runtime for {dtype} input support")
            # A non-null shape with rank zero denotes an actual scalar. NULL
            # would request the entire maximum shape from the C ABI.
            shape_arr = (ctypes.c_int64 * max(1, arr.ndim))(*arr.shape)
            ctype = _ABI_TYPES[dtype]
            if dtype == "bf16":
                bits = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
                arr_c = ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16).astype(np.uint16)
                # Rounding a NaN payload could carry into the exponent or sign.
                nan = (bits & 0x7FFFFFFF) > 0x7F800000
                if nan.any():
                    arr_c[nan] = (bits[nan] >> 16) | 0x40
            elif dtype == "f16":
                arr_c = np.ascontiguousarray(arr, dtype=np.float16).view(np.uint16)
            else:
                arr_c = np.ascontiguousarray(arr, dtype=ctype)
            rc = int(setter(h, name.encode("utf-8"), arr_c.ctypes.data_as(ctypes.POINTER(ctype)),
                            shape_arr, arr.ndim))
            if rc != KIRI_OK:
                raise RuntimeError(f"Failed to set input '{name}' (rc={rc}): {self._last_error()}")

        rc = int(self._lib.kiri_session_run(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_run failed (rc={rc}): {self._last_error()}")

        outputs: Dict[str, Any] = {}
        copy_output = getattr(self._lib, "kiri_session_copy_output", None)
        out_shape = (ctypes.c_int64 * KIRI_MAX_RANK)()
        out_ndim = ctypes.c_int()
        for out_name in self._output_names:
            out_dt = self._output_dtypes.get(out_name, "f32")
            name_bytes = out_name.encode("utf-8")
            ctype = _ABI_TYPES[out_dt]
            if copy_output is not None:
                # Querying the shape leaves a ring cache in place, so C++ can
                # linearize it directly into the final NumPy buffer.
                code = _DTYPE_IDS[out_dt]
                rc = copy_output(h, name_bytes, code, None, 0, out_shape, ctypes.byref(out_ndim))
                if rc == KIRI_OK:
                    arr_copy = np.empty(tuple(out_shape[:out_ndim.value]), dtype=ctype)
                    rc = copy_output(h, name_bytes, code, arr_copy.ctypes.data, arr_copy.nbytes, None, None)
            else:
                getter = getattr(self._lib, f"kiri_session_get_output_{out_dt}", None)
                if getter is None:
                    raise NotImplementedError(f"Rebuild libkiri_runtime for {out_dt} output support")
                ptr = ctypes.POINTER(ctype)()
                rc = getter(h, name_bytes, ctypes.byref(ptr), out_shape, ctypes.byref(out_ndim))
                if rc == KIRI_OK:
                    shape = tuple(out_shape[:out_ndim.value])
                    arr_copy = np.ctypeslib.as_array(ptr, shape=shape or (1,)).copy().reshape(shape)
            if rc != KIRI_OK:
                raise RuntimeError(f"Failed to get {out_dt} output '{out_name}' (rc={rc}): {self._last_error()}")
            if out_dt == "f16":
                arr_copy = arr_copy.view(np.float16)
            elif out_dt == "bf16":
                # NumPy has no built-in bfloat16. Widen losslessly to f32.
                arr_copy = np.asarray(arr_copy.astype(np.uint32) << np.uint32(16)).view(np.float32)
            if as_torch:
                try:
                    import torch
                except ImportError as exc:
                    raise ImportError(
                        "Install PyTorch support via: pip install kiri-runtime[torch]"
                    ) from exc

                result = torch.from_numpy(arr_copy)
                outputs[out_name] = result.bfloat16() if out_dt == "bf16" else result
            else:
                outputs[out_name] = arr_copy
        self._can_reuse_inputs = True
        return outputs

    @_exclusive
    def close(self) -> None:
        if self._handle:
            self._lib.kiri_session_free(self._handle)
            self._handle = None
            self._pinned.clear()

    def __enter__(self) -> "NativeSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


__all__ = ["NativeSession"]
