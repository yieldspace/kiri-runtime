"""Clean ctypes `NativeSession` wrapper around `libkiri_runtime.{dylib,so,dll}` (`include/kiri_runtime.h`)."""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from kiri_runtime.kernels._build import find_native_runtime_lib

KIRI_MAX_RANK = 8
KIRI_OK = 0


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


_BOUND_LIBS: Dict[str, ctypes.CDLL] = {}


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

    lib.kiri_session_num_inputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_inputs.restype = ctypes.c_int

    lib.kiri_session_num_outputs.argtypes = [ctypes.c_void_p]
    lib.kiri_session_num_outputs.restype = ctypes.c_int

    lib.kiri_session_input_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kiri_session_input_name.restype = ctypes.c_char_p

    lib.kiri_session_output_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.kiri_session_output_name.restype = ctypes.c_char_p

    lib.kiri_session_set_input_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
    ]
    lib.kiri_session_set_input_f32.restype = ctypes.c_int

    lib.kiri_session_set_input_i64.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
    ]
    lib.kiri_session_set_input_i64.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_set_input_f16"):
        lib.kiri_session_set_input_f16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
        ]
        lib.kiri_session_set_input_f16.restype = ctypes.c_int

    lib.kiri_session_run.argtypes = [ctypes.c_void_p]
    lib.kiri_session_run.restype = ctypes.c_int

    lib.kiri_session_get_output_f32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.kiri_session_get_output_f32.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_get_output_f16"):
        lib.kiri_session_get_output_f16.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.kiri_session_get_output_f16.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_get_output_i64"):
        lib.kiri_session_get_output_i64.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_int64)),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.kiri_session_get_output_i64.restype = ctypes.c_int

    if hasattr(lib, "kiri_session_reset_state"):
        lib.kiri_session_reset_state.argtypes = [ctypes.c_void_p]
        lib.kiri_session_reset_state.restype = ctypes.c_int

    lib.kiri_session_last_error.argtypes = [ctypes.c_void_p]
    lib.kiri_session_last_error.restype = ctypes.c_char_p

    _BOUND_LIBS[key] = lib
    return lib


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
    in_dtypes: Dict[str, str] = {}
    out_dtypes: Dict[str, str] = {}
    try:
        doc = json.loads(graph_json_bytes.decode("utf-8"))
    except Exception:
        return in_dtypes, out_dtypes
    tensors = doc.get("tensors")
    if not isinstance(tensors, list):
        return in_dtypes, out_dtypes
    by_id: Dict[int, Dict[str, Any]] = {}
    for td in tensors:
        if isinstance(td, dict) and "id" in td:
            by_id[int(td["id"])] = td
    for idx, tid in enumerate(doc.get("inputs") or ()):
        td = by_id.get(int(tid))
        if td is not None:
            name = str(td.get("name") or f"input_{idx}")
            dt = _DTYPE_ALIASES.get(str(td.get("dtype", "f32")).lower(), "f32")
            in_dtypes[name] = dt
    for idx, tid in enumerate(doc.get("outputs") or ()):
        td = by_id.get(int(tid))
        if td is not None:
            name = str(td.get("name") or f"output_{idx}")
            dt = _DTYPE_ALIASES.get(str(td.get("dtype", "f32")).lower(), "f32")
            out_dtypes[name] = dt
    return in_dtypes, out_dtypes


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
        self._lib = lib
        self._handle: Optional[int] = int(handle)
        self._pinned = pinned_buffers or []
        self._input_dtypes: Dict[str, str] = dict(input_dtypes or {})
        self._output_dtypes: Dict[str, str] = dict(output_dtypes or {})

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
        handle = lib.kiri_session_load(str(gp).encode("utf-8"), str(wp).encode("utf-8"))
        if not handle:
            raise RuntimeError(f"kiri_session_load failed for graph={gp}, weights={wp}")
        in_dtypes, out_dtypes = _extract_io_dtypes(gp.read_bytes())
        return cls(lib, handle, input_dtypes=in_dtypes, output_dtypes=out_dtypes)

    @classmethod
    def from_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_buf: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = False,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "NativeSession":
        """Load a KIRI Graph IR session zero-copy from in-memory buffers (including `mmap.mmap`)."""
        lib = _load_native_lib(lib_path)
        gb = graph_json_bytes.encode("utf-8") if isinstance(graph_json_bytes, str) else bytes(graph_json_bytes)
        g_arr = np.frombuffer(gb, dtype=np.uint8)
        if isinstance(weights_buf, np.ndarray):
            w_arr = np.ascontiguousarray(weights_buf).view(np.uint8).reshape(-1)
        else:
            w_arr = np.frombuffer(weights_buf, dtype=np.uint8)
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
            raise RuntimeError("kiri_session_load_memory failed")
        pinned: List[Any] = [] if copy_weights else [w_arr, weights_buf]
        in_dtypes, out_dtypes = _extract_io_dtypes(gb)
        return cls(lib, handle, pinned_buffers=pinned, input_dtypes=in_dtypes, output_dtypes=out_dtypes)

    @classmethod
    def load_memory(
        cls,
        graph_json_bytes: Union[bytes, bytearray, memoryview, str],
        weights_bytes: Union[bytes, bytearray, memoryview, np.ndarray, Any],
        *,
        copy_weights: bool = True,
        lib_path: Optional[Union[str, Path]] = None,
    ) -> "NativeSession":
        """Load a KIRI Graph IR session directly from in-memory buffers."""
        return cls.from_memory(
            graph_json_bytes,
            weights_bytes,
            copy_weights=copy_weights,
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
        h = self._require_handle()
        n = int(self._lib.kiri_session_num_inputs(h))
        out: List[str] = []
        for i in range(n):
            raw = self._lib.kiri_session_input_name(h, i)
            out.append(raw.decode("utf-8") if raw else f"input_{i}")
        return out

    @property
    def output_names(self) -> List[str]:
        h = self._require_handle()
        n = int(self._lib.kiri_session_num_outputs(h))
        out: List[str] = []
        for i in range(n):
            raw = self._lib.kiri_session_output_name(h, i)
            out.append(raw.decode("utf-8") if raw else f"output_{i}")
        return out

    @property
    def input_dtypes(self) -> Dict[str, str]:
        return dict(self._input_dtypes)

    @property
    def output_dtypes(self) -> Dict[str, str]:
        return dict(self._output_dtypes)

    def reset_state(self) -> None:
        """Reset stateful graph buffers (e.g. KV caches and LICM caches) to initial state."""
        h = self._require_handle()
        fn = getattr(self._lib, "kiri_session_reset_state", None)
        if fn is None:
            raise NotImplementedError(
                "Loaded libkiri_runtime does not export `kiri_session_reset_state`; rebuild libkiri_runtime."
            )
        rc = int(fn(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_reset_state failed (rc={rc}): {self._last_error()}")

    def arena_stats(self) -> Dict[str, int]:
        h = self._require_handle()
        st = _KiriArenaStats()
        rc = int(self._lib.kiri_session_arena_stats(h, ctypes.byref(st)))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_arena_stats failed (rc={rc}): {self._last_error()}")
        return {
            "arena_bytes": int(st.arena_bytes),
            "naive_bytes": int(st.naive_bytes),
            "weight_mmap_bytes": int(st.weight_mmap_bytes),
            "num_ops": int(st.num_ops),
            "num_tensors": int(st.num_tensors),
            "num_slots": int(st.num_slots),
            "run_alloc_count": int(st.run_alloc_count),
        }

    def run(
        self,
        inputs: Dict[str, Any],
        *,
        as_torch: bool = False,
    ) -> Dict[str, Any]:
        """Set inputs, execute the static-arena graph (0 mallocs), and return output arrays/tensors."""
        h = self._require_handle()

        for name, val in inputs.items():
            if hasattr(val, "detach") and hasattr(val, "cpu") and hasattr(val, "numpy"):
                arr = val.detach().cpu().numpy()
            else:
                arr = np.asarray(val)
            name_s = str(name)
            name_b = name_s.encode("utf-8")
            shape_arr = (ctypes.c_int64 * arr.ndim)(*[int(d) for d in arr.shape]) if arr.ndim > 0 else None
            decl_in_dt = self._input_dtypes.get(name_s)

            if decl_in_dt in ("i64", "i32") or (
                decl_in_dt is None and (np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_)
            ):
                arr_c = np.ascontiguousarray(arr, dtype=np.int64)
                rc = int(
                    self._lib.kiri_session_set_input_i64(
                        h,
                        name_b,
                        arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                        shape_arr,
                        int(arr_c.ndim),
                    )
                )
            elif decl_in_dt == "f16" and hasattr(self._lib, "kiri_session_set_input_f16"):
                arr_c = np.ascontiguousarray(arr, dtype=np.float16)
                arr_u16 = arr_c.view(np.uint16)
                rc = int(
                    self._lib.kiri_session_set_input_f16(
                        h,
                        name_b,
                        arr_u16.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                        shape_arr,
                        int(arr_c.ndim),
                    )
                )
            else:
                arr_c = np.ascontiguousarray(arr, dtype=np.float32)
                rc = int(
                    self._lib.kiri_session_set_input_f32(
                        h,
                        name_b,
                        arr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                        shape_arr,
                        int(arr_c.ndim),
                    )
                )
            if rc != KIRI_OK:
                raise RuntimeError(f"Failed to set input '{name}' (rc={rc}): {self._last_error()}")

        rc = int(self._lib.kiri_session_run(h))
        if rc != KIRI_OK:
            raise RuntimeError(f"kiri_session_run failed (rc={rc}): {self._last_error()}")

        outputs: Dict[str, Any] = {}
        for out_name in self.output_names:
            out_shape = (ctypes.c_int64 * KIRI_MAX_RANK)()
            out_ndim = ctypes.c_int(0)
            out_dt = self._output_dtypes.get(out_name, "f32")

            if out_dt == "i64":
                fn_i64 = getattr(self._lib, "kiri_session_get_output_i64", None)
                if fn_i64 is None:
                    raise NotImplementedError(
                        "Loaded libkiri_runtime does not export `kiri_session_get_output_i64`; rebuild libkiri_runtime."
                    )
                out_ptr_i64 = ctypes.POINTER(ctypes.c_int64)()
                rc = int(
                    fn_i64(
                        h,
                        out_name.encode("utf-8"),
                        ctypes.byref(out_ptr_i64),
                        out_shape,
                        ctypes.byref(out_ndim),
                    )
                )
                if rc != KIRI_OK:
                    raise RuntimeError(
                        f"kiri_session_get_output_i64('{out_name}') failed (rc={rc}): {self._last_error()}"
                    )
                shape = tuple(int(out_shape[i]) for i in range(int(out_ndim.value)))
                if shape:
                    view = np.ctypeslib.as_array(out_ptr_i64, shape=shape)
                    arr_copy = np.array(view, dtype=np.int64, copy=True)
                else:
                    arr_copy = np.array(out_ptr_i64[0], dtype=np.int64)
            elif out_dt == "f16":
                fn_f16 = getattr(self._lib, "kiri_session_get_output_f16", None)
                if fn_f16 is None:
                    raise NotImplementedError(
                        "Loaded libkiri_runtime does not export `kiri_session_get_output_f16`; rebuild libkiri_runtime."
                    )
                out_ptr_f16 = ctypes.POINTER(ctypes.c_uint16)()
                rc = int(
                    fn_f16(
                        h,
                        out_name.encode("utf-8"),
                        ctypes.byref(out_ptr_f16),
                        out_shape,
                        ctypes.byref(out_ndim),
                    )
                )
                if rc != KIRI_OK:
                    raise RuntimeError(
                        f"kiri_session_get_output_f16('{out_name}') failed (rc={rc}): {self._last_error()}"
                    )
                shape = tuple(int(out_shape[i]) for i in range(int(out_ndim.value)))
                if shape:
                    view = np.ctypeslib.as_array(out_ptr_f16, shape=shape)
                    arr_copy = np.array(view, dtype=np.uint16, copy=True).view(np.float16)
                else:
                    arr_copy = np.array(out_ptr_f16[0], dtype=np.uint16).view(np.float16)
            else:
                out_ptr = ctypes.POINTER(ctypes.c_float)()
                rc = int(
                    self._lib.kiri_session_get_output_f32(
                        h,
                        out_name.encode("utf-8"),
                        ctypes.byref(out_ptr),
                        out_shape,
                        ctypes.byref(out_ndim),
                    )
                )
                if rc != KIRI_OK:
                    raise RuntimeError(
                        f"kiri_session_get_output_f32('{out_name}') failed (rc={rc}): {self._last_error()}"
                    )
                shape = tuple(int(out_shape[i]) for i in range(int(out_ndim.value)))
                # Copy out of the static arena so callers own safe arrays across subsequent runs
                if shape:
                    view = np.ctypeslib.as_array(out_ptr, shape=shape)
                    arr_copy = np.array(view, dtype=np.float32, copy=True)
                else:
                    arr_copy = np.array(out_ptr[0], dtype=np.float32)
            if as_torch:
                try:
                    import torch
                except ImportError as exc:
                    raise ImportError(
                        "Install PyTorch support via: pip install kiri-runtime[torch]"
                    ) from exc

                outputs[out_name] = torch.from_numpy(arr_copy)
            else:
                outputs[out_name] = arr_copy
        return outputs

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
