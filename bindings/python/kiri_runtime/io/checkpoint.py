"""Checkpoint loader and inspector for `kiri_runtime`.

Loads `kiri_structure.json` metadata and `model.safetensors` weights (single or sharded).
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from kiri_runtime.layers.compiled import (
    AffineBypassFFN,
    LICMCachedLinear,
    SharedBasisLinear,
    SharedBasisTable,
)
from kiri_runtime.layers.lrq import LRQConv1d, LRQLinear
from kiri_runtime.layers.quant import (
    QuantSpec,
    QuantizedConv1d,
    QuantizedEmbedding,
    QuantizedLinear,
)
from kiri_runtime.layers.seed_vq import (
    SeedVQConv1d,
    SeedVQLinear,
    SeedVQSpec,
    set_vq_runtime_mode,
)
from kiri_runtime.layers.structural import (
    BlockContract,
    CompactEmbedding,
    CompactLMHead,
    ConstantBranchModule,
    DeadBranchStub,
    FactorizedConv1d,
    FactorizedConv2d,
    FactorizedLinear,
    ResidualBypassBlock,
    SubBlockBypass,
    VocabRemapWrapper,
    get_module_by_path,
    get_parent_and_attr,
    set_module_by_path,
)

FORMAT_VERSION = "4.0"
FORMAT_VERSION_V41 = "4.1"
STRUCTURE_FILENAME = "kiri_structure.json"
DEFAULT_SAFETENSORS_FILENAME = "model.safetensors"
INDEX_FILENAME = "model.safetensors.index.json"
NP_PREFIX = "__kiri_np__."

_ArchDetector = Callable[[nn.Module], bool]
_ArchFactory = Callable[[Dict[str, Any]], nn.Module]
_RebuildDetector = Callable[[str, nn.Module, str, torch.Tensor], Optional[Dict[str, Any]]]
_RebuildFn = Callable[[nn.Module, Dict[str, Any]], None]

_ARCH_BACKENDS: Dict[str, Tuple[_ArchDetector, _ArchFactory]] = {}
_BUFFER_REBUILD_RULES: Dict[str, Tuple[_RebuildDetector, _RebuildFn]] = {}
_SIDECAR_HOOKS: Dict[
    str,
    Tuple[
        Callable[[nn.Module, Path, Dict[str, Any]], None],
        Callable[[nn.Module, Path, Dict[str, Any]], None],
    ],
] = {}
_ARCHIVE_LOADER: Optional[Callable[[Path], Dict[str, torch.Tensor]]] = None


def register_archive_loader(
    loader_fn: Callable[[Path], Dict[str, torch.Tensor]],
) -> None:
    """Register an optional state-dict loader for compressed checkpoint archives."""
    global _ARCHIVE_LOADER
    _ARCHIVE_LOADER = loader_fn


def register_sidecar_hook(
    backend_name: str,
    save_fn: Callable[[nn.Module, Path, Dict[str, Any]], None],
    load_fn: Callable[[nn.Module, Path, Dict[str, Any]], None],
) -> None:
    if not backend_name or not isinstance(backend_name, str):
        raise ValueError("Sidecar hook backend name must be a non-empty string.")
    _SIDECAR_HOOKS[backend_name] = (save_fn, load_fn)


def register_arch_backend(
    name: str,
    detector: _ArchDetector,
    factory: _ArchFactory,
) -> None:
    if not name or not isinstance(name, str):
        raise ValueError("Architecture backend name must be a non-empty string.")
    _ARCH_BACKENDS[name] = (detector, factory)


def register_buffer_rebuild_rule(
    rule_name: str,
    detector: _RebuildDetector,
    rebuilder: _RebuildFn,
) -> None:
    if not rule_name or not isinstance(rule_name, str):
        raise ValueError("Buffer rebuild rule name must be a non-empty string.")
    _BUFFER_REBUILD_RULES[rule_name] = (detector, rebuilder)


def _resolve_callable(dotted_path: str) -> Callable[..., Any]:
    if ":" in dotted_path:
        mod_name, attr_name = dotted_path.split(":", 1)
    else:
        mod_name, attr_name = dotted_path.rsplit(".", 1)
    mod = importlib.import_module(mod_name)
    obj: Any = mod
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    return obj


def _build_meta_skeleton(
    ckpt_dir: Path,
    structure: Dict[str, Any],
    model_fn: Optional[Callable[[], nn.Module]],
) -> nn.Module:
    factory_path = structure.get("factory_path")
    factory_kwargs = structure.get("factory_kwargs") or {}
    backend = structure.get("arch_backend", "custom")

    with torch.device("meta"):
        if model_fn is not None:
            return model_fn()
        if factory_path:
            fn = _resolve_callable(factory_path)
            return fn(**factory_kwargs)
        if backend in _ARCH_BACKENDS:
            _detector, factory = _ARCH_BACKENDS[backend]
            return factory(factory_kwargs)
        if backend == "hf":
            cfg_path = ckpt_dir / "config.json"
            if not cfg_path.exists():
                raise FileNotFoundError(f"HF checkpoint missing config.json in {ckpt_dir}")
            from transformers import AutoConfig, AutoModel

            cfg = AutoConfig.from_pretrained(str(ckpt_dir))
            mc = structure.get("model_class")
            if mc:
                try:
                    cls = _resolve_callable(mc)
                    if hasattr(cls, "from_config"):
                        return cls.from_config(cfg)
                    return cls(cfg)
                except Exception:
                    pass
            return AutoModel.from_config(cfg)
    raise ValueError(
        "Cannot construct meta skeleton without `model_fn`, `factory_path`, or known `arch_backend`."
    )


def _apply_compacted_module_lists(
    model: nn.Module,
    compacted_map: Optional[Dict[str, Dict[str, Any]]],
) -> None:
    if not compacted_map:
        return
    restored: Dict[str, Dict[str, Any]] = {}
    for parent_path, info in compacted_map.items():
        if not isinstance(info, dict):
            continue
        kept_indices = [int(i) for i in info.get("kept_indices", [])]
        orig_len = int(info.get("orig_len", -1))
        if not kept_indices:
            continue
        try:
            ml = get_module_by_path(model, parent_path)
        except Exception:
            continue
        if not isinstance(ml, nn.ModuleList):
            continue
        if len(ml) == orig_len:
            new_ml = nn.ModuleList([ml[i] for i in kept_indices])
            for new_i, blk in enumerate(new_ml):
                for sub in blk.modules():
                    if hasattr(sub, "layer_idx") and isinstance(getattr(sub, "layer_idx"), int):
                        setattr(sub, "layer_idx", new_i)
            set_module_by_path(model, parent_path, new_ml)
            low = parent_path.lower()
            cfg = getattr(model, "config", None)
            if cfg is not None:
                if "encoder" in low and hasattr(cfg, "encoder_layers"):
                    cfg.encoder_layers = len(kept_indices)
                elif "decoder" in low and hasattr(cfg, "decoder_layers"):
                    cfg.decoder_layers = len(kept_indices)
                elif hasattr(cfg, "num_hidden_layers"):
                    cfg.num_hidden_layers = len(kept_indices)
            arch_kw = getattr(model, "_arch_kwargs", None)
            if isinstance(arch_kw, dict) and "n_layers" in arch_kw and "encoder" in low:
                arch_kw["n_layers"] = len(kept_indices)
        restored[parent_path] = {"orig_len": orig_len, "kept_indices": kept_indices}
    if restored:
        setattr(model, "_kiri_compacted_lists", restored)


def _make_meta_remap(orig_vocab_size: int, new_vocab_size: int) -> VocabRemapWrapper:
    remap = object.__new__(VocabRemapWrapper)
    nn.Module.__init__(remap)
    remap.orig_vocab_size = int(orig_vocab_size)
    remap.new_vocab_size = int(new_vocab_size)
    remap.register_buffer("new_to_orig", torch.empty(new_vocab_size, dtype=torch.long, device="meta"))
    remap.register_buffer("orig_to_new", torch.empty(orig_vocab_size, dtype=torch.long, device="meta"))
    return remap


def _make_meta_quantized_linear(desc: Dict[str, Any]) -> QuantizedLinear:
    sd = desc["spec"]
    spec = QuantSpec(
        bits=int(sd["bits"]),
        group_size=int(sd.get("group_size", 128)),
        symmetric=bool(sd.get("symmetric", True)),
        scale_bits=int(sd.get("scale_bits", 16)),
        zp_bits=int(sd.get("zp_bits", 16)),
        mse_scale_search=bool(sd.get("mse_scale_search", True)),
        use_fwht=bool(sd.get("use_fwht", False)),
        fwht_block_size=int(sd.get("fwht_block_size", 128)),
        fwht_seed=int(sd.get("fwht_seed", 0)),
    )
    in_f = int(desc["in_features"])
    out_f = int(desc["out_features"])
    has_bias = bool(desc.get("has_bias", False))
    g_eff = in_f if (spec.group_size <= 0 or spec.group_size >= in_f) else int(spec.group_size)
    n_groups = math.ceil(in_f / max(1, g_eff))

    mod = object.__new__(QuantizedLinear)
    nn.Module.__init__(mod)
    mod.in_features = in_f
    mod.out_features = out_f
    mod._n_in = in_f
    mod._n_out = out_f
    mod.spec = spec
    mod.use_fused_kernels = True
    if spec.bits == 4:
        packed_in = (in_f + 1) // 2
        mod.register_buffer("qweight_packed", torch.empty((out_f, packed_in), dtype=torch.uint8, device="meta"))
        mod.register_buffer("scales", torch.empty((out_f, n_groups), dtype=spec.scale_dtype, device="meta"))
        if not spec.symmetric:
            mod.register_buffer("zeros", torch.empty((out_f, n_groups), dtype=spec.zp_dtype, device="meta"))
    elif spec.bits == 8:
        mod.register_buffer("qweight", torch.empty((out_f, in_f), dtype=torch.int8, device="meta"))
        mod.register_buffer("scales", torch.empty((out_f, n_groups), dtype=spec.scale_dtype, device="meta"))
        if not spec.symmetric:
            mod.register_buffer("zeros", torch.empty((out_f, n_groups), dtype=spec.zp_dtype, device="meta"))
    else:
        mod.register_buffer("weight_fp16", torch.empty((out_f, in_f), dtype=torch.float16, device="meta"))
    if has_bias:
        mod.register_parameter("bias", nn.Parameter(torch.empty((out_f,), dtype=torch.float32, device="meta")))
    else:
        mod.register_parameter("bias", None)
    return mod


def _make_meta_quantized_conv1d(desc: Dict[str, Any]) -> QuantizedConv1d:
    sd = desc["spec"]
    spec = QuantSpec(
        bits=int(sd["bits"]),
        group_size=int(sd.get("group_size", 128)),
        symmetric=bool(sd.get("symmetric", True)),
        scale_bits=int(sd.get("scale_bits", 16)),
        zp_bits=int(sd.get("zp_bits", 16)),
        mse_scale_search=bool(sd.get("mse_scale_search", True)),
        use_fwht=bool(sd.get("use_fwht", False)),
        fwht_block_size=int(sd.get("fwht_block_size", 128)),
        fwht_seed=int(sd.get("fwht_seed", 0)),
    )
    in_c = int(desc["in_channels"])
    out_c = int(desc["out_channels"])
    ks = desc.get("kernel_size", 1)
    k_val = int(ks[0]) if isinstance(ks, list) else int(ks)
    groups = int(desc.get("groups", 1))
    stride = tuple(desc["stride"]) if isinstance(desc.get("stride"), list) else int(desc.get("stride", 1))
    padding = desc["padding"]
    if isinstance(padding, list):
        padding = tuple(padding)
    dilation = tuple(desc["dilation"]) if isinstance(desc.get("dilation"), list) else int(desc.get("dilation", 1))
    has_bias = bool(desc.get("has_bias", False))
    flat_in = (in_c // max(1, groups)) * k_val
    g_eff = flat_in if (spec.group_size <= 0 or spec.group_size >= flat_in) else int(spec.group_size)
    n_groups = math.ceil(flat_in / max(1, g_eff))

    mod = object.__new__(QuantizedConv1d)
    nn.Module.__init__(mod)
    mod.in_channels = in_c
    mod.out_channels = out_c
    mod.kernel_size = k_val
    mod.stride = stride
    mod.padding = padding
    mod.dilation = dilation
    mod.groups = groups
    mod._n_in = flat_in
    mod._n_out = out_c
    mod.spec = spec
    mod.use_fused_kernels = True
    if spec.bits == 4:
        packed_in = (flat_in + 1) // 2
        mod.register_buffer("qweight_packed", torch.empty((out_c, packed_in), dtype=torch.uint8, device="meta"))
        mod.register_buffer("scales", torch.empty((out_c, n_groups), dtype=spec.scale_dtype, device="meta"))
        if not spec.symmetric:
            mod.register_buffer("zeros", torch.empty((out_c, n_groups), dtype=spec.zp_dtype, device="meta"))
    elif spec.bits == 8:
        mod.register_buffer("qweight", torch.empty((out_c, flat_in), dtype=torch.int8, device="meta"))
        mod.register_buffer("scales", torch.empty((out_c, n_groups), dtype=spec.scale_dtype, device="meta"))
        if not spec.symmetric:
            mod.register_buffer("zeros", torch.empty((out_c, n_groups), dtype=spec.zp_dtype, device="meta"))
    else:
        mod.register_buffer("weight_fp16", torch.empty((out_c, flat_in), dtype=torch.float16, device="meta"))
    if has_bias:
        mod.register_parameter("bias", nn.Parameter(torch.empty((out_c,), dtype=torch.float32, device="meta")))
    else:
        mod.register_parameter("bias", None)
    return mod


def _make_meta_seed_vq_linear(desc: Dict[str, Any]) -> SeedVQLinear:
    sd = dict(desc.get("spec") or {})
    valid_fields = {f.name for f in dataclasses.fields(SeedVQSpec)}
    sd = {k: v for k, v in sd.items() if k in valid_fields}
    spec = SeedVQSpec(**sd)
    in_f = int(desc["in_features"])
    out_f = int(desc["out_features"])
    has_bias = bool(desc.get("has_bias", False))
    with torch.device("meta"):
        bias_t = torch.empty((out_f,), dtype=torch.float32, device="meta") if has_bias else None
        return SeedVQLinear(in_f, out_f, spec, bias=bias_t)


def _make_meta_seed_vq_conv1d(desc: Dict[str, Any]) -> SeedVQConv1d:
    sd = dict(desc.get("spec") or {})
    valid_fields = {f.name for f in dataclasses.fields(SeedVQSpec)}
    sd = {k: v for k, v in sd.items() if k in valid_fields}
    spec = SeedVQSpec(**sd)
    in_c = int(desc["in_channels"])
    out_c = int(desc["out_channels"])
    ks = desc.get("kernel_size", 1)
    k_val = int(ks[0]) if isinstance(ks, list) else int(ks)
    stride = tuple(desc["stride"]) if isinstance(desc.get("stride"), list) else int(desc.get("stride", 1))
    padding = desc["padding"]
    if isinstance(padding, list):
        padding = tuple(padding)
    dilation = tuple(desc["dilation"]) if isinstance(desc.get("dilation"), list) else int(desc.get("dilation", 1))
    groups = int(desc.get("groups", 1))
    has_bias = bool(desc.get("has_bias", False))
    with torch.device("meta"):
        bias_t = torch.empty((out_c,), dtype=torch.float32, device="meta") if has_bias else None
        return SeedVQConv1d(
            in_c,
            out_c,
            k_val,
            spec,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=bias_t,
        )


def _materialize_meta_module(
    model: nn.Module,
    path: str,
    desc: Dict[str, Any],
    shared_basis_tables: Dict[str, SharedBasisTable],
) -> None:
    t = desc["type"]

    if t == "Linear":
        mod: nn.Module = nn.Linear(
            int(desc["in_features"]),
            int(desc["out_features"]),
            bias=bool(desc.get("has_bias", True)),
            device="meta",
        )
    elif t == "Conv1d":
        ks = tuple(desc["kernel_size"]) if isinstance(desc["kernel_size"], list) else int(desc["kernel_size"])
        st = tuple(desc["stride"]) if isinstance(desc["stride"], list) else int(desc["stride"])
        pd = tuple(desc["padding"]) if isinstance(desc["padding"], list) else desc["padding"]
        dl = tuple(desc["dilation"]) if isinstance(desc["dilation"], list) else int(desc["dilation"])
        mod = nn.Conv1d(
            int(desc["in_channels"]),
            int(desc["out_channels"]),
            kernel_size=ks,
            stride=st,
            padding=pd,
            dilation=dl,
            groups=int(desc.get("groups", 1)),
            padding_mode=str(desc.get("padding_mode", "zeros")),
            bias=bool(desc.get("has_bias", True)),
            device="meta",
        )
    elif t == "Conv2d":
        ks = tuple(desc["kernel_size"]) if isinstance(desc["kernel_size"], list) else int(desc["kernel_size"])
        st = tuple(desc["stride"]) if isinstance(desc["stride"], list) else int(desc["stride"])
        pd = tuple(desc["padding"]) if isinstance(desc["padding"], list) else desc["padding"]
        dl = tuple(desc["dilation"]) if isinstance(desc["dilation"], list) else int(desc["dilation"])
        mod = nn.Conv2d(
            int(desc["in_channels"]),
            int(desc["out_channels"]),
            kernel_size=ks,
            stride=st,
            padding=pd,
            dilation=dl,
            groups=int(desc.get("groups", 1)),
            padding_mode=str(desc.get("padding_mode", "zeros")),
            bias=bool(desc.get("has_bias", True)),
            device="meta",
        )
    elif t == "Embedding":
        mod = nn.Embedding(
            int(desc["num_embeddings"]),
            int(desc["embedding_dim"]),
            padding_idx=desc.get("padding_idx"),
            device="meta",
        )
    elif t == "Identity":
        mod = nn.Identity()
    elif t == "FactorizedLinear":
        mod = object.__new__(FactorizedLinear)
        nn.Module.__init__(mod)
        mod.in_features = int(desc["in_features"])
        mod.rank = int(desc["rank"])
        mod.out_features = int(desc["out_features"])
        mod.proj_a = nn.Linear(mod.in_features, mod.rank, bias=False, device="meta")
        mod.proj_b = nn.Linear(mod.rank, mod.out_features, bias=bool(desc.get("has_bias", False)), device="meta")
    elif t == "FactorizedConv1d":
        st = tuple(desc["stride"]) if isinstance(desc.get("stride"), list) else int(desc.get("stride", 1))
        pd = tuple(desc["padding"]) if isinstance(desc.get("padding"), list) else desc.get("padding", 0)
        dl = tuple(desc["dilation"]) if isinstance(desc.get("dilation"), list) else int(desc.get("dilation", 1))
        mod = object.__new__(FactorizedConv1d)
        nn.Module.__init__(mod)
        mod.in_channels = int(desc["in_channels"])
        mod.rank = int(desc["rank"])
        mod.out_channels = int(desc["out_channels"])
        mod.stride = st
        mod.padding = pd
        mod.dilation = dl
        mod.conv_a = nn.Conv1d(mod.in_channels, mod.rank, kernel_size=1, bias=False, device="meta")
        mod.conv_b = nn.Conv1d(
            mod.rank,
            mod.out_channels,
            kernel_size=1,
            stride=st,
            padding=pd,
            dilation=dl,
            bias=bool(desc.get("has_bias", False)),
            device="meta",
        )
    elif t == "FactorizedConv2d":
        st = tuple(desc["stride"]) if isinstance(desc.get("stride"), list) else int(desc.get("stride", 1))
        pd = tuple(desc["padding"]) if isinstance(desc.get("padding"), list) else desc.get("padding", 0)
        dl = tuple(desc["dilation"]) if isinstance(desc.get("dilation"), list) else int(desc.get("dilation", 1))
        mod = object.__new__(FactorizedConv2d)
        nn.Module.__init__(mod)
        mod.in_channels = int(desc["in_channels"])
        mod.rank = int(desc["rank"])
        mod.out_channels = int(desc["out_channels"])
        mod.stride = st
        mod.padding = pd
        mod.dilation = dl
        mod.conv_a = nn.Conv2d(mod.in_channels, mod.rank, kernel_size=1, bias=False, device="meta")
        mod.conv_b = nn.Conv2d(
            mod.rank,
            mod.out_channels,
            kernel_size=1,
            stride=st,
            padding=pd,
            dilation=dl,
            bias=bool(desc.get("has_bias", False)),
            device="meta",
        )
    elif t == "CompactEmbedding":
        mod = object.__new__(CompactEmbedding)
        nn.Module.__init__(mod)
        mod.remap = _make_meta_remap(int(desc["orig_vocab_size"]), int(desc["new_vocab_size"]))
        mod.unk_new_id = int(desc.get("unk_new_id", 0))
        mod.embedding = nn.Embedding(
            int(desc["new_vocab_size"]),
            int(desc["embedding_dim"]),
            padding_idx=desc.get("padding_idx"),
            device="meta",
        )
    elif t == "CompactLMHead":
        mod = object.__new__(CompactLMHead)
        nn.Module.__init__(mod)
        mod.remap = _make_meta_remap(int(desc["orig_vocab_size"]), int(desc["new_vocab_size"]))
        mod.expand_output = bool(desc.get("expand_output", False))
        shared_path = desc.get("shared_embedding_path")
        if shared_path:
            mod.shared_embedding = get_module_by_path(model, shared_path)
            mod.proj = None
            if desc.get("has_bias", False):
                mod.register_parameter("bias_param", nn.Parameter(torch.empty(int(desc["new_vocab_size"]), device="meta")))
            else:
                mod.register_parameter("bias_param", None)
        else:
            mod.shared_embedding = None
            mod.proj = nn.Linear(
                int(desc["in_features"]),
                int(desc["new_vocab_size"]),
                bias=bool(desc.get("has_bias", False)),
                device="meta",
            )
    elif t == "ConstantBranchModule":
        dt = getattr(torch, desc.get("dtype", "float32"), torch.float32)
        mod = object.__new__(ConstantBranchModule)
        nn.Module.__init__(mod)
        mod.batch_dim = desc.get("batch_dim", 0)
        mod.register_buffer("const_value", torch.empty(tuple(desc["shape"]), dtype=dt, device="meta"))
    elif t == "DeadBranchStub":
        mod = DeadBranchStub(branch_name=desc.get("branch_name", ""))
    elif t == "QuantizedLinear":
        mod = _make_meta_quantized_linear(desc)
    elif t == "QuantizedConv1d":
        mod = _make_meta_quantized_conv1d(desc)
    elif t == "SeedVQLinear":
        mod = _make_meta_seed_vq_linear(desc)
    elif t == "SeedVQConv1d":
        mod = _make_meta_seed_vq_conv1d(desc)
    elif t == "LRQLinear":
        mod = object.__new__(LRQLinear)
        nn.Module.__init__(mod)
        mod.in_features = int(desc["in_features"])
        mod.out_features = int(desc["out_features"])
        mod.rank = int(desc["rank"])
        mod.lrq_bits = int(desc.get("lrq_bits", 8))
        mod.use_fused_kernels = True
        mod.base = nn.Linear(mod.in_features, mod.out_features, bias=False, device="meta")
        mod.lrq_v = nn.Linear(mod.in_features, mod.rank, bias=False, device="meta")
        mod.lrq_u = nn.Linear(mod.rank, mod.out_features, bias=False, device="meta")
    elif t == "LRQConv1d":
        st = tuple(desc["stride"]) if isinstance(desc.get("stride"), list) else int(desc.get("stride", 1))
        pd = tuple(desc["padding"]) if isinstance(desc.get("padding"), list) else desc.get("padding", 0)
        dl = tuple(desc["dilation"]) if isinstance(desc.get("dilation"), list) else int(desc.get("dilation", 1))
        mod = object.__new__(LRQConv1d)
        nn.Module.__init__(mod)
        mod.in_channels = int(desc["in_channels"])
        mod.out_channels = int(desc["out_channels"])
        mod.kernel_size = 1
        mod.stride = st
        mod.padding = pd
        mod.dilation = dl
        mod.groups = 1
        mod.rank = int(desc["rank"])
        mod.lrq_bits = int(desc.get("lrq_bits", 8))
        mod.use_fused_kernels = True
        mod.base = nn.Conv1d(
            mod.in_channels,
            mod.out_channels,
            kernel_size=1,
            stride=st,
            padding=pd,
            dilation=dl,
            bias=False,
            device="meta",
        )
        mod.lrq_v = nn.Conv1d(mod.in_channels, mod.rank, kernel_size=1, bias=False, device="meta")
        mod.lrq_u = nn.Conv1d(
            mod.rank,
            mod.out_channels,
            kernel_size=1,
            stride=st,
            padding=pd,
            dilation=dl,
            bias=False,
            device="meta",
        )
    elif t == "QuantizedEmbedding":
        # Legacy checkpoints store scaling precision but no logical output
        # dtype. Preserve the architecture's embedding dtype when available.
        parent, attr = get_parent_and_attr(model, path)
        original = getattr(parent, attr, None)
        if desc.get("output_dtype") is not None:
            dtype_name = str(desc["output_dtype"]).removeprefix("torch.")
            output_dtype = getattr(torch, dtype_name, None)
            if not isinstance(output_dtype, torch.dtype) or not output_dtype.is_floating_point:
                raise ValueError(f"Invalid embedding output_dtype {dtype_name!r} for {path!r}")
        elif isinstance(original, nn.Embedding):
            output_dtype = original.weight.dtype
        else:
            output_dtype = original.output_dtype if isinstance(original, QuantizedEmbedding) else torch.float32
        with torch.device("meta"):
            mod = QuantizedEmbedding(
                int(desc["num_embeddings"]),
                int(desc["embedding_dim"]),
                padding_idx=desc.get("padding_idx"),
                bits=desc["bits"],
                group_size=desc["group_size"],
                output_dtype=output_dtype,
            )
    elif t == "AffineBypassFFN":
        orig_mod = get_module_by_path(model, path)
        pre_norm_mod = None
        pn_attr = desc.get("pre_norm_attr")
        if bool(desc.get("has_pre_norm", False)) and pn_attr and hasattr(orig_mod, pn_attr):
            pre_norm_mod = getattr(orig_mod, pn_attr)
            if bool(desc.get("has_inner_ffn", True)):
                setattr(orig_mod, pn_attr, nn.Identity())
        inner_ffn = orig_mod if bool(desc.get("has_inner_ffn", True)) else None
        with torch.device("meta"):
            mod = AffineBypassFFN(
                in_features=int(desc["in_features"]),
                out_features=int(desc["out_features"]),
                rank=int(desc["rank"]),
                inner_ffn=inner_ffn,
                pre_norm=pre_norm_mod,
                bias=bool(desc.get("has_bias", True)),
                bypass_scale=float(desc.get("bypass_scale", 1.0)),
                device=torch.device("meta"),
            )
            mod._kiri_pre_norm_attr = pn_attr
    elif t == "SharedBasisLinear":
        bid = str(desc["basis_id"])
        b_shape = tuple(int(s) for s in desc["basis_shape"])
        b_dt = getattr(torch, str(desc.get("basis_dtype", "float32")), torch.float32)
        tbl = shared_basis_tables.get(bid)
        if tbl is None:
            with torch.device("meta"):
                tbl = SharedBasisTable(torch.empty(b_shape, dtype=b_dt, device="meta"), basis_id=bid)
            shared_basis_tables[bid] = tbl
        with torch.device("meta"):
            mod = SharedBasisLinear(
                in_features=int(desc["in_features"]),
                out_features=int(desc["out_features"]),
                rank=int(desc["rank"]),
                mode=str(desc.get("mode", "row")),
                basis_table=tbl,
                has_bias=bool(desc.get("has_bias", False)),
                device=torch.device("meta"),
            )
    elif t == "LICMCachedLinear":
        orig_mod = get_module_by_path(model, path)
        mod = LICMCachedLinear(
            orig_mod,
            in_features=int(desc.get("in_features", 0)),
            out_features=int(desc.get("out_features", 0)),
            table_mode=str(desc.get("table_mode", "identity")),
            max_cache_len=int(desc.get("max_cache_len", 0)),
        )
        mod._kiri_source_pe_path = desc.get("source_pe_path")
    elif t == "SubBlockBypass":
        dt = getattr(torch, desc.get("dtype", "float32"), torch.float32)
        with torch.device("meta"):
            mod = SubBlockBypass(
                mode=str(desc.get("mode", "zero")),
                dim=int(desc.get("dim", 0)),
                kind=str(desc.get("kind", "generic")),
                channel_axis=int(desc.get("channel_axis", -1)),
                return_is_tuple=bool(desc.get("return_is_tuple", False)),
                tuple_len=int(desc.get("tuple_len", 1)),
                primary_out_idx=int(desc.get("primary_out_idx", 0)),
                aux_out_kinds=tuple(str(x) for x in desc.get("aux_out_kinds", ())),
                dtype=dt,
                device=torch.device("meta"),
            )
    elif t == "ResidualBypassBlock":
        contract = BlockContract.from_dict(desc.get("contract") or {})
        dt = getattr(torch, desc.get("dtype", "float32"), torch.float32)
        ch_ax = int(desc.get("channel_axis", -1))
        exp_ax = desc.get("explicit_channel_axis")
        with torch.device("meta"):
            mod = ResidualBypassBlock(
                mode=str(desc.get("mode", "identity")),
                dim=int(desc.get("dim", 0)),
                rank=int(desc.get("rank", 0)),
                contract=contract,
                dtype=dt,
                device=torch.device("meta"),
                channel_axis=ch_ax,
                explicit_channel_axis=(bool(exp_ax) if exp_ax is not None else None),
            )
    else:
        raise ValueError(f"Unknown module descriptor type '{t}' at path '{path}'")

    set_module_by_path(model, path, mod)


def _set_tensor_by_state_key(model: nn.Module, key: str, tensor: torch.Tensor) -> None:
    parts = key.split(".")
    attr = parts[-1]
    parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
    if attr in parent._parameters:
        parent._parameters[attr] = tensor if isinstance(tensor, nn.Parameter) else nn.Parameter(tensor)
    elif attr in parent._buffers:
        parent._buffers[attr] = tensor
    else:
        setattr(parent, attr, tensor)


def _get_tensor_by_state_key(model: nn.Module, key: str) -> torch.Tensor:
    parts = key.split(".")
    attr = parts[-1]
    parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
    if attr in parent._parameters and parent._parameters[attr] is not None:
        return parent._parameters[attr]
    if attr in parent._buffers and parent._buffers[attr] is not None:
        return parent._buffers[attr]
    return getattr(parent, attr)


_QUANTIZED_OWNERS = (QuantizedLinear, QuantizedConv1d, SeedVQLinear, SeedVQConv1d, QuantizedEmbedding)
_QUANTIZED_OWNER_NAMES = frozenset({
    "QuantizedLinear",
    "QuantizedConv1d",
    "SeedVQLinear",
    "E8VQLinear",
    "SeedVQConv1d",
    "QuantizedEmbedding",
})


def _is_quantized_owner(mod: nn.Module) -> bool:
    return isinstance(mod, _QUANTIZED_OWNERS) or mod.__class__.__name__ in _QUANTIZED_OWNER_NAMES


def _cast_float_non_scale(model: nn.Module, target_dtype: torch.dtype) -> None:
    for module in model.modules():
        if isinstance(module, QuantizedEmbedding):
            module.output_dtype = target_dtype
    param_groups: Dict[int, List[Tuple[nn.Module, str, nn.Parameter]]] = {}
    for name, param in model.named_parameters(recurse=True, remove_duplicate=False):
        if param is None or not param.is_floating_point():
            continue
        parts = name.split(".")
        parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
        param_groups.setdefault(id(param), []).append((parent, parts[-1], param))

    for owners in param_groups.values():
        orig = owners[0][2]
        if orig.dtype == target_dtype:
            continue
        cast_p = nn.Parameter(orig.data.to(dtype=target_dtype), requires_grad=orig.requires_grad)
        for parent, attr, _ in owners:
            parent._parameters[attr] = cast_p

    buf_groups: Dict[int, List[Tuple[nn.Module, str, torch.Tensor]]] = {}
    for name, buf in model.named_buffers(recurse=True, remove_duplicate=False):
        if buf is None or not buf.is_floating_point():
            continue
        parts = name.split(".")
        parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
        buf_groups.setdefault(id(buf), []).append((parent, parts[-1], buf))

    for owners in buf_groups.values():
        if any(_is_quantized_owner(parent) for parent, _, _ in owners):
            continue
        orig_b = owners[0][2]
        if orig_b.dtype == target_dtype:
            continue
        cast_b = orig_b.to(dtype=target_dtype)
        for parent, attr, _ in owners:
            parent._buffers[attr] = cast_b


def _guard_mps_float64(model: nn.Module) -> None:
    param_groups: Dict[int, List[Tuple[nn.Module, str, nn.Parameter]]] = {}
    for name, param in model.named_parameters(recurse=True, remove_duplicate=False):
        if param is None or param.dtype != torch.float64:
            continue
        parts = name.split(".")
        parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
        param_groups.setdefault(id(param), []).append((parent, parts[-1], param))

    for owners in param_groups.values():
        orig = owners[0][2]
        cast_p = nn.Parameter(orig.data.to(dtype=torch.float32), requires_grad=orig.requires_grad)
        for parent, attr, _ in owners:
            parent._parameters[attr] = cast_p

    buf_groups: Dict[int, List[Tuple[nn.Module, str, torch.Tensor]]] = {}
    for name, buf in model.named_buffers(recurse=True, remove_duplicate=False):
        if buf is None or buf.dtype != torch.float64:
            continue
        parts = name.split(".")
        parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
        buf_groups.setdefault(id(buf), []).append((parent, parts[-1], buf))

    for owners in buf_groups.values():
        orig_b = owners[0][2]
        cast_b = orig_b.to(dtype=torch.float32)
        for parent, attr, _ in owners:
            parent._buffers[attr] = cast_b


def _assert_no_meta_tensors(model: nn.Module) -> None:
    meta_keys: List[str] = []
    for name, p in model.named_parameters():
        if p is not None and p.device.type == "meta":
            meta_keys.append(f"param:{name}")
    for name, b in model.named_buffers():
        if b is not None and b.device.type == "meta":
            meta_keys.append(f"buffer:{name}")
    if meta_keys:
        raise RuntimeError(
            f"Loaded checkpoint still contains {len(meta_keys)} unmaterialized meta tensor(s): {meta_keys[:10]}"
        )


def _apply_rebuild_rules(model: nn.Module, rules: Sequence[Dict[str, Any]]) -> None:
    for r in rules:
        rule_name = r.get("rule")
        path = r.get("path", "")
        mod = model if not path else get_module_by_path(model, path)
        entry = _BUFFER_REBUILD_RULES.get(rule_name) if rule_name is not None else None
        if entry is not None:
            _detector, rebuilder = entry
            rebuilder(mod, r)


def _load_safetensors_all(ckpt_dir: Path, shards: Optional[Sequence[str]] = None) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    def unique_keys(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError(f"Duplicate checkpoint index key {key!r}: {obj[key]!r}, {value!r}")
            obj[key] = value
        return obj

    index_path = ckpt_dir / INDEX_FILENAME
    weight_map = None
    if index_path.exists():
        idx = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
        weight_map = idx.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map or not all(isinstance(v, str) for v in weight_map.values()):
            raise ValueError(f"Invalid weight_map in {index_path}")
    if shards:
        shard_files = list(shards)
    elif weight_map:
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = [DEFAULT_SAFETENSORS_FILENAME]

    merged: Dict[str, torch.Tensor] = {}
    owners = {}
    for fname in shard_files:
        fp = ckpt_dir / fname
        if not fp.is_file():
            raise FileNotFoundError(f"Missing checkpoint shard: {fp}")
        for key, value in load_file(str(fp), device="cpu").items():
            if key in owners:
                raise ValueError(f"Duplicate tensor {key!r} in shards {owners[key]!r} and {fname!r}")
            owners[key] = fname
            merged[key] = value
    if weight_map is not None:
        for key in owners.keys() | weight_map.keys():
            if weight_map.get(key) != owners.get(key):
                raise ValueError(f"Checkpoint index mismatch for {key!r}: expected {weight_map.get(key)!r}, found {owners.get(key)!r}")
    return merged


def _embedding_layout(path, desc, tensors, tied):
    def tensor(suffix):
        key = f"{path}.{suffix}" if path else suffix
        return tensors.get(tied.get(key, key))

    spec = desc.get("spec") or {}
    packed, plain, scales = tensor("qweight_packed"), tensor("qweight"), tensor("scales")
    bits = int(desc.get("bits", spec.get("bits", 4 if packed is not None else 8)))
    rows, width = int(desc["num_embeddings"]), int(desc["embedding_dim"])
    q = packed if bits == 4 else plain
    if (bits not in (4, 8) or q is None or (packed is not None and plain is not None)
            or q.dtype != (torch.uint8 if bits == 4 else torch.int8)
            or q.shape != (rows, (width + 1) // 2 if bits == 4 else width)
            or scales is None or not scales.is_floating_point() or scales.ndim != 2
            or scales.shape[0] != rows or not 1 <= scales.shape[1] <= width):
        raise ValueError(f"Invalid {bits}-bit embedding weight or scales for {path!r}")
    groups = scales.shape[1]
    group_size = desc.get("group_size", spec.get("group_size"))
    if group_size is None:
        # Legacy checkpoints may lack group_size. The number of groups
        # determines it only when the range of valid widths is a singleton.
        low = (width + groups - 1) // groups
        high = width if groups == 1 else (width - 1) // (groups - 1)
        if low != high:
            raise ValueError(f"Ambiguous embedding group_size for {path!r}. Specify it in {STRUCTURE_FILENAME}")
        group_size = low
    group_size = int(group_size)
    if group_size <= 0 or group_size > width:
        group_size = width
    if (width + group_size - 1) // group_size != groups:
        raise ValueError(f"Embedding group_size does not match scales for {path!r}")
    return {**desc, "bits": bits, "group_size": group_size}


def load_carved(
    ckpt_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = None,
    model_fn: Optional[Callable[[], nn.Module]] = None,
    vq_runtime_mode: str = "packed",
) -> Tuple[nn.Module, Optional[dict]]:
    """Reconstruct a carved/quantized/SeedVQ model from disk with ZERO teacher or optimizer dependency."""
    ckpt = Path(ckpt_dir)
    struct_path = ckpt / STRUCTURE_FILENAME
    if not struct_path.exists():
        raise FileNotFoundError(f"Not a KIRI checkpoint (missing {STRUCTURE_FILENAME}): {ckpt}")
    structure = json.loads(struct_path.read_text(encoding="utf-8"))

    modules_map: Dict[str, Dict[str, Any]] = structure.get("modules", {})
    has_seed_vq = any(d.get("type") in {"SeedVQLinear", "SeedVQConv1d"} for d in modules_map.values())

    model = _build_meta_skeleton(ckpt, structure, model_fn)
    _apply_compacted_module_lists(model, structure.get("compacted_module_lists"))

    phase1, phase2, phase3 = [], [], []
    for path, desc in modules_map.items():
        mt = desc["type"]
        if mt == "CompactEmbedding":
            phase1.append((path, desc))
        elif mt in {"QuantizedLinear", "QuantizedConv1d", "SeedVQLinear", "SeedVQConv1d", "QuantizedEmbedding"}:
            phase3.append((path, desc))
        else:
            phase2.append((path, desc))

    phase1.sort(key=lambda kv: (kv[0].count("."), kv[0]))
    phase2.sort(key=lambda kv: (0 if kv[1]["type"] != "CompactLMHead" else 1, kv[0].count("."), kv[0]))
    phase3.sort(key=lambda kv: (kv[0].count("."), kv[0]))

    comp_archive = structure.get("compressed_archive")
    if comp_archive:
        if _ARCHIVE_LOADER is None:
            raise NotImplementedError(
                "Compressed `.kiri.bin` archives require a registered archive loader or safetensors export."
            )
        arch_path = ckpt / str(comp_archive)
        if not arch_path.exists():
            raise FileNotFoundError(f"Missing compressed checkpoint archive: {arch_path}")
        raw_sd = _ARCHIVE_LOADER(arch_path)
    else:
        raw_sd = _load_safetensors_all(ckpt, structure.get("shards"))

    shared_basis_tables: Dict[str, SharedBasisTable] = {}
    for path, desc in phase1 + phase2 + phase3:
        if desc["type"] == "QuantizedEmbedding":
            desc = _embedding_layout(path, desc, raw_sd, structure.get("tied_weights", {}))
        _materialize_meta_module(model, path, desc, shared_basis_tables)

    for path, patches in structure.get("attr_patches", {}).items():
        mod = model if not path else get_module_by_path(model, path)
        for attr, val in patches.items():
            setattr(mod, attr, val)

    np_sd: Dict[str, torch.Tensor] = {}
    load_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k.startswith(NP_PREFIX):
            np_sd[k.removeprefix(NP_PREFIX)] = v
        else:
            load_sd[k] = v

    tied_weights: Dict[str, str] = structure.get("tied_weights", {})
    model_sd_keys = set(model.state_dict().keys())
    for dup_key, canon_key in tied_weights.items():
        if dup_key in model_sd_keys and dup_key not in load_sd and canon_key in load_sd:
            load_sd[dup_key] = load_sd[canon_key]

    model.load_state_dict(load_sd, strict=True, assign=True)

    for dup_key, canon_key in tied_weights.items():
        if dup_key in model_sd_keys:
            canon_t = _get_tensor_by_state_key(model, canon_key)
            _set_tensor_by_state_key(model, dup_key, canon_t)

    # Meta construction skips CompactLMHead.__init__. Validate the actual
    # remap buffers after loading and restoring ties, before inference.
    for path, desc in phase2:
        if desc["type"] == "CompactLMHead" and desc.get("shared_embedding_path"):
            head = get_module_by_path(model, path)
            ref = head.bias_param if head.bias_param is not None else head.shared_embedding.weight
            width = int(desc.get("in_features", head.shared_embedding.weight.shape[1]))
            head._bind_shared(width, ref.dtype, ref.device)

    for full_name, buf_t in np_sd.items():
        parts = full_name.split(".")
        attr = parts[-1]
        parent = model if len(parts) == 1 else get_module_by_path(model, ".".join(parts[:-1]))
        parent.register_buffer(attr, buf_t, persistent=False)

    _apply_rebuild_rules(model, structure.get("rebuild_rules", []))

    gen_cfg_path = ckpt / "generation_config.json"
    if gen_cfg_path.exists():
        try:
            from transformers import GenerationConfig

            if hasattr(GenerationConfig, "from_pretrained"):
                model.generation_config = GenerationConfig.from_pretrained(str(ckpt))
            elif hasattr(GenerationConfig, "from_json_file"):
                model.generation_config = GenerationConfig.from_json_file(str(gen_cfg_path))
            else:
                model.generation_config = GenerationConfig(
                    **json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                )
        except Exception:
            try:
                from transformers import GenerationConfig

                model.generation_config = GenerationConfig(
                    **json.loads(gen_cfg_path.read_text(encoding="utf-8"))
                )
            except Exception:
                pass

    if dtype is not None:
        _cast_float_non_scale(model, dtype)

    target_dev = torch.device(device)
    if target_dev.type == "mps":
        _guard_mps_float64(model)
    model = model.to(target_dev)

    for dup_key, canon_key in tied_weights.items():
        if dup_key in model_sd_keys:
            canon_t = _get_tensor_by_state_key(model, canon_key)
            _set_tensor_by_state_key(model, dup_key, canon_t)

    if has_seed_vq:
        set_vq_runtime_mode(model, vq_runtime_mode)

    for _lp, lmod in model.named_modules():
        if isinstance(lmod, LICMCachedLinear):
            pe_path = getattr(lmod, "_kiri_source_pe_path", None)
            if pe_path:
                try:
                    pe_owner = get_module_by_path(model, pe_path)
                    pe_buf = getattr(pe_owner, "pe", None)
                    if isinstance(pe_buf, torch.Tensor):
                        lmod.bind_source_table(pe_buf, eager=False)
                except Exception:
                    pass

    _assert_no_meta_tensors(model)

    sidecar_entry = _SIDECAR_HOOKS.get(structure.get("arch_backend", ""))
    if sidecar_entry is not None:
        _sidecar_save_fn, sidecar_load_fn = sidecar_entry
        sidecar_load_fn(model, ckpt, {"structure": structure})

    model.eval()
    cartridge_dict: Optional[dict] = None
    cart_path = ckpt / "cartridge.json"
    if cart_path.exists():
        cartridge_dict = json.loads(cart_path.read_text(encoding="utf-8"))

    return model, cartridge_dict


def load(
    ckpt_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = None,
    model_fn: Optional[Callable[[], nn.Module]] = None,
    vq_runtime_mode: str = "packed",
) -> nn.Module:
    """Load a standalone KIRI checkpoint and return the ready-to-run `nn.Module` in eval mode."""
    model, _meta = load_carved(
        ckpt_dir,
        device=device,
        dtype=dtype,
        model_fn=model_fn,
        vq_runtime_mode=vq_runtime_mode,
    )
    return model.eval()


def load_with_meta(
    ckpt_dir: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: Optional[torch.dtype] = None,
    model_fn: Optional[Callable[[], nn.Module]] = None,
    vq_runtime_mode: str = "packed",
) -> Tuple[nn.Module, Optional[dict]]:
    """Load a standalone KIRI checkpoint and return `(model, metadata_dict)`."""
    model, meta = load_carved(
        ckpt_dir,
        device=device,
        dtype=dtype,
        model_fn=model_fn,
        vq_runtime_mode=vq_runtime_mode,
    )
    return model.eval(), meta


def inspect_checkpoint(ckpt_dir: str | Path) -> Dict[str, Any]:
    """Fast (<1 ms) JSON-only inspection of a KIRI checkpoint without loading weights."""
    ckpt = Path(ckpt_dir)
    struct_path = ckpt / STRUCTURE_FILENAME
    if not struct_path.exists():
        raise FileNotFoundError(f"Not a KIRI checkpoint (missing {STRUCTURE_FILENAME}): {ckpt}")
    structure = json.loads(struct_path.read_text(encoding="utf-8"))
    shards = list(structure.get("shards", []))
    comp_archive = structure.get("compressed_archive")
    comp_stats = structure.get("compression_stats") or {}
    total_bytes = 0
    if comp_archive:
        fp = ckpt / str(comp_archive)
        if fp.exists():
            total_bytes = int(fp.stat().st_size)
    else:
        for s in shards:
            fp = ckpt / s
            if fp.exists():
                total_bytes += int(fp.stat().st_size)

    modules = structure.get("modules", {})
    type_counts: Dict[str, int] = {}
    for desc in modules.values():
        mt = desc.get("type", "unknown")
        type_counts[mt] = type_counts.get(mt, 0) + 1

    raw_bytes = int(comp_stats.get("raw_bytes", total_bytes)) if comp_archive else total_bytes
    return {
        "format_version": structure.get("format_version"),
        "arch_backend": structure.get("arch_backend"),
        "model_class": structure.get("model_class"),
        "factory_path": structure.get("factory_path"),
        "num_modules": len(modules),
        "module_type_counts": type_counts,
        "num_tied_weights": len(structure.get("tied_weights", {})),
        "num_non_persistent_buffers": len(structure.get("non_persistent_buffers", [])),
        "num_rebuild_rules": len(structure.get("rebuild_rules", [])),
        "shards": shards,
        "compressed_archive": comp_archive,
        "raw_size_bytes": raw_bytes,
        "compression_ratio": (total_bytes / max(1, raw_bytes)) if comp_archive else 1.0,
        "total_size_bytes": total_bytes,
        "total_size_mb": total_bytes / (1024.0 * 1024.0),
        "has_config": bool(structure.get("has_config")) or (ckpt / "config.json").exists(),
        "has_cartridge": bool(structure.get("has_cartridge")) or (ckpt / "cartridge.json").exists(),
        "has_atlas": bool(structure.get("has_atlas")) or (ckpt / "atlas.json").exists(),
    }


def inspect(ckpt_dir: str | Path) -> Dict[str, Any]:
    """Alias for `inspect_checkpoint`."""
    return inspect_checkpoint(ckpt_dir)


__all__ = [
    "FORMAT_VERSION",
    "FORMAT_VERSION_V41",
    "STRUCTURE_FILENAME",
    "DEFAULT_SAFETENSORS_FILENAME",
    "INDEX_FILENAME",
    "register_sidecar_hook",
    "register_arch_backend",
    "register_buffer_rebuild_rule",
    "register_archive_loader",
    "load",
    "load_with_meta",
    "load_carved",
    "inspect",
    "inspect_checkpoint",
]
