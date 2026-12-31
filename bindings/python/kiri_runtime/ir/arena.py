"""Exact Static Arena Memory Planner for KIRI Graph IR (`kiri_runtime.ir.arena`).

Computes exact tensor liveness intervals `[birth, death]` and performs 64-byte aligned
greedy best-fit interval coloring so non-overlapping intermediate activations share a
single pre-allocated static arena (`arena_bytes << naive_bytes`, zero malloc during run).
Supports both static shapes and dynamic symbolic shapes bounded by `max_dims`, as well
as mixed FP32 / FP16 activation arenas.
"""

from __future__ import annotations

import ast
import heapq
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

DTYPE_NBYTES: Dict[str, int] = {
    "f32": 4,
    "float32": 4,
    "f16": 2,
    "float16": 2,
    "bf16": 2,
    "bfloat16": 2,
    "i8": 1,
    "int8": 1,
    "u8": 1,
    "uint8": 1,
    "i32": 4,
    "int32": 4,
    "i64": 8,
    "int64": 8,
}


def align_up(n: int, align: int = 64) -> int:
    n = int(n)
    if n <= 0:
        return 0
    a = max(1, int(align))
    return ((n + a - 1) // a) * a


def _eval_ast_node(node: ast.AST, bindings: Mapping[str, int]) -> int:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body, bindings)
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    if isinstance(node, ast.Name):
        if node.id not in bindings:
            raise ValueError(f"Unknown symbolic dimension {node.id!r}; provide it in max_dims")
        return int(bindings[node.id])
    if isinstance(node, ast.UnaryOp):
        v = _eval_ast_node(node.operand, bindings)
        if isinstance(node.op, ast.UAdd):
            return v
        if isinstance(node.op, ast.USub):
            return -v
    if isinstance(node, ast.BinOp):
        lv = _eval_ast_node(node.left, bindings)
        rv = _eval_ast_node(node.right, bindings)
        if isinstance(node.op, ast.Add):
            return lv + rv
        if isinstance(node.op, ast.Sub):
            return lv - rv
        if isinstance(node.op, ast.Mult):
            return lv * rv
        if isinstance(node.op, ast.FloorDiv):
            return lv // rv
    raise ValueError(f"Unsupported symbolic dimension expression: {ast.dump(node)}")


def eval_sym_dim(dim: Union[int, str], bindings: Mapping[str, int]) -> int:
    """Safely evaluate a concrete or symbolic dimension expression against `bindings`."""
    if isinstance(dim, int) and not isinstance(dim, bool):
        return int(dim)
    s = str(dim).strip()
    if s in bindings:
        return int(bindings[s])
    try:
        return int(s)
    except ValueError:
        pass
    tree = ast.parse(s, mode="eval")
    return int(_eval_ast_node(tree, bindings))


def resolve_max_shape(
    shape: Sequence[int],
    sym_shape: Optional[Sequence[Union[int, str]]],
    max_dims: Optional[Mapping[str, int]],
) -> List[int]:
    """Return concrete maximum shape sized for `max_dims`."""
    if sym_shape and max_dims:
        return [max(0, eval_sym_dim(d, max_dims)) for d in sym_shape]
    return [int(d) for d in shape]


def tensor_nbytes(dtype: str, shape: Sequence[int]) -> int:
    key = str(dtype).lower()
    if key not in DTYPE_NBYTES:
        raise ValueError(f"Unsupported IR dtype: {dtype!r}")
    numel = math.prod(int(d) for d in shape) if shape else 1
    if numel < 0:
        raise ValueError(f"Negative dimension in tensor shape: {tuple(shape)}")
    return int(numel) * DTYPE_NBYTES[key]


def plan_static_arena(
    tensors: Sequence[Dict[str, Any]],
    ops: Sequence[Mapping[str, Any]],
    inputs: Sequence[int],
    outputs: Sequence[int],
    *,
    align: int = 64,
    max_dims: Optional[Mapping[str, int]] = None,
) -> Dict[str, Any]:
    """Compute exact liveness intervals and 64-byte aligned greedy best-fit arena offsets.

    Mutates each tensor dict in `tensors` in place to set `bytes` and `arena_offset`
    (and updates `shape` from `sym_shape` + `max_dims` when provided), returning:
      - `arena_bytes`: total static arena size (64-byte aligned)
      - `naive_bytes`: sum of all tensor byte sizes without reuse
      - `num_slots`: number of distinct arena offsets assigned
      - `offsets`: `{tensor_id: arena_offset}`
      - `liveness`: `{tensor_id: (birth, death)}`
    """
    nt = len(tensors)
    num_ops = len(ops)
    id_to_idx: Dict[int, int] = {}
    naive_bytes = 0

    for idx, t in enumerate(tensors):
        tid = int(t["id"])
        id_to_idx[tid] = idx
        sym = t.get("sym_shape")
        if sym and max_dims:
            t["shape"] = resolve_max_shape(t.get("shape", ()), sym, max_dims)
        computed = tensor_nbytes(str(t.get("dtype", "f32")), t.get("shape", ()))
        nbytes = int(t.get("bytes", 0) or 0)
        if nbytes < computed or (sym and max_dims):
            nbytes = computed
        t["bytes"] = nbytes
        naive_bytes += nbytes

    if nt == 0:
        return {
            "arena_bytes": 0,
            "naive_bytes": 0,
            "num_slots": 0,
            "offsets": {},
            "liveness": {},
        }

    inf_op = num_ops + 10**9
    birth = [inf_op] * nt
    death = [-inf_op] * nt

    # Graph inputs stay pinned across the full run so repeated runs never overwrite them.
    for tid in inputs:
        idx = id_to_idx.get(int(tid))
        if idx is not None:
            birth[idx] = -1
            death[idx] = num_ops

    for k, op in enumerate(ops):
        for tid in op.get("outputs", ()):
            idx = id_to_idx.get(int(tid))
            if idx is not None:
                if k < birth[idx]:
                    birth[idx] = k
                if k > death[idx]:
                    death[idx] = k
        for tid in op.get("inputs", ()):
            idx = id_to_idx.get(int(tid))
            if idx is not None:
                if birth[idx] == inf_op:
                    birth[idx] = -1
                if k > death[idx]:
                    death[idx] = k

    # Graph outputs remain pinned until after the final op completes.
    for tid in outputs:
        idx = id_to_idx.get(int(tid))
        if idx is not None:
            if birth[idx] == inf_op:
                birth[idx] = 0
            death[idx] = num_ops

    for idx in range(nt):
        if birth[idx] == inf_op:
            birth[idx] = 0
            death[idx] = 0

    # Greedy best-fit interval coloring ordered by (aligned_bytes DESC, birth ASC, id ASC).
    order = sorted(
        range(nt),
        key=lambda i: (-align_up(int(tensors[i]["bytes"]), align), birth[i], int(tensors[i]["id"])),
    )

    # Equal-size chains are already ordered by birth. For other graphs keep
    # an interval tree in birth order. A subtree whose last death precedes
    # this birth cannot conflict, even when size ordering revisits old ops.
    chronological = all(birth[a] <= birth[b] for a, b in zip(order, order[1:]))
    if chronological:
        active: Dict[int, Tuple[int, int]] = {}
        expires: List[Tuple[int, int]] = []
    else:
        base = 1 << (nt - 1).bit_length()
        first = [inf_op] * (2 * base)
        last = [-inf_op] * (2 * base)
        rank = [0] * nt
        spans = [(0, 0)] * nt
        for leaf, i in enumerate(sorted(range(nt), key=birth.__getitem__), base):
            first[leaf] = birth[i]
            rank[i] = leaf
        for node in range(base - 1, 0, -1):
            first[node] = first[2 * node]
    peak_bytes = 0
    unique_offsets: set[int] = set()
    offsets: Dict[int, int] = {}

    for idx in order:
        sz = align_up(int(tensors[idx]["bytes"]), align)
        tid = int(tensors[idx]["id"])
        if sz == 0:
            tensors[idx]["arena_offset"] = 0
            offsets[tid] = 0
            continue

        b_i = birth[idx]
        d_i = death[idx]
        if chronological:
            while expires and expires[0][0] < b_i:
                del active[heapq.heappop(expires)[1]]
            conflicts = sorted(active.values())
        else:
            conflicts = []
            pending = [1]
            while pending:
                node = pending.pop()
                if first[node] > d_i or last[node] < b_i:
                    continue
                if node >= base:
                    conflicts.append(spans[node - base])
                else:
                    pending.append(2 * node)
                    pending.append(2 * node + 1)
            conflicts.sort()

        best_offset: int | None = None
        best_gap: int | None = None
        cursor = 0
        for iv_start, iv_end in conflicts:
            if iv_start > cursor:
                gap = iv_start - cursor
                if gap >= sz and (best_gap is None or gap < best_gap):
                    best_gap = gap
                    best_offset = cursor
            if iv_end > cursor:
                cursor = iv_end

        chosen = align_up(best_offset if best_offset is not None else cursor, align)
        end_off = chosen + sz
        tensors[idx]["arena_offset"] = chosen
        offsets[tid] = chosen
        if chronological:
            active[idx] = (chosen, end_off)
            heapq.heappush(expires, (d_i, idx))
        else:
            node = rank[idx]
            spans[node - base] = (chosen, end_off)
            while node and last[node] < d_i:
                last[node] = d_i
                node //= 2
        unique_offsets.add(chosen)
        if end_off > peak_bytes:
            peak_bytes = end_off

    arena_bytes = align_up(peak_bytes, align)
    liveness = {int(tensors[i]["id"]): (birth[i], death[i]) for i in range(nt)}
    return {
        "arena_bytes": arena_bytes,
        "naive_bytes": naive_bytes,
        "num_slots": len(unique_offsets),
        "offsets": offsets,
        "liveness": liveness,
    }


__all__ = [
    "DTYPE_NBYTES",
    "align_up",
    "eval_sym_dim",
    "resolve_max_shape",
    "tensor_nbytes",
    "plan_static_arena",
]
