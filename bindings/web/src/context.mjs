import { evalSymDim } from "./graph_common.mjs";

// Context capacity and the working sequence are independent. Rewrite only
// exported sequence symbols and private cache outputs. Leave the caller's
// graph untouched, including the source shared across bundle functions.
export function configureContext(graph, io, options) {
  const { kvCache, ropeScaling, prefillChunkSize, maxContextLength } = options;
  const positive = n => Number.isSafeInteger(n) && n >= 1 && n <= 0x7fffffff;
  for (const n of [prefillChunkSize, maxContextLength, kvCache?.pageTokens]) {
    if (n !== undefined && !positive(n)) throw new RangeError("Invalid context, chunk or page length");
  }
  const dtype = kvCache?.dtype ?? "auto";
  const quant = dtype === "int8" ? 3 : dtype === "int4" ? 7 : 0;
  if ((kvCache != null && typeof kvCache !== "object") || (dtype !== "auto" && !quant) ||
      (kvCache?.paged === false && (quant || kvCache.pageTokens))) throw new TypeError("Invalid kvCache options");
  const slots = graph.ops.filter(o => o.op === "kv_cache_update");
  const mode = slots.length && kvCache?.paged !== false && (quant || kvCache?.paged || kvCache?.pageTokens)
    ? quant || 8 : -1;
  const resolve = ref => typeof ref === "number" ? io.byId.get(ref) : typeof ref === "string"
    ? io.byName.get(ref) : io.byId.get(ref.id) ?? io.byName.get(ref.name);
  const cache = new Map();
  let original = Infinity;
  for (const op of slots) {
    const t = resolve(op.outputs[0]);
    let axis = op.attrs?.axis ?? op.axis ?? 2;
    if (axis < 0) axis += t.shape.length;
    if (!Number.isInteger(axis) || axis < 0 || axis >= t.shape.length) throw new Error("Invalid KV axis");
    original = Math.min(original, op.attrs?.max_len ?? op.max_len ?? t.shape[axis]);
    cache.set(t.name, axis);
  }

  const max_dims = { ...graph.max_dims };
  let sequence;
  if (slots.length && prefillChunkSize) {
    const candidates = io.inputs.filter(t => (t.dtype === "I64" || t.dtype === "I32") &&
      t.shape.at(-1) > prefillChunkSize && typeof t.symShape?.at(-1) === "string" &&
      t.shape.slice(0, -1).every(n => n === 1));
    if (candidates.length === 1) {
      const name = candidates[0].symShape.at(-1);
      if (/^[A-Za-z_]\w*$/.test(name)) {
        max_dims[name] = prefillChunkSize;
        sequence = name;
      }
    }
  }
  const resize = sequence || (cache.size && maxContextLength);
  let scaling;
  if (ropeScaling) {
    scaling = { ...ropeScaling };
    if ((scaling.rope_type ?? scaling.type) === "yarn" && Number.isFinite(original))
      scaling.original_max_position_embeddings ??= original;
  }
  if (!resize && !scaling) return { graph, mode };
  const ops = graph.ops.map(op => {
    if (op.op === "rope" && scaling) return { ...op, attrs: { ...op.attrs, rope_scaling: scaling } };
    if (op.op === "kv_cache_update" && maxContextLength)
      return { ...op, attrs: { ...op.attrs, max_len: maxContextLength } };
    return op;
  });
  if (!resize) return { graph: { ...graph, ops }, mode };

  function resizeTensor(t, name) {
    if (!t || typeof t !== "object") return t;
    const meta = resolve(t) ?? io.byName.get(name);
    const { bytes, arena_offset, ...out } = t;
    if (!meta || !(t.shape || t.max_shape || t.sym_shape)) return out;
    const axis = cache.get(meta.name);
    // The original numeric bounds are authoritative for unrelated axes.
    // Cache capacity may have shared the old sequence symbol with queries.
    const shape = meta.shape.map((n, i) => {
      if (i === axis) return maxContextLength ?? n;
      const dim = meta.symShape?.[i];
      return sequence && typeof dim === "string" && dim.match(/\w+/g)?.includes(sequence)
        ? evalSymDim(dim, max_dims) : n;
    });
    if (meta.symShape) {
      out.sym_shape = meta.symShape.slice();
      if (axis != null) out.sym_shape[axis] = shape[axis];
    }
    if (t.max_shape) out.max_shape = shape;
    if (t.shape || !t.max_shape) out.shape = shape;
    return out;
  }
  const tensors = Array.isArray(graph.tensors) ? graph.tensors.map(t => resizeTensor(t)) :
    Object.fromEntries(Object.entries(graph.tensors ?? {}).map(([name, t]) => [name, resizeTensor(t, name)]));
  return {
    graph: { ...graph, ops, tensors, max_dims, arena_bytes: 0, naive_bytes: 0, num_slots: 0,
      inputs: graph.inputs.map(t => resizeTensor(t)), outputs: graph.outputs.map(t => resizeTensor(t)) },
    mode,
  };
}
