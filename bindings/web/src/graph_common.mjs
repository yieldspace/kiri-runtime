// Data layout, arena planning and sampling shared by browser graph backends.
import { KIRI_DT } from "./wasm_runtime.mjs";

const WASM_ALIGN = 64;
const SAFETENSORS_DTYPE_TO_KIRI = Object.freeze({
  F32: KIRI_DT.F32,
  F16: KIRI_DT.F16,
  BF16: KIRI_DT.BF16,
  I8: KIRI_DT.I8,
  U8: 4,
  I32: 5,
  I64: 6,
  U16: 9,
});

const SAFETENSORS_DTYPE_BYTES = Object.freeze({
  F32: 4,
  F16: 2,
  BF16: 2,
  I8: 1,
  U8: 1,
  I32: 4,
  I64: 8,
  U16: 2,
});

function alignUp(n, align) {
  return Math.ceil(n / align) * align;
}

function align4(n) {
  return Math.max(4, alignUp(n, 4));
}

function ceilDiv(a, b) {
  return Math.floor((a + b - 1) / b);
}

function numelOf(shape) {
  if (!shape || shape.length === 0) return 1;
  let n = 1;
  for (let i = 0; i < shape.length; i++) n *= shape[i];
  return n;
}

function shapesEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function toArrayBufferSlice(input) {
  if (input instanceof ArrayBuffer) {
    return { buffer: input, byteOffset: 0, byteLength: input.byteLength };
  }
  if (ArrayBuffer.isView(input)) {
    return { buffer: input.buffer, byteOffset: input.byteOffset, byteLength: input.byteLength };
  }
  throw new TypeError("Expected ArrayBuffer or ArrayBufferView for safetensors buffer");
}

// ============================================================================
// IEEE-754 Float16 & BFloat16 Conversion (Zero-Allocation)
// ============================================================================

const _f32ConvBuf = new ArrayBuffer(4);
const _f32ConvF32 = new Float32Array(_f32ConvBuf);
const _f32ConvU32 = new Uint32Array(_f32ConvBuf);

export function f16BitsToF32(h) {
  const magnitude = h & 0x7fff;
  if (magnitude < 0x400) return (h & 0x8000 ? -magnitude : magnitude) * 2 ** -24;
  if (magnitude >= 0x7c00) return magnitude > 0x7c00 ? NaN : h & 0x8000 ? -Infinity : Infinity;
  // Normal values only need a wider exponent bias and shifted mantissa.
  _f32ConvU32[0] = ((h & 0x8000) << 16) | ((magnitude << 13) + 0x38000000);
  return _f32ConvF32[0];
}

/**
 * Exact IEEE-754 round-to-nearest-even float32 -> float16 bit pattern (`uint16`).
 */
export function f32ToF16Bits(val) {
  _f32ConvF32[0] = val;
  const x = _f32ConvU32[0];
  const sign = (x >>> 16) & 0x8000;
  const absX = x & 0x7fffffff;

  // NaN or Inf
  if (absX >= 0x7f800000) {
    if (absX > 0x7f800000) {
      // Quiet NaN
      return sign | 0x7e00 | ((absX >>> 13) & 0x03ff);
    }
    return sign | 0x7c00;
  }

  // Overflow to Inf (> 65504)
  if (absX > 0x477fefff) {
    return sign | 0x7c00;
  }

  // Subnormal or underflow to zero
  if (absX < 0x38800000) {
    const exp = absX >>> 23;
    const shift = 13 + 113 - exp;
    if (shift > 24) return sign;
    const mant = (absX & 0x007fffff) | 0x00800000;
    const half = 1 << (shift - 1);
    const rem = mant & ((1 << shift) - 1);
    let rounded = mant >>> shift;
    if (rem > half || (rem === half && (rounded & 1) !== 0)) {
      rounded += 1;
    }
    return sign | rounded;
  }

  // Normal f16 with round-to-nearest-even
  const exp = ((absX >>> 23) - 112) << 10;
  const mant = absX & 0x007fffff;
  const lsb = (mant >>> 13) & 1;
  const rounded = mant + 0x0fff + lsb;
  return (sign | (exp + (rounded >>> 13))) & 0xffff;
}

export function f32ToBF16Bits(value) {
  _f32ConvF32[0] = value;
  const bits = _f32ConvU32[0];
  if (Number.isNaN(value)) return (bits >>> 16) | 0x40;
  return (bits + 0x7fff + ((bits >>> 16) & 1)) >>> 16;
}

export function bf16BitsToF32(h) {
  _f32ConvU32[0] = (h & 0xffff) << 16;
  return _f32ConvF32[0];
}

function decodeToFloat32(entry) {
  const count = numelOf(entry.shape);
  if (entry.dtype === "F32") {
    if ((entry.byteOffset & 3) === 0) {
      return new Float32Array(entry.buffer, entry.byteOffset, count);
    }
    const out = new Float32Array(count);
    for (let i = 0; i < count; i++) {
      out[i] = entry.dataView.getFloat32(i * 4, true);
    }
    return out;
  }
  const out = new Float32Array(count);
  if (entry.dtype === "F16") {
    for (let i = 0; i < count; i++) {
      out[i] = f16BitsToF32(entry.dataView.getUint16(i * 2, true));
    }
    return out;
  }
  if (entry.dtype === "BF16") {
    for (let i = 0; i < count; i++) {
      out[i] = bf16BitsToF32(entry.dataView.getUint16(i * 2, true));
    }
    return out;
  }
  if (entry.dtype === "I8") {
    for (let i = 0; i < count; i++) {
      out[i] = entry.dataView.getInt8(i);
    }
    return out;
  }
  if (entry.dtype === "U8") {
    for (let i = 0; i < count; i++) {
      out[i] = entry.dataView.getUint8(i);
    }
    return out;
  }
  throw new Error(`Cannot decode safetensors dtype '${entry.dtype}' to Float32`);
}

// ============================================================================
// Safe Symbolic Dimension Evaluator (Supports ints, symbol names, +-*/ // ())
// ============================================================================

function evalSymDim(dim, bindings) {
  if (typeof dim === "number") return dim;
  const s = String(dim).trim();
  if (/^-?\d+$/.test(s)) return Number(s);
  if (bindings && Object.prototype.hasOwnProperty.call(bindings, s)) {
    return Number(bindings[s]);
  }
  // Tokenize simple integer arithmetic expression
  const tokens = [];
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (ch === " " || ch === "\t") {
      i++;
      continue;
    }
    if (ch === "/" && s[i + 1] === "/") {
      tokens.push({ t: "op", v: "//" });
      i += 2;
      continue;
    }
    if ("+-*/()".includes(ch)) {
      tokens.push({ t: ch === "(" || ch === ")" ? ch : "op", v: ch });
      i++;
      continue;
    }
    if (/[0-9]/.test(ch)) {
      let j = i;
      while (j < s.length && /[0-9]/.test(s[j])) j++;
      tokens.push({ t: "num", v: Number(s.slice(i, j)) });
      i = j;
      continue;
    }
    if (/[A-Za-z_]/.test(ch)) {
      let j = i;
      while (j < s.length && /[A-Za-z0-9_]/.test(s[j])) j++;
      const sym = s.slice(i, j);
      if (!bindings || !Object.prototype.hasOwnProperty.call(bindings, sym)) {
        throw new Error(`Unbound symbolic dimension '${sym}' in '${s}'`);
      }
      tokens.push({ t: "num", v: Number(bindings[sym]) });
      i = j;
      continue;
    }
    throw new Error(`Invalid character '${ch}' in symbolic dimension '${s}'`);
  }

  let pos = 0;
  const parseExpr = () => {
    let left = parseTerm();
    while (pos < tokens.length && tokens[pos].t === "op" && (tokens[pos].v === "+" || tokens[pos].v === "-")) {
      const op = tokens[pos++].v;
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  };
  const parseTerm = () => {
    let left = parseFactor();
    while (
      pos < tokens.length &&
      tokens[pos].t === "op" &&
      (tokens[pos].v === "*" || tokens[pos].v === "/" || tokens[pos].v === "//")
    ) {
      const op = tokens[pos++].v;
      const right = parseFactor();
      if (op === "*") left = left * right;
      else left = Math.floor(left / right);
    }
    return left;
  };
  const parseFactor = () => {
    if (pos < tokens.length && tokens[pos].t === "op" && tokens[pos].v === "-") {
      pos++;
      return -parseFactor();
    }
    if (pos < tokens.length && tokens[pos].t === "(") {
      pos++;
      const v = parseExpr();
      if (pos >= tokens.length || tokens[pos].t !== ")") {
        throw new Error(`Unmatched '(' in symbolic dimension '${s}'`);
      }
      pos++;
      return v;
    }
    if (pos < tokens.length && tokens[pos].t === "num") {
      return tokens[pos++].v;
    }
    throw new Error(`Unexpected token in symbolic dimension '${s}'`);
  };

  return Math.trunc(parseExpr());
}

function evalSymShape(symShape, bindings) {
  return symShape.map((d) => evalSymDim(d, bindings));
}

function tensorLayout(name, info, dataLimit) {
  if (!info || !Array.isArray(info.data_offsets) || info.data_offsets.length !== 2) {
    throw new Error(`Invalid safetensors entry for '${name}'`);
  }
  const [start, end] = info.data_offsets;
  if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || end > dataLimit) {
    throw new Error(`Safetensors offsets out of bounds for '${name}': [${start}, ${end}]`);
  }
  const len = end - start;
  const dtype = String(info.dtype).toUpperCase();
  const kiriDtype = SAFETENSORS_DTYPE_TO_KIRI[dtype];
  const shape = info.shape;
  if (kiriDtype == null || !Array.isArray(shape) ||
      shape.some(d => !Number.isSafeInteger(d) || d < 0 || d > 0x7fffffff) ||
      numelOf(shape) * SAFETENSORS_DTYPE_BYTES[dtype] !== len) {
    throw new Error(`Invalid safetensors dtype, shape or length for '${name}'`);
  }
  return { start, len, dtype, kiriDtype, shape };
}

/**
 * Zero-copy Safetensors binary parser.
 * Produces `Uint8Array` and `DataView` views directly over `safetensorsBuffer` with zero weight copies.
 *
 * @param {ArrayBuffer | ArrayBufferView} safetensorsBuffer
 * @returns {{ metadata: Record<string, string>, tensors: Map<string, object>, totalBytes: number }}
 */
export function parseSafetensors(safetensorsBuffer) {
  const { buffer, byteOffset, byteLength } = toArrayBufferSlice(safetensorsBuffer);
  if (byteLength < 8) {
    throw new Error(`Invalid safetensors buffer: too small (${byteLength} bytes)`);
  }
  const rootView = new DataView(buffer, byteOffset, byteLength);
  const headerLenBig = rootView.getBigUint64(0, true);
  if (headerLenBig > BigInt(byteLength - 8)) {
    throw new Error(`Invalid safetensors header length ${headerLenBig} for buffer of ${byteLength} bytes`);
  }
  const headerLen = Number(headerLenBig);
  const headerBytes = new Uint8Array(buffer, byteOffset + 8, headerLen);
  const headerJson = new TextDecoder("utf-8").decode(headerBytes);
  const header = JSON.parse(headerJson);

  const dataBase = byteOffset + 8 + headerLen;
  const dataLimit = byteLength - 8 - headerLen;
  const tensors = new Map();
  let metadata = {};

  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") {
      metadata = info || {};
      continue;
    }
    const { start, len, dtype, kiriDtype, shape } = tensorLayout(name, info, dataLimit);
    const absStart = dataBase + start;
    const bytes = new Uint8Array(buffer, absStart, len);
    const dataView = new DataView(buffer, absStart, len);

    const entry = {
      name,
      dtype,
      kiriDtype,
      shape,
      buffer,
      byteOffset: absStart,
      byteLength: len,
      bytes,
      dataView,
      _f32Cache: null,
      asFloat32() {
        if (!this._f32Cache) {
          this._f32Cache = decodeToFloat32(this);
        }
        return this._f32Cache;
      },
    };
    tensors.set(name, entry);
  }

  return { metadata, tensors, totalBytes: byteLength };
}

/**
 * Exact Static Arena Memory Planner (liveness + best-fit coalescing 1D byte allocator).
 *
 * Guarantees:
 *  - Every live tensor occupies a strictly non-overlapping `[offset, offset + alignedBytes)` range
 *    sized for its maximum static/symbolic shape.
 *  - Graph inputs stay pinned through the run so callers can reuse them.
 *  - Graph outputs stay pinned from their producer op until after the final op (`numOps`).
 *  - Strict `< step` freeing ensures an op's input and output never alias in the same op.
 */
export function planStaticArena(graph, alignBytes = WASM_ALIGN) {
  return planArena(graph, alignBytes);
}

function countWeightUses(graphs) {
  const uses = new Map();
  for (const graph of graphs) {
    for (const op of graph.ops || graph.nodes || []) {
      for (const name of Object.values(op.weights || op.params || {})) {
        uses.set(name, (uses.get(name) ?? 0) + 1);
      }
    }
  }
  return uses;
}

function planArena(graph, alignBytes, views, retained, groups, candidates) {
  const { inputs, outputs, ops, tensorMeta } = graph;
  const numOps = ops.length;
  const inputSet = new Set(inputs.map((i) => i.name));
  const outputSet = new Set(outputs);

  const tensors = new Map();
  for (const [name, meta] of tensorMeta.entries()) {
    const numel = numelOf(meta.shape);
    const elemBytes = SAFETENSORS_DTYPE_BYTES[meta.dtype];
    if (!elemBytes || !Number.isSafeInteger(numel) || numel > 0x7fffffff ||
        meta.shape.length > 8 || meta.shape.some(d => !Number.isSafeInteger(d) || d <= 0)) {
      throw new Error(`Invalid dtype or shape of '${name}'`);
    }
    const bytes = numel * elemBytes;
    tensors.set(name, {
      name,
      shape: meta.shape.slice(),
      symShape: meta.symShape ? meta.symShape.slice() : null,
      dtype: meta.dtype,
      elemBytes,
      numel,
      bytes,
      alignedBytes: Math.max(alignBytes, alignUp(bytes, alignBytes)),
      firstUse: inputSet.has(name) || retained?.has(name) ? -1 : numOps,
      lastUse: inputSet.has(name) || outputSet.has(name) || retained?.has(name) ? numOps : -1,
    });
  }

  const stages = views && graph.gpuStages;
  if (stages) for (const stage of stages) {
    for (const name of stage.names) {
      const t = tensors.get(name);
      if (t.firstUse >= 0) t.lastUse = stage.end === numOps ? numOps : stage.end - 1;
    }
  }
  for (let i = 0; i < numOps; i++) {
    const op = ops[i];
    for (const outName of op.outputs) {
      const t = tensors.get(outName);
      if (t.firstUse === numOps) t.firstUse = i;
      if (t.lastUse < i) t.lastUse = i;
    }
    if (views && op.gpuOutputJoin) {
      // A leading-axis output concat is assembled in its destination.
      // Keep its logical extent for dynamic shape checks, with no slot.
      tensors.get(op.outputs[0]).alignedBytes = 0;
      continue;
    }
    for (const inName of op.inputs) {
      const t = tensors.get(inName);
      if (t.lastUse < i) t.lastUse = i;
    }
    if (views && op.gpuSegments) {
      for (const { suffix } of op.gpuSegments) {
        const t = tensors.get(suffix.src);
        t.lastUse = Math.max(t.lastUse, i);
      }
    }
    if (views && op.gpuGate) {
      for (const x of op.gpuGate.args) {
        const t = tensors.get(x);
        if (t) t.lastUse = Math.max(t.lastUse, i);
      }
    }
    if (views && op.gpuCacheOnly) {
      const virtual = tensors.get(op.outputs[0]);
      virtual.storageBytes = virtual.alignedBytes = 0;
      if (op.gpuRopePair) {
        const q = tensors.get(op.gpuRopePair.q.inputs[0]);
        q.lastUse = Math.max(q.lastUse, i);
      }
    }
    if (views && op.gpuInlineKV) {
      const { q, k, v } = op.gpuInlineKV;
      for (const source of [q, k, v]) {
        const x = tensors.get(source.inputs[0]);
        x.lastUse = Math.max(x.lastUse, i);
      }
    }
    if (op.gpuPrefixRows && retained?.has(op.outputs[0])) {
      const t = tensors.get(op.outputs[0]);
      t.storageBytes = op.gpuPrefixRows * t.shape.at(-1) * t.elemBytes;
      t.alignedBytes = alignUp(t.storageBytes, alignBytes);
    }
    const window = op.gpuJoin?.crop ?? op.gpuCrop;
    if (views && window) {
      // The full result is a logical shape only. Its sole reader is
      // fused, so reserve just the cropped destination.
      const root = tensors.get(op.outputs[0]);
      const crop = tensors.get(window.outputs[0]);
      root.storageBytes = crop.bytes;
      root.alignedBytes = crop.alignedBytes;
    }
    if (op.gpuScores || op.gpuSoftmaxProduct) {
      const { base, mask, relative } = op.gpuScores ?? {};
      const end = op.gpuSoftmaxProduct?.index ?? i;
      for (const name of [op.inputs[0], base, mask, relative]) {
        const t = tensors.get(name);
        if (t && t.lastUse < end) t.lastUse = end;
      }
    }
    if ((op.op === "rms_norm" || op.op === "layer_norm") && op.gpuResidual) {
      for (const name of op.gpuResidual.inputs) {
        const t = tensors.get(name);
        if (t.lastUse < i) t.lastUse = i;
      }
    }
  }
  for (const { leader, pre } of candidates ?? []) {
    const x = tensors.get(pre.input);
    x.lastUse = Math.max(x.lastUse, leader.index);
  }
  if (views) {
    // Propagate pinning and last uses through chains of views to the one
    // allocation that owns their bytes. Only that allocation may retire.
    for (let i = numOps - 1; i >= 0; i--) {
      const name = ops[i].outputs[0];
      if (!views.has(name)) continue;
      const source = tensors.get(views.get(name));
      source.lastUse = Math.max(source.lastUse, tensors.get(name).lastUse);
    }
  }

  if (views) {
    // Each short decode workgroup privately consumes one raw query head.
    // Longer queries are first rotated into their separate output. Both
    // paths can overwrite the expired projection after reading it.
    const root = name => {
      let src = tensors.get(name);
      while (src.alias || views.has(src.name)) src = tensors.get(src.alias ?? views.get(src.name));
      return src;
    };
    for (let i = 0; i < numOps; i++) {
      const pair = ops[i].gpuInlineKV;
      if (!pair) continue;
      const dst = tensors.get(ops[i].outputs[0]);
      const raw = root(pair.q.inputs[0]);
      if (raw.lastUse !== i || raw.bytes !== dst.bytes || views.has(dst.name) ||
          raw === root(pair.k.inputs[0]) || raw === root(pair.v.inputs[0]) ||
          raw === root(ops[i].inputs[0])) continue;
      dst.alias = raw.name;
      raw.lastUse = dst.lastUse;
    }
  }

  /** @type {Array<{start: number, end: number}>} */
  const freeBlocks = [];
  const allocations = new Map();
  const retiring = new Map();
  const rotations = new Map();
  const slotOffsets = new Map();
  let nextSlotId = 0;
  let arenaBytes = 0;
  let naiveBytes = 0;

  function releaseBlock(start, end) {
    // Keep a sorted list of disjoint intervals. Only the two neighbours
    // of a retiring range can touch it.
    let lo = 0, hi = freeBlocks.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (freeBlocks[mid].start < start) lo = mid + 1;
      else hi = mid;
    }
    const left = freeBlocks[lo - 1], right = freeBlocks[lo];
    if (left?.end === start) {
      left.end = end;
      if (right?.start === end) {
        left.end = right.end;
        freeBlocks.splice(lo, 1);
      }
    } else if (right?.start === end) {
      right.start = start;
    } else {
      freeBlocks.splice(lo, 0, { start, end });
    }
  }

  function allocateTensor(t) {
    if (allocations.has(t.name)) return;
    const group = groups?.get(t.name);
    const bytes = group?.byteLength ?? t.alignedBytes;
    naiveBytes += t.storageBytes !== undefined ? alignUp(t.bytes, alignBytes) : bytes;
    if (!bytes) {
      recordAllocation(t, 0);
      return;
    }
    if (t.alias || views?.has(t.name)) {
      const source = allocations.get(t.alias ?? views.get(t.name));
      allocations.set(t.name, {
        ...source, name: t.name, shape: t.shape, symShape: t.symShape,
        size: t.bytes, alignedSize: t.alignedBytes, numel: t.numel,
        firstUse: t.firstUse, lastUse: t.lastUse,
      });
      return;
    }

    let bestIdx = -1;
    let bestSpan = Infinity;
    for (let i = 0; i < freeBlocks.length; i++) {
      const span = freeBlocks[i].end - freeBlocks[i].start;
      if (span >= bytes && span < bestSpan) {
        bestSpan = span;
        bestIdx = i;
        if (span === bytes) break;
      }
    }

    let offset;
    if (bestIdx >= 0) {
      const blk = freeBlocks[bestIdx];
      offset = blk.start;
      blk.start += bytes;
      if (blk.start >= blk.end) {
        freeBlocks.splice(bestIdx, 1);
      }
    } else {
      // Extend a free suffix when a larger tensor first appears.
      offset = views && freeBlocks.at(-1)?.end === arenaBytes ? freeBlocks.pop().start : arenaBytes;
      arenaBytes = offset + bytes;
    }
    if (group?.swiGLU) {
      recordAllocation(t, offset);
      const other = group.outputs[1];
      allocations.set(other, { ...allocations.get(t.name), name: other, firstUse: t.firstUse });
    } else if (group) {
      // Write every arm at the first projection. Their aligned disjoint
      // subranges retire independently after their respective last uses.
      for (const name of group.outputs) {
        const arm = tensors.get(name);
        arm.firstUse = t.firstUse;
        recordAllocation(arm, offset);
        offset += arm.alignedBytes;
      }
    } else {
      recordAllocation(t, offset);
    }
  }

  function recordAllocation(t, offset) {
    let slotId = slotOffsets.get(offset);
    if (slotId === undefined) {
      slotId = nextSlotId++;
      slotOffsets.set(offset, slotId);
    }

    allocations.set(t.name, {
      name: t.name,
      offset,
      size: t.storageBytes ?? t.bytes,
      alignedSize: t.alignedBytes,
      numel: t.numel,
      shape: t.shape,
      symShape: t.symShape,
      dtype: t.dtype,
      elemBytes: t.elemBytes,
      slotId,
      firstUse: t.firstUse,
      lastUse: t.lastUse,
    });
    if (t.alignedBytes && t.lastUse < numOps) {
      if (!retiring.has(t.lastUse)) retiring.set(t.lastUse, []);
      retiring.get(t.lastUse).push({ offset, end: offset + t.alignedBytes });
    }
  }

  for (const inp of inputs) {
    allocateTensor(tensors.get(inp.name));
  }
  if (retained) for (const name of retained) allocateTensor(tensors.get(name));

  for (let step = 0; step < numOps; step++) {
    const expired = retiring.get(step - 1);
    if (expired) for (const dead of expired) releaseBlock(dead.offset, dead.end);
    const op = ops[step];
    for (const outName of op.outputs) allocateTensor(tensors.get(outName));
    // A projection's rotated input lives only between two consecutive
    // dispatches. Find storage disjoint from its live inputs and outputs,
    // including any space that the arena only needs later in the graph.
    if (views && (op.op === "e8_linear" || op.op === "trellis_linear") && (op.weights.fwht_signs || op.weights.signs) && !op.attrs.pre_rotated) {
      const size = tensors.get(op.inputs[0]).numel * 4;
      const gap = freeBlocks.find(b => b.end - b.start >= size || b.end === arenaBytes);
      rotations.set(op, { offset: gap?.start ?? arenaBytes, size });
    }
  }

  return {
    arenaBytes,
    ...(views && { rotations }),
    naiveBytes,
    ...(stages && { stages }),
    numTensors: allocations.size,
    numSlots: slotOffsets.size,
    numOps,
    alignBytes,
    allocations,
  };
}

// ============================================================================
// Sampling and session helpers
// ============================================================================

function sampleOrder(scores, cutoff, topK, scratch) {
  const n = scores.length;
  const limit = Number.isInteger(topK) && topK > 0 ? Math.min(topK, n) : n;
  const rank = (a, b) => scores[b] - scores[a] || a - b;
  // A small top-k only needs to retain k candidates. Keep the worst one
  // at the root of the heap and prefer earlier IDs on ties.
  if (limit > 0 && limit * 16 <= n && limit < 4096) {
    const ids = scratch.best ??= [];
    ids.length = 0;
    function siftDown(i, id) {
      while (2 * i + 1 < ids.length) {
        let child = 2 * i + 1;
        if (child + 1 < ids.length && rank(ids[child + 1], ids[child]) > 0) child++;
        if (rank(ids[child], id) <= 0) break;
        ids[i] = ids[child];
        i = child;
      }
      ids[i] = id;
    }
    for (let i = 0; i < n; i++) {
      if (!(scores[i] >= cutoff)) continue;
      if (ids.length < limit) {
        ids.push(i);
        if (ids.length === limit) {
          for (let j = Math.floor(limit / 2) - 1; j >= 0; j--) siftDown(j, ids[j]);
        }
      } else if (scores[i] > scores[ids[0]]) {
        siftDown(0, i);
      }
    }
    return ids.sort(rank);
  }
  if (!scratch.ids || scratch.ids.length < n) {
    scratch.ids = new Uint32Array(n);
    scratch.tmp = new Uint32Array(n);
    scratch.keys = new Uint32Array(n);
    scratch.hist = new Uint32Array(2048);
  }
  let { ids, tmp, keys, hist } = scratch;
  const bits = new Int32Array(scores.buffer, scores.byteOffset, n);
  let count = 0;
  for (let i = 0; i < n; i++) {
    const score = scores[i];
    if (!(score >= cutoff)) continue;
    const word = score === 0 ? 0 : bits[i];
    keys[i] = word ^ (word >> 31 | 0x80000000);
    ids[count++] = i;
  }
  // Stable descending radix order on float32 keys, preserving the original
  // vocabulary order for ties including -0 and +0.
  if (count < 1024) {
    ids.subarray(0, count).sort(rank);
    return ids.subarray(0, Math.min(count, limit));
  }
  for (let shift = 0; shift < 32; shift += 11) {
    hist.fill(0);
    for (let i = 0; i < count; i++) hist[(keys[ids[i]] >>> shift) & 2047]++;
    let offset = 0;
    for (let i = 2047; i >= 0; i--) {
      const size = hist[i];
      hist[i] = offset;
      offset += size;
    }
    for (let i = 0; i < count; i++) {
      const id = ids[i];
      tmp[hist[(keys[id] >>> shift) & 2047]++] = id;
    }
    [ids, tmp] = [tmp, ids];
  }
  return ids.subarray(0, Math.min(count, limit));
}

// Scratch is scoped to one generation. Keep Float64 probability sums and
// stable token order identical to a full sort followed by nucleus sampling.
export function sampleScores(scores, maxScaled, topP, topK, scratch, cutoff = -Infinity, hasNaN = false) {
  const order = hasNaN
    ? Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b] - scores[a])
    : sampleOrder(scores, cutoff, topK, scratch);
  return drawSample(scores, order, maxScaled, topP, topK, scratch);
}

function drawSample(scores, order, maxScaled, topP, topK, scratch) {
  const limit = topK > 0 ? Math.min(topK, order.length) : order.length;
  if (!limit) return undefined;
  if (!scratch.probs || scratch.probs.length < limit) scratch.probs = new Float64Array(limit);
  const probs = scratch.probs;
  let sum = 0;
  for (let i = 0; i < limit; i++) {
    const p = Math.exp(scores[order[i]] - maxScaled);
    probs[i] = p;
    sum += p;
  }
  let cut = limit;
  if (topP > 0 && topP < 1 && sum > 0) {
    const target = topP * sum;
    sum = 0;
    for (let i = 0; i < limit; i++) {
      sum += probs[i];
      if (sum >= target) { cut = i + 1; break; }
    }
  }
  const r = (scratch.pendingDraw ?? Math.random()) * sum;
  scratch.pendingDraw = undefined;
  let acc = 0;
  for (let i = 0; i < cut; i++) {
    acc += probs[i];
    if (r <= acc) return order[i];
  }
  return order[cut - 1];
}

function normalizeDtypeStr(dt) {
  const s = String(dt || "f32").toUpperCase();
  if (s === "FLOAT32") return "F32";
  if (s === "FLOAT16") return "F16";
  if (s === "BFLOAT16") return "BF16";
  if (s === "INT64") return "I64";
  if (s === "INT32") return "I32";
  if (s === "INT8") return "I8";
  if (s === "UINT8") return "U8";
  return s;
}

const RAW_ARRAYS = Object.freeze({
  F32: Float32Array, F16: Uint16Array, BF16: Uint16Array,
  I64: BigInt64Array, I32: Int32Array, I8: Int8Array, U8: Uint8Array,
});

// Convert directly into the destination. TypedArray.from with a mapper
// first collects iterable inputs into a temporary list on V8.
export function floatValues(data, dtype, out = new Float32Array(data.length)) {
  if (dtype === "F16") {
    for (let i = 0; i < out.length; ++i) out[i] = f16BitsToF32(data[i]);
  } else if (dtype === "BF16") {
    for (let i = 0; i < out.length; ++i) {
      const h = data[i];
      // Quiet signaling NaNs as in a numeric conversion, preserving the payload.
      out[i] = bf16BitsToF32((h & 0x7fff) > 0x7f80 ? h | 0x40 : h);
    }
  } else if (ArrayBuffer.isView(data) && typeof data[0] === "number") {
    out.set(data);
  } else {
    for (let i = 0; i < out.length; ++i) out[i] = Number(data[i]);
  }
  return out;
}

function typedInput(data, dtype) {
  const ArrayType = RAW_ARRAYS[dtype];
  if (!ArrayType) throw new TypeError(`Unsupported input dtype ${dtype}`);
  if (data instanceof ArrayType) return data;
  if (dtype === "F32") return floatValues(data);
  const out = new ArrayType(data.length);
  if (dtype === "F16") {
    for (let i = 0; i < out.length; ++i) out[i] = f32ToF16Bits(Number(data[i]));
  } else if (dtype === "BF16") {
    for (let i = 0; i < out.length; ++i) out[i] = f32ToBF16Bits(Number(data[i]));
  } else if (dtype === "I64") {
    for (let i = 0; i < out.length; ++i) {
      const v = data[i];
      if (typeof v !== "bigint" && !Number.isSafeInteger(v)) throw new RangeError("Use bigint for large integer inputs");
      const x = BigInt(v);
      if (BigInt.asIntN(64, x) !== x) throw new RangeError("I64 input out of range");
      out[i] = x;
    }
  } else {
    const bits = ArrayType.BYTES_PER_ELEMENT * 8;
    const min = dtype === "U8" ? 0 : -(2 ** (bits - 1));
    const max = min + 2 ** bits - 1;
    for (let i = 0; i < out.length; ++i) {
      const n = Number(data[i]);
      if (!Number.isInteger(n) || n < min || n > max) throw new RangeError(`${dtype} input out of range`);
      out[i] = n;
    }
  }
  return out;
}

function resolveInputShape(name, data, actualShape, max, sym, current) {
  if (!Number.isSafeInteger(data?.length) || data.length < 1) {
    throw new TypeError(`Invalid input '${name}' length`);
  }
  let shape = actualShape;
  if (shape == null) {
    if (current && data.length === numelOf(current)) return current.slice();
    shape = max.slice();
    if (data.length !== numelOf(max)) {
      const axes = [];
      sym?.forEach((d, i) => { if (typeof d === "string" && d) axes.push(i); });
      if (axes.length === 1) {
        const axis = axes[0];
        shape[axis] = data.length / (numelOf(max) / max[axis]);
      }
    }
  }
  if (!Array.isArray(shape) || shape.length !== max.length || shape.length > 8) {
    throw new Error(`Input '${name}' rank mismatch (expected ${max.length})`);
  }
  for (let i = 0; i < shape.length; ++i) {
    if (!Number.isSafeInteger(shape[i]) || shape[i] < 1 || shape[i] > max[i] ||
        (shape[i] !== max[i] && !(typeof sym?.[i] === "string" && sym[i]))) {
      throw new Error(`Input '${name}' invalid dimension ${i} for shape [${shape}]`);
    }
  }
  if (data.length !== numelOf(shape)) {
    throw new Error(`Input '${name}' length ${data.length} does not match shape [${shape}]`);
  }
  return shape.slice();
}

export {
  WASM_ALIGN, SAFETENSORS_DTYPE_BYTES, SAFETENSORS_DTYPE_TO_KIRI, RAW_ARRAYS, alignUp, align4, ceilDiv,
  numelOf, shapesEqual, toArrayBufferSlice, evalSymDim, evalSymShape, tensorLayout, countWeightUses,
  planArena, sampleOrder, drawSample, normalizeDtypeStr, typedInput, resolveInputShape,
};
