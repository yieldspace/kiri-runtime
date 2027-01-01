/**
 * KIRI Graph IR Static-Arena Executor for Browser Web (WASM32+SIMD128 + Core WGSL WebGPU).
 *
 * Pure Browser ES Module using standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).
 *
 * Features:
 *  - WASM backend: delegates 100% of graph loading, static arena planning, dynamic shape propagation,
 *    and all 57 ops directly to the freestanding C++20 `kiri_session_*` engine inside `kiri_runtime.wasm`
 *    (zero heap allocations during `run()`).
 *  - WebGPU backend: ONE contiguous `GPUBuffer` static arena + single `GPUCommandEncoder` per `run()`
 *    using Core WGSL (`requiredFeatures: []`), with automatic fallback to the C++20 57-op WASM engine
 *    when WebGPU is unavailable or when a graph uses ops outside the WebGPU shader set.
 */

import { KIRI_DT, KIRI_U_MODE, loadKiriWasm } from "./wasm_runtime.mjs";
import { checkedGPU, kernelGrid, loadKiriWebGPU } from "./webgpu_runtime.mjs";

const WEBGPU_SUPPORTED_OPS = new Set([
  "layer_norm",
  "rms_norm",
  "batch_norm",
  "group_norm",
  "silu",
  "gelu",
  "relu",
  "neg",
  "exp",
  "log",
  "sqrt",
  "tanh",
  "sigmoid",
  "scale",
  "pow",
  "glu",
  "softmax",
  "log_softmax",
  "add",
  "sub",
  "mul",
  "div",
  "residual_add",
  "where",
  "cast",
  "reshape",
  "transpose",
  "permute",
  "concat",
  "slice",
  "gather",
  "rel_shift",
  "embedding",
  "e8_embedding",
  "snake1d",
  "pad",
  "constant",
  "reduce_sum",
  "reduce_mean",
  "argmax",
  "kv_cache_update",
  "matmul",
  "sdpa",
  "conv1d",
  "conv_transpose1d",
  "conv2d",
  "avg_pool1d",
  "max_pool1d",
  "avg_pool2d",
  "max_pool2d",
  "rope",
  "linear",
  "licm_linear",
  "shared_basis_linear",
  "affine_bypass_ffn",
  "shared_fwht",
  "fwht_block",
  "e8_linear",
  "w4_linear",
  "w8_linear",
]);

const WASM_ALIGN = 64;
const WEBGPU_ALIGN = 256;
// Bound the synchronous recording time before yielding for ID readback.
const GREEDY_BATCH = 64;
const PREFIX_BATCH = 16;
const GREEDY_TILE = 1024;
const SAMPLE_LANES = 256;
const SAMPLE_MIN_VOCAB = 16384;
const SAMPLE_PER_LANE = 16;
const MASS_BUCKETS = 2048;
const MASS_LANES = 64;
const SAMPLE_BYTES = Math.max((SAMPLE_LANES * SAMPLE_PER_LANE + 1) * 8,
  (MASS_LANES * SAMPLE_PER_LANE + 1) * 8 + MASS_BUCKETS * 12);
const INVALID_LICM_DIMS = new Uint32Array(2);

// Pipeline layouts and shader modules are immutable and device-specific.
// A bundle's functions share them without retaining any session buffers.
const GRAPH_PROGRAMS = new WeakMap();
const FLAT_GRAPH_KERNELS = new Set([
  "unary_op", "binary_op", "cast_op", "transpose_op", "glu_op",
  "rel_shift_op", "batch_norm_op", "concat_copy_op", "concat_spans", "slice_op", "gather_take_op",
  "gather_torch_op", "where_op", "embedding_op", "e8_embedding_op", "snake1d_op", "pad_op", "constant_op", "fill_bias_op",
  "accum_x_op", "kv_cache_assemble_op", "kv_cache_commit_op", "dense_short_op",
]);

const SAFETENSORS_DTYPE_TO_KIRI = Object.freeze({
  F32: KIRI_DT.F32,
  F16: KIRI_DT.F16,
  BF16: KIRI_DT.BF16,
  I8: KIRI_DT.I8,
  U8: 4,
  I32: 5,
  I64: 6,
});

const SAFETENSORS_DTYPE_BYTES = Object.freeze({
  F32: 4,
  F16: 2,
  BF16: 2,
  I8: 1,
  U8: 1,
  I32: 4,
  I64: 8,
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

function normalizePair(val, defVal = 0) {
  if (val === undefined || val === null) return [defVal, defVal];
  if (Array.isArray(val)) {
    return val.length >= 2 ? [Number(val[0]), Number(val[1])] : [Number(val[0]), Number(val[0])];
  }
  const n = Number(val);
  return [n, n];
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
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) {
    if (f === 0) return s ? -0.0 : 0.0;
    return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
  }
  if (e === 0x1f) {
    return f ? NaN : (s ? -Infinity : Infinity);
  }
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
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

function broadcastShapes(sa, sb) {
  const rank = Math.max(sa.length, sb.length);
  const out = new Array(rank);
  for (let i = 0; i < rank; i++) {
    const da = i < rank - sa.length ? 1 : sa[i - (rank - sa.length)];
    const db = i < rank - sb.length ? 1 : sb[i - (rank - sb.length)];
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`Incompatible broadcast shapes [${sa}] and [${sb}]`);
    }
    out[i] = Math.max(da, db);
  }
  return out;
}

function compute4dBroadcast(sa, sb) {
  const out = broadcastShapes(sa, sb);
  if (out.length > 4) {
    throw new Error(`Broadcast rank ${out.length} exceeds 4D limit for WebGPU`);
  }
  const pad = 4 - out.length;
  const outD = [1, 1, 1, 1];
  for (let i = 0; i < out.length; i++) outD[pad + i] = out[i];

  const makeStrides = (s) => {
    const strides = [0, 0, 0, 0];
    let st = 1;
    for (let i = s.length - 1; i >= 0; i--) {
      const dstIdx = 4 - s.length + i;
      strides[dstIdx] = s[i] === 1 ? 0 : st;
      st *= s[i];
    }
    return strides;
  };
  return { out, outD, aS: makeStrides(sa), bS: makeStrides(sb) };
}

function compute4dBroadcast3(sc, sa, sb) {
  const out = broadcastShapes(broadcastShapes(sc, sa), sb);
  if (out.length > 4) {
    throw new Error(`Broadcast3 rank ${out.length} exceeds 4D limit for WebGPU`);
  }
  const pad = 4 - out.length;
  const outD = [1, 1, 1, 1];
  for (let i = 0; i < out.length; i++) outD[pad + i] = out[i];

  const makeStrides = (s) => {
    const strides = [0, 0, 0, 0];
    let st = 1;
    for (let i = s.length - 1; i >= 0; i--) {
      const dstIdx = 4 - s.length + i;
      strides[dstIdx] = s[i] === 1 ? 0 : st;
      st *= s[i];
    }
    return strides;
  };
  return { out, outD, cS: makeStrides(sc), aS: makeStrides(sa), bS: makeStrides(sb) };
}

function sliceRange(dim, attrs) {
  if (attrs.chunks !== undefined || attrs.split_size !== undefined) {
    const size = attrs.chunks !== undefined ? ceilDiv(dim, attrs.chunks) : attrs.split_size;
    const i = attrs.part_index;
    if (!Number.isSafeInteger(size) || size <= 0 || !Number.isSafeInteger(i) ||
        i < 0 || i >= attrs.part_count || ceilDiv(dim, size) !== attrs.part_count) {
      throw new Error("chunk/split output count differs from the exported graph");
    }
    return [i * size, Math.min(dim, (i + 1) * size)];
  }
  const clip = x => Math.max(0, Math.min(dim, x < 0 ? dim + x : x));
  const start = clip(Number(attrs.start ?? 0));
  return [start, Math.max(start, clip(Number(attrs.end ?? dim)))];
}

function normalizeAxis(ax, rank) {
  let a = Number(ax);
  if (a < 0) a += rank;
  if (a < 0 || a >= rank) {
    throw new Error(`Axis ${ax} out of bounds for rank ${rank}`);
  }
  return a;
}

function split2DGrid(totalCount, maxX = 32768) {
  const n = Math.max(1, totalCount);
  if (n <= maxX) return { gx: n, gy: 1, strideX: n };
  const gy = ceilDiv(n, maxX);
  return { gx: maxX, gy, strideX: maxX };
}

function dtypeCode(dt) {
  if (dt === "F32") return 0;
  if (dt === "F16") return 1;
  if (dt === "I32") return 2;
  if (dt === "I64") return 3;
  return 0;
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

function transposeAxes(attrs, rank) {
  const perm = attrs.perm || attrs.dims;
  if (Array.isArray(perm)) return perm.map(Number);
  const axes = Array.from({length: rank}, (_, i) => i);
  const a = ((attrs.dim0 ?? rank - 2) + rank) % rank;
  const b = ((attrs.dim1 ?? rank - 1) + rank) % rank;
  [axes[a], axes[b]] = [axes[b], axes[a]];
  return axes;
}

/**
 * Compute concrete output shape for an op given concrete input shapes.
 */
function inferOpOutputShape(op, inputShapes, weights, attrs, weightTensors, symBindings = null, existingOutShape = null) {
  if (op === "constant") {
    const wKey = weights.value || weights.weight;
    const wt = wKey ? weightTensors.get(wKey) : null;
    if (wt && Array.isArray(wt.shape)) return wt.shape.slice();
    return existingOutShape ? existingOutShape.slice() : [];
  }
  const in0 = inputShapes[0];
  const prefix = in0.slice(0, -1);

  if (op === "e8_linear" || op === "w4_linear" || op === "w8_linear" || op === "linear" || op === "licm_linear") {
    let outF = attrs.out_features;
    if (!outF) {
      const wKey = weights.codes || weights.weight_codes || weights.qweight || weights.qweight_packed || weights.weight;
      const w = wKey ? weightTensors.get(wKey) : null;
      if (w && w.shape.length >= 1) outF = w.shape[0];
    }
    if (!outF) throw new Error(`Cannot infer out_features for op '${op}'`);
    return [...prefix, Number(outF)];
  }
  if (op === "shared_basis_linear") {
    let outF = attrs.out_features;
    if (!outF) {
      const isCol = String(attrs.mode || "row").toLowerCase() === "col";
      const secondKey = isCol
        ? (weights.basis || weights.U || weights.u || weights.basis_u || weights.u_weight)
        : (weights.coeff_weight || weights.coeff || weights.C || weights.c || weights.coeffs || weights.u_weight || weights.U);
      const w = secondKey ? weightTensors.get(secondKey) : null;
      if (w && w.shape.length >= 1) outF = w.shape[0];
    }
    if (!outF) throw new Error(`Cannot infer out_features for op '${op}'`);
    return [...prefix, Number(outF)];
  }
  if (op === "affine_bypass_ffn") {
    let outF = attrs.out_features;
    if (!outF) {
      const k =
        weights.bypass_b ||
        weights.bypass_weight ||
        weights.w2 ||
        weights.down_weight ||
        weights.fc2_weight ||
        weights.inner_w2 ||
        weights.bypass_bias;
      const w = k ? weightTensors.get(k) : null;
      if (w && w.shape.length >= 1) outF = w.shape[0];
      else outF = in0[in0.length - 1];
    }
    return [...prefix, Number(outF)];
  }
  if (op === "glu") {
    const ax = normalizeAxis(attrs.axis ?? attrs.dim ?? -1, in0.length);
    const out = in0.slice();
    out[ax] = Math.floor(in0[ax] / 2);
    return out;
  }
  if (op === "rel_shift") {
    const T = in0[in0.length - 2];
    const outLen = attrs.out_len !== undefined ? Number(attrs.out_len) : T;
    return [...in0.slice(0, -1), outLen];
  }
  if (op === "add" || op === "sub" || op === "residual_add" || op === "mul" || op === "div") {
    if (inputShapes.length >= 2 && inputShapes[1]) {
      return broadcastShapes(in0, inputShapes[1]);
    }
    return in0.slice();
  }
  if (op === "pow") {
    if (inputShapes.length >= 2 && inputShapes[1]) {
      return broadcastShapes(in0, inputShapes[1]);
    }
    return in0.slice();
  }
  if (op === "where") {
    return broadcastShapes(broadcastShapes(in0, inputShapes[1]), inputShapes[2]);
  }
  if (op === "concat") {
    const ax = normalizeAxis(attrs.axis ?? attrs.dim ?? -1, in0.length);
    let sum = 0;
    for (const s of inputShapes) sum += s[ax];
    const out = in0.slice();
    out[ax] = sum;
    return out;
  }
  if (op === "slice") {
    const ax = normalizeAxis(attrs.axis ?? attrs.dim ?? -1, in0.length);
    const dim = in0[ax];
    const [st, en] = sliceRange(dim, attrs);
    const out = in0.slice();
    out[ax] = en - st;
    return out;
  }
  if (op === "gather") {
    const ax = normalizeAxis(attrs.axis ?? attrs.dim ?? 0, in0.length);
    const idxShape = inputShapes[1] || (weights.indices ? weightTensors.get(weights.indices)?.shape : null);
    if (!idxShape) throw new Error("gather requires indices input or weight");
    const mode = String(attrs.mode || "").toLowerCase();
    const torchMode =
      mode === "torch" ||
      (mode === "" &&
        in0.length > 1 &&
        idxShape.length === in0.length &&
        existingOutShape &&
        existingOutShape.length === in0.length);
    if (torchMode) return idxShape.slice();
    return [...in0.slice(0, ax), ...idxShape, ...in0.slice(ax + 1)];
  }
  if (op === "embedding") {
    const wKey = weights.weight || weights.qweight_packed || weights.qweight;
    const w = wKey ? weightTensors.get(wKey) : null;
    if (!w || w.shape.length !== 2) throw new Error("embedding requires 2D weight [V, D]");
    let D = w.shape[1];
    if (w.dtype === "U8") {
      if (attrs.embedding_dim !== undefined) D = Number(attrs.embedding_dim);
      else if (existingOutShape && existingOutShape.length > 0) D = Number(existingOutShape[existingOutShape.length - 1]);
      else D = w.shape[1] * 2;
    }
    return [...in0, D];
  }
  if (op === "e8_embedding") {
    const D = Number(
      attrs.embedding_dim ??
      (existingOutShape && existingOutShape.length > 0 ? existingOutShape[existingOutShape.length - 1] : 0)
    );
    return [...in0, D];
  }
  if (op === "snake1d") {
    return in0.slice();
  }
  if (op === "pad") {
    const rawPads = Array.isArray(attrs.pads) ? attrs.pads.map(Number) : [];
    const out = in0.slice();
    const pairs = Math.floor(rawPads.length / 2);
    for (let i = 0; i < pairs && i < out.length; i++) {
      out[out.length - 1 - i] += rawPads[2 * i] + rawPads[2 * i + 1];
    }
    return out;
  }
  if (op === "reduce_sum" || op === "reduce_mean" || op === "argmax") {
    const ax = normalizeAxis(attrs.axis ?? attrs.dim ?? -1, in0.length);
    const keepdim = Boolean(attrs.keepdim ?? attrs.keepdims ?? false);
    if (keepdim) {
      const out = in0.slice();
      out[ax] = 1;
      return out;
    }
    if (in0.length === 1) {
      return existingOutShape && existingOutShape.length === 0 ? [] : [1];
    }
    return in0.filter((_, i) => i !== ax);
  }
  if (op === "kv_cache_update") {
    const ax = normalizeAxis(attrs.axis ?? 2, in0.length);
    const maxLen = Number(attrs.max_len ?? (existingOutShape ? existingOutShape[ax] : in0[ax]));
    const out = in0.slice();
    out[ax] = maxLen;
    return out;
  }
  if (op === "matmul") {
    const in1 = inputShapes[1];
    if (!in1) throw new Error("matmul requires 2 input tensors");
    const transA = Boolean(attrs.transpose_a);
    const transB = Boolean(attrs.transpose_b);
    const M = transA ? in0[in0.length - 1] : in0[in0.length - 2];
    const N = transB ? in1[in1.length - 2] : in1[in1.length - 1];
    const batch = broadcastShapes(in0.slice(0, -2), in1.slice(0, -2));
    return [...batch, M, N];
  }
  if (op === "sdpa") {
    const inV = inputShapes[2];
    if (!inV) throw new Error("sdpa requires Q, K, V inputs");
    const Dv = inV[inV.length - 1];
    return [...in0.slice(0, -1), Dv];
  }
  if (op === "conv1d") {
    const wKey = weights.weight;
    const wEntry = wKey ? weightTensors.get(wKey) : null;
    if (!wEntry || wEntry.shape.length !== 3) {
      throw new Error("conv1d requires 3D weight [C_out, C_in/groups, K_w]");
    }
    const Cout = wEntry.shape[0];
    const Kw = wEntry.shape[2];
    const stride = Number(attrs.stride ?? 1);
    const pad = Number(attrs.padding ?? 0);
    const dil = Number(attrs.dilation ?? 1);
    const Lin = in0[in0.length - 1];
    const Lout = Math.floor((Lin + 2 * pad - dil * (Kw - 1) - 1) / stride) + 1;
    return in0.length === 3 ? [in0[0], Cout, Lout] : [Cout, Lout];
  }
  if (op === "conv_transpose1d") {
    const wKey = weights.weight;
    const wEntry = wKey ? weightTensors.get(wKey) : null;
    if (!wEntry || wEntry.shape.length !== 3) {
      throw new Error("conv_transpose1d requires 3D weight [C_in, C_out/groups, K_w]");
    }
    const groups = Number(attrs.groups ?? 1);
    const Cout = wEntry.shape[1] * groups;
    const Kw = wEntry.shape[2];
    const stride = Number(attrs.stride ?? 1);
    const pad = Number(attrs.padding ?? 0);
    const outPad = Number(attrs.output_padding ?? 0);
    const dil = Number(attrs.dilation ?? 1);
    const Lin = in0[in0.length - 1];
    const Lout = (Lin - 1) * stride - 2 * pad + dil * (Kw - 1) + outPad + 1;
    return in0.length === 3 ? [in0[0], Cout, Lout] : [Cout, Lout];
  }
  if (op === "avg_pool1d" || op === "max_pool1d") {
    const Kw = Number(attrs.kernel_size ?? attrs.kernel_w ?? 1);
    const stride = Number(attrs.stride ?? attrs.stride_w ?? Kw);
    const pad = Number(attrs.padding ?? attrs.padding_w ?? attrs.pad_w ?? 0);
    const Lin = in0[in0.length - 1];
    const Lout = Math.floor((Lin + 2 * pad - Kw) / stride) + 1;
    return in0.length === 3 ? [in0[0], in0[1], Lout] : [in0[0], Lout];
  }
  if (op === "avg_pool2d" || op === "max_pool2d") {
    let [Kh, Kw] = normalizePair(attrs.kernel_size, 1);
    if (attrs.kernel_h !== undefined) Kh = Number(attrs.kernel_h);
    if (attrs.kernel_w !== undefined) Kw = Number(attrs.kernel_w);
    let [sH, sW] = attrs.stride !== undefined ? normalizePair(attrs.stride, Kh) : [Kh, Kw];
    if (attrs.stride_h !== undefined) sH = Number(attrs.stride_h);
    if (attrs.stride_w !== undefined) sW = Number(attrs.stride_w);
    let [pH, pW] = normalizePair(attrs.padding, 0);
    if (attrs.pad_h !== undefined) pH = Number(attrs.pad_h);
    if (attrs.pad_w !== undefined) pW = Number(attrs.pad_w);
    if (attrs.padding_h !== undefined) pH = Number(attrs.padding_h);
    if (attrs.padding_w !== undefined) pW = Number(attrs.padding_w);
    const [N, C, Hin, Win] = in0;
    const Hout = Math.floor((Hin + 2 * pH - Kh) / sH) + 1;
    const Wout = Math.floor((Win + 2 * pW - Kw) / sW) + 1;
    return [N, C, Hout, Wout];
  }
  if (op === "conv2d") {
    const wKey = weights.weight;
    const wEntry = wKey ? weightTensors.get(wKey) : null;
    if (!wEntry || wEntry.shape.length !== 4) {
      throw new Error("conv2d requires 4D weight [C_out, C_in/groups, K_h, K_w]");
    }
    const [N, , Hin, Win] = in0;
    const Cout = wEntry.shape[0];
    const Kh = wEntry.shape[2];
    const Kw = wEntry.shape[3];
    let [sH, sW] = normalizePair(attrs.stride, 1);
    if (attrs.stride_h !== undefined) sH = Number(attrs.stride_h);
    if (attrs.stride_w !== undefined) sW = Number(attrs.stride_w);
    let [pH, pW] = normalizePair(attrs.padding, 0);
    if (attrs.pad_h !== undefined) pH = Number(attrs.pad_h);
    if (attrs.pad_w !== undefined) pW = Number(attrs.pad_w);
    let [dH, dW] = normalizePair(attrs.dilation, 1);
    if (attrs.dil_h !== undefined) dH = Number(attrs.dil_h);
    if (attrs.dil_w !== undefined) dW = Number(attrs.dil_w);
    const Hout = Math.floor((Hin + 2 * pH - dH * (Kh - 1) - 1) / sH) + 1;
    const Wout = Math.floor((Win + 2 * pW - dW * (Kw - 1) - 1) / sW) + 1;
    return [N, Cout, Hout, Wout];
  }
  if (op === "reshape") {
    const spec = attrs.shape || attrs.target_shape;
    if (!Array.isArray(spec)) {
      if (Array.isArray(existingOutShape) && existingOutShape.length > 0) {
        const total = numelOf(in0);
        const expTotal = numelOf(existingOutShape);
        if (total === expTotal) {
          return existingOutShape.slice();
        }
        // Single dynamic dim fallback when total changed
        if (expTotal > 0 && (total % expTotal === 0 || expTotal % total === 0)) {
          const out = existingOutShape.slice();
          let fixedProd = 1;
          let dynIdx = -1;
          for (let i = 0; i < out.length; i++) {
            if (out[i] > 1 && dynIdx < 0) {
              dynIdx = i;
            } else {
              fixedProd *= out[i];
            }
          }
          if (dynIdx >= 0 && fixedProd > 0 && total % fixedProd === 0) {
            out[dynIdx] = Math.trunc(total / fixedProd);
            return out;
          }
        }
        return existingOutShape.slice();
      }
      return in0.slice();
    }
    const total = numelOf(in0);
    const out = new Array(spec.length);
    let negIdx = -1;
    let knownProd = 1;
    for (let i = 0; i < spec.length; i++) {
      let d = typeof spec[i] === "string" ? evalSymDim(spec[i], symBindings) : Number(spec[i]);
      if (d === 0 && i < in0.length) d = in0[i];
      if (d === -1) {
        if (negIdx >= 0) throw new Error("reshape can have at most one -1 dimension");
        negIdx = i;
        out[i] = -1;
      } else {
        out[i] = d;
        knownProd *= d;
      }
    }
    if (negIdx >= 0) {
      out[negIdx] = Math.trunc(total / knownProd);
    }
    return out;
  }
  if (op === "transpose" || op === "permute") {
    return transposeAxes(attrs, in0.length).map(i => in0[i]);
  }
  return in0.slice();
}

/**
 * Normalize a `kiri_graph.json` object (or JSON string) into canonical IR structures.
 */
function normalizeGraph(graphInput, weightTensors) {
  const raw = typeof graphInput === "string" ? JSON.parse(graphInput) : graphInput;
  if (!raw || typeof raw !== "object") {
    throw new TypeError("graphJson must be a JSON string or object");
  }

  const maxDims = {};
  if (raw.max_dims && typeof raw.max_dims === "object") {
    for (const [k, v] of Object.entries(raw.max_dims)) {
      maxDims[k] = Number(v);
    }
  }

  const tensorMeta = new Map();
  /** @type {Map<number, string>} */
  const idToName = new Map();
  /** @type {Map<string, number>} */
  const usedIdByName = new Map();

  const parseShapeEntry = (shapeArr, symArr) => {
    let symShape = Array.isArray(symArr) ? symArr.slice() : null;
    let maxShape = null;

    if (Array.isArray(shapeArr)) {
      const hasSym = shapeArr.some((d) => typeof d === "string" || Number(d) < 0);
      if (hasSym) {
        if (!symShape) symShape = shapeArr.slice();
        maxShape = shapeArr.map((d) => {
          if (typeof d === "string") return evalSymDim(d, maxDims);
          const n = Number(d);
          if (n < 0) throw new Error(`Negative shape dim ${n} without symbolic max_dims`);
          return n;
        });
      } else {
        maxShape = shapeArr.map(Number);
      }
    } else if (symShape) {
      maxShape = evalSymShape(symShape, maxDims);
    }

    return { maxShape, symShape };
  };

  const registerTensorObj = (t) => {
    if (!t || typeof t !== "object") return null;
    const hasId = typeof t.id === "number";
    let name = t.name ? String(t.name) : hasId ? `t${t.id}` : null;
    if (!name) return null;
    if (hasId) {
      if (idToName.has(t.id)) {
        name = idToName.get(t.id);
      } else {
        const existingId = usedIdByName.get(name);
        if (existingId !== undefined && existingId !== t.id) {
          name = `${name}#${t.id}`;
        }
        idToName.set(t.id, name);
        usedIdByName.set(name, t.id);
      }
    }
    const prev = tensorMeta.get(name);
    const { maxShape, symShape } = parseShapeEntry(t.shape, t.sym_shape);
    tensorMeta.set(name, {
      name,
      shape: maxShape ?? prev?.shape ?? null,
      symShape: symShape ?? prev?.symShape ?? null,
      dtype: normalizeDtypeStr(t.dtype || prev?.dtype),
    });
    return name;
  };

  if (raw.tensors && typeof raw.tensors === "object") {
    if (Array.isArray(raw.tensors)) {
      for (const t of raw.tensors) registerTensorObj(t);
    } else {
      for (const [name, info] of Object.entries(raw.tensors)) {
        registerTensorObj({ name, ...(info || {}) });
      }
    }
  }

  const resolveRef = (ref) => {
    if (typeof ref === "number") {
      const resolved = idToName.get(ref);
      if (!resolved) throw new Error(`Unknown tensor id ${ref} in kiri_graph.json`);
      return resolved;
    }
    return String(ref);
  };

  const inputs = [];
  for (const inp of raw.inputs || []) {
    if (typeof inp === "number" || typeof inp === "string") {
      const name = resolveRef(inp);
      const m = tensorMeta.get(name);
      if (!m || !m.shape) {
        throw new Error(`Input '${name}' is missing shape in kiri_graph.json`);
      }
      inputs.push({ name, shape: m.shape, symShape: m.symShape, dtype: m.dtype });
    } else if (inp && typeof inp === "object") {
      const name = registerTensorObj(inp);
      const m = name ? tensorMeta.get(name) : null;
      if (!m || !m.shape) {
        throw new Error(`Input '${name}' is missing shape in kiri_graph.json`);
      }
      inputs.push({ name: m.name, shape: m.shape, symShape: m.symShape, dtype: m.dtype });
    }
  }

  const outputs = [];
  for (const out of raw.outputs || []) {
    if (typeof out === "number" || typeof out === "string") {
      outputs.push(resolveRef(out));
    } else if (out && typeof out === "object") {
      const name = registerTensorObj(out);
      if (name) outputs.push(name);
    }
  }

  const rawOps = raw.ops || raw.nodes || [];
  const ops = rawOps.map((node, index) => {
    const op = String(node.op || node.type || "").toLowerCase();
    const opInputs = Array.isArray(node.inputs) ? node.inputs.map(resolveRef) : [];
    const opOutputs = Array.isArray(node.outputs)
      ? node.outputs.map(resolveRef)
      : node.output !== undefined
        ? [resolveRef(node.output)]
        : [];
    const attrs = { ...(node.attrs || {}) };
    const weights = { ...(node.weights || node.params || {}) };

    // Copy convenience top-level attributes if present
    for (const key of [
      "eps",
      "k",
      "k_level",
      "group_blocks",
      "group_size",
      "symmetric",
      "block_size",
      "inverse",
      "pre_rotated",
      "in_features",
      "out_features",
      "rank",
      "scale",
      "alpha",
      "factor",
      "approximate",
      "transpose_a",
      "transpose_b",
      "is_causal",
      "causal",
      "layout",
      "stride",
      "padding",
      "dilation",
      "groups",
      "theta",
      "rope_theta",
      "base",
      "rotary_dim",
      "pos_offset",
      "offset",
      "interleaved",
      "to",
      "dtype",
      "shape",
      "target_shape",
      "perm",
      "dims",
      "dim0",
      "dim1",
      "axis",
      "dim",
      "start",
      "end",
      "out_len",
      "mode",
      "residual",
      "activation",
      "fused_act",
      "fused_residual",
      "fused_residual_alpha",
      "num_groups",
      "output_padding",
      "exponent",
      "exp",
      "kernel_size",
      "kernel_h",
      "kernel_w",
      "stride_h",
      "stride_w",
      "pad_h",
      "pad_w",
      "padding_h",
      "padding_w",
      "dil_h",
      "dil_w",
      "count_include_pad",
      "keepdim",
      "keepdims",
      "slot",
      "max_len",
      "ring",
      "fwht_block_size",
      "n_head",
      "lrq_group_size",
      "lrq_u_group_size",
      "lrq_v_group_size",
    ]) {
      if (node[key] !== undefined && attrs[key] === undefined) {
        attrs[key] = node[key];
      }
    }

    // Infer output shapes / dtypes when missing in `tensors`
    const outName = opOutputs[0];
    if (outName && (!tensorMeta.has(outName) || !tensorMeta.get(outName).shape)) {
      const inShapes = opInputs.map((n) => tensorMeta.get(n)?.shape);
      if (inShapes[0]) {
        const existing = tensorMeta.get(outName);
        const inferred = inferOpOutputShape(op, inShapes, weights, attrs, weightTensors, maxDims, existing?.shape ?? null);
        let dtype = existing?.dtype;
        if (!dtype) {
          if (op === "cast") {
            dtype = String(attrs.to || attrs.dtype || "F32").toUpperCase();
          } else if (op === "argmax") {
            dtype = "I64";
          } else if (
            op === "reshape" ||
            op === "transpose" ||
            op === "permute" ||
            op === "concat" ||
            op === "slice" ||
            op === "gather" ||
            op === "kv_cache_update"
          ) {
            dtype = tensorMeta.get(opInputs[0])?.dtype || "F32";
          } else if (op === "where") {
            dtype = tensorMeta.get(opInputs[1])?.dtype || "F32";
          } else {
            dtype = "F32";
          }
        }
        tensorMeta.set(outName, {
          name: outName,
          shape: inferred,
          symShape: existing?.symShape ?? null,
          dtype,
        });
      }
    }

    return {
      index,
      id: node.id || node.name || `op_${index}`,
      op,
      inputs: opInputs,
      outputs: opOutputs,
      weights,
      attrs,
    };
  });

  // Only consume available tensors. A second writer would invalidate arena liveness.
  const available = new Set(inputs.map(t => t.name));
  if (available.size !== inputs.length || new Set(outputs).size !== outputs.length) {
    throw new Error("Duplicate graph input or output");
  }
  for (const op of ops) {
    if ((!op.inputs.length && op.op !== "constant") || op.inputs.some(name => !available.has(name)) ||
        op.outputs.length !== 1 || available.has(op.outputs[0])) {
      throw new Error(`Invalid input order or output in '${op.id}'`);
    }
    available.add(op.outputs[0]);
    for (const name of [...op.inputs, ...op.outputs]) {
      if (!tensorMeta.has(name) || !tensorMeta.get(name).shape) {
        throw new Error(`Activation tensor '${name}' in op '${op.id}' has unknown shape`);
      }
    }
  }

  if (outputs.some(name => !available.has(name))) throw new Error("Undefined graph output");
  return { maxDims, inputs, outputs, ops, tensorMeta };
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

// Once the GPU sessions have uploaded their weights, WASM needs only
// tensors referenced by the remaining functions. Include every unresolved
// graph in case its device initialization falls back to WASM.
function wasmWeightSubset(parsed, graphs, current) {
  const first = graphs?.indexOf(current);
  if (!parsed || !(first > 0) || parsed.totalBytes < (1 << 20)) return;
  const uses = countWeightUses(graphs.slice(first));
  const tensors = [];
  for (const name of uses.keys()) {
    const tensor = parsed.tensors.get(name);
    if (!tensor) return;
    tensors.push(tensor);
  }
  // Wide elements first gives every tensor natural alignment without
  // padding between entries or a second full image in the JS heap.
  tensors.sort((a, b) => SAFETENSORS_DTYPE_BYTES[b.dtype] - SAFETENSORS_DTYPE_BYTES[a.dtype]);
  const header = Object.create(null);
  header.__metadata__ = parsed.metadata;
  let offset = 0;
  for (const { name, dtype, shape, byteLength } of tensors) {
    header[name] = { dtype, shape, data_offsets: [offset, offset + byteLength] };
    offset += byteLength;
  }
  const json = new TextEncoder().encode(JSON.stringify(header));
  const size = alignUp(json.length, 8);
  const byteLength = 8 + size + offset;
  if (byteLength + (1 << 20) > parsed.totalBytes) return;
  return {
    byteLength,
    readInto(destination) {
      const dst = destination();
      new DataView(dst.buffer, dst.byteOffset, 8).setBigUint64(0, BigInt(size), true);
      dst.set(json, 8);
      dst.fill(32, 8 + json.length, 8 + size);
      let pos = 8 + size;
      for (const { bytes } of tensors) {
        dst.set(bytes, pos);
        pos += bytes.length;
      }
    },
  };
}

// Independent quantized projections sharing an activation form a taller
// matrix. Never repack a tied weight already needed by a different consumer.
function groupProjections(graph, weights, uses, limit) {
  const candidates = new Map(), batches = [], short = new Map();
  for (const op of graph.ops) {
    const four = op.op === "w4_linear", e8 = op.op === "e8_linear";
    if ((!four && !e8 && op.op !== "w8_linear") || op.inputs.length !== 1 || op.gpuEpilogue) continue;
    const input = graph.tensorMeta.get(op.inputs[0]);
    const output = graph.tensorMeta.get(op.outputs[0]);
    const k = input.shape.at(-1), n = output.shape.at(-1);
    const w = op.weights, a = op.attrs;
    // Short W8 corrections consume an integral number of packed bytes
    // per arm, even when each row is only four-byte aligned.
    const shortK = op.op === "w8_linear" && k <= 32 && !(k % 4) && Number(a.group_size || k) >= k;
    if (input.dtype !== "F32" || output.dtype !== "F32" || (!shortK && (k < 8 || k % 8)) ||
        n % 4 || typeof input.symShape?.at(-1) === "string" ||
        !shapesEqual(input.shape.slice(0, -1), output.shape.slice(0, -1))) continue;
    const level = e8 ? Number(a.k ?? a.k_level ?? 4) : 0;
    const blocks = e8 ? Number(a.group_blocks ?? 0) : 0;
    if (e8 && (!(level === 2 || level === 3 || level === 4) ||
        (w.fwht_signs || w.signs) && !a.pre_rotated || w.lrq_v || w.lrq_u || w.scale_row ||
        blocks < 0 || blocks > 32767 || !Number.isInteger(blocks))) continue;
    const group = (e8 ? blocks * 8 : Number(a.group_size ?? k)) || k;
    if ((!shortK && (group < 8 || group % 8)) || w.zeros || w.qzeros || a.symmetric === false) continue;
    const q = e8 ? (w.codes || w.weight_codes || w.qweight) :
      (four && w.qweight_packed) || w.qweight || w.weight;
    const s = w.scales || w.weight_scales;
    const names = [q, s, w.bias].filter(Boolean);
    if (names.some(name => uses.get(name) !== 1)) continue;
    const raw = weights.get(q), scales = weights.get(s), bias = w.bias && weights.get(w.bias);
    const rowBytes = e8 ? ceilDiv(k * level, 16) : four ? k / 2 : k;
    if (raw?.dtype !== (four || e8 ? "U8" : "I8") || !shapesEqual(raw.shape, [n, rowBytes]) ||
        !["F16", "F32"].includes(scales?.dtype) || numelOf(scales.shape) !== n * ceilDiv(k, group) ||
        (w.bias && (!["F16", "F32"].includes(bias?.dtype) || numelOf(bias.shape) !== n))) continue;
    const format = JSON.stringify([level, group, scales.dtype, bias?.dtype]);
    const signature = JSON.stringify([input.name, format]);
    if (op.op === "w8_linear" && k <= 32) short.set(op, { format, names });
    if (k % 8 || group % 8) continue;
    if (!candidates.has(signature)) candidates.set(signature, {});
    const formats = candidates.get(signature);
    (formats[op.op] ??= []).push({ op, n, k, names, rows: numelOf(input.shape) / k });
  }

  // Append low-rank W8 rows to an otherwise standalone W4. Their
  // packed bytes and scales stay in native order, with a single boundary.
  for (const formats of candidates.values()) {
    const w4 = formats.w4_linear, w8 = formats.w8_linear;
    if (w4?.length === 1 && w4[0].k > 32 && w8?.length <= 2 && w4[0].op.index < w8[0].op.index) {
      w4.push(...w8);
      delete formats.w8_linear;
    }
    batches.push(...Object.values(formats));
  }
  const groups = new Map();
  for (const arms of batches) {
    for (let first = 0; first + 1 < arms.length;) {
      // Prefer two pairs over a triple and a leftover projection.
      const count = arms.length - first === 4 ? 2 : Math.min(3, arms.length - first);
      const group = arms.slice(first, first + count);
      const parts = group[0].names.map((_, i) => group.map(arm => arm.names[i]));
      if (parts.some(names => names.reduce((s, k) => s + weights.get(k).bytes.byteLength, 0) > limit)) {
        first++;
        continue;
      }
      const widths = group.map(arm => arm.n);
      const totalN = widths.reduce((a, b) => a + b, 0);
      const maxRows = group[0].rows;
      const byteLength = widths.reduce((s, n) => s + alignUp(n * maxRows * 4, WEBGPU_ALIGN), 0);
      if (byteLength <= limit) {
        const outputs = group.map(arm => arm.op.outputs[0]);
        const mixed = group[0].op.op !== group[1].op.op;
        groups.set(outputs[0], { widths, totalN, maxRows, byteLength, outputs, parts, mixed, e8: group[0].op.op === "e8_linear" });
      }
      first += count;
    }
  }
  return { groups, short };
}

// Matching horizontal base and low-rank products also permit a single
// dispatch for the corrections. Their arguments and destinations were
// already allocated together by the two preceding projections.
function groupCorrections(groups, short, consumers, weights, limit) {
  if (!short.size) return;
  for (const hidden of groups.values()) {
    if (hidden.accumParts || hidden.swiGLU || !hidden.widths.every(n => n === hidden.widths[0])) continue;
    const ops = hidden.outputs.map(name => consumers.get(name));
    const first = short.get(ops[0]);
    if (!first || !ops.every(op => short.get(op)?.format === first.format &&
        op.index >= ops[0].index && op.gpuAccum?.alpha === 1)) continue;
    const target = groups.get(ops[0].gpuAccum.residual);
    if (!target || target.swiGLU || target.accumParts || target.maxRows !== hidden.maxRows ||
        !shapesEqual(target.outputs, ops.map(op => op.gpuAccum.residual))) continue;
    const parts = first.names.map((_, i) => ops.map(op => short.get(op).names[i]));
    if (parts.some(names => names.reduce((n, w) => n + weights.get(w).bytes.byteLength, 0) > limit)) continue;

    const outputs = ops.map(op => op.outputs[0]);
    const { widths, totalN, maxRows, byteLength } = target;
    groups.set(outputs[0], {
      widths, totalN, maxRows, byteLength, outputs, parts, accumParts: true,
      input: hidden.outputs[0], inputByteLength: hidden.byteLength, outputBase: target.outputs[0],
    });
  }
}

// If the two products are private to one SwiGLU, only its final value
// ever needs storage. Keep the logical arm order for shape propagation.
function planProjectionGates(groups, consumers, tensorMeta, views) {
  for (const group of groups.values()) {
    const { outputs, widths } = group;
    if (group.e8 || group.mixed || outputs.length !== 2 || widths[0] !== widths[1]) continue;
    const i = outputs.findIndex(name => consumers.get(name)?.op === "silu");
    if (i < 0) continue;
    const act = consumers.get(outputs[i]).outputs[0];
    const mul = consumers.get(act);
    if (mul?.gpuSilu === undefined || views.get(act) !== outputs[i] ||
        consumers.get(outputs[1 - i]) !== mul) continue;
    const output = mul.outputs[0];
    const meta = tensorMeta.get(output);
    if (meta.dtype !== "F32" || !shapesEqual(meta.shape, tensorMeta.get(outputs[0]).shape)) continue;
    if (i === 1) for (const part of group.parts) part.reverse();
    group.swiGLU = { output };
    group.byteLength /= 2;
    views.set(output, outputs[0]);
  }
}

function scaleValue(op, weights) {
  const w = weights.get(op.weights.scale);
  if (w) return w.asFloat32()[0];
  const a = op.attrs;
  const value = Number(a.alpha ?? a.scale ?? a.factor ?? 1);
  if ([a.alpha, a.scale, a.factor].some(x => x != null && Number(x) !== value)) {
    throw new Error("Conflicting scale attributes");
  }
  return value;
}

function activationMode(op) {
  if (op?.op === "silu") return 0;
  if (op?.op === "gelu") return op.attrs.approximate === "tanh" ? 2 : 1;
  if (op?.op === "relu") return 3;
  return undefined;
}

// A projection and the low-rank correction of the same rows can share
// the first projection's output. A common origin proves equal *active*
// row counts even when the max shapes hide a dynamic broadcast.
function planEpilogues(graph, consumers, producers, views, groups) {
  const { ops, tensorMeta } = graph;
  const packed = new Set();
  for (const group of groups.values()) for (const name of group.outputs) packed.add(name);
  const origin = new Map();
  const linear = new Set(["linear", "e8_linear", "w4_linear", "w8_linear"]);
  let accumulations = 0;
  for (let i = 0; i < ops.length; ++i) {
    const op = ops[i], x = op.inputs[0], y = op.outputs[0];
    if (op.gpuIdentity) {
      const source = views.get(y);
      origin.set(y, origin.get(source) ?? source);
    }
    if (linear.has(op.op) || op.op === "shared_fwht" || op.op === "fwht_block") {
      origin.set(y, origin.get(x) ?? x);
    }
    const conv = op.op === "conv1d" || op.op === "conv2d";
    if ((!conv && !linear.has(op.op)) || packed.has(y) || op.weights.lrq_u ||
        op.weights.lrq_v || tensorMeta.get(y).dtype !== "F32") continue;
    if (op.gpuEpilogue) {
      if (!op.gpuEpilogue.residual) {
        op.gpuLinearAct = op.gpuEpilogue.mode;
        op.gpuEpilogue = null;
      }
      continue;
    }
    const user = consumers.get(y);
    const mode = activationMode(user);
    if (mode !== undefined && !views.has(user.outputs[0]) && tensorMeta.get(user.outputs[0]).dtype === "F32") {
      op.gpuLinearAct = mode;
      views.set(user.outputs[0], y);
    }
    if (conv) {
      const out = op.gpuLinearAct === undefined ? y : user.outputs[0];
      const next = consumers.get(out);
      const rank = tensorMeta.get(out).shape.length;
      if (op.op === "conv1d" && (next?.op === "transpose" || next?.op === "permute") &&
          !views.has(next.outputs[0]) && tensorMeta.get(next.outputs[0]).dtype === "F32" &&
          shapesEqual(transposeAxes(next.attrs, rank), rank === 2 ? [1, 0] : [0, 2, 1])) {
        op.gpuTransposeOutput = true;
        views.set(next.outputs[0], out);
      }
      continue;
    }
    const add = user;
    if (op.op === "e8_linear" || (add?.op !== "add" && add?.op !== "residual_add") ||
        add.gpuResidual || add.gpuScale || add.inputs.length !== 2) continue;
    const alpha = add.op === "residual_add" ? Number(add.attrs.alpha ?? 1) : 1;
    const inputs = add.gpuLayout?.inputs ?? add.inputs;
    const first = inputs[0] === y;
    if (first && alpha !== 1) continue;
    const r = inputs[first ? 1 : 0], out = add.gpuLayout?.output ?? add.outputs[0];
    if (consumers.get(r) !== add || views.has(r) || !linear.has(producers.get(r)?.op) ||
        origin.get(y) !== origin.get(r)) continue;
    const shape = tensorMeta.get(y).shape;
    if (![y, r, out].every(name => tensorMeta.get(name).dtype === "F32" &&
        shapesEqual(shape, tensorMeta.get(name).shape))) continue;
    op.gpuAccum = { residual: r, alpha };
    views.set(y, r);
    views.set(add.outputs[0], r);
    accumulations++;
  }
  return accumulations;
}

// Cancel inverse transposes, hoist elementwise additions out of a
// permutation pair, and share identical transposes across branches.
function planLayoutViews(graph, consumers, producers, views) {
  const pinned = new Set(graph.outputs);
  const axes = new Map(), readers = new Map(), uses = new Map();
  for (const op of graph.ops) {
    for (const name of op.inputs) uses.set(name, (uses.get(name) ?? 0) + 1);
    if (op.op !== "transpose" && op.op !== "permute") continue;
    const src = op.inputs[0], dst = op.outputs[0];
    const a = graph.tensorMeta.get(src), b = graph.tensorMeta.get(dst);
    const perm = transposeAxes(op.attrs, a.shape.length);
    if (a.dtype !== b.dtype || perm.length > 4 || perm.length !== a.shape.length ||
        !shapesEqual(perm.map(i => a.shape[i]), b.shape)) continue;
    axes.set(dst, perm);
    if (!readers.has(src)) readers.set(src, []);
    readers.get(src).push(dst);
  }
  const inverse = (p, q) => p && q && p.length === q.length && p.every((axis, i) => q[axis] === i);
  for (const [src, outputs] of readers) {
    const p = axes.get(src);
    if (!p || views.has(src) || pinned.has(src) || !outputs.every(dst => inverse(p, axes.get(dst)))) continue;
    const original = producers.get(src).inputs[0];
    for (const dst of outputs) {
      views.set(dst, original);
      producers.get(dst).gpuIdentity = true;
    }
    if (uses.get(src) === outputs.length) {
      views.set(src, original);
    } else {
      // Another consumer still needs the permutation. Its producer cannot
      // take over that permutation as the unpermuted input stays live.
      pinned.add(original);
      consumers.set(original, null);
    }
  }
  for (const [dst, p] of axes) {
    if (views.has(dst)) continue;
    const transpose = producers.get(dst), src = transpose.inputs[0];
    const add = producers.get(src);
    if (consumers.get(src) !== transpose || (add?.op !== "add" && add?.op !== "residual_add") ||
        add.inputs.length !== 2 || !add.inputs.every(x => !views.has(x) && consumers.get(x) === add &&
          inverse(axes.get(x), p))) continue;
    const inputs = add.inputs.map(name => {
      const prev = producers.get(name), x = prev.inputs[0];
      views.set(name, x);
      if (consumers.get(x) === prev) consumers.set(x, add);
      return x;
    });
    add.gpuLayout = { inputs, output: dst };
    views.set(dst, src);
  }
  for (const [src, outputs] of readers) {
    const unique = new Map();
    for (const dst of outputs) {
      if (views.has(dst)) continue;
      const key = axes.get(dst).join(",");
      const first = unique.get(key);
      if (first === undefined) unique.set(key, dst);
      else {
        views.set(dst, first);
        producers.get(dst).gpuIdentity = true;
        consumers.set(first, null);
      }
    }
    if (outputs.length > 1 && !pinned.has(src) && uses.get(src) === outputs.length &&
        outputs.slice(1).every(name => views.get(name) === outputs[0])) {
      consumers.set(src, producers.get(outputs[0]));
    }
  }
}

// Consume single-use permutations directly in the matrix address
// calculation. A chain maps each logical dimension back to storage.
function planMatrixInput(name, op, tensorMeta, producers, consumers, views) {
  const rank = tensorMeta.get(name).shape.length;
  let axes = null;
  while (!views.has(name) && consumers.get(name) === op) {
    const prev = producers.get(name);
    if (prev?.op !== "transpose" && prev?.op !== "permute") break;
    const src = prev.inputs[0];
    if (tensorMeta.get(src).dtype !== tensorMeta.get(name).dtype || rank > 4 ||
        tensorMeta.get(src).shape.length !== rank) break;
    const perm = transposeAxes(prev.attrs, rank);
    if (perm.length !== rank || new Set(perm).size !== rank ||
        !perm.every(i => Number.isInteger(i) && i >= 0 && i < rank)) break;
    axes = axes ? axes.map(i => perm[i]) : perm;
    views.set(name, src);
    name = src;
    op = prev;
  }
  return axes;
}

function matrixStrides(shape, perm, transpose) {
  const strides = [0, 0, 0, 0];
  const rank = shape.length;
  let stride = 1;
  for (let i = rank - 1; i >= 0; --i) {
    const axis = perm ? perm.indexOf(i) : i;
    if (axis >= rank - 2 || shape[axis] !== 1) strides[4 - rank + axis] = stride;
    stride *= shape[axis];
  }
  if (transpose) [strides[2], strides[3]] = [strides[3], strides[2]];
  return strides;
}

// Four source spans and their strides fit in one graph uniform. Include
// private slices on either side so a sliding window is written just once.
function planConcat(op, tensorMeta, producers, consumers, views) {
  const dst = op.outputs[0];
  const { shape, dtype } = tensorMeta.get(dst);
  if (op.inputs.length > 4 || !op.inputs.every(name => tensorMeta.get(name).dtype === dtype)) return;
  const axis = normalizeAxis(op.attrs.axis ?? op.attrs.dim ?? -1, shape.length);
  const sameAxis = s => s?.op === "slice" &&
    normalizeAxis(s.attrs.axis ?? s.attrs.dim ?? -1, shape.length) === axis &&
    tensorMeta.get(s.inputs[0]).dtype === dtype && tensorMeta.get(s.outputs[0]).dtype === dtype;
  const spans = op.inputs.map(name => {
    const prev = producers.get(name);
    if (!views.has(name) && consumers.get(name) === op && sameAxis(prev)) {
      const src = prev.inputs[0];
      views.set(name, src);
      return { src, crop: prev.attrs };
    }
    return { src: name };
  });
  const next = consumers.get(dst);
  const crop = sameAxis(next) ? next : null;
  if (crop) views.set(crop.outputs[0], dst);
  op.gpuJoin = { axis, spans, crop };
}

// The tiled shader assigns eight lanes to a key, caches one query in
// 256 shared floats and reduces value stripes with 128 invocations.
function supportsAttentionTile(d, dv) {
  return d >= 8 && d <= 256 && dv <= 128;
}

// A private BHTD cache consumed directly by attention needs no contiguous
// mirror. When both normalized rotary inputs are ready, the key commit can
// also write the query and put the rotated keys directly into ring slots.
function planAttentionCaches(graph, producers, consumers, views, limit) {
  const { ops, tensorMeta } = graph;
  const normalized = new Map();
  let pairs = 0;
  const eligible = op => {
    const rope = op.gpuRope;
    const x = tensorMeta.get(op.inputs[0]);
    return x.dtype === "F32" && (op.weights.weight || op.weights.gamma) &&
      x.shape.length === 4 && typeof x.symShape?.at(-1) !== "string" &&
      !rope.weights.cos && !rope.weights.sin && rope.attrs.layout?.toLowerCase() !== "bthd";
  };
  const signature = op => {
    const rope = op.gpuRope, a = rope.attrs;
    const d = tensorMeta.get(op.inputs[0]).shape.at(-1);
    return [d, Number(op.attrs.eps ?? 1e-6), Number(a.rotary_dim ?? d),
      Number(a.theta ?? a.rope_theta ?? a.base ?? 10000), Boolean(a.interleaved),
      Number(a.pos_offset ?? a.offset ?? 0), rope.inputs[1]];
  };
  for (const op of ops) {
    if (op.gpuRope && eligible(op)) normalized.set(op.gpuRope.outputs[0], op);
    if (op.op !== "kv_cache_update") continue;
    const dst = op.outputs[0], src = op.inputs[0];
    const use = consumers.get(dst);
    const rank = tensorMeta.get(dst).shape.length;
    if (use?.op !== "sdpa" || (use.inputs[1] !== dst && use.inputs[2] !== dst) ||
        use.attrs.layout?.toLowerCase() === "bthd" || normalizeAxis(op.attrs.axis ?? 2, rank) !== rank - 2) continue;
    op.gpuCacheOnly = true;
    if (use.inputs[1] !== dst || op.gpuTransposeInput || consumers.get(src) !== op ||
        consumers.get(use.inputs[0]) !== use) continue;
    const q = normalized.get(use.inputs[0]), k = normalized.get(src);
    if (!q || !k || !shapesEqual(signature(q), signature(k))) continue;
    q.gpuPairSkip = true;
    views.set(k.outputs[0], k.inputs[0]);
    op.gpuRopePair = { q, k };
    // Pack a compatible value ring in the second half of this binding.
    // Keep its normal commit for active shapes or cursors that diverge.
    const v = producers.get(use.inputs[2]);
    const out = tensorMeta.get(dst);
    const capacity = Number(op.attrs.max_len ?? out.shape[2]);
    const bytes = alignUp(out.shape[0] * out.shape[1] * capacity * out.shape[3] * 4, WEBGPU_ALIGN);
    if (v?.op === "kv_cache_update" && v.index > op.index && consumers.get(v.outputs[0]) === use &&
        (producers.get(v.inputs[0])?.index ?? -1) < op.index && normalizeAxis(v.attrs.axis ?? 2, 4) === 2 &&
        tensorMeta.get(v.outputs[0]).dtype === "F32" && shapesEqual(tensorMeta.get(v.outputs[0]).shape, out.shape) &&
        Number(v.attrs.max_len ?? out.shape[2]) === capacity && Boolean(v.attrs.ring) === Boolean(op.attrs.ring) &&
        2 * bytes <= limit) {
      op.gpuRopePair.v = v;
      v.gpuValueFor = op.index;
      if (out.shape[3] <= 128 && !(out.shape[3] % 64) && use.inputs.length === 3 &&
          !use.weights.attn_mask && tensorMeta.get(use.outputs[0]).dtype === "F32") {
        use.gpuInlineKV = op.gpuRopePair;
      }
    }
    pairs++;
  }
  return pairs;
}

// Keep the logical graph intact for shape propagation. Only the private
// WebGPU execution plan may turn a single-use intermediate into a view.
// Evaluate private score additions as part of a short-row softmax. Keep
// their ordinary dispatches for dynamic broadcasts and longer active rows.
function planSoftmax(op, tensorMeta, producers, consumers, views) {
  const src = op.inputs[0];
  const meta = tensorMeta.get(src);
  const rank = meta.shape.length;
  const f32 = name => tensorMeta.get(name).dtype === "F32";
  const privateAdd = (name, user) => {
    const sum = producers.get(name);
    return sum?.op === "add" && sum.inputs.length === 2 && !sum.gpuLayout && !sum.gpuResidual && !views.has(name) &&
      consumers.get(name) === user && f32(name) && sum.inputs.every(f32) ? sum : null;
  };
  if (rank > 4 || normalizeAxis(op.attrs.axis ?? op.attrs.dim ?? -1, rank) !== rank - 1) return;
  const product = consumers.get(op.outputs[0]);
  if (op.op === "softmax" && rank >= 2 && product?.op === "matmul" && product.index === op.index + 1 &&
      product.inputs[0] === op.outputs[0] && !product.gpuCrop && product.gpuAxes && !product.gpuAxes.some(Boolean) &&
      !product.attrs.transpose_a && !product.attrs.transpose_b &&
      [src, ...product.inputs, product.outputs[0]].every(f32)) {
    op.gpuSoftmaxProduct = product;
  }
  const add = privateAdd(src, op);
  if (!add) return;

  const first = add.gpuScale?.first ?? shapesEqual(tensorMeta.get(add.inputs[0]).shape, meta.shape);
  const mask = add.inputs[first ? 1 : 0];
  const term = add.inputs[first ? 0 : 1];
  const user = add.gpuScale ? producers.get(term) : add;
  const base = add.gpuScale ? user.inputs[0] : term;
  const scores = op.gpuScores = add.gpuScoreInput = {
    base, mask, alpha: add.gpuScale?.alpha ?? 1, enabled: false,
  };
  const sum = privateAdd(base, user);
  if (!sum || sum.gpuScale || rank < 2) return;
  const i = sum.inputs.findIndex(name => producers.get(name)?.op === "rel_shift" &&
    consumers.get(name) === sum && !views.has(name));
  if (i < 0) return;
  const shift = producers.get(sum.inputs[i]);
  if (!f32(shift.inputs[0])) return;
  scores.base = sum.inputs[1 - i];
  scores.relative = shift.inputs[0];
  scores.shifted = shift.outputs[0];
  shift.gpuScoreInput = sum.gpuScoreInput = scores;
}

// Propagate equality of active dimensions through the operators that can
// feed an in-place residual. Matching maximum sizes alone is insufficient:
// a dynamic length of one can turn an addition into a broadcast.
function projectionShapes({ inputs, ops, tensorMeta }, weights) {
  const shapes = new Map(inputs.map(t => [t.name, t.shape.map((d, i) =>
    typeof t.symShape?.[i] === "string" && t.symShape[i] ? t.symShape[i] : d)]));
  for (const node of ops) {
    const { op, attrs, outputs: [dst] } = node;
    const args = node.inputs.map(name => shapes.get(name));
    const x = args[0];
    if (!x) continue;
    let out;
    if (["w4_linear", "w8_linear", "e8_linear", "linear", "embedding", "transpose", "permute"].includes(op) ||
        (op === "sdpa" && args[2])) {
      out = inferOpOutputShape(op, args, node.weights, attrs, weights, null, tensorMeta.get(dst).shape);
    } else if (op === "reshape") {
      const spec = attrs.shape ?? attrs.target_shape;
      if (!Array.isArray(spec) || spec.some(d => !Number.isInteger(d) || (d < 1 && d !== -1))) continue;
      const dynamic = x.filter(d => typeof d !== "number");
      if (!dynamic.length) out = inferOpOutputShape(op, args, node.weights, attrs, weights);
      else if (dynamic.length === 1 && spec.filter(d => d === -1).length === 1 &&
          numelOf(x.filter(d => typeof d === "number")) === numelOf(spec.filter(d => d !== -1))) {
        out = spec.map(d => d === -1 ? dynamic[0] : d);
      }
    } else if (op === "kv_cache_update") {
      out = x.slice();
      out[normalizeAxis(attrs.axis ?? 2, x.length)] = Symbol();
    } else if (["rms_norm", "layer_norm", "rope", "silu", "relu", "gelu", "scale", "cast", "shared_fwht"].includes(op) ||
        (["mul", "add", "sub", "residual_add"].includes(op) && shapesEqual(x, args[1]))) {
      out = x;
    }
    if (out) shapes.set(dst, out);
  }
  return shapes;
}

// Defer normalization to a single projection (including horizontal groups).
// A preceding projection can first update its dead residual in place. Large
// active batches retain the standalone normalization and its output slot.
function planPreRms(graph, weights, rt, consumers, views, groups, allocations) {
  const { ops, outputs, tensorMeta } = graph;
  const reads = new Map(outputs.map(name => [name, 1]));
  for (const op of ops) for (const name of op.inputs) reads.set(name, 1 + (reads.get(name) ?? 0));
  const proposals = [];
  const packed = new Set();
  for (const group of groups.values()) for (const name of group.outputs) packed.add(name);
  let shapes;
  for (let i = 0; i + 1 < ops.length; ++i) {
    const norm = ops[i], leader = ops[i + 1];
    const input = norm.inputs[0], y = norm.outputs[0];
    if (norm.op !== "rms_norm" || norm.gpuRope || norm.gpuTransposeOutput || views.has(y) || norm.weights.bias ||
        !["w4_linear", "w8_linear"].includes(leader.op) || leader.inputs[0] !== y ||
        leader.gpuAccum || leader.weights.zeros || leader.weights.qzeros || leader.attrs.symmetric === false) continue;
    const dst = leader.outputs[0], group = groups.get(dst);
    const weight = norm.weights.weight || norm.weights.gamma;
    const gamma = weights.get(weight);
    const eps = Math.fround(Number(norm.attrs.eps ?? 1e-6));
    const k = tensorMeta.get(y).shape.at(-1), g = Number(leader.attrs.group_size || k);
    if (reads.get(y) !== (group?.outputs.length ?? 1) || k <= 32 || k % 8 || (g < k && g % 8) ||
        ![input, y, dst].every(n => tensorMeta.get(n).dtype === "F32") ||
        !gamma || numelOf(gamma.shape) !== k || !Number.isFinite(eps) || eps <= 0) continue;
    const n = group?.totalN ?? tensorMeta.get(dst).shape.at(-1);
    const bits = leader.op === "w4_linear" ? 4 : 8;
    const gemv = rt._quantPlan(bits, 1, n, k, g, KIRI_DT.F32, Boolean(group?.swiGLU));
    if (!rt._fusePreRms(gemv, 1, n, k)) continue;
    shapes ??= projectionShapes(graph, weights);
    if (shapes.get(input)?.at(-1) !== k) continue;
    const pre = { input, weight, eps, enabled: false };
    if (!norm.gpuResidual) {
      proposals.push({ norm, leader, pre });
      continue;
    }
    const add = ops[i - 1], prev = ops[i - 2];
    if (!prev || !["w4_linear", "w8_linear"].includes(prev.op) || prev.gpuEpilogue ||
        prev.gpuAccum || prev.gpuLinearAct !== undefined || proposals.at(-1)?.leader === prev ||
        add.gpuScale || add.gpuLayout || views.has(input)) continue;
    const p = prev.outputs[0];
    if (consumers.get(p) !== add || views.has(p) || packed.has(p)) continue;
    const first = add.inputs[0] === p;
    const residual = add.inputs[first ? 1 : 0];
    const alpha = add.op === "residual_add" ? Number(add.attrs.alpha ?? 1) : 1;
    const slot = allocations.get(residual);
    if ((first && alpha !== 1) || views.has(residual) || slot.lastUse !== i ||
        slot.offset === allocations.get(prev.inputs[0]).offset ||
        !shapesEqual(slot.shape, allocations.get(p).shape) || !shapesEqual(shapes.get(p), shapes.get(residual))) continue;
    proposals.push({ norm, leader, pre, prev, accum: { residual, alpha } });
  }
  return proposals;
}

// A cropped private matrix product need not retain rows past the last
// address its right operand can read. A fixed reshape bounds every
// dimension even if its single inferred extent shrinks at run time.
function projectionRows(op, meta, consumers, views, weights) {
  const projected = op.outputs[0];
  const width = meta.get(projected).shape.at(-1);
  if (Number(op.attrs.out_features || weights.get(op.weights.weight)?.shape[0]) !== width) return;
  let src = projected, user = consumers.get(src);
  if (user?.op !== "reshape") return;
  const reshaped = meta.get(user.outputs[0]);
  const spec = user.attrs.shape || user.attrs.target_shape || reshaped.symShape || reshaped.shape;
  if (!shapesEqual(reshaped.shape, spec) || views.get(user.outputs[0]) !== src) return;
  src = user.outputs[0];
  user = consumers.get(src);
  while (user?.op === "transpose" || user?.op === "permute") {
    if (views.get(user.outputs[0]) !== src) return;
    src = user.outputs[0];
    user = consumers.get(src);
  }
  if (user?.op !== "matmul" || user.inputs[1] !== src || !user.gpuCrop) return;
  const shape = meta.get(src).shape;
  const crop = user.gpuCrop.attrs, end = Number(crop.end);
  const transposed = Boolean(user.attrs.transpose_b);
  const columns = shape.at(transposed ? -2 : -1);
  if (shape.length < 2 || shape.length > 4 || crop.chunks !== undefined || crop.split_size !== undefined ||
      !Number.isSafeInteger(end) || end <= 0 || end >= columns) return;
  const stride = matrixStrides(shape, user.gpuAxes[1], transposed)[3];
  return ceilDiv(numelOf(shape) - (columns - end) * stride, width);
}

function planWebGpuArena(graph, weights, uses, limit, rt) {
  const { outputs, ops, tensorMeta } = graph;
  const consumers = new Map(outputs.map(name => [name, null]));
  const producers = new Map();
  let views = new Map();
  const residuals = [];
  let reshapes = 0, swiglu = 0;
  for (const op of ops) {
    for (const name of op.inputs) consumers.set(name, consumers.has(name) ? null : op);
    for (const name of op.outputs) producers.set(name, op);
  }
  planLayoutViews(graph, consumers, producers, views);
  const isF32 = name => tensorMeta.get(name).dtype === "F32";
  for (let i = 0; i < ops.length; i++) {
    const op = ops[i];
    const src = op.inputs[0], dst = op.outputs[0];
    if (views.has(dst)) continue;
    if (op.op === "concat") planConcat(op, tensorMeta, producers, consumers, views);
    if (op.op === "matmul") {
      op.gpuAxes = op.inputs.map(name => planMatrixInput(name, op, tensorMeta, producers, consumers, views));
      // A private column slice can restrict the product itself. Keep B's
      // original strides, including any transposes folded into its load.
      const crop = consumers.get(dst);
      const rank = tensorMeta.get(dst).shape.length;
      if (rank >= 2 && crop?.op === "slice" && !views.has(crop.outputs[0]) && isF32(dst) && isF32(crop.outputs[0]) &&
          isF32(op.inputs[1]) && normalizeAxis(crop.attrs.axis ?? crop.attrs.dim ?? -1, rank) === rank - 1) {
        op.gpuCrop = crop;
        views.set(crop.outputs[0], dst);
      }
    }
    if (op.op === "glu" && isF32(dst)) {
      const next = consumers.get(dst);
      if ((next?.op === "transpose" || next?.op === "permute") && isF32(next.outputs[0]) &&
          !views.has(next.outputs[0])) {
        const rank = tensorMeta.get(dst).shape.length;
        const axes = Array.from({ length: rank }, (_, i) => i);
        axes.splice(-2, 2, rank - 1, rank - 2);
        if (rank >= 2 && shapesEqual(axes, transposeAxes(next.attrs, rank))) {
          op.gpuTransposeOutput = true;
          views.set(next.outputs[0], dst);
        }
      }
    }
    if (op.op === "linear" || op.op === "e8_linear" || op.op === "w4_linear" || op.op === "w8_linear") {
      const act = op.attrs.fused_act || "none";
      const residual = Boolean(op.attrs.fused_residual);
      if (act !== "none" || residual) {
        const mode = ["silu", "gelu", "gelu_tanh", "relu", "none"].indexOf(act);
        if (mode < 0) throw new Error("Unsupported fused_act '" + act + "' on " + op.op);
        if (residual && !op.inputs[1]) throw new Error("fused_residual requires inputs[1] on " + op.op);
        op.gpuEpilogue = { mode, residual, alpha: Number(op.attrs.fused_residual_alpha ?? 1) };
      }
    }
    if (op.inputs.length === 2 && (op.op === "add" || op.op === "residual_add")) {
      const norm = ops[i + 1];
      if ((norm?.op === "rms_norm" || norm?.op === "layer_norm") && norm.inputs[0] === dst &&
          op.inputs.every(isF32) && isF32(dst) && isF32(norm.outputs[0]) &&
          shapesEqual(tensorMeta.get(src).shape, tensorMeta.get(op.inputs[1]).shape)) {
        // Keep both operands live through the reduction. The ordinary add
        // remains available if dynamic shapes require broadcasting.
        const inputs = op.gpuScale?.first ? [op.inputs[1], op.inputs[0]] : op.inputs;
        norm.gpuResidual = op.gpuResidual = { inputs, enabled: false, layer: norm.op === "layer_norm" };
        residuals.push(norm.gpuResidual);
      }
      continue;
    }
    if (op.op === "rope" && consumers.get(src) === op && isF32(src) && isF32(dst) &&
        (op.inputs.length === 1 || (op.inputs.length === 2 && graph.inputs.some(x => x.name === op.inputs[1])))) {
      const prev = producers.get(src);
      const norm = views.has(src) ? producers.get(views.get(src)) : prev;
      const meta = tensorMeta.get(src);
      const d = meta.shape.at(-1), rot = Number(op.attrs.rotary_dim ?? d);
      if (norm?.op === "rms_norm" && !norm.gpuResidual && (norm === prev || norm.gpuTransposeOutput) &&
          (meta.shape.length === 3 || meta.shape.length === 4) &&
          shapesEqual(meta.shape, tensorMeta.get(dst).shape) &&
          typeof meta.symShape?.at(-1) !== "string" && Number.isInteger(rot) && rot > 0 && rot <= d && !(rot % 2)) {
        norm.gpuRope = op;
        views.set(dst, src);
      }
      continue;
    }
    if (op.inputs.length !== 1 || op.outputs.length !== 1) continue;
    const a = tensorMeta.get(src), b = tensorMeta.get(dst);
    if (a.dtype !== b.dtype || numelOf(a.shape) !== numelOf(b.shape)) continue;
    const next = consumers.get(dst);
    if (op.op === "reshape") {
      reshapes++;
    } else if (op.op === "scale" && a.dtype === "F32" && next?.op === "add" &&
               Number(op.attrs.bias ?? 0) === 0 && next.inputs.length === 2 && !next.gpuScale && !next.gpuLayout) {
      next.gpuScale = { first: next.inputs[0] === dst, alpha: scaleValue(op, weights) };
    } else if (op.op === "silu" && a.dtype === "F32" && next?.op === "mul" &&
               next.inputs.length === 2 && next.gpuSilu === undefined) {
      next.gpuSilu = next.inputs.indexOf(dst);
      swiglu++;
    } else if ((op.op === "transpose" || op.op === "permute") && a.shape.length === 4 &&
               shapesEqual(op.attrs.perm || op.attrs.dims, [0, 2, 1, 3])) {
      const prev = producers.get(src);
      if (consumers.get(src) === op && a.dtype === "F32" &&
          (prev?.op === "rms_norm" || prev?.op === "sdpa" || prev?.op === "matmul")) {
        prev.gpuTransposeOutput = true;
      } else if (next?.op === "kv_cache_update" && normalizeAxis(next.attrs.axis ?? 2, 4) === 2) {
        next.gpuTransposeInput = true;
      } else {
        continue;
      }
    } else {
      continue;
    }
    views.set(dst, src);
  }
  // An explicitly loop-invariant linear can keep its previous projection
  // in the arena. Cache only large products and bound the extra live data.
  const retained = new Set(), comparisons = new Map();
  let budget = Math.min(limit / 4, 32 << 20);
  for (const op of ops) {
    if (op.op !== "licm_linear") continue;
    const src = op.inputs[0], dst = op.outputs[0];
    const a = tensorMeta.get(src), b = tensorMeta.get(dst);
    const k = a.shape.at(-1);
    if (!isF32(src) || !isF32(dst) || k < 32 || numelOf(a.shape) / k < 8 ||
        b.shape.at(-1) < 16 || numelOf(b.shape) * k < (1 << 20)) continue;
    const words = numelOf(a.shape);
    const lanes = Math.min(4096, alignUp(ceilDiv(words, 16), 64));
    const bytes = 4 * (words + lanes + 3);
    const rows = projectionRows(op, tensorMeta, consumers, views, weights);
    const elements = rows ? rows * b.shape.at(-1) : numelOf(b.shape);
    const cost = alignUp(elements * 4, WEBGPU_ALIGN) + (comparisons.has(src) ? 0 : bytes);
    if (cost > budget) continue;
    budget -= cost;
    retained.add(dst);
    if (rows) op.gpuPrefixRows = rows;
    if (!comparisons.has(src)) comparisons.set(src, { bytes, lanes, buffer: null });
  }
  const { groups, short } = groupProjections(graph, weights, uses, limit);
  let accumulations = planEpilogues(graph, consumers, producers, views, groups);
  planProjectionGates(groups, consumers, tensorMeta, views);
  for (const op of ops) {
    if (op.op === "softmax" || op.op === "log_softmax") planSoftmax(op, tensorMeta, producers, consumers, views);
  }
  const pairs = planAttentionCaches(graph, producers, consumers, views, limit);
  let plan = planArena(graph, WEBGPU_ALIGN, views, retained, groups);
  if (plan.arenaBytes > limit && ops.some(op => op.gpuSoftmaxProduct)) {
    for (const op of ops) if (op.gpuSoftmaxProduct) op.gpuSoftmaxProduct = null;
    plan = planArena(graph, WEBGPU_ALIGN, views, retained, groups);
  }
  if (plan.arenaBytes > limit && pairs) {
    for (const op of ops) if (op.gpuInlineKV) op.gpuInlineKV = null;
    plan = planArena(graph, WEBGPU_ALIGN, views, retained, groups);
  }
  if (plan.arenaBytes > limit && retained.size) {
    retained.clear();
    comparisons.clear();
    plan = planArena(graph, WEBGPU_ALIGN, views, retained, groups);
  }
  if (plan.arenaBytes > limit && groups.size) {
    for (const group of groups.values()) if (group.swiGLU) views.delete(group.swiGLU.output);
    groups.clear();
    plan = planArena(graph, WEBGPU_ALIGN, views);
  }
  const candidates = planPreRms(graph, weights, rt, consumers, views, groups, plan.allocations);
  if (candidates.length) {
    const projected = new Map(views);
    for (const { prev, accum, pre } of candidates) {
      if (!prev) continue;
      projected.set(prev.outputs[0], accum.residual);
      projected.set(pre.input, accum.residual);
    }
    const next = planArena(graph, WEBGPU_ALIGN, projected, retained, groups, candidates);
    if (next.arenaBytes <= limit) {
      views = projected;
      plan = next;
      for (const { norm, leader, pre, prev, accum } of candidates) {
        norm.gpuPreRms = leader.gpuPreRms = pre;
        if (prev) {
          norm.gpuResidual = null;
          prev.gpuAccum = accum;
          accumulations++;
        }
      }
    }
  }
  groupCorrections(groups, short, consumers, weights, limit);
  const grouped = new Set();
  for (const group of groups.values()) {
    for (let i = 1; i < group.outputs.length; i++) grouped.add(group.outputs[i]);
  }
  return { ...plan, views, reshapes, swiglu, residuals, retained, comparisons, groups, grouped, accumulations, pairs };
}

// Graphs with many outputs can recycle earlier results after copying
// them directly into the existing readback or recurrent state buffers.
// Bound the number of extra passes. Token feedback uses the arena itself
// after the graph and needs all possible logits to stay live.
function planOutputStages(graph, tensors, outputSet) {
  if (outputSet.size < 2 || graph.inputs.some(t => t.dtype === "I32" || t.dtype === "I64") ||
      graph.ops.some(op => op.op === "kv_cache_update")) return;
  let bytes = 0;
  for (const name of outputSet) bytes += tensors.get(name).bytes;
  if (bytes < (4 << 20)) return;
  const stages = [];
  const budget = Math.max(2 << 20, Math.ceil(bytes / 8));
  let names = [], used = 0;
  const pending = new Set(outputSet);
  for (const op of graph.ops) {
    for (const name of op.outputs) {
      if (!pending.has(name)) continue;
      const t = tensors.get(name);
      if (t.firstUse < 0) continue; // Preserve inputs and loop-invariant results.
      pending.delete(name);
      names.push(name);
      used += t.bytes;
    }
    if (used < budget || op.index === graph.ops.length - 1) continue;
    // The following normalization writes both outputs when the add fuses.
    if (op.gpuResidual && (op.op === "add" || op.op === "residual_add")) continue;
    for (const name of names) tensors.get(name).lastUse = op.index;
    stages.push({ names, end: op.index + 1 });
    names = [];
    used = 0;
  }
  if (!stages.length) return;
  for (const name of pending) names.push(name);
  stages.push({ names, end: graph.ops.length });
  return stages;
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

  const stages = views && planOutputStages(graph, tensors, outputSet);
  for (let i = 0; i < numOps; i++) {
    const op = ops[i];
    for (const outName of op.outputs) {
      const t = tensors.get(outName);
      if (t.firstUse === numOps) t.firstUse = i;
      if (t.lastUse < i) t.lastUse = i;
    }
    for (const inName of op.inputs) {
      const t = tensors.get(inName);
      if (t.lastUse < i) t.lastUse = i;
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
  const slotOffsets = new Map();
  let nextSlotId = 0;
  let arenaBytes = 0;
  let naiveBytes = 0;

  function releaseBlock(start, end) {
    freeBlocks.push({ start, end });
    freeBlocks.sort((a, b) => a.start - b.start);
    for (let i = 0; i + 1 < freeBlocks.length; ) {
      if (freeBlocks[i].end >= freeBlocks[i + 1].start) {
        freeBlocks[i].end = Math.max(freeBlocks[i].end, freeBlocks[i + 1].end);
        freeBlocks.splice(i + 1, 1);
      } else {
        i++;
      }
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
      offset = arenaBytes;
      arenaBytes += bytes;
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
    for (const outName of ops[step].outputs) {
      allocateTensor(tensors.get(outName));
    }
  }

  return {
    arenaBytes,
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
// Core WGSL Graph-Op Compute Shaders (Single Contiguous Arena GPUBuffer)
// 100% Core WGSL (requiredFeatures: []) — zero optional extensions!
// ============================================================================

const GRAPH_OPS_WGSL = /* wgsl */ `
struct OpParams {
    p0: u32,
    p1: u32,
    p2: u32,
    p3: u32,
    p4: u32,
    p5: u32,
    p6: u32,
    p7: u32,
    p8: u32,
    p9: u32,
    p10: u32,
    p11: u32,
    p12: u32,
    p13: u32,
    p14: u32,
    p15: u32,
    f0: f32,
    f1: f32,
    out_scratch: u32,
    extra: u32,
};

@group(0) @binding(0) var<uniform> U: OpParams;
@group(0) @binding(1) var<storage, read_write> arena: array<u32>;
@group(0) @binding(2) var<storage, read> w0: array<u32>;
@group(0) @binding(3) var<storage, read> w1: array<u32>;
@group(0) @binding(4) var<storage, read> w2: array<u32>;
@group(0) @binding(5) var<storage, read_write> scratch_out: array<u32>;

var<workgroup> wg_reduce: array<f32, 64>;
var<workgroup> wg_idx: array<u32, 64>;
var<workgroup> wg_q: array<f32, 256>;

fn ld_w0_f32(i: u32) -> f32 { return bitcast<f32>(w0[i]); }
fn ld_w1_f32(i: u32) -> f32 { return bitcast<f32>(w1[i]); }
fn ld_w2_f32(i: u32) -> f32 { return bitcast<f32>(w2[i]); }

fn arena_load(word_off: u32, elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let p = unpack2x16float(arena[word_off + (elem_idx >> 1u)]);
        return select(p.x, p.y, (elem_idx & 1u) != 0u);
    }
    return bitcast<f32>(arena[word_off + elem_idx]);
}

fn arena_load_u16(word_off: u32, elem_idx: u32) -> u32 {
    let word = arena[word_off + (elem_idx >> 1u)];
    return select(word & 0xFFFFu, word >> 16u, (elem_idx & 1u) != 0u);
}

fn w0_load_u16(word_off: u32, elem_idx: u32) -> u32 {
    let word = w0[word_off + (elem_idx >> 1u)];
    return select(word & 0xFFFFu, word >> 16u, (elem_idx & 1u) != 0u);
}

// dt: 0=F32, 1=F16, 2=I32, 3=I64
fn arena_load_typed_f32(word_off: u32, elem_idx: u32, dt: u32) -> f32 {
    if (dt == 1u) {
        return arena_load(word_off, elem_idx, 1u);
    }
    if (dt == 2u) {
        return f32(bitcast<i32>(arena[word_off + elem_idx]));
    }
    if (dt == 3u) {
        return f32(bitcast<i32>(arena[word_off + elem_idx * 2u]));
    }
    return bitcast<f32>(arena[word_off + elem_idx]);
}

// Read signed index from arena (from_w0 == 0u) or w0 (from_w0 != 0u). dt: 0=F32, 1=F16, 2=I32, 3=I64
fn load_index_i32(word_off: u32, elem_idx: u32, dt: u32, from_w0: u32) -> i32 {
    if (from_w0 != 0u) {
        if (dt == 3u) { return bitcast<i32>(w0[word_off + elem_idx * 2u]); }
        if (dt == 2u) { return bitcast<i32>(w0[word_off + elem_idx]); }
        if (dt == 1u) {
            let p = unpack2x16float(w0[word_off + (elem_idx >> 1u)]);
            return i32(select(p.x, p.y, (elem_idx & 1u) != 0u));
        }
        return i32(bitcast<f32>(w0[word_off + elem_idx]));
    }
    if (dt == 3u) { return bitcast<i32>(arena[word_off + elem_idx * 2u]); }
    if (dt == 2u) { return bitcast<i32>(arena[word_off + elem_idx]); }
    if (dt == 1u) { return i32(arena_load(word_off, elem_idx, 1u)); }
    return i32(bitcast<f32>(arena[word_off + elem_idx]));
}

fn arena_load_cond(word_off: u32, elem_idx: u32, dt: u32) -> bool {
    if (dt == 1u) { return arena_load(word_off, elem_idx, 1u) != 0.0; }
    if (dt == 2u) { return arena[word_off + elem_idx] != 0u; }
    if (dt == 3u) { return (arena[word_off + elem_idx * 2u] | arena[word_off + elem_idx * 2u + 1u]) != 0u; }
    return bitcast<f32>(arena[word_off + elem_idx]) != 0.0;
}

fn arena_store_f32(word_off: u32, elem_idx: u32, val: f32) {
    if (U.out_scratch != 0u) {
        scratch_out[word_off + elem_idx] = bitcast<u32>(val);
    } else {
        arena[word_off + elem_idx] = bitcast<u32>(val);
    }
}

fn arena_store_u32(word_off: u32, elem_idx: u32, val: u32) {
    if (U.out_scratch != 0u) {
        scratch_out[word_off + elem_idx] = val;
    } else {
        arena[word_off + elem_idx] = val;
    }
}

fn erf_approx(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

fn safe_pow(a: f32, b: f32) -> f32 {
    if (b == 2.0) { return a * a; }
    if (b == 0.5) { return sqrt(a); }
    if (b == -1.0) { return 1.0 / a; }
    if (b == 0.0) { return 1.0; }
    if (b == 1.0) { return a; }
    if (a < 0.0) {
        let bi = i32(round(b));
        let p = pow(-a, b);
        return select(p, -p, (bi & 1) != 0);
    }
    return pow(a, b);
}

fn apply_act_f32(x: f32, act: u32) -> f32 {
    if (act == 0u) { return x / (1.0 + exp(-x)); }
    if (act == 1u) { return 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476)); }
    if (act == 2u) {
        let c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + tanh(c));
    }
    if (act == 3u) { return max(0.0, x); }
    return x;
}

// Greedy decode keeps token IDs on the device. A tie always chooses
// the smallest index, including ties spanning multiple workgroups.
fn greedy_reduce(score: f32, index: u32, tid: u32) {
    wg_reduce[tid] = score;
    wg_idx[tid] = index;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let a = wg_reduce[tid];
            let b = wg_reduce[tid + s];
            if (b > a || (b == a && wg_idx[tid + s] < wg_idx[tid])) {
                wg_reduce[tid] = b;
                wg_idx[tid] = wg_idx[tid + s];
            }
        }
        workgroupBarrier();
    }
}

// p0=vocab, p1=logits, p2=last-row start, p3=tiles, p4=logits_f16,
// p5=token, p6=position, p7=has_position, p8=batch, p9=partial offset.
@compute @workgroup_size(64)
fn greedy_tiles(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let start = wg.x * ${GREEDY_TILE}u;
    let end = min(U.p0, start + ${GREEDY_TILE}u);
    var best = -3.402823466e+38;
    var index = 0xffffffffu;
    for (var i = start + tid; i < end; i += 64u) {
        let score = arena_load(U.p1, U.p2 + i, U.p4);
        if (score > best || (score == best && i < index)) { best = score; index = i; }
    }
    greedy_reduce(best, index, tid);
    if (tid == 0u) {
        let off = U.p9 + wg.x * 2u;
        scratch_out[off] = bitcast<u32>(wg_reduce[0]);
        scratch_out[off + 1u] = wg_idx[0];
    }
}

@compute @workgroup_size(64)
fn greedy_feedback(@builtin(local_invocation_index) tid: u32) {
    var best = -3.402823466e+38;
    var index = 0xffffffffu;
    for (var i = tid; i < U.p3; i += 64u) {
        let off = U.p9 + i * 2u;
        let score = bitcast<f32>(scratch_out[off]);
        let candidate = scratch_out[off + 1u];
        if (score > best || (score == best && candidate < index)) { best = score; index = candidate; }
    }
    greedy_reduce(best, index, tid);
    if (tid == 0u) {
        let next = scratch_out[0] + 1u;
        scratch_out[0] = next;
        let id = select(wg_idx[0], 0u, wg_idx[0] == 0xffffffffu);
        scratch_out[next] = id;
        if (next < U.p8) {
            // IDs and positions fit in the low word for I32 and I64.
            arena[U.p5] = id;
            if (U.p10 != 0u) { arena[U.p5 + 1u] = 0u; }
            if (U.p7 != 0u) { arena[U.p6] += 1u; }
        }
    }
}

// Partition logits by token ID and compact all scores at or above the
// smallest partition maximum. With at least k partitions, these include
// the full top k. For larger draws, summarize the remaining scores as
// counts and raw extrema. This entry-point family uses the scratch
// binding atomically because multiple workgroups append in parallel.
var<workgroup> sample_max: array<u32, ${SAMPLE_LANES}>;
@group(0) @binding(5) var<storage, read_write> sample_words: array<atomic<u32>>;

fn sample_bits(i: u32) -> u32 {
    if (U.p4 == 0u) { return arena[U.p1 + U.p2 + i]; }
    return bitcast<u32>(arena_load(U.p1, U.p2 + i, 1u));
}

fn sample_key(x: u32) -> u32 {
    return select(x ^ 0x80000000u, ~x, x >= 0x80000000u);
}

@compute @workgroup_size(${SAMPLE_LANES})
fn sample_maxima(@builtin(global_invocation_id) gid: vec3<u32>,
                 @builtin(num_workgroups) grid: vec3<u32>,
                 @builtin(local_invocation_index) tid: u32) {
    var best = 0u;
    var invalid = false;
    for (var i = gid.x; i < U.p0; i += grid.x * ${SAMPLE_LANES}u) {
        let x = sample_bits(i);
        invalid = invalid || (x & 0x7f800000u) == 0x7f800000u;
        best = max(best, sample_key(x));
    }
    if (invalid) { atomicStore(&sample_words[0], U.p5 + 1u); }
    atomicMax(&sample_words[U.p6 + tid], best);
}

@compute @workgroup_size(${SAMPLE_LANES})
fn sample_candidates(@builtin(global_invocation_id) gid: vec3<u32>,
                     @builtin(num_workgroups) grid: vec3<u32>,
                     @builtin(local_invocation_index) tid: u32) {
    sample_max[tid] = atomicLoad(&sample_words[U.p6 + tid]);
    workgroupBarrier();
    for (var s = ${SAMPLE_LANES / 2}u; s > 0u; s >>= 1u) {
        if (tid < s) {
            let a = sample_max[tid];
            let b = sample_max[tid + s];
            sample_max[tid] = select(min(a, b), max(a, b), s >= U.p3);
        }
        workgroupBarrier();
    }
    let bound = sample_max[0];
    let raw = select(~bound, bound ^ 0x80000000u, bound >= 0x80000000u);
    for (var i = gid.x; i < U.p0; i += grid.x * ${SAMPLE_LANES}u) {
        let x = sample_bits(i);
        if (sample_key(x) >= bound) {
            let j = atomicAdd(&sample_words[0], 1u);
            if (j < U.p5) {
                atomicStore(&sample_words[2u * j + 2u], i);
                atomicStore(&sample_words[2u * j + 3u], x);
            }
        } else if (U.p7 != 0u) {
            // The hash is only a locality hint. Save the exact extremal
            // float bits, so no shader approximation can narrow a bound.
            let h = (bitcast<f32>(raw) - bitcast<f32>(x)) * U.f0;
            let j = U.p7 + 3u * min(u32(h), ${MASS_BUCKETS - 1}u);
            atomicAdd(&sample_words[j], 1u);
            atomicMax(&sample_words[j + 1u], sample_key(x));
            atomicMax(&sample_words[j + 2u], ~sample_key(x));
        }
    }
    if (gid.x == 0u) {
        atomicStore(&sample_words[1], raw);
    }
}

// Preserve the 64-lane tree order while reducing synchronization from
// seven barriers to two. A caller reusing wg_reduce must synchronize first.
fn sum8(off: u32, stride: u32) -> f32 {
    let a = wg_reduce[off] + wg_reduce[off + 4u * stride];
    let b = wg_reduce[off + stride] + wg_reduce[off + 5u * stride];
    let c = wg_reduce[off + 2u * stride] + wg_reduce[off + 6u * stride];
    let d = wg_reduce[off + 3u * stride] + wg_reduce[off + 7u * stride];
    return (a + c) + (b + d);
}

fn sum64(tid: u32, partial: f32) -> f32 {
    if (tid < 64u) { wg_reduce[tid] = partial; }
    workgroupBarrier();
    if (tid < 8u) { wg_reduce[tid] = sum8(tid, 8u); }
    workgroupBarrier();
    return sum8(0u, 1u);
}

// 1. layer_norm: p0=M, p1=D, p2=in_wOff, p3=out_wOff, p4=has_weight, p5=has_bias, p6=in_f16, f0=eps
@compute @workgroup_size(64)
fn layer_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * U.p7 + wg.x;
    let M = U.p0;
    let D = U.p1;
    if (row >= M) { return; }
    let tid = lid.x;
    let row_base = row * D;
    let in_f16 = U.p6;

    var sum: f32 = 0.0;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        sum = sum + arena_load(U.p2, row_base + j, in_f16);
    }
    let total_sum = sum64(tid, sum);
    let mean = total_sum / f32(D);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        let d = arena_load(U.p2, row_base + j, in_f16) - mean;
        vsum = vsum + d * d;
    }
    let total_vsum = sum64(tid, vsum);
    let inv_std = inverseSqrt(total_vsum / f32(D) + U.f0);
    let has_w = U.p4 != 0u;
    let has_b = U.p5 != 0u;

    for (var j: u32 = tid; j < D; j = j + 64u) {
        var v = (arena_load(U.p2, row_base + j, in_f16) - mean) * inv_std;
        if (has_w) { v = v * ld_w0_f32(j); }
        if (has_b) { v = v + ld_w1_f32(j); }
        arena_store_f32(U.p3, row_base + j, v);
    }
}

// Load wide rows in parallel and keep them in workgroup memory through
// both reductions. Preserve the 64-lane summation order of the small path.
// Specializing aligned, cacheable row widths lets the shader compiler
// eliminate the second chunk and the dynamic reduction bounds.
override NORM_WIDTH: u32 = 0u;
var<workgroup> norm_row: array<f32, 2048>;

fn norm_load4(base: u32, j: u32, half: u32) -> vec4<f32> {
    return vec4<f32>(arena_load(base, j, half), arena_load(base, j + 256u, half),
                     arena_load(base, j + 512u, half), arena_load(base, j + 768u, half));
}

fn norm_weight4(j: u32) -> vec4<f32> {
    return vec4<f32>(ld_w0_f32(j), ld_w0_f32(j + 256u), ld_w0_f32(j + 512u), ld_w0_f32(j + 768u));
}

fn norm_store4(base: u32, j: u32, x: vec4<f32>) {
    arena_store_f32(base, j, x.x);
    arena_store_f32(base, j + 256u, x.y);
    arena_store_f32(base, j + 512u, x.z);
    arena_store_f32(base, j + 768u, x.w);
}

fn row_moment(base: u32, tid: u32, layer: bool, variance: bool, mean: f32) -> f32 {
    let D = select(U.p1, NORM_WIDTH, NORM_WIDTH != 0u);
    let residual = select(U.p5 != 0u, U.p12 != 0u && !variance, layer);
    var sum = 0.0;
    for (var start = 0u; start < D; start += 2048u) {
        let count = min(2048u, D - start);
        if (!layer || !variance || D > 2048u) {
            var j = tid;
            for (; j + 768u < count; j += 1024u) {
                let i = base + start + j;
                var x: vec4<f32>;
                if (residual) {
                    x = norm_load4(U.p8, i, 0u) + U.f1 * norm_load4(U.p9, i, 0u);
                    norm_store4(U.p2, i, x);
                } else {
                    x = norm_load4(U.p2, i, U.p6);
                }
                norm_row[j] = x.x;
                norm_row[j + 256u] = x.y;
                norm_row[j + 512u] = x.z;
                norm_row[j + 768u] = x.w;
            }
            for (; j < count; j += 256u) {
                let i = base + start + j;
                var x: f32;
                if (residual) {
                    x = bitcast<f32>(arena[U.p8 + i]) + U.f1 * bitcast<f32>(arena[U.p9 + i]);
                    arena[U.p2 + i] = bitcast<u32>(x);
                } else {
                    x = arena_load(U.p2, i, U.p6);
                }
                norm_row[j] = x;
            }
            workgroupBarrier();
        }
        if (tid < 64u) {
            for (var j = tid; j < count; j += 64u) {
                let x = norm_row[j] - mean;
                sum += select(x, x * x, variance);
            }
        }
        if (D > 2048u) { workgroupBarrier(); }
    }
    return sum64(tid, sum);
}

fn cached_norm(wg: vec3<u32>, tid: u32, layer: bool) {
    let row = wg.y * U.p7 + wg.x;
    if (row >= U.p0) { return; }
    let D = select(U.p1, NORM_WIDTH, NORM_WIDTH != 0u);
    let base = row * D;
    var mean = 0.0;
    if (layer) {
        mean = row_moment(base, tid, true, false, 0.0) / f32(D);
        workgroupBarrier();
    }
    let inv = inverseSqrt(row_moment(base, tid, layer, true, mean) / f32(D) + U.f0);
    var dst_base = base;
    if (U.p10 != 0u) {
        dst_base = (((row / U.p11) / U.p10 * U.p11 + row % U.p11) * U.p10 + row / U.p11 % U.p10) * D;
    }
    var j = tid;
    for (; j + 768u < D; j += 1024u) {
        var v: vec4<f32>;
        if (D <= 2048u) {
            v = vec4<f32>(norm_row[j], norm_row[j + 256u], norm_row[j + 512u], norm_row[j + 768u]);
        } else { v = norm_load4(U.p2, base + j, U.p6); }
        v = (v - vec4<f32>(mean)) * inv;
        if (U.p4 != 0u) { v *= norm_weight4(j); }
        if (layer && U.p5 != 0u) {
            v += vec4<f32>(ld_w1_f32(j), ld_w1_f32(j + 256u), ld_w1_f32(j + 512u), ld_w1_f32(j + 768u));
        }
        norm_store4(U.p3, dst_base + j, v);
    }
    for (; j < D; j += 256u) {
        var x: f32;
        if (D <= 2048u) { x = norm_row[j]; }
        else { x = arena_load(U.p2, base + j, U.p6); }
        var v = (x - mean) * inv;
        if (U.p4 != 0u) { v *= ld_w0_f32(j); }
        if (layer && U.p5 != 0u) { v += ld_w1_f32(j); }
        arena_store_f32(U.p3, dst_base + j, v);
    }
}

@compute @workgroup_size(256)
fn layer_norm_cached(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    cached_norm(wg, tid, true);
}

@compute @workgroup_size(256)
fn rms_norm_cached(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    cached_norm(wg, tid, false);
}

fn rotary_phase(pair: u32, pos: u32, dim: u32, theta: f32, flags: u32, after_norm: bool) -> vec2<f32> {
    if ((flags & 4u) != 0u) {
        let i = pos * (dim >> 1u) + pair;
        if (after_norm) { return vec2<f32>(ld_w1_f32(i), ld_w2_f32(i)); }
        return vec2<f32>(ld_w0_f32(i), ld_w1_f32(i));
    }
    let angle = f32(pos) * exp(-2.0 * f32(pair) / f32(dim) * log(theta));
    return vec2<f32>(cos(angle), sin(angle));
}

// 2. rms_norm: p0=M, p1=D, p2=in_wOff, p3=out_wOff, p4=has_weight, p6=in_f16, p7=gridX, f0=eps
// p5 optionally adds p8 + f1*p9 into p2. p10,p11 optionally swap the two inner row axes.
// With RoPE, p8=T, p9=H, p12=rotary_dim, p13=offset, p14=position,
// p15=flags | position_dtype << 5, f1=theta. RoPE never overwrites a residual.
fn rms_impl(wg: vec3<u32>, tid: u32, rotate: bool) {
    let row = wg.y * U.p7 + wg.x;
    let M = U.p0;
    let D = U.p1;
    if (row >= M) { return; }
    let row_base = row * D;
    let in_f16 = U.p6;

    var vsum: f32 = 0.0;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        var x: f32;
        if (!rotate && U.p5 != 0u) {
            let i = row_base + j;
            x = bitcast<f32>(arena[U.p8 + i]) + U.f1 * bitcast<f32>(arena[U.p9 + i]);
            // Each invocation reads back precisely its own elements.
            arena[U.p2 + i] = bitcast<u32>(x);
        } else {
            x = arena_load(U.p2, row_base + j, in_f16);
        }
        vsum = vsum + x * x;
    }
    let total_vsum = sum64(tid, vsum);
    let inv_rms = inverseSqrt(total_vsum / f32(D) + U.f0);
    var dst_base = row_base;
    if (U.p10 != 0u) {
        dst_base = (((row / U.p11) / U.p10 * U.p11 + row % U.p11) * U.p10 + row / U.p11 % U.p10) * D;
    }
    let has_w = U.p4 != 0u;
    var tail = 0u;
    if (rotate) {
        let dim = U.p12;
        tail = dim;
        let interleaved = (U.p15 & 1u) != 0u;
        let r = dst_base / D;
        var pos = U.p13 + select(r, r / U.p9, (U.p15 & 2u) != 0u) % U.p8;
        if ((U.p15 & 16u) != 0u) {
            pos += u32(max(0, load_index_i32(U.p14, 0u, U.p15 >> 5u, 0u)));
        }
        for (var pair = tid; pair < dim / 2u; pair += 64u) {
            let d0 = select(pair, pair * 2u, interleaved);
            let d1 = d0 + select(dim / 2u, 1u, interleaved);
            var x0 = arena_load(U.p2, row_base + d0, in_f16) * inv_rms;
            var x1 = arena_load(U.p2, row_base + d1, in_f16) * inv_rms;
            if (has_w) {
                x0 *= ld_w0_f32(d0);
                x1 *= ld_w0_f32(d1);
            }
            let cs = rotary_phase(pair, pos, dim, U.f1, U.p15, true);
            arena_store_f32(U.p3, dst_base + d0, x0 * cs.x - x1 * cs.y);
            arena_store_f32(U.p3, dst_base + d1, x1 * cs.x + x0 * cs.y);
        }
    }
    for (var j = tid + tail; j < D; j += 64u) {
        var v = arena_load(U.p2, row_base + j, in_f16) * inv_rms;
        if (has_w) { v = v * ld_w0_f32(j); }
        arena_store_f32(U.p3, dst_base + j, v);
    }
}

@compute @workgroup_size(64)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    rms_impl(wg, tid, false);
}

@compute @workgroup_size(64)
fn rms_rope(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    rms_impl(wg, tid, true);
}

fn qk_weight(i: u32, key: bool) -> f32 {
    if (key) { return ld_w1_f32(i); }
    return ld_w0_f32(i);
}

fn qk_store(i: u32, value: f32, key: bool) {
    if (key) { scratch_out[i] = bitcast<u32>(value); }
    else { arena[i] = bitcast<u32>(value); }
}

// Joint Q/K RMSNorm and RoPE. P6 is the ring cursor for replay. When
// flag 1024 is set, out_scratch holds the V input offset and the second
// half of scratch_out is the V ring. The query always stays in the arena.
// A long incoming chunk retains only its last capacity rows.
@compute @workgroup_size(64)
fn rms_rope_commit(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let global_row = wg.y * U.p7 + wg.x;
    if (global_row >= U.p0) { return; }
    let key = global_row >= U.p11;
    let row = select(global_row, global_row - U.p11, key);
    let D = U.p1;
    let H = select(U.p9, U.p10, key);
    let T = select(U.p8, U.extra, key);
    let transpose = (U.p15 & select(256u, 512u, key)) != 0u;
    let t = select(row % T, row / H % T, transpose);
    let bh = select(row / T, row / H / T * H + row % H, transpose);
    let x = select(U.p2, U.p4, key) + row * D;
    var dst = U.p3 + (bh * T + t) * D;
    if (key) {
        let skip = T - min(T, U.p5);
        if (t < skip) { return; }
        dst = (bh * U.p5 + (U.p6 + t - skip) % U.p5) * D;
        if ((U.p15 & 1024u) != 0u) {
            let src_row = select(bh * T + t, (bh / H * T + t) * H + bh % H, (U.p15 & 2048u) != 0u);
            let value_dst = arrayLength(&scratch_out) / 2u + dst;
            for (var j = tid; j < D; j += 64u) {
                scratch_out[value_dst + j] = arena[U.out_scratch + src_row * D + j];
            }
        }
    }
    var vsum = 0.0;
    for (var j = tid; j < D; j += 64u) {
        let v = bitcast<f32>(arena[x + j]);
        vsum += v * v;
    }
    let inv = inverseSqrt(sum64(tid, vsum) / f32(D) + U.f0);
    var pos = U.p13 + t;
    if ((U.p15 & 16u) != 0u) {
        pos += u32(max(0, load_index_i32(U.p14, 0u, (U.p15 >> 5u) & 7u, 0u)));
    }
    let dim = U.p12;
    let interleaved = (U.p15 & 1u) != 0u;
    for (var pair = tid; pair < dim / 2u; pair += 64u) {
        let d0 = select(pair, 2u * pair, interleaved);
        let d1 = d0 + select(dim / 2u, 1u, interleaved);
        let a = bitcast<f32>(arena[x + d0]) * inv * qk_weight(d0, key);
        let b = bitcast<f32>(arena[x + d1]) * inv * qk_weight(d1, key);
        let cs = rotary_phase(pair, pos, dim, U.f1, 0u, false);
        qk_store(dst + d0, a * cs.x - b * cs.y, key);
        qk_store(dst + d1, b * cs.x + a * cs.y, key);
    }
    for (var j = dim + tid; j < D; j += 64u) {
        qk_store(dst + j, bitcast<f32>(arena[x + j]) * inv * qk_weight(j, key), key);
    }
}

fn projection_value(i: u32) -> f32 {
    let y = apply_act_f32(arena_load(U.p1, i, U.p2), U.p3);
    if (U.p4 != 0u) { return arena_load(U.p5, i, U.p6) + U.f0 * y; }
    return y;
}

@compute @workgroup_size(64)
fn projection_epilogue(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let word = gid.y * grid.x * 64u + gid.x;
    let i = word << U.p2;
    if (i >= U.p0) { return; }
    let x = projection_value(i);
    if (U.p2 != 0u) {
        var y = 0.0;
        if (i + 1u < U.p0) { y = projection_value(i + 1u); }
        arena[U.p1 + word] = pack2x16float(vec2<f32>(x, y));
    } else {
        arena[U.p1 + word] = bitcast<u32>(x);
    }
}

// 3. unary_op: p0=N, p1=in_wOff, p2=out_wOff,
//    p3=mode (0=silu,1=gelu_exact,2=gelu_tanh,3=relu,4=scale,5=neg,6=exp,7=log,8=sqrt,9=tanh,10=sigmoid,11=pow_scalar),
//    p6=in_f16, f0=alpha/exponent
@compute @workgroup_size(64)
fn unary_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let x = arena_load(U.p1, i, U.p6);
    var y: f32 = x;
    let m = U.p3;
    if (m <= 3u) {
        y = apply_act_f32(x, m);
    } else if (m == 4u) {
        y = x * U.f0 + U.f1;
    } else if (m == 5u) {
        y = -x;
    } else if (m == 6u) {
        y = exp(x);
    } else if (m == 7u) {
        y = log(x);
    } else if (m == 8u) {
        y = sqrt(x);
    } else if (m == 9u) {
        y = tanh(x);
    } else if (m == 10u) {
        y = 1.0 / (1.0 + exp(-x));
    } else if (m == 11u) {
        y = safe_pow(x, U.f0);
    }
    arena_store_f32(U.p2, i, y);
}

// 4. binary_op: General 4D broadcasting + fast flat path
//    p0=N, p1=in0_wOff, p2=in1_wOff, p3=out_wOff,
//    p4=mode (0=add/res_add,1=mul,2=sub,3=div,4=pow) | (in0_f16<<8) | (in1_f16<<9) | (fast_flat<<10),
//    p5=outD1, p6=outD2, p7=outD3, p8..p11=aS0..aS3, p12..p15=bS0..bS3, f0=alpha
@compute @workgroup_size(64)
fn binary_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let mode = U.p4 & 0xFFu;
    let in0_f16 = (U.p4 >> 8u) & 1u;
    let in1_f16 = (U.p4 >> 9u) & 1u;
    let fast_flat = ((U.p4 >> 10u) & 1u) != 0u;

    var ia: u32 = i;
    var ib: u32 = i;
    if (!fast_flat) {
        var rem = i;
        let c3 = rem % U.p7; rem = rem / U.p7;
        let c2 = rem % U.p6; rem = rem / U.p6;
        let c1 = rem % U.p5; rem = rem / U.p5;
        let c0 = rem;
        ia = c0 * U.p8 + c1 * U.p9 + c2 * U.p10 + c3 * U.p11;
        ib = c0 * U.p12 + c1 * U.p13 + c2 * U.p14 + c3 * U.p15;
    }

    let a = arena_load(U.p1, ia, in0_f16);
    let b = arena_load(U.p2, ib, in1_f16);
    var y: f32 = 0.0;
    if (mode == 0u) {
        y = a + U.f0 * b;
    } else if (mode == 1u) {
        y = a * b;
    } else if (mode == 2u) {
        y = a - b;
    } else if (mode == 3u) {
        y = a / b;
    } else if (mode == 5u) {
        y = (a / (1.0 + exp(-a))) * b;
    } else if (mode == 6u) {
        y = a * (b / (1.0 + exp(-b)));
    } else if (mode == 7u) {
        y = U.f0 * a + b;
    } else {
        y = safe_pow(a, b);
    }
    arena_store_f32(U.p3, i, y);
}

// 5. cast_op: p0=N, p1=in_wOff, p2=out_wOff, p3=mode
//    mode=0: arena F32 -> arena F16 (pair-threaded, zero races)
//    mode=1: arena F16 -> arena F32
//    mode=2: arena F32/I32 -> arena F32/I32 (1 word/elem)
//    mode=3: arena F16 -> arena F16 (word copy)
//    mode=4: w0 F32 -> arena F16 (pair-threaded post-cast for F16 outputs)
//    mode=5: arena I64 -> arena I64 (2 words/elem)
@compute @workgroup_size(64)
fn cast_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    let N = U.p0;
    if (U.p3 == 0u) {
        let e0 = i * 2u;
        if (e0 >= N) { return; }
        let f0 = bitcast<f32>(arena[U.p1 + e0]);
        let f1 = select(0.0, bitcast<f32>(arena[U.p1 + e0 + 1u]), e0 + 1u < N);
        arena[U.p2 + i] = pack2x16float(vec2<f32>(f0, f1));
    } else if (U.p3 == 1u) {
        if (i >= N) { return; }
        let p = unpack2x16float(arena[U.p1 + (i >> 1u)]);
        let v = select(p.x, p.y, (i & 1u) != 0u);
        arena[U.p2 + i] = bitcast<u32>(v);
    } else if (U.p3 == 2u) {
        if (i >= N) { return; }
        arena[U.p2 + i] = arena[U.p1 + i];
    } else if (U.p3 == 3u) {
        let words = (N + 1u) >> 1u;
        if (i >= words) { return; }
        arena[U.p2 + i] = arena[U.p1 + i];
    } else if (U.p3 == 4u) {
        let e0 = i * 2u;
        if (e0 >= N) { return; }
        let f0 = ld_w0_f32(U.p1 + e0);
        let f1 = select(0.0, ld_w0_f32(U.p1 + e0 + 1u), e0 + 1u < N);
        arena[U.p2 + i] = pack2x16float(vec2<f32>(f0, f1));
    } else if (U.p3 == 5u) {
        let words = N * 2u;
        if (i >= words) { return; }
        arena[U.p2 + i] = arena[U.p1 + i];
    }
}

// A short dot product is cheaper in one lane than a workgroup reduction.
@compute @workgroup_size(64)
fn dense_short_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let id = gid.y * grid.x * 64u + gid.x;
    if (id >= U.p0 * U.p1) { return; }
    let n = id % U.p1;
    let x = (id / U.p1) * U.p2;
    var acc = 0.0;
    for (var k = 0u; k < U.p2; k++) {
        acc = fma(arena_load(U.p3, x + k, U.p6), ld_w0_f32(n * U.p2 + k), acc);
    }
    if (U.p5 != 0u) { acc += ld_w1_f32(n); }
    arena_store_f32(U.p4, id, acc);
}

// 6. dense_linear: p0=M, p1=N, p2=K, p3=in_wOff, p4=out_wOff, p5=has_bias, p6=in_f16, p7=accum
@compute @workgroup_size(64)
fn dense_linear(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.z * 32768u + wg.x;
    let m = wg.y;
    if (n >= U.p1 || m >= U.p0) { return; }
    let K = U.p2;
    let tid = lid.x;
    let x_base = m * K;
    let w_base = n * K;
    let in_f16 = U.p6;

    var acc: f32 = 0.0;
    for (var j: u32 = tid; j < K; j = j + 64u) {
        acc = fma(arena_load(U.p3, x_base + j, in_f16), ld_w0_f32(w_base + j), acc);
    }
    let total_acc = sum64(tid, acc);
    if (tid == 0u) {
        var total = total_acc;
        if (U.p5 != 0u) { total = total + ld_w1_f32(n); }
        let out_idx = m * U.p1 + n;
        if (U.p7 != 0u) {
            var prev: f32 = 0.0;
            if (U.out_scratch != 0u) {
                prev = bitcast<f32>(scratch_out[U.p4 + out_idx]);
            } else {
                prev = bitcast<f32>(arena[U.p4 + out_idx]);
            }
            total = total + prev;
        }
        arena_store_f32(U.p4, out_idx, total);
    }
}

// 8. matmul_op: 2D/3D/4D batched matmul with transpose_a, transpose_b, scale, and F16 inputs
//    p0=M, p1=N, p2=K, p3=flags, p4=B1, p5=a_wOff, p6=b_wOff, p7=out_wOff
//    p8..11=batch strides, p12..15=A row/column and B row/column strides, f0=scale
fn matrix_row(batch: u32, m: u32) -> u32 {
    if ((U.p3 & 4u) != 0u) { return (batch / U.p4 * U.p0 + m) * U.p4 + batch % U.p4; }
    return batch * U.p0 + m;
}

@compute @workgroup_size(8, 8, 1)
fn matmul_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    let m = gid.y;
    let batch = gid.z;
    let M = U.p0;
    let N = U.p1;
    let K = U.p2;
    let B1 = U.p4;
    if (n >= N || m >= M) { return; }

    let b0 = batch / B1;
    let b1 = batch % B1;
    let a_base = b0 * U.p8 + b1 * U.p9;
    let b_base = b0 * U.p10 + b1 * U.p11;
    let a_f16 = U.p3 & 1u;
    let b_f16 = (U.p3 >> 1u) & 1u;

    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        let a_idx = a_base + m * U.p12 + k * U.p13;
        let b_idx = b_base + k * U.p14 + n * U.p15;
        acc = fma(arena_load(U.p5, a_idx, a_f16), arena_load(U.p6, b_idx, b_f16), acc);
    }
    let out_idx = matrix_row(batch, m) * N + n;
    arena_store_f32(U.p7, out_idx, acc * U.f0);
}

// Multiple LICM projections may use the same activation. Compare the
// actual words once per distinct input and remember both M*K and K.
@compute @workgroup_size(64)
fn licm_compare(@builtin(global_invocation_id) gid: vec3<u32>) {
    var changed = 0u;
    for (var i = gid.x; i < U.p0; i += U.p3) {
        let at = 3u + U.p3 + i;
        let x = arena[U.p2 + i];
        changed |= x ^ scratch_out[at];
        scratch_out[at] = x;
    }
    scratch_out[3u + gid.x] = changed;
}

@compute @workgroup_size(64)
fn licm_finish(@builtin(local_invocation_index) tid: u32) {
    var changed = 0u;
    for (var i = tid; i < U.p3; i += 64u) { changed |= scratch_out[3u + i]; }
    wg_idx[tid] = changed;
    workgroupBarrier();
    for (var s = 32u; s > 0u; s >>= 1u) {
        if (tid < s) { wg_idx[tid] |= wg_idx[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        scratch_out[0] = wg_idx[0] | (scratch_out[1] ^ U.p0) | (scratch_out[2] ^ U.p1);
        scratch_out[1] = U.p0;
        scratch_out[2] = U.p1;
    }
}

// One 4x4 register block per workgroup. Lanes span K, then perform the
// 64-way tree reduction in two stages with disjoint sets of eight vectors.
var<workgroup> mm_sums: array<vec4<f32>, 256>;

fn mm_reduce8(off: u32, stride: u32) -> vec4<f32> {
    let a = mm_sums[off] + mm_sums[off + 4u * stride];
    let b = mm_sums[off + stride] + mm_sums[off + 5u * stride];
    let c = mm_sums[off + 2u * stride] + mm_sums[off + 6u * stride];
    let d = mm_sums[off + 3u * stride] + mm_sums[off + 7u * stride];
    return (a + c) + (b + d);
}

// Flags 8,16 select a dense weight matrix in w0 with an optional bias in w1.
// Flag 32 enables the input comparison for a retained LICM projection.
fn matmul_tile(wg: vec3<u32>, tid: u32) {
    let M = U.p0;
    let N = U.p1;
    let K = U.p2;
    let m = wg.y * 4u;
    let n = wg.x * 4u;
    if (m >= M || n >= N) { return; }
    let b0 = wg.z / U.p4;
    let b1 = wg.z % U.p4;
    let a_f16 = U.p3 & 1u;
    let b_f16 = (U.p3 >> 1u) & 1u;
    let rows = min(vec4<u32>(m) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(M - 1u));
    let cols = min(vec4<u32>(n) + vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(N - 1u));
    let a_base = vec4<u32>(b0 * U.p8 + b1 * U.p9) + rows * U.p12;
    let b_base = vec4<u32>(b0 * U.p10 + b1 * U.p11) + cols * U.p15;
    var c0 = vec4<f32>(0.0);
    var c1 = vec4<f32>(0.0);
    var c2 = vec4<f32>(0.0);
    var c3 = vec4<f32>(0.0);
    for (var k = tid; k < K; k += 64u) {
        let a = a_base + vec4<u32>(k * U.p13);
        let b = b_base + vec4<u32>(k * U.p14);
        var v: vec4<f32>;
        if ((U.p3 & 8u) != 0u) {
            v = vec4<f32>(ld_w0_f32(b.x), ld_w0_f32(b.y), ld_w0_f32(b.z), ld_w0_f32(b.w));
        } else {
            v = vec4<f32>(arena_load(U.p6, b.x, b_f16), arena_load(U.p6, b.y, b_f16),
                          arena_load(U.p6, b.z, b_f16), arena_load(U.p6, b.w, b_f16));
        }
        c0 = fma(vec4<f32>(arena_load(U.p5, a.x, a_f16)), v, c0);
        c1 = fma(vec4<f32>(arena_load(U.p5, a.y, a_f16)), v, c1);
        c2 = fma(vec4<f32>(arena_load(U.p5, a.z, a_f16)), v, c2);
        c3 = fma(vec4<f32>(arena_load(U.p5, a.w, a_f16)), v, c3);
    }
    mm_sums[tid] = c0;
    mm_sums[tid + 64u] = c1;
    mm_sums[tid + 128u] = c2;
    mm_sums[tid + 192u] = c3;
    workgroupBarrier();
    if (tid < 32u) {
        let off = (tid >> 3u) * 64u + (tid & 7u);
        mm_sums[off] = mm_reduce8(off, 8u);
    }
    workgroupBarrier();
    if (tid < 4u && m + tid < M) {
        let acc = mm_reduce8(tid * 64u, 1u);
        let dst = matrix_row(wg.z, m + tid) * N + n;
        for (var j = 0u; j < 4u && n + j < N; j++) {
            var value = acc[j] * U.f0;
            if ((U.p3 & 16u) != 0u) { value += ld_w1_f32(n + j); }
            arena_store_f32(U.p7, dst + j, value);
        }
    }
}

@compute @workgroup_size(64)
fn matmul_tiled_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32,
                   @builtin(num_workgroups) grid: vec3<u32>) {
    if ((U.p3 & 32u) == 0u) {
        matmul_tile(wg, tid);
        return;
    }
    // A retained projection usually sees the same input. Bound the
    // number of workgroups that need to check its comparison result.
    if (tid == 0u) { wg_idx[0] = w2[0]; }
    if (workgroupUniformLoad(&wg_idx[0]) == 0u) { return; }
    for (var row = wg.y; row * 4u < U.p0; row += grid.y) {
        matmul_tile(vec3<u32>(wg.x, row, wg.z), tid);
        workgroupBarrier();
    }
}

fn sdpa_load_k(i: u32, half_data: u32) -> f32 {
    if (U.p13 == 0u) { return arena_load(U.p8, i, half_data); }
    if (half_data == 0u) { return ld_w1_f32(i); }
    let pair = unpack2x16float(w1[i >> 1u]);
    return select(pair.x, pair.y, (i & 1u) != 0u);
}

fn sdpa_load_v(i: u32, half_data: u32) -> f32 {
    if (U.p14 == 0u) { return arena_load(U.p9, i, half_data); }
    if (half_data == 0u) { return ld_w2_f32(i); }
    let pair = unpack2x16float(w2[i >> 1u]);
    return select(pair.x, pair.y, (i & 1u) != 0u);
}

// Compute 16 query-key dots together. The eight lanes for one key do
// the first three stages of the 64-way reduction in registers. Keep the
// same pairings as the general path and normalize a tile at a time.
override SDPA_TAIL: bool = false;
var<workgroup> sdpa_tile: array<f32, 256>;
var<workgroup> sdpa_weight: array<f32, 256>;

// Register folds preserve the shared-memory tree's order. Up to sixteen
// stripes need a single exchange for either the maximum or the sum.
fn stripe_fold8(i: u32, s: u32, maximum: bool) -> f32 {
    let x = vec4<f32>(sdpa_tile[i], sdpa_tile[i + s], sdpa_tile[i + 2u*s], sdpa_tile[i + 3u*s]);
    let y = vec4<f32>(sdpa_tile[i + 4u*s], sdpa_tile[i + 5u*s], sdpa_tile[i + 6u*s], sdpa_tile[i + 7u*s]);
    if (maximum) {
        let z = max(x, y);
        let p = max(z.xy, z.zw);
        return max(p.x, p.y);
    }
    let z = x + y;
    let p = z.xy + z.zw;
    return p.x + p.y;
}

fn stripe_fold16(maximum: bool) -> f32 {
    let x = stripe_fold8(0u, 2u, maximum);
    let y = stripe_fold8(1u, 2u, maximum);
    return select(x + y, max(x, y), maximum);
}

fn stripe_reduce(tid: u32, x: f32, maximum: bool) -> f32 {
    sdpa_tile[tid] = x;
    workgroupBarrier();
    if (U.p12 > 16u) {
        if (tid < 16u) { sdpa_tile[tid] = stripe_fold8(tid, 16u, maximum); }
        workgroupBarrier();
    }
    return stripe_fold16(maximum);
}

fn tile_values(i: u32, stride: u32, first: u32, last: u32) -> vec4<f32> {
    let half = (U.p11 >> 5u) & 1u;
    let a = i + min(first, last) * stride;
    let b = i + min(first + 1u, last) * stride;
    let c = i + min(first + 2u, last) * stride;
    let d = i + min(first + 3u, last) * stride;
    if (U.p14 != 0u && half == 0u) {
        return vec4<f32>(ld_w2_f32(a), ld_w2_f32(b), ld_w2_f32(c), ld_w2_f32(d));
    }
    return vec4<f32>(sdpa_load_v(a, half), sdpa_load_v(b, half), sdpa_load_v(c, half), sdpa_load_v(d, half));
}

@compute @workgroup_size(128)
fn sdpa_tiled_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let tq = wg.x;
    let b = wg.y / U.p1;
    let hq = wg.y % U.p1;
    let hkv = hq / (U.p1 / U.p2);
    let bhkv = b * U.p2 + hkv;
    let Tq = U.p3;
    let Tkv = U.p4;
    let Dh = U.p5;
    let Dv = U.p6;
    if (tq >= Tq || b >= U.p0) { return; }

    let is_bthd = (U.p11 & 2u) != 0u;
    let q_f16 = (U.p11 >> 3u) & 1u;
    let k_f16 = (U.p11 >> 4u) & 1u;
    let row_ht = wg.y * Tq + tq;
    let row_th = (b * Tq + tq) * U.p1 + hq;
    let q_base = select(row_ht, row_th, is_bthd) * Dh;
    let out_base = select(row_ht, row_th, is_bthd != (U.p15 != 0u)) * Dv;
    var end = Tkv;
    if ((U.p11 & 1u) != 0u) {
        end = select(max(tq + Tkv + 1u, Tq) - Tq, min(tq + 1u, Tkv), (U.p11 & 128u) != 0u);
    }
    for (var j = tid; j < Dh; j += 128u) {
        wg_q[j] = arena_load(U.p7, q_base + j, q_f16);
    }
    workgroupBarrier();

    let lane = tid & 7u;
    var acc = 0.0;
    var m = -3.402823466e+38;
    var l = 0.0;
    let shards = max(U.p12, 1u);
    for (var base = wg.z * 16u; base < end; base += shards * 16u) {
        let tk = base + (tid >> 3u);
        let half = (U.p11 >> 5u) & 1u;
        let limit = min(16u, end - base);
        var stride = select(Dv, Dv * U.p2, is_bthd);
        var offset = select(bhkv * Tkv + base, (b * Tkv + base) * U.p2 + hkv, is_bthd) * Dv + tid;
        var contiguous = true;
        if (U.p14 != 0u) {
            let first = (U.p9 + base) % U.p14;
            contiguous = first + limit <= U.p14;
            stride = Dv + (Dv & half);
            offset = (bhkv * U.p14 + first) * stride + tid;
        }
        // Load V while K and Q are in flight. Clamp the final partial
        // stripe to the last valid key, so no stale cache slots are read.
        var v: array<vec4<f32>, 4>;
        if (tid < Dv && contiguous) {
            v[0] = tile_values(offset, stride, 0u, limit - 1u);
            v[1] = tile_values(offset, stride, 4u, limit - 1u);
            v[2] = tile_values(offset, stride, 8u, limit - 1u);
            v[3] = tile_values(offset, stride, 12u, limit - 1u);
        }
        var lo = vec4<f32>(0.0);
        var hi = vec4<f32>(0.0);
        if (tk < end) {
            var k_row = select(bhkv * Tkv + tk, (b * Tkv + tk) * U.p2 + hkv, is_bthd);
            if (U.p13 != 0u) { k_row = bhkv * U.p13 + (U.p8 + tk) % U.p13; }
            // Cached F16 rows are padded to whole words.
            let stride_k = select(Dh, Dh + (Dh & k_f16), SDPA_TAIL && U.p13 != 0u);
            let packed = select(Dh, Dh & ~63u, SDPA_TAIL);
            for (var j = lane; j < packed; j += 64u) {
                let k = k_row * stride_k + j;
                let q0 = vec4<f32>(wg_q[j], wg_q[j + 8u], wg_q[j + 16u], wg_q[j + 24u]);
                let q1 = vec4<f32>(wg_q[j + 32u], wg_q[j + 40u], wg_q[j + 48u], wg_q[j + 56u]);
                let k0 = vec4<f32>(sdpa_load_k(k, k_f16), sdpa_load_k(k + 8u, k_f16),
                                   sdpa_load_k(k + 16u, k_f16), sdpa_load_k(k + 24u, k_f16));
                let k1 = vec4<f32>(sdpa_load_k(k + 32u, k_f16), sdpa_load_k(k + 40u, k_f16),
                                   sdpa_load_k(k + 48u, k_f16), sdpa_load_k(k + 56u, k_f16));
                lo = fma(q0, k0, lo);
                hi = fma(q1, k1, hi);
            }
            // Finish partial head blocks with the same eight lanes.
            if (SDPA_TAIL) {
                for (var j = packed + lane; j < Dh; j += 8u) {
                    lo.x = fma(wg_q[j], sdpa_load_k(k_row * stride_k + j, k_f16), lo.x);
                }
            }
        }
        let four = lo + hi;
        let two = four.xy + four.zw;
        sdpa_weight[tid] = two.x + two.y;
        workgroupBarrier();
        if (tid < 16u) {
            let i = tid * 8u;
            let a = sdpa_weight[i] + sdpa_weight[i + 4u];
            let b0 = sdpa_weight[i + 1u] + sdpa_weight[i + 5u];
            let c = sdpa_weight[i + 2u] + sdpa_weight[i + 6u];
            let d = sdpa_weight[i + 3u] + sdpa_weight[i + 7u];
            let score = ((a + c) + (b0 + d)) * U.f0;
            sdpa_tile[tid] = select(-3.402823466e+38, score, base + tid < end);
        }
        workgroupBarrier();
        let next_m = max(m, stripe_fold16(true));
        if (tid < 16u) { sdpa_weight[tid] = select(0.0, exp(sdpa_tile[tid] - next_m), tid < limit); }
        workgroupBarrier();
        let alpha = exp(m - next_m);
        m = next_m;
        if (tid < Dv) {
            l *= alpha;
            acc *= alpha;
            if (contiguous) {
                for (var j = 0u; j < 4u; j++) {
                    let i = j * 4u;
                    let p = vec4<f32>(sdpa_weight[i], sdpa_weight[i + 1u], sdpa_weight[i + 2u], sdpa_weight[i + 3u]);
                    l += (p.x + p.y) + (p.z + p.w);
                    acc = fma(p.x, v[j].x, acc);
                    acc = fma(p.y, v[j].y, acc);
                    acc = fma(p.z, v[j].z, acc);
                    acc = fma(p.w, v[j].w, acc);
                }
            } else {
                for (var i = 0u; i < limit; i++) {
                    l += sdpa_weight[i];
                    let row = bhkv * U.p14 + (U.p9 + base + i) % U.p14;
                    acc = fma(sdpa_weight[i], sdpa_load_v(row * stride + tid, half), acc);
                }
            }
        }
        workgroupBarrier();
    }
    if (shards > 1u) {
        // A shard stores its unnormalized value vector, max and sum.
        let off = (row_ht * shards + wg.z) * (Dv + 2u);
        if (tid < Dv) { scratch_out[off + tid] = bitcast<u32>(acc); }
        if (tid == 0u) {
            scratch_out[off + Dv] = bitcast<u32>(m);
            scratch_out[off + Dv + 1u] = bitcast<u32>(l);
        }
    } else if (tid < Dv) {
        arena_store_f32(U.p10, out_base + tid, acc * (1.0 / max(1.0, l)));
    }
}

override DECODE_CACHED: bool = true;
override DECODE_INLINE: bool = false;
override DECODE_THREADS: u32 = 256;
var<workgroup> decode_sums: array<f32, DECODE_THREADS>;

// Fold RMS pairs in the same order as the 64-lane norm. Unused lanes
// of a short head retain workgroup memory's initial zero.
fn decode_squares(i: u32) -> vec4<f32> {
    let a = vec4<f32>(wg_q[i], wg_q[i + 8u], wg_q[i + 16u], wg_q[i + 24u]);
    let b = vec4<f32>(wg_q[i + 64u], wg_q[i + 72u], wg_q[i + 80u], wg_q[i + 88u]);
    return fma(b, b, a * a);
}

// Each stripe prepares both heads in shared memory. The first stripe of
// one query per GQA group writes the new cache row. All stripes read that
// row locally, so no workgroup waits for a cache write from another.
fn decode_prepare(head: u32, kv: u32, last: u32, tid: u32, shard: u32) {
    let save = shard == 0u && head % (U.p1 / U.p2) == 0u;
    let key = tid >= 64u;
    let lane = tid & 63u;
    let d = U.p5;
    // Each query element is read by the same invocation that may later
    // overwrite it. Keep rotary pairs in shared memory through the fold.
    if (tid < d) {
        wg_q[tid] = bitcast<f32>(arena[U.p7 + head * d + tid]);
        wg_q[tid + 128u] = bitcast<f32>(arena[U.p8 + kv * d + tid]);
    }
    workgroupBarrier();
    if (tid < 16u) {
        let i = (tid >> 3u) * 64u + tid % 8u;
        let j = (tid >> 3u) * 128u + tid % 8u;
        let z = decode_squares(j) + decode_squares(j + 32u);
        let p = z.xy + z.zw;
        sdpa_tile[i] = p.x + p.y;
    }
    workgroupBarrier();
    if (tid < 128u) {
        let ss = stripe_fold8(select(0u, 64u, key), 1u, false);
        let inv = inverseSqrt(ss / f32(d) + bitcast<f32>(U.p3));
        let rot = U.extra;
        let off = select(0u, 128u, key);
        if (lane < rot / 2u) {
            var pos = U.p14;
            if ((U.p11 & 16u) != 0u) {
                pos += u32(max(0, load_index_i32(U.p15, 0u, (U.p11 >> 5u) & 7u, 0u)));
            }
            let interleaved = (U.p11 & 1u) != 0u;
            let i = select(lane, lane * 2u, interleaved);
            let j = i + select(rot / 2u, 1u, interleaved);
            let a = wg_q[off + i] * inv * qk_weight(i, key);
            let b = wg_q[off + j] * inv * qk_weight(j, key);
            let cs = rotary_phase(lane, pos, rot, U.f1, 0u, false);
            wg_q[off + i] = a * cs.x - b * cs.y;
            wg_q[off + j] = b * cs.x + a * cs.y;
        }
        for (var j = rot + lane; j < d; j += 64u) {
            wg_q[off + j] = wg_q[off + j] * inv * qk_weight(j, key);
        }
    }
    workgroupBarrier();
    if (save && tid < d) {
        scratch_out[last + tid] = bitcast<u32>(wg_q[128u + tid]);
        scratch_out[arrayLength(&scratch_out) / 2u + last + tid] = arena[U.p9 + kv * d + tid];
    }
}

fn decode_q(i: u32) -> f32 {
    if (DECODE_INLINE) { return wg_q[i]; }
    return bitcast<f32>(arena[i]);
}

fn decode_k(i: u32) -> f32 {
    if (DECODE_INLINE) { return bitcast<f32>(scratch_out[i]); }
    if (DECODE_CACHED) { return ld_w1_f32(i); }
    return bitcast<f32>(arena[i]);
}

fn decode_v(i: u32) -> f32 {
    if (DECODE_INLINE) { return bitcast<f32>(scratch_out[arrayLength(&scratch_out) / 2u + i]); }
    if (DECODE_CACHED) { return ld_w2_f32(i); }
    return bitcast<f32>(arena[i]);
}

fn merge_decoded(a: vec3<f32>, b: vec3<f32>) -> vec3<f32> {
    let peak = max(a.x, b.x);
    let x = exp(a.x - peak);
    let y = exp(b.x - peak);
    return vec3<f32>(peak, x * a.y + y * b.y, fma(y, b.z, x * a.z));
}

fn decode_row(tid: u32, i: u32) -> vec3<f32> {
    return vec3<f32>(wg_reduce[i], wg_reduce[8u + i], decode_sums[tid + i * 128u]);
}

// The inline path binds K/V at scratch_out. Its private, unmaterialized
// rotary query is free for partial results until the following merge.
// Decode and merge produce F32 exclusively. Use out_scratch to pass its
// arena offset plus one, reserving zero for ordinary scratch storage.
fn save_partial(i: u32, value: f32) {
    if (DECODE_INLINE) { arena[U.out_scratch - 1u + i] = bitcast<u32>(value); }
    else { scratch_out[i] = bitcast<u32>(value); }
}

// One query and contiguous F32 keys and values permit direct addressing.
// Merge 16-key stripes in local memory before spilling partial results.
@compute @workgroup_size(DECODE_THREADS)
fn sdpa_decode_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    if (wg.y >= U.p0 * U.p1) { return; }
    let bhkv = wg.y / (U.p1 / U.p2);
    var kbase = select(U.p8 + bhkv * U.p4 * U.p5, (bhkv * U.p13 + U.p8) * U.p5, DECODE_CACHED);
    var vbase = select(U.p9 + bhkv * U.p4 * U.p6, (bhkv * U.p14 + U.p9) * U.p6, DECODE_CACHED);
    if (DECODE_INLINE) {
        kbase = bhkv * U.p13 * U.p5;
        vbase = kbase;
    }
    let last = kbase + (U.p4 - 1u) * U.p5;
    let dim = U.p5;
    let width = U.p6;
    let first = wg.z * (DECODE_THREADS / 8u);
    let tk = first + (tid >> 3u);
    let stripe = tid >> 7u;
    let col = tid & 127u;
    let stripe_first = first + stripe * 16u;
    let stripe_row = min(stripe_first, U.p4 - 1u);
    let tail = U.p4 - 1u - stripe_row;
    let limit = tail - select(0u, 1u, DECODE_INLINE && tail > 0u);
    let row = vbase + stripe_row * width + col;
    let raw = U.p9 + bhkv * width + col;
    var v: array<vec4<f32>, 4>;
    if (col < width && stripe_first + select(0u, 1u, DECODE_INLINE) < U.p4) {
        for (var i = 0u; i < 4u; i++) {
            let j = 4u * i;
            v[i] = vec4<f32>(
                decode_v(row + min(j, limit) * width), decode_v(row + min(j + 1u, limit) * width),
                decode_v(row + min(j + 2u, limit) * width), decode_v(row + min(j + 3u, limit) * width)
            );
        }
    }
    if (DECODE_INLINE) {
        if (col < width && stripe_first < U.p4 && tail < 16u) {
            let y = vec4<f32>(bitcast<f32>(arena[raw]));
            for (var i = 0u; i < 4u; i++) {
                let j = vec4<u32>(i * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
                v[i] = select(v[i], y, j == vec4<u32>(tail));
            }
        }
        decode_prepare(wg.y, bhkv, last, tid, wg.z);
    }
    var lo = vec4<f32>(0.0);
    var hi = vec4<f32>(0.0);
    if (tk < U.p4) {
        let packed = select(dim, dim & ~63u, SDPA_TAIL);
        for (var j = tid & 7u; j < packed; j += 64u) {
            let q = select(U.p7 + wg.y * dim, 0u, DECODE_INLINE) + j;
            let k = kbase + tk * dim + j;
            let q0 = vec4<f32>(decode_q(q), decode_q(q + 8u), decode_q(q + 16u), decode_q(q + 24u));
            let q1 = vec4<f32>(decode_q(q + 32u), decode_q(q + 40u), decode_q(q + 48u), decode_q(q + 56u));
            var k0: vec4<f32>;
            var k1: vec4<f32>;
            if (DECODE_INLINE && tk + 1u == U.p4) {
                let z = 128u + j;
                k0 = vec4<f32>(wg_q[z], wg_q[z + 8u], wg_q[z + 16u], wg_q[z + 24u]);
                k1 = vec4<f32>(wg_q[z + 32u], wg_q[z + 40u], wg_q[z + 48u], wg_q[z + 56u]);
            } else {
                k0 = vec4<f32>(decode_k(k), decode_k(k + 8u), decode_k(k + 16u), decode_k(k + 24u));
                k1 = vec4<f32>(decode_k(k + 32u), decode_k(k + 40u), decode_k(k + 48u), decode_k(k + 56u));
            }
            lo = fma(q0, k0, lo);
            hi = fma(q1, k1, hi);
        }
        if (SDPA_TAIL) {
            for (var j = packed + (tid & 7u); j < dim; j += 8u) {
                let q = U.p7 + wg.y * dim + j;
                lo.x = fma(decode_q(q), decode_k(kbase + tk * dim + j), lo.x);
            }
        }
    }
    let four = lo + hi;
    let two = four.xy + four.zw;
    decode_sums[tid] = two.x + two.y;
    workgroupBarrier();
    if (tid < DECODE_THREADS / 8u) {
        let i = tid * 8u;
        let a = decode_sums[i] + decode_sums[i + 4u];
        let b = decode_sums[i + 1u] + decode_sums[i + 5u];
        let c = decode_sums[i + 2u] + decode_sums[i + 6u];
        let d = decode_sums[i + 3u] + decode_sums[i + 7u];
        sdpa_tile[tid] = select(-3.402823466e+38, ((a + c) + (b + d)) * U.f0, first + tid < U.p4);
    }
    workgroupBarrier();
    let off = stripe * 16u;
    let m = max(stripe_fold8(off, 2u, true), stripe_fold8(off + 1u, 2u, true));
    if (col < 16u) {
        sdpa_weight[off + col] = select(0.0, exp(sdpa_tile[off + col] - m), stripe_first + col < U.p4);
    }
    workgroupBarrier();
    var l = 0.0;
    var acc = 0.0;
    if (col < width) {
        for (var i = 0u; i < 4u; i++) {
            let j = off + i * 4u;
            let p = vec4<f32>(sdpa_weight[j], sdpa_weight[j + 1u], sdpa_weight[j + 2u], sdpa_weight[j + 3u]);
            l += (p.x + p.y) + (p.z + p.w);
            acc = fma(p.x, v[i].x, acc);
            acc = fma(p.y, v[i].y, acc);
            acc = fma(p.z, v[i].z, acc);
            acc = fma(p.w, v[i].w, acc);
        }
    }
    decode_sums[tid] = acc;
    if (col == 0u) { wg_reduce[stripe] = m; wg_reduce[stripe + 8u] = l; }
    workgroupBarrier();
    if (tid < width) {
        var combined = merge_decoded(vec3<f32>(m, l, acc), decode_row(tid, 1u));
        if (DECODE_THREADS >= 512u) {
            combined = merge_decoded(combined, merge_decoded(decode_row(tid, 2u), decode_row(tid, 3u)));
        }
        let peak = combined.x;
        let sum = combined.y;
        let value = combined.z;
        if (U.p12 > 1u) {
            let dest = (wg.y * U.p12 + wg.z) * (width + 2u);
            save_partial(dest + tid, value);
            if (tid == 0u) {
                save_partial(dest + width, peak);
                save_partial(dest + width + 1u, sum);
            }
        } else {
            arena[U.p10 + wg.y * width + tid] = bitcast<u32>(value * (1.0 / max(1.0, sum)));
        }
    }
}

// Merge at most 128 independently normalized KV stripes per attention row.
@compute @workgroup_size(128)
fn sdpa_merge_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    // Inline decoding binds only the output slice at arena and aliases
    // the old query slice to scratch_out. Ordinary merges use the arena.
    let sliced = U.out_scratch != 0u;
    let queries = select(U.p3, 1u, sliced);
    let row = wg.y * queries + wg.x;
    let Dv = U.p6;
    let shards = U.p12;
    let off = row * shards * (Dv + 2u);
    var m = -3.402823466e+38;
    var l = 0.0;
    if (tid < shards) {
        let p = off + tid * (Dv + 2u) + Dv;
        m = bitcast<f32>(scratch_out[p]);
        l = bitcast<f32>(scratch_out[p + 1u]);
    }
    let maximum = stripe_reduce(tid, m, true);
    let weight = select(0.0, exp(m - maximum), l > 0.0);
    sdpa_weight[tid] = weight;
    workgroupBarrier();
    let sum = stripe_reduce(tid, weight * l, false);
    if (tid < Dv) {
        var acc = 0.0;
        var i = 0u;
        for (; i + 3u < shards; i += 4u) {
            let a = off + i * (Dv + 2u) + tid;
            let b = a + Dv + 2u;
            let c = b + Dv + 2u;
            let d = c + Dv + 2u;
            acc = fma(sdpa_weight[i], bitcast<f32>(scratch_out[a]), acc);
            acc = fma(sdpa_weight[i + 1u], bitcast<f32>(scratch_out[b]), acc);
            acc = fma(sdpa_weight[i + 2u], bitcast<f32>(scratch_out[c]), acc);
            acc = fma(sdpa_weight[i + 3u], bitcast<f32>(scratch_out[d]), acc);
        }
        for (; i < shards; i++) {
            let v = bitcast<f32>(scratch_out[off + i * (Dv + 2u) + tid]);
            acc = fma(sdpa_weight[i], v, acc);
        }
        let th = (wg.y / U.p1 * queries + wg.x) * U.p1 + wg.y % U.p1;
        let out_row = select(row, th, ((U.p11 & 2u) != 0u) != (U.p15 != 0u));
        arena[select(U.p10, 0u, sliced) + out_row * Dv + tid] = bitcast<u32>(acc * (1.0 / max(1.0, sum)));
    }
}

// 9. sdpa_op: Multi-head scaled dot-product attention (GQA, causal mask, optional additive mask, online softmax)
//    p0=B, p1=H_q, p2=H_kv, p3=T_q, p4=T_kv, p5=D_h, p6=D_v
//    p7=q_wOff, p8=k_wOff or k_start, p9=v_wOff or v_start, p10=out_wOff,
//    p11=flags, p12=mask_wOff, p13=k_capacity, p14=v_capacity, f0=scale
@compute @workgroup_size(64)
fn sdpa_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tq = wg.x;
    let bh = wg.y;
    let B = U.p0;
    let Hq = U.p1;
    let Hkv = U.p2;
    let Tq = U.p3;
    let Tkv = U.p4;
    let Dh = U.p5;
    let Dv = U.p6;
    if (tq >= Tq || bh >= B * Hq) { return; }

    let b = bh / Hq;
    let hq = bh % Hq;
    let hkv = hq / (Hq / Hkv);
    let tid = lid.x;

    let causal = (U.p11 & 1u) != 0u;
    let is_bthd = (U.p11 & 2u) != 0u;
    let has_mask = (U.p11 & 4u) != 0u;
    let q_f16 = (U.p11 >> 3u) & 1u;
    let k_f16 = (U.p11 >> 4u) & 1u;
    let v_f16 = (U.p11 >> 5u) & 1u;
    let mask_f16 = (U.p11 >> 6u) & 1u;
    let upper_left = (U.p11 & 128u) != 0u;
    // Each active axis multiplies the current index by its extent. Singleton
    // axes contribute zero, including implicit leading dimensions.
    var mask_row = 0u;
    if ((U.p11 & 256u) != 0u) { mask_row = b; }
    if ((U.p11 & 512u) != 0u) { mask_row = mask_row * Hq + hq; }
    if ((U.p11 & 1024u) != 0u) { mask_row = mask_row * Tq + tq; }
    let mask_key = (U.p11 & 2048u) != 0u;
    let mask_const = (U.p11 & 4096u) != 0u;
    let mask_bool = (U.p11 & 8192u) != 0u;
    let mask_i64 = (U.p11 & 16384u) != 0u;
    let mask_byte = (U.p11 & 32768u) != 0u;

    let q_base = select(
        ((b * Hq + hq) * Tq + tq) * Dh,
        ((b * Tq + tq) * Hq + hq) * Dh,
        is_bthd
    );
    let out_base = select(
        ((b * Hq + hq) * Tq + tq) * Dv,
        ((b * Tq + tq) * Hq + hq) * Dv,
        is_bthd != (U.p15 != 0u)
    );

    if (Dh <= 256u) {
        for (var j: u32 = tid; j < Dh; j = j + 64u) {
            wg_q[j] = arena_load(U.p7, q_base + j, q_f16);
        }
        workgroupBarrier();
    }

    for (var dv_chunk: u32 = 0u; dv_chunk < Dv; dv_chunk = dv_chunk + 256u) {
        var acc0: f32 = 0.0;
        var acc1: f32 = 0.0;
        var acc2: f32 = 0.0;
        var acc3: f32 = 0.0;
        var m_val: f32 = -3.402823466e+38;
        var l_val: f32 = 0.0;
        var has_valid: bool = false;

        let d0 = dv_chunk + tid;
        let d1 = dv_chunk + tid + 64u;
        let d2 = dv_chunk + tid + 128u;
        let d3 = dv_chunk + tid + 192u;

        for (var tk: u32 = 0u; tk < Tkv; tk = tk + 1u) {
            if (causal && select(tk + Tq > tq + Tkv, tk > tq, upper_left)) {
                continue;
            }
            var k_base = select(
                ((b * Hkv + hkv) * Tkv + tk) * Dh,
                ((b * Tkv + tk) * Hkv + hkv) * Dh,
                is_bthd
            );
            if (U.p13 != 0u) {
                let width = Dh + (Dh & k_f16);
                k_base = ((b * Hkv + hkv) * U.p13 + (U.p8 + tk) % U.p13) * width;
            }

            var dot_p: f32 = 0.0;
            if (Dh <= 256u) {
                for (var j: u32 = tid; j < Dh; j = j + 64u) {
                    dot_p = fma(wg_q[j], sdpa_load_k(k_base + j, k_f16), dot_p);
                }
            } else {
                for (var j: u32 = tid; j < Dh; j = j + 64u) {
                    dot_p = fma(arena_load(U.p7, q_base + j, q_f16), sdpa_load_k(k_base + j, k_f16), dot_p);
                }
            }
            let total_dot_p = sum64(tid, dot_p);

            var score = total_dot_p * U.f0;
            var excluded = false;
            if (has_mask) {
                let mi = select(mask_row, mask_row * Tkv + tk, mask_key);
                if (mask_bool) {
                    if (mask_const) {
                        if (mask_byte) {
                            excluded = ((w0[mi >> 2u] >> (8u * (mi & 3u))) & 255u) == 0u;
                        } else if (mask_i64) {
                            excluded = (w0[mi * 2u] | w0[mi * 2u + 1u]) == 0u;
                        } else {
                            excluded = w0[mi] == 0u;
                        }
                    } else if (mask_i64) {
                        let off = U.p12 + mi * 2u;
                        excluded = (arena[off] | arena[off + 1u]) == 0u;
                    } else {
                        excluded = arena[U.p12 + mi] == 0u;
                    }
                } else {
                    var weight: f32;
                    if (mask_const) { weight = ld_w0_f32(mi); }
                    else { weight = arena_load(U.p12, mi, mask_f16); }
                    excluded = bitcast<u32>(weight) == 0xff800000u;
                    if (!excluded) { score += weight; }
                }
            }
            workgroupBarrier();

            // Storage-buffer reads need not be uniform. Keep all barriers
            // outside this branch, even for an entirely masked row.
            if (!excluded && bitcast<u32>(score) != 0xff800000u) {
                var alpha: f32 = 0.0;
                var p: f32 = 1.0;
                if (!has_valid) {
                    m_val = score;
                    l_val = 1.0;
                    has_valid = true;
                } else {
                    let new_m = max(m_val, score);
                    alpha = exp(m_val - new_m);
                    p = exp(score - new_m);
                    l_val = l_val * alpha + p;
                    m_val = new_m;
                }

                var v_base = select(
                    ((b * Hkv + hkv) * Tkv + tk) * Dv,
                    ((b * Tkv + tk) * Hkv + hkv) * Dv,
                    is_bthd
                );
                if (U.p14 != 0u) {
                    let width = Dv + (Dv & v_f16);
                    v_base = ((b * Hkv + hkv) * U.p14 + (U.p9 + tk) % U.p14) * width;
                }
                if (d0 < Dv) { acc0 = fma(p, sdpa_load_v(v_base + d0, v_f16), acc0 * alpha); }
                if (d1 < Dv) { acc1 = fma(p, sdpa_load_v(v_base + d1, v_f16), acc1 * alpha); }
                if (d2 < Dv) { acc2 = fma(p, sdpa_load_v(v_base + d2, v_f16), acc2 * alpha); }
                if (d3 < Dv) { acc3 = fma(p, sdpa_load_v(v_base + d3, v_f16), acc3 * alpha); }
            }
        }

        let inv_l = 1.0 / max(1.0, l_val);
        if (d0 < Dv) { arena_store_f32(U.p10, out_base + d0, acc0 * inv_l); }
        if (d1 < Dv) { arena_store_f32(U.p10, out_base + d1, acc1 * inv_l); }
        if (d2 < Dv) { arena_store_f32(U.p10, out_base + d2, acc2 * inv_l); }
        if (d3 < Dv) { arena_store_f32(U.p10, out_base + d3, acc3 * inv_l); }
    }
}

// 10. conv1d_op: NCL with stride, padding, dilation, groups
//     p0=N, p1=C_in, p2=L_in, p3=C_out, p4=L_out, p5=K_w
//     p6=stride, p7=padding, p8=dilation, p9=groups, p10=in_wOff, p11=out_wOff, p12=flags
@compute @workgroup_size(64)
fn conv1d_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lo = gid.x;
    let co = gid.y;
    let n = gid.z;
    if (lo >= U.p4 || co >= U.p3 || n >= U.p0) { return; }

    let Cin = U.p1;
    let Lin = U.p2;
    let Cout = U.p3;
    let Lout = U.p4;
    let Kw = U.p5;
    let stride = U.p6;
    let pad = i32(U.p7);
    let dil = U.p8;
    let groups = U.p9;
    let has_bias = (U.p12 & 1u) != 0u;
    let in_f16 = (U.p12 >> 1u) & 1u;

    let cin_per_g = Cin / groups;
    let cout_per_g = Cout / groups;
    let g = co / cout_per_g;
    let ci_start = g * cin_per_g;

    var acc: f32 = select(0.0, ld_w1_f32(co), has_bias);
    let w_co_base = co * cin_per_g * Kw;
    let x_n_base = n * Cin * Lin;

    for (var ci_rel: u32 = 0u; ci_rel < cin_per_g; ci_rel = ci_rel + 1u) {
        let x_c_base = x_n_base + (ci_start + ci_rel) * Lin;
        let w_c_base = w_co_base + ci_rel * Kw;
        for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
            let li = i32(lo * stride + kw * dil) - pad;
            if (li >= 0 && li < i32(Lin)) {
                acc = fma(arena_load(U.p10, x_c_base + u32(li), in_f16), ld_w0_f32(w_c_base + kw), acc);
            }
        }
    }
    let out_idx = select((n * Cout + co) * Lout + lo, (n * Lout + lo) * Cout + co, U.p14 != 0u);
    arena_store_f32(U.p11, out_idx, apply_act_f32(acc, U.p13));
}

// 11. conv2d_op: NCHW with stride, padding, dilation, groups
//     p0=N, p1=C_in, p2=H_in, p3=W_in, p4=C_out, p5=H_out, p6=W_out
//     p7=K_h|(K_w<<16), p8=sH|(sW<<16), p9=pH|(pW<<16), p10=dH|(dW<<16)
//     p11=in_wOff, p12=out_wOff, p13=groups|(has_bias<<16)|(in_f16<<17)
@compute @workgroup_size(8, 8, 1)
fn conv2d_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wo = gid.x;
    let ho = gid.y;
    let nc = gid.z;
    let N = U.p0;
    let Cout = U.p4;
    let Hout = U.p5;
    let Wout = U.p6;
    if (wo >= Wout || ho >= Hout || nc >= N * Cout) { return; }

    let n = nc / Cout;
    let co = nc % Cout;
    let Cin = U.p1;
    let Hin = U.p2;
    let Win = U.p3;
    let Kh = U.p7 & 0xFFFFu;
    let Kw = U.p7 >> 16u;
    let sH = U.p8 & 0xFFFFu;
    let sW = U.p8 >> 16u;
    let pH = i32(U.p9 & 0xFFFFu);
    let pW = i32(U.p9 >> 16u);
    let dH = U.p10 & 0xFFFFu;
    let dW = U.p10 >> 16u;
    let groups = U.p13 & 0xFFFFu;
    let has_bias = ((U.p13 >> 16u) & 1u) != 0u;
    let in_f16 = (U.p13 >> 17u) & 1u;

    let cin_per_g = Cin / groups;
    let cout_per_g = Cout / groups;
    let g = co / cout_per_g;
    let ci_start = g * cin_per_g;

    var acc: f32 = select(0.0, ld_w1_f32(co), has_bias);
    let w_co_base = co * cin_per_g * Kh * Kw;
    let x_n_base = n * Cin * Hin * Win;

    for (var ci_rel: u32 = 0u; ci_rel < cin_per_g; ci_rel = ci_rel + 1u) {
        let x_c_base = x_n_base + (ci_start + ci_rel) * Hin * Win;
        let w_c_base = w_co_base + ci_rel * Kh * Kw;
        for (var kh: u32 = 0u; kh < Kh; kh = kh + 1u) {
            let hi = i32(ho * sH + kh * dH) - pH;
            if (hi >= 0 && hi < i32(Hin)) {
                let x_h_base = x_c_base + u32(hi) * Win;
                let w_h_base = w_c_base + kh * Kw;
                for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
                    let wi = i32(wo * sW + kw * dW) - pW;
                    if (wi >= 0 && wi < i32(Win)) {
                        acc = fma(arena_load(U.p11, x_h_base + u32(wi), in_f16), ld_w0_f32(w_h_base + kw), acc);
                    }
                }
            }
        }
    }
    let out_idx = ((n * Cout + co) * Hout + ho) * Wout + wo;
    arena_store_f32(U.p12, out_idx, apply_act_f32(acc, U.p14));
}

// 12. rope_op: Rotary Positional Embedding (half-split NeoX or interleaved, BHTD or BTHD, optional cos/sin tables, optional dynamic pos_offset)
//     p0=B, p1=H, p2=T, p3=D, p4=rotary_dim, p5=pos_offset, p6=in_wOff, p7=out_wOff, p8=flags,
//     p9=pos_wOff, p10=pos_dtype (2=I32, 3=I64), f0=theta
@compute @workgroup_size(64)
fn rope_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let d = gid.x;
    let t = gid.y;
    let bh = gid.z;
    let B = U.p0;
    let H = U.p1;
    let T = U.p2;
    let D = U.p3;
    if (d >= D || t >= T || bh >= B * H) { return; }

    let b = bh / H;
    let h = bh % H;
    let rot_dim = U.p4;
    let interleaved = (U.p8 & 1u) != 0u;
    let is_bthd = (U.p8 & 2u) != 0u;
    let in_f16 = (U.p8 >> 3u) & 1u;
    let has_dyn_pos = (U.p8 & 16u) != 0u;
    var dyn_off: u32 = 0u;
    if (has_dyn_pos) {
        dyn_off = u32(max(0, load_index_i32(U.p9, 0u, U.p10, 0u)));
    }
    let pos = t + U.p5 + dyn_off;

    let base = select(
        ((b * H + h) * T + t) * D,
        ((b * T + t) * H + h) * D,
        is_bthd
    );

    if (d >= rot_dim) {
        arena_store_f32(U.p7, base + d, arena_load(U.p6, base + d, in_f16));
        return;
    }

    let half = rot_dim >> 1u;
    var pair: u32 = 0u;
    if (interleaved) {
        pair = d >> 1u;
    } else {
        pair = select(d - half, d, d < half);
    }

    let cs = rotary_phase(pair, pos, rot_dim, U.f0, U.p8, false);
    let c_val = cs.x;
    let s_val = cs.y;

    var y: f32 = 0.0;
    if (interleaved) {
        if ((d & 1u) == 0u) {
            let x0 = arena_load(U.p6, base + d, in_f16);
            let x1 = arena_load(U.p6, base + d + 1u, in_f16);
            y = x0 * c_val - x1 * s_val;
        } else {
            let x0 = arena_load(U.p6, base + d - 1u, in_f16);
            let x1 = arena_load(U.p6, base + d, in_f16);
            y = x0 * s_val + x1 * c_val;
        }
    } else {
        if (d < half) {
            let x0 = arena_load(U.p6, base + d, in_f16);
            let x1 = arena_load(U.p6, base + d + half, in_f16);
            y = x0 * c_val - x1 * s_val;
        } else {
            let x0 = arena_load(U.p6, base + d - half, in_f16);
            let x1 = arena_load(U.p6, base + d, in_f16);
            y = x1 * c_val + x0 * s_val;
        }
    }
    arena_store_f32(U.p7, base + d, y);
}

// 13. transpose_op: Up to 4D tensor permutation (F32/F16/I32/I64)
//     p0=N, p1=in_wOff, p2=out_wOff, p3=in_dt (0=F32/I32, 1=F16, 3=I64)
//     p4..p7=out_shape[0..3], p8..p11=permuted_in_strides[0..3]
@compute @workgroup_size(64)
fn transpose_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    var rem = idx;
    let c3 = rem % U.p7; rem = rem / U.p7;
    let c2 = rem % U.p6; rem = rem / U.p6;
    let c1 = rem % U.p5; rem = rem / U.p5;
    let c0 = rem;
    let in_idx = c0 * U.p8 + c1 * U.p9 + c2 * U.p10 + c3 * U.p11;
    if (U.p3 == 3u) {
        arena[U.p2 + idx * 2u] = arena[U.p1 + in_idx * 2u];
        arena[U.p2 + idx * 2u + 1u] = arena[U.p1 + in_idx * 2u + 1u];
    } else if (U.p3 == 1u) {
        arena_store_f32(U.p2, idx, arena_load(U.p1, in_idx, 1u));
    } else {
        arena_store_u32(U.p2, idx, arena[U.p1 + in_idx]);
    }
}

// 14. glu_op: Split axis 2*H -> H, out = a * sigmoid(b)
//     p0=total_out, p1=in_wOff, p2=out_wOff, p3=H, p4=inner, p5=in_f16
@compute @workgroup_size(64)
fn glu_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let H = U.p3;
    let inner = U.p4;
    let in_i = idx % inner;
    let tmp = idx / inner;
    let h = tmp % H;
    let o = tmp / H;
    let a_idx = (o * 2u * H + h) * inner + in_i;
    let b_idx = a_idx + H * inner;
    let av = arena_load(U.p1, a_idx, U.p5);
    let bv = arena_load(U.p1, b_idx, U.p5);
    var dst = idx;
    if (U.p6 != 0u) {
        let row = idx / U.p7;
        dst = (row / U.p6 * U.p7 + idx % U.p7) * U.p6 + row % U.p6;
    }
    arena_store_f32(U.p2, dst, av / (1.0 + exp(-bv)));
}

// 15. softmax_op: Numerically stable softmax / log_softmax along arbitrary axis
//     p0=total_slices, p1=D, p2=inner, p3=in_wOff, p4=out_wOff, p5=is_log, p6=in_f16, p7=gridX
//     p5 bit 1: F32 last-axis scores with alpha and a broadcast mask.
//     p2,p6=middle dimensions, p8..12=mask and strides, p13..15=optional relative scores, T and P.
fn softmax_row(s: u32, tid: u32, project: bool) {
    let D = U.p1;
    let first = select(tid, D, tid >= 64u);
    let is_log = (U.p5 & 1u) != 0u;
    let scores = (U.p5 & 2u) != 0u;
    let inner = select(U.p2, 1u, scores || project);
    let base = s / inner * D * inner + s % inner;
    let cached = D <= 256u;
    var mask = 0u;
    var pos = 0u;
    if (scores) {
        let b = s / U.p6;
        mask = U.p8 + b / U.p2 * U.p9 + b % U.p2 * U.p10 + s % U.p6 * U.p11;
        if (U.p14 != 0u) { pos = U.p13 + s * U.p15 + U.p14 - 1u - s % U.p14; }
    }

    var row = vec4<f32>(0.0);
    var mx = -3.402823466e+38;
    for (var d = first; d < D; d += 64u) {
        var x = arena_load(U.p3, base + d * inner, select(U.p6, 0u, scores || project));
        if (scores) {
            if (U.p14 != 0u) { x += bitcast<f32>(arena[pos + d]); }
            x = U.f0 * x + bitcast<f32>(arena[mask + d * U.p12]);
        }
        if (cached) { row[d >> 6u] = x; }
        mx = max(mx, x);
    }
    if (tid < 64u) { sdpa_tile[tid] = mx; }
    workgroupBarrier();
    if (tid < 8u) { sdpa_tile[tid] = stripe_fold8(tid, 8u, true); }
    workgroupBarrier();
    let max_val = stripe_fold8(0u, 1u, true);

    var sum = 0.0;
    for (var d = first; d < D; d += 64u) {
        var x: f32;
        if (cached) { x = row[d >> 6u]; }
        else { x = arena_load(U.p3, base + d * inner, U.p6); }
        let e = exp(x - max_val);
        sum += e;
        if (cached && !is_log) { row[d >> 6u] = e; }
    }
    let total_sum = sum64(tid, sum);
    let inv_s = 1.0 / total_sum;
    let lse = max_val + log(total_sum);

    for (var d = first; d < D; d += 64u) {
        let idx = base + d * inner;
        var x: f32;
        if (cached) { x = row[d >> 6u]; }
        else {
            x = arena_load(U.p3, idx, U.p6);
            if (!is_log) { x = exp(x - max_val); }
        }
        if (project) { sdpa_weight[d] = x * inv_s; }
        else { arena_store_f32(U.p4, idx, select(x * inv_s, x - lse, is_log)); }
    }
}

@compute @workgroup_size(64)
fn softmax_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let s = wg.y * U.p7 + wg.x;
    if (s < U.p0) { softmax_row(s, tid, false); }
}

// Consume a short probability row directly as matmul's left operand.
// Four lanes per column emulate the existing 64-way tree in registers.
override VALUE_THREADS: u32 = 256;
var<workgroup> value_sums: array<f32, VALUE_THREADS>;

fn value_term(k: u32, column: u32, stride: u32) -> f32 {
    if (k >= U.p1) { return 0.0; }
    var y = sdpa_weight[k] * bitcast<f32>(arena[column + k * stride]);
    if (k + 64u < U.p1) {
        y = fma(sdpa_weight[k + 64u], bitcast<f32>(arena[column + (k + 64u) * stride]), y);
    }
    return y;
}

fn value_four(k: u32, col: u32, stride: u32) -> vec4<f32> {
    return vec4<f32>(value_term(k, col, stride), value_term(k + 4u, col, stride),
                     value_term(k + 8u, col, stride), value_term(k + 12u, col, stride));
}

@compute @workgroup_size(VALUE_THREADS)
fn softmax_product(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let s = wg.y * U.p7 + wg.x;
    if (s >= U.p0) { return; }
    softmax_row(s, tid, true);
    workgroupBarrier();
    let n = U.p5 >> 8u;
    let tile = VALUE_THREADS / 4u;
    let lane = tid / tile;
    let j = wg.z * tile + tid % tile;
    let batch = s / U.p6;
    if (j < n) {
        let col = U.extra + batch * U.p1 * n + j;
        let a = value_four(lane, col, n) + value_four(lane + 32u, col, n);
        let b = value_four(lane + 16u, col, n) + value_four(lane + 48u, col, n);
        let v = a + b;
        value_sums[tid] = (v.x + v.z) + (v.y + v.w);
    }
    workgroupBarrier();
    if (lane == 0u && j < n) {
        let a = value_sums[tid] + value_sums[tid + tile * 2u];
        let b = value_sums[tid + tile] + value_sums[tid + tile * 3u];
        let swapped = (batch / U.p2 * U.p6 + s % U.p6) * U.p2 + batch % U.p2;
        let row = select(s, swapped, (U.p5 & 4u) != 0u);
        arena[U.p4 + row * n + j] = bitcast<u32>((a + b) * U.f1);
    }
}

// 16. rel_shift_op: Exact relative positional shift [..., T, P] -> [..., T, L_out]
//     p0=total_out, p1=T, p2=P, p3=L_out, p4=in_wOff, p5=out_wOff, p6=in_f16
@compute @workgroup_size(64)
fn rel_shift_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let T = U.p1;
    let P = U.p2;
    let L_out = U.p3;
    let k = idx % L_out;
    let rem = idx / L_out;
    let q = rem % T;
    let o = rem / T;
    let lin = T + q * P + k;
    let P1 = P + 1u;
    let r = lin / P1;
    let c = lin % P1;
    var val: f32 = 0.0;
    if (c != 0u) {
        let src = o * (T * P) + r * P + (c - 1u);
        val = arena_load(U.p4, src, U.p6);
    }
    arena_store_f32(U.p5, idx, val);
}

// 17. batch_norm_op: Single-pass FMA using precomputed per-channel scale (w0) and shift (w1)
//     p0=total_numel, p1=C, p2=inner, p3=in_wOff, p4=out_wOff, p5=in_f16
@compute @workgroup_size(64)
fn batch_norm_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let c = (idx / U.p2) % U.p1;
    let v = arena_load(U.p3, idx, U.p5);
    arena_store_f32(U.p4, idx, fma(v, ld_w0_f32(c), ld_w1_f32(c)));
}

// 18. group_norm_op: Parallel reduction per (b, group)
//     p0=B*G, p1=C, p2=G, p3=inner, p4=in_wOff, p5=out_wOff, p6=has_w, p7=has_b, p8=in_f16, p9=gridX, f0=eps
@compute @workgroup_size(64)
fn group_norm_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let bg = wg.y * U.p9 + wg.x;
    if (bg >= U.p0) { return; }
    let C = U.p1;
    let G = U.p2;
    let inner = U.p3;
    let c_per_g = C / G;
    let group_n = c_per_g * inner;
    let b = bg / G;
    let g = bg % G;
    let c0 = g * c_per_g;
    let g_base = (b * C + c0) * inner;
    let tid = lid.x;
    let in_f16 = U.p8;

    var sum: f32 = 0.0;
    for (var i: u32 = tid; i < group_n; i = i + 64u) {
        sum = sum + arena_load(U.p4, g_base + i, in_f16);
    }
    let total_sum = sum64(tid, sum);
    let mean = total_sum / f32(group_n);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    for (var i: u32 = tid; i < group_n; i = i + 64u) {
        let d = arena_load(U.p4, g_base + i, in_f16) - mean;
        vsum = vsum + d * d;
    }
    let total_vsum = sum64(tid, vsum);
    let inv_std = inverseSqrt(total_vsum / f32(group_n) + U.f0);
    let has_w = U.p6 != 0u;
    let has_b = U.p7 != 0u;

    for (var i: u32 = tid; i < group_n; i = i + 64u) {
        let c = c0 + (i / inner);
        var v = (arena_load(U.p4, g_base + i, in_f16) - mean) * inv_std;
        if (has_w) { v = v * ld_w0_f32(c); }
        if (has_b) { v = v + ld_w1_f32(c); }
        arena_store_f32(U.p5, g_base + i, v);
    }
}

// Each source is an absolute element offset, row stride and copy width.
// The destination is dense even when either end of the window was sliced.
@compute @workgroup_size(64)
fn concat_spans(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let row = i / U.p1;
    let col = i % U.p1;
    var src: u32;
    if (col < U.p6) {
        src = U.p4 + row * U.p5 + col;
    } else if (col < U.p6 + U.p9) {
        src = U.p7 + row * U.p8 + col - U.p6;
    } else if (col < U.p6 + U.p9 + U.p12) {
        src = U.p10 + row * U.p11 + col - U.p6 - U.p9;
    } else {
        src = U.p13 + row * U.p14 + col - U.p6 - U.p9 - U.p12;
    }
    if (U.p3 == 3u) {
        arena[U.p2 + 2u*i] = arena[2u*src];
        arena[U.p2 + 2u*i + 1u] = arena[2u*src + 1u];
    } else if (U.p3 == 1u) {
        arena_store_f32(U.p2, i, arena_load(0u, src, 1u));
    } else {
        arena[U.p2 + i] = arena[src];
    }
}

// 19. concat_copy_op: Copy one input chunk into concat output at axis offset dst_axis_off
//     p0=total_in_elems, p1=in_axis_dim, p2=out_axis_dim, p3=inner, p4=dst_axis_off,
//     p5=in_wOff, p6=out_wOff, p7=in_dt (0=F32/I32, 1=F16, 3=I64)
@compute @workgroup_size(64)
fn concat_copy_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let inner = U.p3;
    let in_i = idx % inner;
    let tmp = idx / inner;
    let ax_i = tmp % U.p1;
    let o = tmp / U.p1;
    let dst_idx = (o * U.p2 + (U.p4 + ax_i)) * inner + in_i;
    if (U.p7 == 3u) {
        arena[U.p6 + dst_idx * 2u] = arena[U.p5 + idx * 2u];
        arena[U.p6 + dst_idx * 2u + 1u] = arena[U.p5 + idx * 2u + 1u];
    } else if (U.p7 == 1u) {
        arena_store_f32(U.p6, dst_idx, arena_load(U.p5, idx, 1u));
    } else {
        arena_store_u32(U.p6, dst_idx, arena[U.p5 + idx]);
    }
}

// 20. slice_op: Slice tensor along arbitrary axis [start..end)
//     p0=total_out_elems, p1=in_axis_dim, p2=out_axis_dim, p3=inner, p4=start,
//     p5=in_wOff, p6=out_wOff, p7=in_dt (0=F32/I32, 1=F16, 3=I64)
@compute @workgroup_size(64)
fn slice_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let inner = U.p3;
    let in_i = idx % inner;
    let tmp = idx / inner;
    let ax_i = tmp % U.p2;
    let o = tmp / U.p2;
    let src_idx = (o * U.p1 + (U.p4 + ax_i)) * inner + in_i;
    if (U.p7 == 3u) {
        arena[U.p6 + idx * 2u] = arena[U.p5 + src_idx * 2u];
        arena[U.p6 + idx * 2u + 1u] = arena[U.p5 + src_idx * 2u + 1u];
    } else if (U.p7 == 1u) {
        arena_store_f32(U.p6, idx, arena_load(U.p5, src_idx, 1u));
    } else {
        arena_store_u32(U.p6, idx, arena[U.p5 + src_idx]);
    }
}

// 21. gather_take_op: ONNX / NumPy axis-gather mode
//     p0=total_out, p1=axis_dim, p2=M_idx, p3=inner, p4=data_wOff, p5=idx_wOff, p6=out_wOff,
//     p7=data_dt | (idx_dt<<4) | (idx_from_w0<<8)
@compute @workgroup_size(64)
fn gather_take_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let axis_dim = U.p1;
    let M = U.p2;
    let inner = U.p3;
    let data_dt = U.p7 & 0xFu;
    let idx_dt = (U.p7 >> 4u) & 0xFu;
    let idx_from_w0 = (U.p7 >> 8u) & 1u;

    let in_i = idx % inner;
    let tmp = idx / inner;
    let m = tmp % M;
    let o = tmp / M;
    var g_idx = load_index_i32(U.p5, m, idx_dt, idx_from_w0);
    if (g_idx < 0) { g_idx = g_idx + i32(axis_dim); }
    let src_idx = (o * axis_dim + u32(g_idx)) * inner + in_i;

    if (data_dt == 3u) {
        arena[U.p6 + idx * 2u] = arena[U.p4 + src_idx * 2u];
        arena[U.p6 + idx * 2u + 1u] = arena[U.p4 + src_idx * 2u + 1u];
    } else if (data_dt == 1u) {
        arena_store_f32(U.p6, idx, arena_load(U.p4, src_idx, 1u));
    } else {
        arena_store_u32(U.p6, idx, arena[U.p4 + src_idx]);
    }
}

// 22. gather_torch_op: PyTorch torch.gather mode (up to 4D)
//     p0=total_out, p1=axis4, p2=axis_dim, p3=data_wOff, p4=idx_wOff, p5=out_wOff,
//     p6=data_dt | (idx_dt<<4) | (idx_from_w0<<8),
//     p7=outD1, p8=outD2, p9=outD3, p10..p13=dataStrides[0..3]
@compute @workgroup_size(64)
fn gather_torch_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let axis4 = U.p1;
    let axis_dim = U.p2;
    let data_dt = U.p6 & 0xFu;
    let idx_dt = (U.p6 >> 4u) & 0xFu;
    let idx_from_w0 = (U.p6 >> 8u) & 1u;

    var rem = idx;
    var c3 = rem % U.p9; rem = rem / U.p9;
    var c2 = rem % U.p8; rem = rem / U.p8;
    var c1 = rem % U.p7; rem = rem / U.p7;
    var c0 = rem;

    var g_idx = load_index_i32(U.p4, idx, idx_dt, idx_from_w0);
    if (g_idx < 0) { g_idx = g_idx + i32(axis_dim); }
    let ug = u32(g_idx);
    if (axis4 == 0u) { c0 = ug; }
    else if (axis4 == 1u) { c1 = ug; }
    else if (axis4 == 2u) { c2 = ug; }
    else { c3 = ug; }

    let src_idx = c0 * U.p10 + c1 * U.p11 + c2 * U.p12 + c3 * U.p13;
    if (data_dt == 3u) {
        arena[U.p5 + idx * 2u] = arena[U.p3 + src_idx * 2u];
        arena[U.p5 + idx * 2u + 1u] = arena[U.p3 + src_idx * 2u + 1u];
    } else if (data_dt == 1u) {
        arena_store_f32(U.p5, idx, arena_load(U.p3, src_idx, 1u));
    } else {
        arena_store_u32(U.p5, idx, arena[U.p3 + src_idx]);
    }
}

// 23. where_op: cond != 0 ? a : b with general 3-way 4D broadcasting
//     w0 holds 16 u32s: [outD0..3, cS0..3, aS0..3, bS0..3]
//     p0=N, p1=c_wOff, p2=a_wOff, p3=b_wOff, p4=out_wOff,
//     p5=c_dt, p6=a_dt, p7=b_dt, p8=out_dt, p9=fast_flat
@compute @workgroup_size(64)
fn where_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    var ic: u32 = idx;
    var ia: u32 = idx;
    var ib: u32 = idx;
    if (U.p9 == 0u) {
        var rem = idx;
        let c3 = rem % w0[3]; rem = rem / w0[3];
        let c2 = rem % w0[2]; rem = rem / w0[2];
        let c1 = rem % w0[1]; rem = rem / w0[1];
        let c0 = rem;
        ic = c0 * w0[4] + c1 * w0[5] + c2 * w0[6] + c3 * w0[7];
        ia = c0 * w0[8] + c1 * w0[9] + c2 * w0[10] + c3 * w0[11];
        ib = c0 * w0[12] + c1 * w0[13] + c2 * w0[14] + c3 * w0[15];
    }
    let take_a = arena_load_cond(U.p1, ic, U.p5);
    if (U.p8 == 3u && U.p6 == 3u && U.p7 == 3u) {
        let src_off = select(U.p3 + ib * 2u, U.p2 + ia * 2u, take_a);
        arena[U.p4 + idx * 2u] = arena[src_off];
        arena[U.p4 + idx * 2u + 1u] = arena[src_off + 1u];
    } else if (U.p8 == 2u && U.p6 == 2u && U.p7 == 2u) {
        let v = select(arena[U.p3 + ib], arena[U.p2 + ia], take_a);
        arena_store_u32(U.p4, idx, v);
    } else {
        let v = select(
            arena_load_typed_f32(U.p3, ib, U.p7),
            arena_load_typed_f32(U.p2, ia, U.p6),
            take_a
        );
        arena_store_f32(U.p4, idx, v);
    }
}

// 24. embedding_op: Lookup table supporting F32, F16, I8+scales, and U8 packed symmetric 4-bit+scales weights with I32/I64 indices
//     p0=M*D, p1=D, p2=in_wOff, p3=out_wOff, p4=idx_dt (2=I32, 3=I64),
//     p5=w_mode (0=F32, 1=F16, 2=I8+scales, 4=U8 W4 symmetric+scales), p6=n_g, p7=group_size, p8=k_packed
@compute @workgroup_size(64)
fn embedding_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let D = U.p1;
    let m = idx / D;
    let d = idx % D;
    let tok = u32(load_index_i32(U.p2, m, U.p4, 0u));
    let elem = tok * D + d;
    var val: f32 = 0.0;
    if (U.p5 == 0u) {
        val = ld_w0_f32(elem);
    } else if (U.p5 == 1u) {
        let p = unpack2x16float(w0[elem >> 1u]);
        val = select(p.x, p.y, (elem & 1u) != 0u);
    } else if (U.p5 == 4u) {
        let byte_idx = tok * U.p8 + (d >> 1u);
        let word = w0[byte_idx >> 2u];
        let shift = ((byte_idx & 3u) * 8u) + ((d & 1u) * 4u);
        let nib = (word >> shift) & 0xFu;
        let q = f32(i32(nib) - 8);
        let n_g = U.p6;
        let g = U.p7;
        let gi = min(n_g - 1u, d / g);
        let sc = ld_w1_f32(tok * n_g + gi);
        val = q * sc;
    } else {
        let q = f32(extractBits(bitcast<i32>(w0[elem >> 2u]), (elem & 3u) * 8u, 8u));
        let n_g = U.p6;
        let g = U.p7;
        let gi = min(n_g - 1u, d / g);
        let sc = ld_w1_f32(tok * n_g + gi);
        val = q * sc;
    }
    arena_store_f32(U.p3, idx, val);
}

// 25. reduce_op: reduce_sum (p5=0) / reduce_mean (p5=1) along arbitrary axis
//     p0=total_slices, p1=D, p2=inner, p3=in_wOff, p4=out_wOff, p5=is_mean, p6=in_f16, p7=gridX
@compute @workgroup_size(64)
fn reduce_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = wg.y * U.p7 + wg.x;
    if (s >= U.p0) { return; }
    let D = U.p1;
    let inner = U.p2;
    let tid = lid.x;
    let o = s / inner;
    let in_i = s % inner;
    let base = o * D * inner + in_i;

    var sum: f32 = 0.0;
    for (var d: u32 = tid; d < D; d = d + 64u) {
        sum = sum + arena_load(U.p3, base + d * inner, U.p6);
    }
    let total_sum = sum64(tid, sum);
    if (tid == 0u) {
        var res = total_sum;
        if (U.p5 != 0u) { res = res / f32(D); }
        arena_store_f32(U.p4, s, res);
    }
}

// 26. argmax_op: Argmax along arbitrary axis, writing I64 (low/high u32 pair) or I32
//     p0=total_slices, p1=D, p2=inner, p3=in_wOff, p4=out_wOff, p5=in_dt, p6=out_is_i32, p7=gridX
@compute @workgroup_size(64)
fn argmax_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = wg.y * U.p7 + wg.x;
    if (s >= U.p0) { return; }
    let D = U.p1;
    let inner = U.p2;
    let tid = lid.x;
    let o = s / inner;
    let in_i = s % inner;
    let base = o * D * inner + in_i;

    var best_v: f32 = -3.402823466e+38;
    var best_d: u32 = 0xFFFFFFFFu;
    for (var d: u32 = tid; d < D; d = d + 64u) {
        let v = arena_load_typed_f32(U.p3, base + d * inner, U.p5);
        if (best_d == 0xFFFFFFFFu || v > best_v) {
            best_v = v;
            best_d = d;
        }
    }
    wg_reduce[tid] = best_v;
    wg_idx[tid] = best_d;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) {
            let idx_b = wg_idx[tid + st];
            if (idx_b != 0xFFFFFFFFu) {
                let idx_a = wg_idx[tid];
                let va = wg_reduce[tid];
                let vb = wg_reduce[tid + st];
                if (idx_a == 0xFFFFFFFFu || vb > va || (vb == va && idx_b < idx_a)) {
                    wg_reduce[tid] = vb;
                    wg_idx[tid] = idx_b;
                }
            }
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        let ans = select(wg_idx[0], 0u, wg_idx[0] == 0xFFFFFFFFu);
        if (U.p6 != 0u) {
            arena[U.p4 + s] = ans;
        } else {
            arena[U.p4 + s * 2u] = ans;
            arena[U.p4 + s * 2u + 1u] = 0u;
        }
    }
}

// 27. conv_transpose1d_op: Gather-form 1D transposed convolution (zero atomics)
//     p0=B, p1=C_in, p2=L_in, p3=C_out, p4=L_out, p5=K_w,
//     p6=stride, p7=padding, p8=dilation, p9=groups, p10=in_wOff, p11=out_wOff, p12=flags
@compute @workgroup_size(64)
fn conv_transpose1d_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lo = gid.x;
    let co = gid.y;
    let b = gid.z;
    if (lo >= U.p4 || co >= U.p3 || b >= U.p0) { return; }

    let Cin = U.p1;
    let Lin = U.p2;
    let Cout = U.p3;
    let Lout = U.p4;
    let Kw = U.p5;
    let stride = i32(U.p6);
    let pad = i32(U.p7);
    let dil = i32(U.p8);
    let groups = U.p9;
    let has_bias = (U.p12 & 1u) != 0u;
    let in_f16 = (U.p12 >> 1u) & 1u;

    let cin_g = Cin / groups;
    let cout_g = Cout / groups;
    let g = co / cout_g;
    let co_local = co % cout_g;
    let ci_base = g * cin_g;

    var acc: f32 = select(0.0, ld_w1_f32(co), has_bias);
    for (var ci: u32 = 0u; ci < cin_g; ci = ci + 1u) {
        let ci_abs = ci_base + ci;
        let x_base = (b * Cin + ci_abs) * Lin;
        let w_base = (ci_abs * cout_g + co_local) * Kw;
        for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
            let num = i32(lo) + pad - i32(kw) * dil;
            if (num >= 0 && (num % stride) == 0) {
                let li = u32(num / stride);
                if (li < Lin) {
                    acc = fma(arena_load(U.p10, x_base + li, in_f16), ld_w0_f32(w_base + kw), acc);
                }
            }
        }
    }
    arena_store_f32(U.p11, (b * Cout + co) * Lout + lo, acc);
}

// 28. pool1d_op: avg_pool1d (is_avg=1) & max_pool1d (is_avg=0)
//     p0=B, p1=C, p2=L_in, p3=L_out, p4=K_w, p5=stride, p6=pad,
//     p7=in_wOff, p8=out_wOff, p9=is_avg | (count_pad<<1) | (in_f16<<2)
@compute @workgroup_size(64)
fn pool1d_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lo = gid.x;
    let c = gid.y;
    let b = gid.z;
    if (lo >= U.p3 || c >= U.p1 || b >= U.p0) { return; }

    let Lin = U.p2;
    let Kw = U.p4;
    let li0 = i32(lo * U.p5) - i32(U.p6);
    let is_avg = (U.p9 & 1u) != 0u;
    let count_pad = ((U.p9 >> 1u) & 1u) != 0u;
    let in_f16 = (U.p9 >> 2u) & 1u;
    let x_base = (b * U.p1 + c) * Lin;

    var out_v: f32 = 0.0;
    if (is_avg) {
        var sum: f32 = 0.0;
        var valid: u32 = 0u;
        for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
            let li = li0 + i32(kw);
            if (li >= 0 && li < i32(Lin)) {
                sum = sum + arena_load(U.p7, x_base + u32(li), in_f16);
                valid = valid + 1u;
            }
        }
        let denom = select(max(1u, valid), Kw, count_pad);
        out_v = sum / f32(denom);
    } else {
        var mx: f32 = -3.402823466e+38;
        for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
            let li = li0 + i32(kw);
            if (li >= 0 && li < i32(Lin)) {
                mx = max(mx, arena_load(U.p7, x_base + u32(li), in_f16));
            }
        }
        out_v = mx;
    }
    arena_store_f32(U.p8, (b * U.p1 + c) * U.p3 + lo, out_v);
}

// 29. pool2d_op: avg_pool2d (is_avg=1) & max_pool2d (is_avg=0)
//     p0=B, p1=C, p2=H_in, p3=W_in, p4=H_out, p5=W_out,
//     p6=K_h|(K_w<<16), p7=sH|(sW<<16), p8=pH|(pW<<16),
//     p9=in_wOff, p10=out_wOff, p11=is_avg | (count_pad<<1) | (in_f16<<2)
@compute @workgroup_size(8, 8, 1)
fn pool2d_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let wo = gid.x;
    let ho = gid.y;
    let bc = gid.z;
    let B = U.p0;
    let C = U.p1;
    let Hout = U.p4;
    let Wout = U.p5;
    if (wo >= Wout || ho >= Hout || bc >= B * C) { return; }

    let Hin = U.p2;
    let Win = U.p3;
    let Kh = U.p6 & 0xFFFFu;
    let Kw = U.p6 >> 16u;
    let sH = U.p7 & 0xFFFFu;
    let sW = U.p7 >> 16u;
    let pH = i32(U.p8 & 0xFFFFu);
    let pW = i32(U.p8 >> 16u);
    let is_avg = (U.p11 & 1u) != 0u;
    let count_pad = ((U.p11 >> 1u) & 1u) != 0u;
    let in_f16 = (U.p11 >> 2u) & 1u;

    let x_base = bc * Hin * Win;
    let hi0 = i32(ho * sH) - pH;
    let wi0 = i32(wo * sW) - pW;

    var out_v: f32 = 0.0;
    if (is_avg) {
        var sum: f32 = 0.0;
        var valid: u32 = 0u;
        for (var kh: u32 = 0u; kh < Kh; kh = kh + 1u) {
            let hi = hi0 + i32(kh);
            if (hi >= 0 && hi < i32(Hin)) {
                let row_off = x_base + u32(hi) * Win;
                for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
                    let wi = wi0 + i32(kw);
                    if (wi >= 0 && wi < i32(Win)) {
                        sum = sum + arena_load(U.p9, row_off + u32(wi), in_f16);
                        valid = valid + 1u;
                    }
                }
            }
        }
        let denom = select(max(1u, valid), Kh * Kw, count_pad);
        out_v = sum / f32(denom);
    } else {
        var mx: f32 = -3.402823466e+38;
        for (var kh: u32 = 0u; kh < Kh; kh = kh + 1u) {
            let hi = hi0 + i32(kh);
            if (hi >= 0 && hi < i32(Hin)) {
                let row_off = x_base + u32(hi) * Win;
                for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
                    let wi = wi0 + i32(kw);
                    if (wi >= 0 && wi < i32(Win)) {
                        mx = max(mx, arena_load(U.p9, row_off + u32(wi), in_f16));
                    }
                }
            }
        }
        out_v = mx;
    }
    arena_store_f32(U.p10, (bc * Hout + ho) * Wout + wo, out_v);
}

// 31. fill_bias_op: Fill [M, N] with bias w0[n] (if p3!=0) or 0.0
//     p0=M*N, p1=N, p2=out_wOff, p3=has_bias
@compute @workgroup_size(64)
fn fill_bias_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let v = select(0.0, ld_w0_f32(i % U.p1), U.p3 != 0u);
    arena_store_f32(U.p2, i, v);
}

// 32. accum_x_op: y[i] += x[i] (reads x from arena[in_wOff], adds into arena[out_wOff] or scratch_out[out_wOff])
//     p0=N, p1=in_wOff, p2=out_wOff, p3=in_f16
@compute @workgroup_size(64)
fn accum_x_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let x = arena_load(U.p1, i, U.p3);
    if (U.out_scratch != 0u) {
        let prev = bitcast<f32>(scratch_out[U.p2 + i]);
        scratch_out[U.p2 + i] = bitcast<u32>(prev + x);
    } else {
        let prev = bitcast<f32>(arena[U.p2 + i]);
        arena[U.p2 + i] = bitcast<u32>(prev + x);
    }
}

// 33. Append only the new rows. FP16 rows are padded to a whole word so no
// two invocations have to modify different halves of the same storage word.
// p0=words, p1=capacity, p2=count, p3=inner, p4=input, p5=dtype,
// p6=write position, p7=input length, p8=words per row.
@compute @workgroup_size(64)
fn kv_cache_commit_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let tid = gid.y * grid.x * 64u + gid.x;
    if (tid >= U.p0) { return; }
    let row = tid / U.p8;
    let col = tid % U.p8;
    let o = row / U.p2;
    let t = row % U.p2;
    let t_src = U.p7 - U.p2 + t;
    var src_row = o * U.p7 + t_src;
    if (U.p9 != 0u) { src_row = (o / U.p9 * U.p7 + t_src) * U.p9 + o % U.p9; }
    let dst = (o * U.p1 + (U.p6 + t) % U.p1) * U.p8 + col;
    if (U.p5 == 1u && (U.p3 & 1u) != 0u) {
        let i = src_row * U.p3 + col * 2u;
        var packed = w0_load_u16(U.p4, i);
        if (col * 2u + 1u < U.p3) { packed |= w0_load_u16(U.p4, i + 1u) << 16u; }
        arena[dst] = packed;
    } else {
        arena[dst] = w0[U.p4 + src_row * U.p8 + col];
    }
}

// 34. Only assemble a contiguous tensor for other ops or an explicit readback.
// p0=elements, p1=capacity, p2=length, p3=inner, p4=output, p5=dtype, p6=start.
fn kv_index(e: u32, width: u32) -> u32 {
    let row = e / U.p3;
    return ((row / U.p2) * U.p1 + (U.p6 + row % U.p2) % U.p1) * width + e % U.p3;
}

@compute @workgroup_size(64)
fn kv_cache_assemble_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let tid = gid.y * grid.x * 64u + gid.x;
    if (U.p5 == 1u) {
        let e = tid * 2u;
        if (e >= U.p0) { return; }
        let width = U.p3 + (U.p3 & 1u);
        var packed = w0_load_u16(0u, kv_index(e, width));
        if (e + 1u < U.p0) { packed |= w0_load_u16(0u, kv_index(e + 1u, width)) << 16u; }
        arena[U.p4 + tid] = packed;
    } else if (tid < U.p0) {
        let src = kv_index(tid, U.p3);
        if (U.p5 == 2u) {
            arena[U.p4 + tid * 2u] = w0[src * 2u];
            arena[U.p4 + tid * 2u + 1u] = w0[src * 2u + 1u];
        } else {
            arena[U.p4 + tid] = w0[src];
        }
    }
}

// 35. constant_op: Copy/cast weight tensor w0 into arena[p2] (F32/F16/BF16/I32/I64/U8 source)
//     p0=numel, p1=src_dt (0=F32,1=F16,2=BF16,3=I8,4=U8,5=I32,6=I64), p2=dst_wOff, p3=dst_dt
@compute @workgroup_size(64)
fn constant_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    let s_dt = U.p1;
    let d_dt = U.p3;
    if (d_dt == 5u || d_dt == 6u) {
        var iv: i32 = 0;
        if (s_dt == 5u) { iv = bitcast<i32>(w0[i]); }
        else if (s_dt == 6u) { iv = bitcast<i32>(w0[i * 2u]); }
        else if (s_dt == 1u) {
            let p = unpack2x16float(w0[i >> 1u]);
            iv = i32(select(p.x, p.y, (i & 1u) != 0u));
        } else { iv = i32(ld_w0_f32(i)); }
        if (d_dt == 5u) { arena_store_u32(U.p2, i, bitcast<u32>(iv)); }
        else {
            arena_store_u32(U.p2, i * 2u, bitcast<u32>(iv));
            arena_store_u32(U.p2, i * 2u + 1u, select(0u, 0xFFFFFFFFu, iv < 0));
        }
        return;
    }
    var val: f32 = 0.0;
    if (s_dt == 0u) {
        val = ld_w0_f32(i);
    } else if (s_dt == 1u) {
        let p = unpack2x16float(w0[i >> 1u]);
        val = select(p.x, p.y, (i & 1u) != 0u);
    } else if (s_dt == 2u) {
        let hw = (w0[i >> 1u] >> ((i & 1u) * 16u)) & 0xFFFFu;
        val = bitcast<f32>(hw << 16u);
    } else if (s_dt == 3u) {
        val = f32(extractBits(bitcast<i32>(w0[i >> 2u]), (i & 3u) * 8u, 8u));
    } else if (s_dt == 4u) {
        val = f32((w0[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu);
    } else if (s_dt == 5u) {
        val = f32(bitcast<i32>(w0[i]));
    } else if (s_dt == 6u) {
        val = f32(bitcast<i32>(w0[i * 2u]));
    }
    arena_store_f32(U.p2, i, val);
}

// 36. snake1d_op: y = x + sin(a * x)^2 / (a + 1e-9) over [B, C, L]
//     p0=total (B*C*L), p1=C, p2=L, p3=in_wOff, p4=out_wOff, p5=in_f16
@compute @workgroup_size(64)
fn snake1d_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let c = (idx / U.p2) % U.p1;
    let a = ld_w0_f32(c);
    let v = arena_load(U.p3, idx, U.p5);
    let s = sin(a * v);
    arena_store_f32(U.p4, idx, v + (s * s) / (a + 1.0e-9));
}

// 37. pad_op: 1D..4D padding (mode: 0=constant, 1=reflect, 2=replicate, 3=circular)
//     p0=total_out, p1=ndim | (in_f16<<3) | (mode<<4), p2=in_wOff, p3=out_wOff,
//     p4..p7=in_shape[0..3], p8..p11=out_shape[0..3], p12..p15=pad_before[0..3], f0=pad_val
fn pad_map_coord(idx: i32, len: i32, mode: u32) -> i32 {
    if (idx >= 0 && idx < len) { return idx; }
    if (mode == 2u) { return clamp(idx, 0, len - 1); }
    if (mode == 3u) {
        let r = ((idx % len) + len) % len;
        return r;
    }
    // reflect
    if (len <= 1) { return 0; }
    let period = 2 * (len - 1);
    var r = ((idx % period) + period) % period;
    if (r >= len) { r = period - r; }
    return r;
}

@compute @workgroup_size(64)
fn pad_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let ndim = U.p1 & 7u;
    let in_f16 = (U.p1 >> 3u) & 1u;
    let mode = (U.p1 >> 4u) & 3u;
    let in_sh = array<u32, 4>(U.p4, U.p5, U.p6, U.p7);
    let out_sh = array<u32, 4>(U.p8, U.p9, U.p10, U.p11);
    let pb = array<i32, 4>(bitcast<i32>(U.p12), bitcast<i32>(U.p13), bitcast<i32>(U.p14), bitcast<i32>(U.p15));
    var rem = idx;
    var src_idx: u32 = 0u;
    var src_stride: u32 = 1u;
    var is_const = false;
    for (var ri: u32 = 0u; ri < ndim; ri = ri + 1u) {
        let d = ndim - 1u - ri;
        let od = out_sh[d];
        let coord = i32(rem % od);
        rem = rem / od;
        let sc = coord - pb[d];
        let ind = i32(in_sh[d]);
        if (sc >= 0 && sc < ind) {
            src_idx = src_idx + u32(sc) * src_stride;
        } else if (mode == 0u) {
            is_const = true;
            break;
        } else {
            src_idx = src_idx + u32(pad_map_coord(sc, ind, mode)) * src_stride;
        }
        src_stride = src_stride * in_sh[d];
    }
    let val = select(arena_load(U.p2, src_idx, in_f16), U.f0, is_const);
    arena_store_f32(U.p3, idx, val);
}

// 38. e8_embedding_op: E8 lattice embedding lookup (k=2..4 LUT in w2, pre-expanded F32 scales in w1)
//     p0=M*D, p1=D, p2=in_wOff, p3=out_wOff, p4=idx_dt (2=I32, 3=I64),
//     p5=k_level, p6=n_g, p7=g_blk, p8=row_bytes
fn e8_emb_u8(byte_off: u32) -> u32 {
    return (w0[byte_off >> 2u] >> ((byte_off & 3u) * 8u)) & 0xFFu;
}

fn e8_emb_code(row_byte_off: u32, b: u32, k_level: u32) -> u32 {
    if (k_level == 4u) {
        let o = row_byte_off + b * 2u;
        return e8_emb_u8(o) | (e8_emb_u8(o + 1u) << 8u);
    }
    if (k_level == 2u) {
        return e8_emb_u8(row_byte_off + b);
    }
    let o = row_byte_off + (b >> 1u) * 3u;
    let b0 = e8_emb_u8(o);
    let b1 = e8_emb_u8(o + 1u);
    let b2 = e8_emb_u8(o + 2u);
    if ((b & 1u) == 0u) {
        return b0 | ((b1 & 0x0Fu) << 8u);
    }
    return (b1 >> 4u) | (b2 << 4u);
}

@compute @workgroup_size(64)
fn e8_embedding_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let idx = gid.y * grid.x * 64u + gid.x;
    if (idx >= U.p0) { return; }
    let D = U.p1;
    let m = idx / D;
    let d = idx % D;
    let tok = u32(load_index_i32(U.p2, m, U.p4, 0u));
    let b = d >> 3u;
    let lane = d & 7u;
    let k_level = U.p5;
    let code = e8_emb_code(tok * U.p8, b, k_level);
    let gi = b / U.p7;
    let sc = ld_w1_f32(tok * U.p6 + gi);
    let lut_word = w2[code * 2u + (lane >> 2u)];
    let q_i8 = extractBits(bitcast<i32>(lut_word), (lane & 3u) * 8u, 8u);
    let coord = f32(q_i8) * select(0.25, 0.20439045214515642, k_level == 2u);
    arena_store_f32(U.p3, idx, coord * sc);
}
`;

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

// Bound each tail bucket's softmax mass by the probabilities of its
// smallest and largest scores. Cutoffs and cumulative probabilities
// inside the prefix use the same order as the full sampler. Accept a
// token only if both ends of the possible draw interval select it.
// Otherwise reuse the draw after reading back the full vocabulary.
function samplePrefix(scores, order, max, bound, limit, topP, scratch, masses, temperature) {
  if (!Number.isFinite(bound) || !Number.isFinite(max)) return;
  if (!scratch.prefix || scratch.prefix.length < order.length) scratch.prefix = new Float64Array(order.length);
  const sums = scratch.prefix;
  let n = 0, lo = 0;
  for (; n < order.length; n++) {
    const score = scores[order[n]];
    if (score <= bound) break;
    lo += Math.exp(score - max);
    sums[n] = lo;
  }
  if (!n || !Number.isFinite(lo) || !lo) return;
  const next = Math.exp(bound - max);
  const pad = 8 * Number.EPSILON * limit;
  const bits = scratch.scoreBits ??= new Uint32Array(1);
  const value = scratch.scoreValue ??= new Float32Array(bits.buffer);
  const weight = key => {
    bits[0] = key >= 0x80000000 ? key ^ 0x80000000 : ~key;
    return Math.exp(Math.fround(value[0] / temperature) - max);
  };
  const prefix = lo;
  lo += (order.length - n) * next;
  let hi = lo;
  let previous = 0xffffffff, left = limit - order.length;
  for (let j = 0; j < masses.length; j += 3) {
    const size = masses[j];
    if (!size) continue;
    const largest = masses[j + 1], smallest = ~masses[j + 2] >>> 0;
    if (largest > previous || smallest > largest) return;
    previous = smallest;
    if (left > 0) {
      const count = Math.min(size, left);
      hi += count * weight(largest);
      lo += count * weight(smallest);
      left -= count;
    }
  }
  if (left || !Number.isFinite(hi)) return;
  // Bound Float64 summation error as well as the omitted scores.
  const margin = Math.max(1, hi) * pad;
  lo = Math.max(prefix, lo - margin);
  hi += margin;
  const lower = x => {
    let a = 0, b = n;
    while (a < b) {
      const m = (a + b) >>> 1;
      if (sums[m] < x) a = m + 1;
      else b = m;
    }
    return a;
  };
  if (topP > 0 && topP < 1) {
    const low = lower(lo * topP), high = lower(hi * topP);
    lo = low < n ? sums[low] : lo * topP;
    hi = high < n ? sums[high] : Math.min(hi, hi * topP + next + margin);
  }
  const draw = Math.random();
  const i = lower(lo * draw);
  if (i < n && sums[i] >= hi * draw) return order[i];
  scratch.pendingDraw = draw;
}

function sampleCandidates(mapped, capacity, { temperature, topP, topK, scratch }, vocab) {
  const data = new Uint32Array(mapped);
  const count = data[0];
  if (!count || count > capacity) return undefined;
  const floats = new Float32Array(mapped);
  // GPU append order is arbitrary. Sort by original ID before resolving
  // equal scaled scores, retaining the compacted index in the low bits.
  scratch.tagged ??= new Float64Array(capacity);
  scratch.filtered ??= new Float32Array(capacity);
  const ids = scratch.tagged.subarray(0, count);
  const scores = scratch.filtered.subarray(0, count);
  for (let i = 0; i < count; ++i) ids[i] = data[2 * i + 2] * capacity + i;
  ids.sort();
  let max = -Infinity;
  for (let i = 0; i < count; ++i) {
    const v = floats[(ids[i] % capacity) * 2 + 3] / temperature;
    scores[i] = v;
    if (v > max) max = v;
  }
  const order = sampleOrder(scores, -Infinity, topK, scratch);
  // Rounding after scaling can create ties across the filter boundary.
  // Only trust scores strictly above it without examining the tail.
  const bound = Math.fround(floats[1] / temperature);
  const fixed = topK && topK <= count && scores[order[topK - 1]] > bound;
  if (!fixed && topK && topK <= SAMPLE_LANES / 2) return undefined;
  const index = fixed ? drawSample(scores, order, max, topP, topK, scratch) :
    samplePrefix(scores, order, max, bound, Math.min(topK || vocab, vocab), topP, scratch,
      data.subarray((capacity + 1) * 2), temperature);
  if (index === undefined) return undefined;
  return Math.floor(ids[index] / capacity);
}

// Prefilling multiple tokens at once is valid when the only cross-token
// dependency is causal attention. Follow the dynamic axis through the DAG,
// including head reshapes. Unknown operators keep one-token execution.
function promptCapacity({ inputs, ops, tensorMeta }, tokenInput, posInput) {
  const token = tensorMeta.get(tokenInput);
  const symbol = token?.symShape?.at(-1);
  const limit = token?.shape.at(-1);
  if (typeof symbol !== "string" || !symbol || !Number.isSafeInteger(limit) || limit <= 1 ||
      token.shape.slice(0, -1).some(n => n !== 1) || tokenInput === posInput ||
      inputs.some(t => !["I64", "I32"].includes(t.dtype) ||
        (t.name !== tokenInput && (t.name !== posInput || numelOf(t.shape) !== 1)))) return 1;
  const axes = new Map([[tokenInput, token.shape.length - 1]]);
  const cache = new Set();
  for (const { op, inputs: names, outputs: [dst], attrs: a, weights } of ops) {
    const src = names[0];
    const axis = axes.get(src);
    if (axis === undefined) return 1;
    const shape = tensorMeta.get(src).shape;
    const out = tensorMeta.get(dst);
    const time = shape.length === 4 && String(a.layout).toLowerCase() === "bthd" ? 1 : shape.length - 2;
    let next = axis;
    if (axis === -1) {
      // The final-token slice may feed logits, never a cache or positional op.
      if (op === "kv_cache_update" || op === "rope" || names.some(n => axes.get(n) !== -1)) return 1;
    } else if (op === "rope") {
      if (!posInput || names.length !== 2 || names[1] !== posInput || axis !== time) return 1;
    } else if (op === "kv_cache_update") {
      if (normalizeAxis(a.axis ?? 2, shape.length) !== axis) return 1;
      cache.add(dst);
      continue;
    } else if (op === "sdpa") {
      if (names.length !== 3 || !cache.has(names[1]) || !cache.has(names[2]) || axis !== time ||
          !(a.is_causal ?? a.causal) || a.causal_alignment === "upper_left" || weights.attn_mask) return 1;
    } else if (op === "transpose" || op === "permute") {
      next = transposeAxes(a, shape.length).indexOf(axis);
      if (next < 0) return 1;
    } else if (op === "reshape") {
      const target = a.shape ?? a.target_shape ?? out.symShape;
      if (!Array.isArray(target)) return 1;
      next = target.findIndex(d => d === -1 || d === symbol);
      if (next < 0 || target.some((d, i) => i !== next && d !== out.shape[i]) ||
          numelOf(shape.slice(0, axis)) !== numelOf(out.shape.slice(0, next)) ||
          numelOf(shape.slice(axis + 1)) !== numelOf(out.shape.slice(next + 1))) return 1;
    } else if (op === "slice") {
      if (normalizeAxis(a.axis ?? a.dim ?? -1, shape.length) !== axis ||
          Number(a.start) !== -1 || a.end != null) return 1;
      next = -1;
    } else if (op === "embedding") {
      if (src !== tokenInput) return 1;
    } else {
      if (!["w4_linear", "w8_linear", "e8_linear", "linear", "rms_norm", "layer_norm", "shared_fwht",
            "fwht_block", "add", "sub", "residual_add", "mul", "div", "silu", "gelu", "relu",
            "sigmoid", "tanh", "scale", "cast"].includes(op) || axis === shape.length - 1 ||
          names.some(n => axes.get(n) !== axis || tensorMeta.get(n).shape.length !== shape.length)) return 1;
    }
    if (next >= 0 && (out.symShape?.[next] !== symbol || out.shape[next] !== limit)) return 1;
    axes.set(dst, next);
  }
  return cache.size ? limit : 1;
}

function readCString(memBuf, ptr) {
  if (!ptr) return "";
  const u8 = new Uint8Array(memBuf);
  let end = ptr;
  while (end < u8.length && u8[end] !== 0) end++;
  return new TextDecoder().decode(u8.subarray(ptr, end));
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

function canExecuteOnWebGPU(rawGraph) {
  if (!rawGraph || !Array.isArray(rawGraph.ops)) return false;
  // Match the graph loader's numeric IDs, named references and inline IO.
  const tensors = new Map();
  function register(t, name = t?.name) {
    if (!t || typeof t !== "object") return;
    const prev = tensors.get(t.id) || tensors.get(name);
    const meta = prev ? { ...prev, ...t } : t;
    if (meta.id != null) tensors.set(meta.id, meta);
    if (name) tensors.set(name, meta);
  }
  if (Array.isArray(rawGraph.tensors)) {
    for (const t of rawGraph.tensors) register(t);
  } else {
    for (const [name, t] of Object.entries(rawGraph.tensors || {})) register(t, name);
  }
  for (const t of rawGraph.inputs || []) register(t);
  for (const t of rawGraph.outputs || []) register(t);
  for (const t of tensors.values()) {
    if (!["F32", "F16", "I32", "I64"].includes(normalizeDtypeStr(t.dtype))) return false;
  }
  for (const op of rawGraph.ops) {
    const opName = op ? String(op.op || op.type || "").toLowerCase() : "";
    if (!WEBGPU_SUPPORTED_OPS.has(opName)) return false;
    const inputs = (op.inputs || []).map(id => tensors.get(id) || id);
    const attrs = op.attrs || op;
    const rank = t => (t?.shape || t?.sym_shape || []).length;
    if (["transpose", "permute", "add", "sub", "mul", "div", "pow", "where", "gather", "matmul"].includes(opName) &&
        inputs.some(t => rank(t) > 4)) return false;
    if (opName === "sdpa" && ![3, 4].includes(rank(inputs[0]))) return false;
    if (opName === "div" && (attrs.rounding_mode || inputs.length !== 2 ||
        inputs.some(t => !["F16", "F32"].includes(normalizeDtypeStr(t?.dtype))))) return false;
    if (opName === "cast") {
      // The integer shader modes only copy words of the same type.
      const ref = op.outputs?.[0] ?? op.output;
      const output = tensors.get(ref) || ref;
      const from = normalizeDtypeStr(inputs[0]?.dtype);
      const to = normalizeDtypeStr(attrs.to || attrs.dtype || output?.dtype);
      if (from !== to && (from.startsWith("I") || to.startsWith("I"))) return false;
    }
    if (opName === "conv2d" && rank(inputs[0]) !== 4) return false;
    if (opName.startsWith("conv") && attrs.padding_mode && attrs.padding_mode !== "zeros") return false;
    if (opName.includes("pool") && (attrs.ceil_mode || attrs.divisor_override != null ||
        [attrs.dilation, attrs.dil_h, attrs.dil_w].flat().some(d => d != null && Number(d) !== 1))) return false;
    // Floating-point GPU kernels cannot preserve wide integral values.
    if (["I32", "I64"].includes(normalizeDtypeStr(inputs[0]?.dtype)) &&
        !["reshape", "embedding", "e8_embedding", "where", "cast", "transpose", "permute", "slice", "concat", "gather", "kv_cache_update"].includes(opName)) {
      return false;
    }
  }
  return true;
}

// Resolve both v1 inline descriptors and ID references, preserving metadata
// when a descriptor contains only an ID. Shared by the bundle and WASM paths.
export function extractGraphIoMeta(rawGraph) {
  const byId = new Map();
  const byName = new Map();
  const maxDims = rawGraph.max_dims || {};
  function register(t) {
    const prev = byId.get(t.id) || byName.get(t.name);
    const id = t.id ?? prev?.id;
    const name = t.name || prev?.name || (id != null ? `t${id}` : "");
    if (!name) throw new Error("Missing tensor name and id");
    const dtype = normalizeDtypeStr(t.dtype || prev?.dtype);
    const symShape = t.sym_shape ?? prev?.symShape ?? null;
    const dims = t.shape ?? t.max_shape ?? prev?.shape ?? symShape;
    const shape = dims?.map(d => typeof d === "string" ? evalSymDim(d, maxDims) : Number(d));
    const meta = { id, name, dtype, shape, symShape };
    if (id != null) byId.set(id, meta);
    byName.set(name, meta);
    return meta;
  }
  if (Array.isArray(rawGraph.tensors)) {
    for (const t of rawGraph.tensors) register(t);
  } else {
    for (const [name, t] of Object.entries(rawGraph.tensors || {})) register({ name, ...t });
  }
  function resolve(ref) {
    const meta = typeof ref === "object" && ref !== null ? register(ref)
      : typeof ref === "number" ? byId.get(ref) : byName.get(ref);
    if (!meta || !meta.shape) throw new Error(`Unknown or incomplete tensor ${JSON.stringify(ref)}`);
    return meta;
  }
  const inputs = (rawGraph.inputs || []).map(resolve);
  const outputs = (rawGraph.outputs || []).map(resolve);
  return { byId, byName, inputs, outputs };
}

const RAW_ARRAYS = Object.freeze({
  F32: Float32Array, F16: Uint16Array, BF16: Uint16Array,
  I64: BigInt64Array, I32: Int32Array, I8: Int8Array, U8: Uint8Array,
});

function typedInput(data, dtype) {
  const ArrayType = RAW_ARRAYS[dtype];
  if (!ArrayType) throw new TypeError(`Unsupported input dtype ${dtype}`);
  if (data instanceof ArrayType) return data;
  if (dtype === "F16") return Uint16Array.from(data, v => f32ToF16Bits(Number(v)));
  if (dtype === "BF16") return Uint16Array.from(data, v => f32ToBF16Bits(Number(v)));
  if (dtype === "F32") return Float32Array.from(data, Number);
  if (dtype === "I64") return BigInt64Array.from(data, v => {
    if (typeof v !== "bigint" && !Number.isSafeInteger(v)) {
      throw new RangeError("Use bigint for large integer inputs");
    }
    const x = BigInt(v);
    if (BigInt.asIntN(64, x) !== x) throw new RangeError("I64 input out of range");
    return x;
  });
  const bits = ArrayType.BYTES_PER_ELEMENT * 8;
  const min = dtype === "U8" ? 0 : -(2 ** (bits - 1));
  const max = min + 2 ** bits - 1;
  return ArrayType.from(data, v => {
    const n = Number(v);
    if (!Number.isInteger(n) || n < min || n > max) throw new RangeError(`${dtype} input out of range`);
    return n;
  });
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

// ============================================================================
// KiriWebSession — Static-Arena Graph IR Session
// ============================================================================

// Internal hand-off between autoregressive functions on the same GPUDevice.
// Each buffer outlives the next run's arena writes and is owned by the producer.
class DeviceState {
  constructor(device, buffer, dtype, shape, offset = 0) {
    this.device = device;
    this.buffer = buffer;
    this.offset = offset;
    this.dtype = dtype;
    this.shape = shape.slice();
    this.length = numelOf(shape);
  }
}

export class KiriWebSession {
  /**
   * @private — Use `await KiriWebSession.load(...)`
   */
  constructor({ backend, wasm = null, webgpu = null }) {
    this.backend = backend;
    this._graph = this._plan = this._safetensors = null;
    this._wasm = wasm || null;
    this._webgpu = webgpu || null;
    this._destroyed = false;
    this._runAllocCount = 0;
    this._readbackBytes = 0;
    this._running = false;
    this._invalidState = false;
    this._requestedOutputs = null;
    this._lastStepOutputs = null;

    // C++20 WASM Session state (when backend === "wasm")
    this._wasmSessPtr = 0;
    this._wasmCtrlPtr = 0;
    this._wasmNamesPtr = 0;
    this._wasmStagePtr = 0;
    this._wasmStageCap = 0;
    /** @type {Map<string, {namePtr: number, dtype: string, maxShape: number[], maxBytes: number}>} */
    this._wasmInputs = new Map();
    /** @type {Map<string, {namePtr: number, dtype: string, maxShape: number[]}>} */
    this._wasmOutputs = new Map();
    /** @type {Map<string, number[]>} */
    this._wasmShapes = new Map();

    // WebGPU state (when backend === "webgpu")
    this._symBindings = {};
    /** @type {Map<string, number[]>} */
    this._activeShapes = new Map();
    /** @type {Map<string, number[]>} */
    this._activeInputShapes = new Map();
    this._shapesDirty = false;

    this._gpuArenaBuf = null;
    this._gpuGreedy = null;
    this._gpuAttentionBuf = null;
    this._gpuScratchOutBuf = null;
    this._gpuScratchOutFloats = 0;
    this._gpuProjectionTmpBuf = null;
    this._gpuGraphProgram = null;
    this._gpuDummyBuf = null;
    this._gpuDummyRwBuf = null;
    /** @type {Array<{name: string, buf: GPUBuffer, curLen: number, prevLen: number, newLen: number, tNew: number, keep: number, srcShift: number, inSkip: number, maxLen: number, axis: number, ring: boolean, dtype: string, elemBytes: number, opIndex: number}>} */
    this._gpuKvSlots = [];
    /** @type {Map<number, object>} */
    this._gpuKvSlotByOp = new Map();
    this._gpuKvByOutput = new Map();
    this._hasKvCacheOps = false;
    this._gpuPrefixEnd = undefined;
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightBufs = new Map();
    this._gpuWeightQueued = 0;
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightF32Bufs = new Map();
    /** @type {Array<GPUBuffer>} */
    this._gpuOwnedBufs = [];
    /** @type {Map<string, {page: object, offset: number, maxBytes: number, dtype: string, elemBytes: number}>} */
    this._gpuOutputReadbacks = new Map();
    this._gpuReadbackPages = [];
    this._hasMappedOutputs = false;
    this._gpuOutputStages = null;
    /** @type {Map<string, Uint16Array | Float32Array | Int32Array | BigInt64Array>} */
    this._gpuOutputRawCache = new Map();
    this._gpuStateInputs = new Map();
    this._gpuCompiledOps = [];
    this._graphUniformPages = [];
    this._kvUniformPages = [];
    this._kvReplay = false;
    this._kvReplayReady = false;
    this._gpuPrepared = null;
    this._gpuTransfers = null;
    this._kvConsumers = [];
  }

  /**
   * Load a KIRI Graph IR model (`kiri_graph.json` + binary `model.safetensors`)
   * onto WebGPU (single `GPUCommandEncoder`) or C++20 WASM32+SIMD128 (static-arena Graph IR engine).
   */
  static async load(graphJson, safetensorsBuffer, options = {}) {
    const rawReq = String(options.device ?? options.backend ?? "auto").toLowerCase();
    let requested = rawReq;
    if (requested === "cpu") requested = "wasm";
    if (requested !== "auto" && requested !== "webgpu" && requested !== "wasm") {
      throw new Error(`Invalid device/backend '${rawReq}': expected 'auto', 'webgpu', 'wasm', or 'cpu'`);
    }

    const rawGraph = typeof graphJson === "string" ? JSON.parse(graphJson) : graphJson;
    const gpuSupportedGraph = requested !== "wasm" && canExecuteOnWebGPU(rawGraph);

    // A bundle creates one resource map per safetensors image. Sessions
    // retain independent mutable arenas while sharing immutable weights.
    const resources = options._bundleResources ?? new Map();
    const strictGPU = requested === "webgpu" && options.strictBackend;
    if (strictGPU && !gpuSupportedGraph) throw new Error("Graph is unsupported by the requested WebGPU backend");

    let fallbackReason;
    if (gpuSupportedGraph) {
      let session;
      try {
        let shared = resources.get("webgpu");
        const webgpu = shared?.runtime || options.webgpuRuntime || await loadKiriWebGPU({
          wgslSource: options.wgslSource, wgslUrl: options.wgslUrl,
        });
        if (!shared) {
          shared = { runtime: webgpu, owned: !options.webgpuRuntime, users: 0, raw: new Map(), f32: new Map() };
          resources.set("webgpu", shared);
        }
        session = new KiriWebSession({ backend: "webgpu", webgpu });
        session._retainResources(resources, shared);
        shared.safetensors ??= parseSafetensors(safetensorsBuffer);
        session._safetensors = shared.safetensors;
        session._gpuWeightBufs = shared.raw;
        session._gpuWeightF32Bufs = shared.f32;
        session._graph = normalizeGraph(rawGraph, shared.safetensors.tensors);
        const limit = Math.min(webgpu.device.limits.maxStorageBufferBindingSize, webgpu.device.limits.maxBufferSize);
        shared.uses ??= countWeightUses(options._bundleGraphs ?? [rawGraph]);
        session._plan = planWebGpuArena(session._graph, shared.safetensors.tensors, shared.uses, limit, webgpu);
        if (session._plan.arenaBytes > limit) throw new RangeError("WebGPU arena exceeds device limits");
        session._symBindings = { ...session._graph.maxDims };
        for (const [name, alloc] of session._plan.allocations) session._activeShapes.set(name, alloc.shape.slice());
        for (const input of session._graph.inputs) session._activeInputShapes.set(input.name, input.shape.slice());
        await session._initWebGPU();
        if (!options._bundleResources) KiriWebSession._releaseHostWeights(resources);
        return session;
      } catch (error) {
        session?.destroy();
        if (strictGPU || (requested === "webgpu" && !options._bundleResources)) throw error;
        fallbackReason = String(error?.message || error);
      }
    }

    let shared = resources.get("wasm");
    if (!shared) {
      const wasm = options.wasmRuntime || await loadKiriWasm(
        options.wasmSource || options.wasmUrl || new URL("../dist/kiri_runtime.wasm", import.meta.url),
      );
      shared = { runtime: wasm, users: 0, weightsPtr: 0 };
      resources.set("wasm", shared);
    }
    const session = new KiriWebSession({ backend: "wasm", wasm: shared.runtime });
    session._retainResources(resources, shared);
    session.fallbackReason = fallbackReason;
    try {
      const graphJsonStr = typeof graphJson === "string" ? graphJson : JSON.stringify(graphJson);
      let source = safetensorsBuffer;
      if (!shared.weightsPtr && source !== shared.runtime.memory.buffer && source?.buffer !== shared.runtime.memory.buffer) {
        const parsed = resources.get("webgpu")?.safetensors;
        source = wasmWeightSubset(parsed, options._bundleGraphs, rawGraph) ?? source;
      }
      await session._initWasmSession(graphJsonStr, rawGraph, source);
      return session;
    } catch (error) {
      session.destroy();
      throw error;
    }
  }

  // Fetch decodes compressed bodies before exposing their bytes. Validate
  // the tensor table before reserving a destination of an inferred length.
  static _safetensorsPayloadSize(header) {
    const entries = JSON.parse(new TextDecoder().decode(header));
    let size = 0, payload = 0;
    for (const [name, info] of Object.entries(entries)) {
      if (name === "__metadata__") continue;
      // The native parser accepts additional dtype aliases. Only reserve
      // space in advance when the whole table can be validated here.
      if (!SAFETENSORS_DTYPE_BYTES[String(info?.dtype).toUpperCase()]) return Infinity;
      const { start, len } = tensorLayout(name, info, Number.MAX_SAFE_INTEGER);
      size = Math.max(size, start + len);
      payload += len;
    }
    return size === payload ? size : Infinity;
  }

  // Upload is complete. Dynamic shape propagation only uses weight metadata.
  // Drop views in place because shape-update callbacks retain some entries.
  static _releaseHostWeights(resources) {
    const weights = resources.get("webgpu")?.safetensors;
    if (!weights) return;
    for (const entry of weights.tensors.values()) {
      entry.bytes = entry.buffer = entry.dataView = entry._f32Cache = null;
      entry.asFloat32 = null;
    }
  }

  _retainResources(resources, shared) {
    this._resources = resources;
    this._shared = shared;
    ++shared.users;
  }

  _releaseResources() {
    const shared = this._shared;
    this._shared = null;
    if (!shared || --shared.users !== 0) return;
    this._resources.delete(this.backend);
    if (shared.weightsPtr) shared.runtime.exports.kiri_wasm_free(shared.weightsPtr);
    for (const cache of [shared.raw, shared.f32]) {
      if (!cache) continue;
      for (const buf of cache.values()) buf.destroy();
      cache.clear();
    }
    if (shared.owned) shared.runtime.destroy();
  }

  // --------------------------------------------------------------------------
  // Initialization: C++20 Static-Arena Graph IR Session inside WASM32+SIMD128
  // --------------------------------------------------------------------------

  async _initWasmSession(graphJsonStr, rawGraph, safetensorsBuffer) {
    const wasm = this._wasm;
    const ex = wasm.exports;
    if (typeof ex.kiri_session_load_memory !== "function") {
      throw new Error("Loaded WASM module does not export kiri_session_load_memory");
    }

    const enc = new TextEncoder();
    const jsonBytes = enc.encode(graphJsonStr);
    if (!this._shared.weightsPtr) {
      const stream = !(safetensorsBuffer instanceof ArrayBuffer) && !ArrayBuffer.isView(safetensorsBuffer) &&
        typeof safetensorsBuffer?.readInto === "function";
      const source = stream ? safetensorsBuffer : toArrayBufferSlice(safetensorsBuffer);
      const size = source.byteLength;
      if (size > 0xffffffff) throw new RangeError("Safetensors image exceeds wasm32 capacity");
      const resident = source.buffer === wasm.memory.buffer;
      const ptr = ex.kiri_wasm_alloc(size) >>> 0;
      if (!ptr) throw new Error("WASM allocation failed for safetensors weights");
      this._shared.weightsPtr = ptr;
      this._shared.weightBytes = size;
      // The same runtime can grow while network reads are pending.
      const destination = () => new Uint8Array(wasm.memory.buffer, ptr, size);
      if (stream) await source.readInto(destination);
      else destination().set(new Uint8Array(resident ? wasm.memory.buffer : source.buffer, source.byteOffset, size));
    }

    const jsonPtr = ex.kiri_wasm_alloc(jsonBytes.byteLength) >>> 0;
    if (jsonPtr === 0) {
      throw new Error(`kiri_wasm_alloc(${jsonBytes.byteLength}) failed for graph JSON`);
    }
    new Uint8Array(wasm.memory.buffer).set(jsonBytes, jsonPtr);

    let sessPtr;
    try {
      sessPtr = ex.kiri_session_load_memory(
        jsonPtr, jsonBytes.byteLength, this._shared.weightsPtr, this._shared.weightBytes,
        0, // keep the shared backing store alive until the final session is freed
        0, // opts == NULL (default options)
      ) >>> 0;
    } finally {
      ex.kiri_wasm_free(jsonPtr);
    }

    if (sessPtr === 0) {
      const errPtr = ex.kiri_session_last_error(0) >>> 0;
      const errMsg = readCString(wasm.memory.buffer, errPtr) || "unknown C++20 session load error";
      throw new Error(`kiri_session_load_memory failed: ${errMsg}`);
    }

    this._wasmSessPtr = sessPtr;

    // Control scratch block (512 bytes, allocated ONCE for zero-alloc v2 ABI calls):
    //   [0..79]    KiriSessionStats (80 bytes)
    //   [80..159]  KiriTensorInfo (80 bytes)
    //   [160..163] const void** out_ptr
    //   [164..167] int out_ndim
    //   [168..231] int64_t out_shape[8]
    //   [232..295] int64_t in_shape[8]
    //   [296..343] KiriGenerateConfig (48 bytes)
    //   [344..347] int out_num_tokens
    const ctrlPtr = ex.kiri_wasm_alloc(512) >>> 0;
    if (ctrlPtr === 0) {
      this.destroy();
      throw new Error("kiri_wasm_alloc(512) failed for session control block");
    }
    this._wasmCtrlPtr = ctrlPtr;

    const ioMeta = extractGraphIoMeta(rawGraph);
    const numInputs = ex.kiri_session_num_inputs(sessPtr) | 0;
    const numOutputs = ex.kiri_session_num_outputs(sessPtr) | 0;

    const inputNames = [];
    for (let i = 0; i < numInputs; i++) {
      if ((ex.kiri_session_input_info(sessPtr, i, ctrlPtr + 80) | 0) !== 0) {
        this.destroy();
        throw new Error(`kiri_session_input_info(${i}) failed`);
      }
      const p = new DataView(wasm.memory.buffer).getUint32(ctrlPtr + 80, true);
      inputNames.push(readCString(wasm.memory.buffer, p));
    }
    const outputNames = [];
    for (let i = 0; i < numOutputs; i++) {
      if ((ex.kiri_session_output_info(sessPtr, i, ctrlPtr + 80) | 0) !== 0) {
        this.destroy();
        throw new Error(`kiri_session_output_info(${i}) failed`);
      }
      const p = new DataView(wasm.memory.buffer).getUint32(ctrlPtr + 80, true);
      outputNames.push(readCString(wasm.memory.buffer, p));
    }

    // Store all NUL-terminated input/output names in ONE contiguous buffer
    const allNames = [...new Set([...inputNames, ...outputNames])];
    const encodedNames = allNames.map((n) => enc.encode(n));
    let totalNameBytes = 0;
    for (const b of encodedNames) totalNameBytes += b.byteLength + 1;
    const namesPtr = ex.kiri_wasm_alloc(Math.max(16, totalNameBytes)) >>> 0;
    if (namesPtr === 0) {
      this.destroy();
      throw new Error("kiri_wasm_alloc failed for session IO names");
    }
    this._wasmNamesPtr = namesPtr;

    const namePtrMap = new Map();
    {
      const heap = new Uint8Array(wasm.memory.buffer);
      let cur = namesPtr;
      for (let i = 0; i < allNames.length; i++) {
        heap.set(encodedNames[i], cur);
        heap[cur + encodedNames[i].byteLength] = 0;
        namePtrMap.set(allNames[i], cur);
        cur += encodedNames[i].byteLength + 1;
      }
    }

    let maxInputBytes = 64;
    for (const name of inputNames) {
      const meta = ioMeta.byName.get(name) || { dtype: "F32", shape: [] };
      const elemBytes = SAFETENSORS_DTYPE_BYTES[meta.dtype] || 4;
      const maxBytes = Math.max(elemBytes, numelOf(meta.shape) * elemBytes);
      if (maxBytes > maxInputBytes) maxInputBytes = maxBytes;
      this._wasmInputs.set(name, {
        namePtr: namePtrMap.get(name),
        dtype: meta.dtype,
        maxShape: meta.shape.slice(),
        symShape: meta.symShape,
        maxBytes,
      });
      this._wasmShapes.set(name, meta.shape.slice());
    }

    for (const name of outputNames) {
      const meta = ioMeta.byName.get(name) || { dtype: "F32", shape: [] };
      this._wasmOutputs.set(name, {
        namePtr: namePtrMap.get(name),
        dtype: meta.dtype,
        maxShape: meta.shape.slice(),
      });
      this._wasmShapes.set(name, meta.shape.slice());
    }

    // setInput and generate never use the staging area concurrently.
    // Reserve room for short token sequences even for a single-token input.
    for (const meta of this._wasmInputs.values()) {
      if (meta.dtype === "I64") maxInputBytes = Math.max(4096, maxInputBytes);
    }
    this._reserveWasmStage(maxInputBytes);
  }

  _reserveWasmStage(bytes) {
    if (bytes <= this._wasmStageCap) return;
    const capacity = alignUp(bytes, WASM_ALIGN);
    if (!Number.isSafeInteger(capacity) || capacity > 0x7fffffff) throw new RangeError("WASM staging size exceeds wasm32 capacity");
    const ex = this._wasm.exports;
    const ptr = ex.kiri_wasm_alloc(capacity) >>> 0;
    if (!ptr) throw new Error(`kiri_wasm_alloc(${capacity}) failed for input staging buffer`);
    if (this._wasmStagePtr) ex.kiri_wasm_free(this._wasmStagePtr);
    this._wasmStagePtr = ptr;
    this._wasmStageCap = capacity;
  }

  // --------------------------------------------------------------------------
  // Initialization: WebGPU Single Contiguous Arena GPUBuffer
  // --------------------------------------------------------------------------

  async _initWebGPU() {
    const rt = this._webgpu;
    const device = rt.device;

    let program = GRAPH_PROGRAMS.get(device);
    if (!program) {
      const module = device.createShaderModule({ label: "kiri_graph_ops_wgsl", code: GRAPH_OPS_WGSL });
      program = {
        module, info: module.getCompilationInfo?.(), pipelines: Object.create(null), flat: new Set(),
      };
      GRAPH_PROGRAMS.set(device, program);
    }
    this._gpuGraphProgram = program;
    const info = await program.info;
    const errors = info?.messages?.filter(m => m.type === "error");
    if (errors?.length) {
      throw new Error(
        `KIRI Graph Ops WGSL error:\n${errors.map(e => `L${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`,
      );
    }
    await checkedGPU(device, () => this._buildPipelines(() => this._compileWebGPUGraph(rt, device)));
  }

  // Start compiling independent variants as the plan is built. Pending
  // entries stay local to this session so a concurrent user of the same
  // device can never see a placeholder in its shared pipeline cache.
  _buildPipelines(build) {
    const device = this._webgpu.device;
    if (!device.createComputePipelineAsync) return build();
    const caches = new Map(), ready = new Map(), jobs = [];
    this._gpuPipelineBatch = (cache, key, descriptor, flat = null) => {
      if (!caches.has(cache)) caches.set(cache, new Map());
      const pending = caches.get(cache);
      if (pending.has(key)) return pending.get(key);
      const ticket = { flat };
      pending.set(key, ticket);
      jobs.push(device.createComputePipelineAsync(descriptor).then(pipeline => {
        cache[key] ??= pipeline;
        flat?.add(cache[key]);
        ready.set(ticket, cache[key]);
      }));
      return ticket;
    };
    try {
      build();
    } catch (error) {
      if (!jobs.length) throw error;
      jobs.push(Promise.reject(error));
    } finally {
      this._gpuPipelineBatch = null;
    }
    if (!jobs.length) return;
    return Promise.allSettled(jobs).then(results => {
      // Settle every request before an error can release the device.
      for (const result of results) if (result.status === "rejected") throw result.reason;
      for (const step of this._gpuCompiledOps) step.pipeline = ready.get(step.pipeline) ?? step.pipeline;
      const greedy = this._gpuGreedy;
      if (greedy) {
        greedy.tiles = ready.get(greedy.tiles) ?? greedy.tiles;
        greedy.feedback = ready.get(greedy.feedback) ?? greedy.feedback;
      }
    });
  }

  _graphPipeline(entryPoint, variant = "", constants = undefined) {
    const program = this._gpuGraphProgram;
    const key = entryPoint + variant;
    let pipeline = program.pipelines[key];
    if (!pipeline) {
      const descriptor = {
        label: `kiri_graph_${key}`, layout: program.layout,
        compute: { module: program.module, entryPoint, constants },
      };
      const flat = FLAT_GRAPH_KERNELS.has(entryPoint) ? program.flat : null;
      if (this._gpuPipelineBatch) return this._gpuPipelineBatch(program.pipelines, key, descriptor, flat);
      pipeline = this._webgpu.device.createComputePipeline(descriptor);
      program.pipelines[key] = pipeline;
      flat?.add(pipeline);
    }
    return pipeline;
  }

  _compileWebGPUGraph(rt, device) {
    const program = this._gpuGraphProgram;
    program.bgl ??= device.createBindGroupLayout({
      label: "kiri_graph_ops_bgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });
    program.layout ??= device.createPipelineLayout({
      label: "kiri_graph_ops_pl", bindGroupLayouts: [program.bgl],
    });

    this._gpuDummyBuf = device.createBuffer({
      label: "kiri_graph_dummy",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this._gpuDummyBuf, 0, new Float32Array(1));
    this._gpuOwnedBufs.push(this._gpuDummyBuf);

    this._gpuDummyRwBuf = device.createBuffer({
      label: "kiri_graph_dummy_rw",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this._gpuDummyRwBuf, 0, new Float32Array(1));
    this._gpuOwnedBufs.push(this._gpuDummyRwBuf);

    // 2. Allocate ONE contiguous static activation arena GPUBuffer
    const arenaSize = Math.max(WEBGPU_ALIGN, align4(this._plan.arenaBytes));
    this._gpuArenaBuf = device.createBuffer({
      label: "kiri_static_arena",
      size: arenaSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(this._gpuArenaBuf);

    // 3. Determine max scratch sizes (F16 output staging + FWHT/shared_basis/LRQ/FFN tmp)
    // A transform, basis, low-rank or FFN intermediate is consumed by
    // the next dispatch. These lifetimes never overlap, even with both
    // FWHT and low-rank correction on a single projection.
    let maxProjectionFloats = 0;
    let maxF16OutFloats = 0;
    let maxAttentionBytes = 0;

    for (const op of this._graph.ops) {
      const outAlloc = this._plan.allocations.get(op.outputs[0]);
      if (op.op === "sdpa" && outAlloc.dtype === "F32" && op.inputs.length === 3 && !op.weights.attn_mask) {
        const q = this._plan.allocations.get(op.inputs[0]).shape;
        const k = this._plan.allocations.get(op.inputs[1]).shape;
        const time = q.length === 4 && op.attrs.layout?.toLowerCase() === "bthd" ? 1 : q.length - 2;
        const heads = numelOf(q) / (q[time] * q.at(-1));
        const dv = outAlloc.shape.at(-1);
        if (k[time] > 16 && supportsAttentionTile(q.at(-1), dv)) {
          const shards = Math.min(128, ceilDiv(k[time], 16));
          // A bounded scratch region is shared across all attention ops.
          const stripes = Math.min(2048, heads * q[time] * shards);
          maxAttentionBytes = Math.max(maxAttentionBytes, stripes * (dv + 2) * 4);
        }
      }
      if (
        outAlloc &&
        outAlloc.dtype === "F16" &&
        op.op !== "cast" &&
        op.op !== "reshape" &&
        op.op !== "kv_cache_update"
      ) {
        if (outAlloc.numel > maxF16OutFloats) maxF16OutFloats = outAlloc.numel;
      }

      if (op.op === "e8_linear") {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        const sKey = op.weights.fwht_signs || op.weights.signs;
        const isPreRot = op.attrs.pre_rotated !== undefined ? Boolean(op.attrs.pre_rotated) : !sKey;
        if (!isPreRot && sKey && inAlloc.numel > maxProjectionFloats) {
          maxProjectionFloats = inAlloc.numel;
        }
        if (op.weights.lrq_u && op.weights.lrq_v) {
          const K = inAlloc.shape[inAlloc.shape.length - 1];
          const M = inAlloc.numel / K;
          const vEntry = this._safetensors.tensors.get(op.weights.lrq_v);
          const R = vEntry ? vEntry.shape[0] : 0;
          if (M * R > maxProjectionFloats) maxProjectionFloats = M * R;
        }
      } else if (op.op === "e8_embedding") {
        if ((op.weights.fwht_signs || op.weights.signs) && outAlloc.numel > maxProjectionFloats) {
          maxProjectionFloats = outAlloc.numel;
        }
      } else if (op.op === "shared_basis_linear") {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        const K = inAlloc.shape[inAlloc.shape.length - 1];
        const M = inAlloc.numel / K;
        const isCol = String(op.attrs.mode || "row").toLowerCase() === "col";
        const firstKey = isCol
          ? (op.weights.coeff || op.weights.C || op.weights.c || op.weights.coeffs)
          : (op.weights.basis_weight || op.weights.basis || op.weights.V || op.weights.v || op.weights.basis_v || op.weights.v_weight);
        const firstEntry = firstKey ? this._safetensors.tensors.get(firstKey) : null;
        const R = op.attrs.rank || (firstEntry ? firstEntry.shape[0] : 0);
        if (M * R > maxProjectionFloats) maxProjectionFloats = M * R;
      } else if (op.op === "affine_bypass_ffn") {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        const K = inAlloc.shape[inAlloc.shape.length - 1];
        const M = inAlloc.numel / K;
        const w = op.weights;
        const baKey = w.bypass_a;
        const bbKey = w.bypass_b || w.bypass_weight;
        const w1Key = w.w1 || w.up_weight || w.fc1_weight || w.inner_w1;
        const w2Key = w.w2 || w.down_weight || w.fc2_weight || w.inner_w2;
        if (baKey && bbKey) {
          const R = this._safetensors.tensors.get(baKey)?.shape[0] || 0;
          if (M * R > maxProjectionFloats) maxProjectionFloats = M * R;
        }
        if (w1Key && w2Key) {
          const R2 = this._safetensors.tensors.get(w1Key)?.shape[0] || 0;
          if (M * R2 > maxProjectionFloats) maxProjectionFloats = M * R2;
        }
      }
    }

    if (maxAttentionBytes > 0) {
      this._gpuAttentionBuf = device.createBuffer({
        label: "kiri_sdpa_shards", size: maxAttentionBytes, usage: GPUBufferUsage.STORAGE,
      });
      this._gpuOwnedBufs.push(this._gpuAttentionBuf);
    }
    if (maxProjectionFloats > 0) {
      this._gpuProjectionTmpBuf = device.createBuffer({
        label: "kiri_projection_tmp",
        size: align4(maxProjectionFloats * 4),
        usage: GPUBufferUsage.STORAGE,
      });
      this._gpuOwnedBufs.push(this._gpuProjectionTmpBuf);
    }

    if (maxF16OutFloats > 0) {
      this._gpuScratchOutFloats = maxF16OutFloats;
      this._gpuScratchOutBuf = device.createBuffer({
        label: "kiri_f16_out_scratch",
        size: align4(maxF16OutFloats * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuScratchOutBuf);
    }

    // Stage multiple outputs together. Each mapped page starts at zero,
    // and every I64 result starts on an eight-byte boundary.
    let page;
    for (const outName of this._graph.outputs) {
      const alloc = this._plan.allocations.get(outName);
      const rbSize = align4(alloc.size);
      if (!page || alignUp(page.size, 8) + rbSize > device.limits.maxBufferSize) {
        page = { size: 0, used: 0, outputs: [] };
        this._gpuReadbackPages.push(page);
      }
      page.size = alignUp(page.size, 8) + rbSize;
      this._gpuOutputReadbacks.set(outName, {
        page, offset: alloc.offset, maxBytes: rbSize,
        dtype: alloc.dtype, elemBytes: alloc.elemBytes,
      });
    }
    for (const p of this._gpuReadbackPages) {
      p.buf = device.createBuffer({
        label: "kiri_readback", size: p.size,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(p.buf);
    }

    // 5. Compile all ops into static pre-bound GPU dispatch descriptors (zero per-run allocations!)
    let stage = 0;
    const stages = this._plan.stages;
    for (const op of this._graph.ops) {
      if (stages?.[stage].end === op.index) stages[stage++].steps = this._gpuCompiledOps.length;
      op.inputs.forEach((name, i) => {
        const slot = this._gpuKvByOutput.get(name);
        if (slot && !(op.op === "sdpa" && (i === 1 || i === 2) &&
            slot.timeAxis && op.attrs.layout?.toLowerCase() !== "bthd")) slot.materialize = true;
      });
      const dst = op.outputs[0];
      if (op.gpuPairSkip || (this._plan.views.has(dst) && !op.gpuAccum) || this._plan.grouped.has(dst)) continue;
      const group = this._plan.groups.get(dst);
      if (group) {
        if (group.accumParts) op.gpuAccum = null;
        const [qweight, scales, bias] = group.parts;
        op.gpuHorizontal = {
          ...group, qweightBuf: this._uploadJoinedWeights(qweight), scalesBuf: this._uploadJoinedWeights(scales),
          biasBuf: bias ? this._uploadJoinedWeights(bias) : null,
        };
      }
      this._compileWebGpuOp(op);
      if (op.gpuEpilogue) this._appendProjectionEpilogue(op);
      // A retained projection and its input comparison must run together.
      if ((op.op === "kv_cache_update" || op.gpuInlineKV) && !this._plan.comparisons.size) {
        this._gpuPrefixEnd = this._gpuCompiledOps.length;
      }
    }
    if (stages) {
      stages[stage].steps = this._gpuCompiledOps.length;
      this._gpuOutputStages = stages.map(({ steps, names }) => ({
        end: steps, outputs: names.map(name => this._gpuOutputReadbacks.get(name)),
      }));
    }
    for (const step of this._gpuCompiledOps) this._prepareGrid(step);
    this._flushGraphUniforms();
    // A direct BHTD attention consumer changes only the score length
    // and its KV split count. Other shapes and grids are invariant.
    // A KV output symbol could affect unrelated shape expressions.
    this._kvReplay = this._hasKvCacheOps && this._gpuKvSlots.every(slot =>
      slot.timeAxis && !slot.materialize && !this._gpuOutputReadbacks.has(slot.outputName) &&
      typeof this._plan.allocations.get(slot.outputName).symShape?.[slot.axis] !== "string");
    if (this._graph.inputs.some(t => t.dtype === "I64" || t.dtype === "I32")) this._prepareGreedy(device);
  }

  _prepareGreedy(device) {
    let vocab = 0;
    for (const name of this._graph.outputs) {
      const out = this._plan.allocations.get(name);
      if (out.dtype === "F32" || out.dtype === "F16") vocab = Math.max(vocab, out.shape.at(-1) ?? 1);
    }
    const tiles = ceilDiv(vocab, GREEDY_TILE);
    if (vocab < 128 || tiles > device.limits.maxComputeWorkgroupsPerDimension) return;
    const sampleBytes = vocab >= SAMPLE_MIN_VOCAB ? SAMPLE_BYTES : 0;
    const scratch = device.createBuffer({
      label: "kiri_greedy_ids",
      size: Math.max(sampleBytes ? sampleBytes + SAMPLE_LANES * 4 : 0, (1 + GREEDY_BATCH + tiles * 2) * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const readback = device.createBuffer({
      label: "kiri_greedy_readback", size: Math.max(sampleBytes, GREEDY_BATCH * 4),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(scratch, readback);
    const uniform = this._allocGraphUniform();
    const bindGroup = this._makeGraphBindGroup(uniform.uBuf, this._gpuArenaBuf, null, null, null, scratch);
    this._gpuGreedy = {
      vocab, uniform, bindGroup, scratch, readback, sampleBytes,
      tiles: this._graphPipeline("greedy_tiles"),
      feedback: this._graphPipeline("greedy_feedback"),
    };
  }

  _prepareGrid(step) {
    const limit = this._webgpu.device.limits.maxComputeWorkgroupsPerDimension;
    const { gx, gy, gz = 1 } = step;
    if (![gx, gy, gz].every(n => Number.isSafeInteger(n) && n > 0)) {
      throw new RangeError("Invalid WebGPU dispatch dimensions");
    }
    if (gx <= limit && gy <= limit && gz <= limit) {
      step.grid = [gx, gy, gz];
    } else if (this._gpuGraphProgram.flat.has(step.pipeline) || step.pipeline.flat === this._gpuGraphProgram.flat) {
      const rows = ceilDiv(gx, limit);
      if (rows > limit) throw new RangeError("WebGPU dispatch exceeds 2D limits");
      step.grid = [ceilDiv(gx, rows), rows, 1];
    } else if (step.kind === "kernel") {
      // Some graph steps pre-split columns at 32768. Keep their X tile
      // boundary while also folding excess rows into Z.
      const [x, y, z] = kernelGrid(gx, gy, limit);
      if (z * gz > limit) throw new RangeError("WebGPU dispatch exceeds 3D limits");
      step.grid = [x, y, z * gz];
    } else {
      throw new RangeError(`WebGPU dispatch [${gx}, ${gy}, ${gz}] exceeds device limit ${limit}`);
    }
  }

  _uploadWeights(inputs) {
    const device = this._webgpu.device;
    const size = inputs.reduce((n, bytes) => n + bytes.byteLength, 0);
    if (size > device.limits.maxBufferSize) throw new RangeError("Weight exceeds WebGPU buffer limit");
    const buffer = device.createBuffer({
      label: "kiri_projection_weights", size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    // Feed the queue in modest pages so completed staging memory can be
    // recycled while loading a large model. The final partial page is
    // ordered before the next dispatch by the same device queue.
    const page = 2 * 1024 * 1024;
    let queued = this._gpuWeightQueued;
    let offset = 0;
    for (const bytes of inputs) {
      let pos = 0;
      while (pos < bytes.byteLength) {
        const n = Math.min(page - queued, bytes.byteLength - pos);
        device.queue.writeBuffer(buffer, offset, bytes.buffer, bytes.byteOffset + pos, n);
        pos += n;
        offset += n;
        queued += n;
        if (queued >= page) {
          device.queue.submit([]);
          queued = 0;
        }
      }
    }
    this._gpuWeightQueued = queued;
    return buffer;
  }

  _uploadJoinedWeights(names) {
    // Grouping requires widths divisible by four, so every raw weight,
    // scale and bias slice ends at a valid writeBuffer boundary.
    const buf = this._uploadWeights(names.map(name => this._safetensors.tensors.get(name).bytes));
    this._gpuOwnedBufs.push(buf);
    return buf;
  }

  _getGpuWeightRaw(name) {
    if (!name) return null;
    if (this._gpuWeightBufs.has(name)) return this._gpuWeightBufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    const buf = entry.bytes.byteLength > 0 && entry.bytes.byteLength % 4 === 0
      ? this._uploadWeights([entry.bytes])
      : this._webgpu.uploadBuffer(entry.bytes);
    this._gpuWeightBufs.set(name, buf);
    return buf;
  }

  _getGpuExpandedE8Scales(sKey, srKey, nG) {
    const cacheKey = `${sKey}::u8row::${srKey}::${nG}`;
    if (this._gpuWeightF32Bufs.has(cacheKey)) return this._gpuWeightF32Bufs.get(cacheKey);
    const sEntry = this._safetensors.tensors.get(sKey);
    const srArr = this._safetensors.tensors.get(srKey).asFloat32();
    const sq = sEntry.bytes;
    const rows = srArr.length;
    const expanded = new Float32Array(rows * nG);
    for (let r = 0; r < rows; r++) {
      const fac = srArr[r] * (1.0 / 255.0);
      const off = r * nG;
      for (let g = 0; g < nG; g++) expanded[off + g] = fac * sq[off + g];
    }
    const buf = expanded.length ? this._uploadWeights([expanded]) : this._webgpu.uploadBuffer(expanded);
    this._gpuWeightF32Bufs.set(cacheKey, buf);
    return buf;
  }

  _getGpuWeightF32(name) {
    if (!name) return null;
    if (this._gpuWeightF32Bufs.has(name)) return this._gpuWeightF32Bufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    if (entry.dtype === "F32") return this._getGpuWeightRaw(name);
    const f32 = entry.asFloat32();
    const buf = f32.length ? this._uploadWeights([f32]) : this._webgpu.uploadBuffer(f32);
    this._gpuWeightF32Bufs.set(name, buf);
    return buf;
  }

  // Static descriptors and the KV cursor updates use separate pages.
  // Bind only the 80-byte graph record or 32-byte kernel record, so the
  // page size is independent of the limit on a single uniform binding.
  _allocGraphUniform(kv = false, bytes = 80) {
    const pages = kv ? this._kvUniformPages : this._graphUniformPages;
    const device = this._webgpu.device;
    const stride = alignUp(bytes, device.limits.minUniformBufferOffsetAlignment || 256);
    let page = pages.at(-1);
    if (!page || page.used + stride > page.data.byteLength) {
      const size = stride * 256;
      const buffer = device.createBuffer({
        size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(buffer);
      page = { buffer, data: new ArrayBuffer(size), used: 0 };
      pages.push(page);
    }
    const offset = page.used;
    page.used += stride;
    const uBuf = { buffer: page.buffer, offset, size: bytes };
    return { uBuf, dv: new DataView(page.data, offset, bytes) };
  }

  _flushGraphUniforms(kvOnly = false) {
    const queue = this._webgpu.device.queue;
    if (!kvOnly) {
      for (const page of this._graphUniformPages) queue.writeBuffer(page.buffer, 0, page.data, 0, page.used);
    }
    for (const page of this._kvUniformPages) {
      queue.writeBuffer(page.buffer, 0, page.data, 0, page.used);
    }
  }

  _writeGraphUniform(uRec, params, f0 = 0.0, f1 = 0.0, outScratch = 0, extra = 0) {
    const { dv } = uRec;
    for (let i = 0; i < 16; i++) {
      dv.setUint32(i * 4, (params[i] ?? 0) >>> 0, true);
    }
    dv.setFloat32(64, f0, true);
    dv.setFloat32(68, f1, true);
    dv.setUint32(72, outScratch >>> 0, true);
    dv.setUint32(76, extra, true);
  }

  _allocKernelUniform() {
    return this._allocGraphUniform(false, 32);
  }

  _writeKernelUniform(uRec, words) {
    for (let i = 0; i < 8; i++) uRec.dv.setUint32(i * 4, (words[i] ?? 0) >>> 0, true);
  }

  _makeGraphBindGroup(uBuf, arenaBuf, w0Buf, w1Buf, w2Buf = null, scratchOutBuf = null) {
    return this._webgpu.device.createBindGroup({
      layout: this._gpuGraphProgram.bgl,
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: arenaBuf.buffer ? arenaBuf : { buffer: arenaBuf } },
        { binding: 2, resource: { buffer: w0Buf || this._gpuDummyBuf } },
        { binding: 3, resource: { buffer: w1Buf || this._gpuDummyBuf } },
        { binding: 4, resource: w2Buf?.buffer ? w2Buf : { buffer: w2Buf || this._gpuDummyBuf } },
        { binding: 5, resource: scratchOutBuf?.buffer ? scratchOutBuf : { buffer: scratchOutBuf || this._gpuDummyRwBuf } },
      ],
    });
  }

  // The arena planner keeps both tensors live for this dispatch. Bind only
  // the disjoint ranges, using storage access for both (see kernels.wgsl).
  _kernelArenaSlice(alloc) {
    return { buffer: this._gpuArenaBuf, offset: alloc.offset, size: align4(alloc.size) };
  }

  _makeKernelBindGroup(uBuf, inSlice, b2, b3, b4, b5, outSlice) {
    const rt = this._webgpu;
    return rt.device.createBindGroup({
      layout: rt._bindGroupLayout,
      entries: [
        { binding: 0, resource: uBuf },
        { binding: 1, resource: inSlice },
        { binding: 2, resource: { buffer: b2 || rt._dummyBuf } },
        { binding: 3, resource: { buffer: b3 || rt._dummyBuf } },
        { binding: 4, resource: { buffer: b4 || rt._dummyBuf } },
        { binding: 5, resource: { buffer: b5 || rt._dummyBuf } },
        { binding: 6, resource: outSlice },
      ],
    });
  }

  /**
   * Append a pre-bound `cast_op` mode=4 step (F32 in `_gpuScratchOutBuf` -> F16 in `_gpuArenaBuf[out0.offset]`)
   * whenever a compute op has an F16 arena output tensor.
   */
  _appendF16PostCast(outAlloc, opOutName) {
    const uRec = this._allocGraphUniform();
    const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, this._gpuScratchOutBuf, null, null);
    const step = {
      kind: "graph",
      pipeline: this._graphPipeline("cast_op"),
      bindGroup: bg,
      gx: ceilDiv(ceilDiv(outAlloc.numel, 2), 64),
      gy: 1,
      gz: 1,
      update: () => {
        const activeN = numelOf(this._activeShapes.get(opOutName));
        this._writeGraphUniform(uRec, [activeN, 0, outAlloc.offset >>> 2, 4]);
        step.gx = Math.max(1, ceilDiv(ceilDiv(activeN, 2), 64));
      },
    };
    step.update();
    this._gpuCompiledOps.push(step);
  }

  // Explicit IR epilogues apply after the complete projection, including
  // bias and any low-rank correction. Use its output buffer in place.
  _appendProjectionEpilogue(op) {
    const { mode, residual, alpha } = op.gpuEpilogue;
    const name = op.outputs[0];
    const y = this._plan.allocations.get(name);
    const r = residual ? this._plan.allocations.get(op.inputs[1]) : null;
    const half = y.dtype === "F16" ? 1 : 0;
    const uniform = this._allocGraphUniform();
    const step = {
      kind: "graph", pipeline: this._graphPipeline("projection_epilogue"),
      bindGroup: this._makeGraphBindGroup(uniform.uBuf, this._gpuArenaBuf),
      gx: 1, gy: 1, gz: 1,
      update: () => {
        const n = numelOf(this._activeShapes.get(name));
        if (residual && numelOf(this._activeShapes.get(op.inputs[1])) !== n) {
          throw new Error("fused_residual shape mismatch on " + op.op);
        }
        this._writeGraphUniform(uniform, [
          n, y.offset >>> 2, half, mode, residual ? 1 : 0, r?.offset >>> 2, r?.dtype === "F16" ? 1 : 0,
        ], alpha);
        step.gx = Math.max(1, ceilDiv(n, 64 << half));
      },
    };
    step.update();
    this._gpuCompiledOps.push(step);
  }

  _licmComparison(name) {
    const slot = this._plan.comparisons.get(name);
    if (slot.buffer) return slot.buffer;
    slot.buffer = this._webgpu.device.createBuffer({
      label: "kiri_licm_input", size: slot.bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(slot.buffer);
    const uniform = this._allocGraphUniform();
    const bindGroup = this._makeGraphBindGroup(uniform.uBuf, this._gpuArenaBuf, null, null, null, slot.buffer);
    const input = this._plan.allocations.get(name);
    const compare = {
      kind: "graph", pipeline: this._graphPipeline("licm_compare"), bindGroup,
      gx: slot.lanes / 64, gy: 1, gz: 1,
      update: () => {
        const shape = this._activeShapes.get(name);
        this._writeGraphUniform(uniform, [numelOf(shape), shape.at(-1), input.offset >>> 2, slot.lanes]);
      },
    };
    compare.update();
    this._gpuCompiledOps.push(compare, {
      kind: "graph", pipeline: this._graphPipeline("licm_finish"), bindGroup,
      gx: 1, gy: 1, gz: 1,
    });
    return slot.buffer;
  }

  _ropeParams(op) {
    const { attrs: a, weights: w } = op;
    const allocs = this._plan.allocations;
    const isBthd = String(a.layout || "bhtd").toLowerCase() === "bthd";
    const cosBuf = w.cos ? this._getGpuWeightF32(w.cos) : null;
    const sinBuf = w.sin ? this._getGpuWeightF32(w.sin) : null;
    const pos = allocs.get(op.inputs[1]);
    return {
      theta: Number(a.theta ?? a.rope_theta ?? a.base ?? 10000),
      posOffset: Number(a.pos_offset ?? a.offset ?? 0),
      isBthd, cosBuf, sinBuf, posWOff: pos?.offset >>> 2, posDt: pos ? dtypeCode(pos.dtype) : 0,
      flags: (a.interleaved ? 1 : 0) | (isBthd ? 2 : 0) | (cosBuf && sinBuf ? 4 : 0) |
        (allocs.get(op.inputs[0]).dtype === "F16" ? 8 : 0) | (pos ? 16 : 0),
    };
  }

  _compileRopeCommit(op, slot) {
    const { q, k, v } = op.gpuRopePair;
    const rope = this._ropeParams(q.gpuRope);
    const weight = n => this._getGpuWeightF32(n.weights.weight || n.weights.gamma);
    const word = name => this._plan.allocations.get(name).offset >>> 2;
    const uniform = slot.commit;
    const flags = rope.flags | (rope.posDt << 5) | (q.gpuTransposeOutput ? 256 : 0) | (k.gpuTransposeOutput ? 512 : 0);
    const step = {
      kind: "graph", pipeline: this._graphPipeline("rms_rope_commit"),
      skip: () => slot.inline,
      bindGroup: this._makeGraphBindGroup(uniform.uBuf, this._gpuArenaBuf, weight(q), weight(k), null, slot.buf),
      gx: 1, gy: 1, gz: 1,
      update: () => {
        const qs = this._activeShapes.get(q.gpuRope.inputs[0]);
        const ks = this._activeShapes.get(k.gpuRope.inputs[0]);
        const d = qs[3], queryRows = numelOf(qs) / d;
        const rows = queryRows + numelOf(ks) / d;
        const g = split2DGrid(rows);
        const rot = Number(q.gpuRope.attrs.rotary_dim ?? d);
        if (d !== ks[3] || rot > d || (rot & 1)) throw new Error("Invalid active rotary dimensions");
        const value = v && this._gpuKvSlotByOp.get(v.index);
        slot.valuesWritten = value && value.writePos === slot.writePos &&
          shapesEqual(ks, this._activeShapes.get(v.inputs[0]));
        const valueFlags = slot.valuesWritten ? 1024 | (v.gpuTransposeInput ? 2048 : 0) : 0;
        this._writeGraphUniform(uniform, [
          rows, d, word(q.inputs[0]), word(q.outputs[0]), word(k.inputs[0]), slot.maxLen, slot.writePos, g.strideX,
          qs[2], qs[1], ks[1], queryRows, rot, rope.posOffset, rope.posWOff, flags | valueFlags,
        ], Number(q.attrs.eps ?? 1e-6), rope.theta, v ? word(v.inputs[0]) : 0, ks[2]);
        step.gx = g.gx;
        step.gy = g.gy;
      },
    };
    step.update();
    this._gpuCompiledOps.push(step);
  }

  // Keep dense weights and biases in their original precision. Reuse a
  // converted buffer if an earlier op already needed an F32 copy.
  _denseWeight(name) {
    const dtype = this._safetensors.tensors.get(name)?.kiriDtype;
    if (dtype >= KIRI_DT.F32 && dtype <= KIRI_DT.I8 && !this._gpuWeightF32Bufs.has(name)) {
      return { buffer: this._getGpuWeightRaw(name), dtype };
    }
    return { buffer: this._getGpuWeightF32(name), dtype: KIRI_DT.F32 };
  }

  // A rank selects the intermediate [M, rank] slice in place of the
  // original input or final output. All intermediates accumulate in F32.
  _appendDenseProjection(op, weight, bias, {
    fromRank, toRank, activation, multiply = false, accumulate,
  } = {}) {
    const rt = this._webgpu;
    const src = this._plan.allocations.get(op.inputs[0]);
    const dst = this._plan.allocations.get(accumulate?.residual ?? op.outputs[0]);
    const tmp = this._gpuProjectionTmpBuf;
    const x = fromRank ? { buffer: tmp } : this._kernelArenaSlice(src);
    const out = toRank ? { buffer: tmp } : dst.dtype === "F16"
      ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(dst.numel * 4) }
      : this._kernelArenaSlice(dst);
    const w = this._denseWeight(weight);
    const b = bias ? this._denseWeight(bias) : { buffer: null, dtype: KIRI_DT.F32 };
    const xDt = !fromRank && src.dtype === "F16" ? KIRI_DT.F16 : KIRI_DT.F32;
    const flags = xDt | (w.dtype << 4) | (b.dtype << 12) | (b.buffer ? 1 << 16 : 0);
    const format = rt._linearFormat(flags, { activation, accumulate, multiply });
    const uniform = this._allocKernelUniform();
    const step = {
      kind: "kernel",
      pipeline: null,
      bindGroup: this._makeKernelBindGroup(uniform.uBuf, x, w.buffer, null, null, b.buffer, out),
      gx: 1, gy: 1, gz: 1,
      update: () => {
        const shape = this._activeShapes.get(op.inputs[0]);
        const M = numelOf(shape) / shape.at(-1);
        const N = toRank ?? this._activeShapes.get(op.outputs[0]).at(-1);
        const K = fromRank ?? shape.at(-1);
        this._writeKernelUniform(uniform, [M, N, K, 0, 1, flags, 0, 0]);
        if (accumulate) {
          if (accumulate.residual) {
            const residual = this._activeShapes.get(accumulate.residual);
            if (numelOf(residual) !== M * N || !shapesEqual(residual, this._activeShapes.get(op.outputs[0]))) {
              throw new RangeError("In-place dense residual requires matching shapes");
            }
          }
          uniform.dv.setFloat32(28, accumulate.alpha ?? 1, true);
        }
        const plan = rt._densePlan(M, N, K, xDt, w.dtype);
        step.pipeline = rt._linearPipeline(plan, format, null, this._gpuPipelineBatch);
        step.gx = ceilDiv(N, plan.nr);
        step.gy = ceilDiv(M, plan.mr);
      },
    };
    step.update();
    this._gpuCompiledOps.push(step);
  }

  _compileWebGpuOp(op) {
    const rt = this._webgpu;
    const allocs = this._plan.allocations;
    const in0 = op.inputs.length > 0 ? allocs.get(op.inputs[0]) : null;
    const out0 = allocs.get(op.outputs[0]);
    const in0Name = op.inputs[0] ?? null;
    const out0Name = op.outputs[0];
    const in0W = in0 ? in0.offset >>> 2 : 0;
    const out0W = out0.offset >>> 2;
    const in0F16 = in0 && in0.dtype === "F16" ? 1 : 0;
    const outIsF16 = out0.dtype === "F16";
    const outScratch = outIsF16 ? 1 : 0;
    const outScratchBuf = outIsF16 ? this._gpuScratchOutBuf : null;
    const dstW = outIsF16 ? 0 : out0W;
    const w = op.weights;
    const a = op.attrs;

    switch (op.op) {
      case "layer_norm": {
        const eps = Number(a.eps ?? 1e-5);
        const wKey = w.weight || w.gamma;
        const bKey = w.bias || w.beta;
        const wBuf = wKey ? this._getGpuWeightF32(wKey) : null;
        const bBuf = bKey ? this._getGpuWeightF32(bKey) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const D = s[s.length - 1];
            const M = numelOf(s) / D;
            const g = split2DGrid(M);
            const add = op.gpuResidual;
            const left = add ? allocs.get(add.inputs[0]).offset >>> 2 : 0;
            const right = add ? allocs.get(add.inputs[1]).offset >>> 2 : 0;
            step.pipeline = D > 128 && D <= 2048 && D % 128 === 0
              ? this._graphPipeline("layer_norm_cached", "_" + D, { NORM_WIDTH: D })
              : this._graphPipeline(D > 128 || add?.enabled ? "layer_norm_cached" : "layer_norm");
            this._writeGraphUniform(uRec, [
              M, D, in0W, dstW, wBuf ? 1 : 0, bBuf ? 1 : 0, in0F16, g.strideX,
              left, right, 0, 0, add?.enabled ? 1 : 0,
            ], eps, add?.alpha ?? 0, outScratch);
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "rms_norm": {
        const eps = Number(a.eps ?? 1e-6);
        const wKey = w.weight || w.gamma;
        const wBuf = wKey ? this._getGpuWeightF32(wKey) : null;
        const uRec = this._allocGraphUniform();
        const rope = op.gpuRope ? this._ropeParams(op.gpuRope) : null;
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, rope?.cosBuf, rope?.sinBuf, outScratchBuf);
        const step = {
          kind: "graph",
          skip: op.gpuPreRms ? () => op.gpuPreRms.enabled : null,
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const D = s[s.length - 1];
            const M = numelOf(s) / D;
            const g = split2DGrid(M);
            step.pipeline = !rope && D > 128 && D <= 2048 && D % 128 === 0
              ? this._graphPipeline("rms_norm_cached", "_" + D, { NORM_WIDTH: D })
              : this._graphPipeline(rope ? "rms_rope" : D > 128 ? "rms_norm_cached" : "rms_norm");
            const add = op.gpuResidual;
            let left = add ? allocs.get(add.inputs[0]).offset >>> 2 : 0;
            let right = add ? allocs.get(add.inputs[1]).offset >>> 2 : 0;
            let rot = 0;
            if (rope) {
              const shape = this._activeShapes.get(op.gpuRope.inputs[0]);
              left = shape.length === 3 || rope.isBthd ? shape[1] : shape[2];
              right = shape.length === 3 ? 1 : (rope.isBthd ? shape[2] : shape[1]);
              rot = Number(op.gpuRope.attrs.rotary_dim ?? D);
              if (rot > D || (rot & 1)) throw new Error("Invalid active rotary dimension");
            }
            this._writeGraphUniform(uRec, [
              M, D, in0W, dstW, wBuf ? 1 : 0, add?.enabled ? 1 : 0, in0F16, g.strideX,
              left, right, op.gpuTransposeOutput ? s[1] : 0, op.gpuTransposeOutput ? s[2] : 0,
              rot, rope?.posOffset ?? 0, rope?.posWOff ?? 0, rope ? rope.flags | (rope.posDt << 5) : 0,
            ], eps, rope?.theta ?? add?.alpha ?? 0, outScratch);
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "batch_norm": {
        const eps = Number(a.eps ?? 1e-5);
        const meanKey = w.running_mean || w.mean;
        const varKey = w.running_var || w.var;
        const gammaKey = w.weight || w.gamma;
        const betaKey = w.bias || w.beta;
        const meanArr = this._safetensors.tensors.get(meanKey).asFloat32();
        const varArr = this._safetensors.tensors.get(varKey).asFloat32();
        const gammaArr = gammaKey ? this._safetensors.tensors.get(gammaKey).asFloat32() : null;
        const betaArr = betaKey ? this._safetensors.tensors.get(betaKey).asFloat32() : null;
        const C = in0.shape[1];
        const scaleArr = new Float32Array(C);
        const shiftArr = new Float32Array(C);
        for (let c = 0; c < C; c++) {
          const sc = (gammaArr ? gammaArr[c] : 1.0) / Math.sqrt(varArr[c] + eps);
          scaleArr[c] = sc;
          shiftArr[c] = (betaArr ? betaArr[c] : 0.0) - meanArr[c] * sc;
        }
        const scaleBuf = rt.uploadBuffer(scaleArr);
        const shiftBuf = rt.uploadBuffer(shiftArr);
        this._gpuOwnedBufs.push(scaleBuf, shiftBuf);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, scaleBuf, shiftBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("batch_norm_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const total = numelOf(s);
            const inner = total / (s[0] * s[1]);
            this._writeGraphUniform(uRec, [total, s[1], inner, in0W, dstW, in0F16], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "group_norm": {
        const eps = Number(a.eps ?? 1e-5);
        const G = Number(a.num_groups ?? a.groups ?? 1);
        const wKey = w.weight || w.gamma;
        const bKey = w.bias || w.beta;
        const wBuf = wKey ? this._getGpuWeightF32(wKey) : null;
        const bBuf = bKey ? this._getGpuWeightF32(bKey) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("group_norm_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const B = s[0];
            const C = s[1];
            const inner = numelOf(s) / (B * C);
            const g = split2DGrid(B * G);
            this._writeGraphUniform(
              uRec,
              [B * G, C, G, inner, in0W, dstW, wBuf ? 1 : 0, bBuf ? 1 : 0, in0F16, g.strideX],
              eps,
              0,
              outScratch,
            );
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "silu":
      case "gelu":
      case "relu":
      case "scale":
      case "neg":
      case "exp":
      case "log":
      case "sqrt":
      case "tanh":
      case "sigmoid": {
        let mode = activationMode(op);
        let alpha = 1.0;
        if (op.op === "scale") {
          mode = 4;
          alpha = scaleValue(op, this._safetensors.tensors);
        } else if (op.op === "neg") mode = 5;
        else if (op.op === "exp") mode = 6;
        else if (op.op === "log") mode = 7;
        else if (op.op === "sqrt") mode = 8;
        else if (op.op === "tanh") mode = 9;
        else if (op.op === "sigmoid") mode = 10;

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("unary_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const N = numelOf(this._activeShapes.get(in0Name));
            this._writeGraphUniform(uRec, [N, in0W, dstW, mode, 0, 0, in0F16], alpha, Number(a.bias ?? 0), outScratch);
            step.gx = Math.max(1, ceilDiv(N, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "pow": {
        if (op.inputs.length >= 2) {
          const in1Name = op.inputs[1];
          const in1 = allocs.get(in1Name);
          const in1W = in1.offset >>> 2;
          const in1F16 = in1.dtype === "F16" ? 1 : 0;
          const uRec = this._allocGraphUniform();
          const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
          const step = {
            kind: "graph",
            pipeline: this._graphPipeline("binary_op"),
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const sa = this._activeShapes.get(in0Name);
              const sb = this._activeShapes.get(in1Name);
              const N = numelOf(this._activeShapes.get(out0Name));
              const fastFlat = shapesEqual(sa, sb) ? 1 : 0;
              const p4 = 4 | (in0F16 << 8) | (in1F16 << 9) | (fastFlat << 10);
              if (fastFlat) {
                this._writeGraphUniform(uRec, [N, in0W, in1W, dstW, p4, 1, 1, 1], 1.0, 0, outScratch);
              } else {
                const bc = compute4dBroadcast(sa, sb);
                this._writeGraphUniform(
                  uRec,
                  [
                    N,
                    in0W,
                    in1W,
                    dstW,
                    p4,
                    bc.outD[1],
                    bc.outD[2],
                    bc.outD[3],
                    bc.aS[0],
                    bc.aS[1],
                    bc.aS[2],
                    bc.aS[3],
                    bc.bS[0],
                    bc.bS[1],
                    bc.bS[2],
                    bc.bS[3],
                  ],
                  1.0,
                  0,
                  outScratch,
                );
              }
              step.gx = Math.max(1, ceilDiv(N, 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        } else {
          const exponent = Number(a.exponent ?? a.exp ?? 1.0);
          const uRec = this._allocGraphUniform();
          const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
          const step = {
            kind: "graph",
            pipeline: this._graphPipeline("unary_op"),
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const N = numelOf(this._activeShapes.get(in0Name));
              this._writeGraphUniform(uRec, [N, in0W, dstW, 11, 0, 0, in0F16], exponent, 0, outScratch);
              step.gx = Math.max(1, ceilDiv(N, 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "add":
      case "residual_add":
      case "mul":
      case "sub":
      case "div": {
        const in1Name = op.inputs[1];
        const in1 = allocs.get(in1Name);
        const in1W = in1.offset >>> 2;
        const in1F16 = in1.dtype === "F16" ? 1 : 0;
        let mode = 0;
        if (op.op === "mul") mode = op.gpuSilu === undefined ? 1 : 5 + op.gpuSilu;
        else if (op.op === "sub") mode = 2;
        else if (op.op === "div") mode = 3;
        else if (op.gpuScale?.first) mode = 7;
        const alpha = op.op === "residual_add" ? Number(a.alpha ?? 1.0) : op.gpuScale?.alpha ?? 1;
        if (op.gpuResidual) op.gpuResidual.alpha = alpha;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("binary_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const sa = this._activeShapes.get(op.gpuLayout?.inputs[0] ?? in0Name);
            const sb = this._activeShapes.get(op.gpuLayout?.inputs[1] ?? in1Name);
            const N = numelOf(this._activeShapes.get(out0Name));
            const fastFlat = shapesEqual(sa, sb) ? 1 : 0;
            if (op.gpuResidual) op.gpuResidual.enabled = Boolean(fastFlat);
            const p4 = mode | (in0F16 << 8) | (in1F16 << 9) | (fastFlat << 10);
            if (fastFlat) {
              this._writeGraphUniform(uRec, [N, in0W, in1W, dstW, p4, 1, 1, 1], alpha, 0, outScratch);
            } else {
              const bc = compute4dBroadcast(sa, sb);
              this._writeGraphUniform(
                uRec,
                [
                  N,
                  in0W,
                  in1W,
                  dstW,
                  p4,
                  bc.outD[1],
                  bc.outD[2],
                  bc.outD[3],
                  bc.aS[0],
                  bc.aS[1],
                  bc.aS[2],
                  bc.aS[3],
                  bc.bS[0],
                  bc.bS[1],
                  bc.bS[2],
                  bc.bS[3],
                ],
                alpha,
                0,
                outScratch,
              );
            }
            step.gx = Math.max(1, ceilDiv(N, 64));
          },
        };
        if (op.gpuResidual) step.skip = () => op.gpuResidual.enabled;
        if (op.gpuScoreInput) step.skip = () => op.gpuScoreInput.enabled;
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "where": {
        const aName = op.inputs[1];
        const bName = op.inputs[2];
        const aAlloc = allocs.get(aName);
        const bAlloc = allocs.get(bName);
        const cDt = dtypeCode(in0.dtype);
        const aDt = dtypeCode(aAlloc.dtype);
        const bDt = dtypeCode(bAlloc.dtype);
        const oDt = dtypeCode(out0.dtype);
        const descData = new Uint32Array(16);
        const descBuf = rt.device.createBuffer({
          label: `kiri_where_desc_${op.id}`,
          size: 64,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        });
        this._gpuOwnedBufs.push(descBuf);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, descBuf, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("where_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const sc = this._activeShapes.get(in0Name);
            const sa = this._activeShapes.get(aName);
            const sb = this._activeShapes.get(bName);
            const N = numelOf(this._activeShapes.get(out0Name));
            const fastFlat = shapesEqual(sc, sa) && shapesEqual(sc, sb) ? 1 : 0;
            if (!fastFlat) {
              const bc = compute4dBroadcast3(sc, sa, sb);
              for (let k = 0; k < 4; k++) {
                descData[k] = bc.outD[k];
                descData[4 + k] = bc.cS[k];
                descData[8 + k] = bc.aS[k];
                descData[12 + k] = bc.bS[k];
              }
              rt.device.queue.writeBuffer(descBuf, 0, descData);
            }
            this._writeGraphUniform(
              uRec,
              [N, in0W, aAlloc.offset >>> 2, bAlloc.offset >>> 2, dstW, cDt, aDt, bDt, oDt, fastFlat],
              0,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(N, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "glu": {
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("glu_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const ax = normalizeAxis(a.axis ?? a.dim ?? -1, inS.length);
            const H = outS[ax];
            let inner = 1;
            for (let i = ax + 1; i < inS.length; i++) inner *= inS[i];
            const total = numelOf(outS);
            this._writeGraphUniform(uRec, [total, in0W, dstW, H, inner, in0F16,
              op.gpuTransposeOutput ? outS.at(-2) : 0, outS.at(-1)], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "softmax":
      case "log_softmax": {
        const isLog = op.op === "log_softmax" ? 1 : 0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const product = op.gpuSoftmaxProduct;
        const limits = rt.device.limits;
        const threads = Math.min(limits.maxComputeWorkgroupSizeX, limits.maxComputeInvocationsPerWorkgroup) >= 512 ? 512 : 256;
        const step = {
          kind: "graph",
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const ax = normalizeAxis(a.axis ?? a.dim ?? -1, inS.length);
            const D = inS[ax];
            let outer = 1;
            for (let i = 0; i < ax; i++) outer *= inS[i];
            let inner = 1;
            for (let i = ax + 1; i < inS.length; i++) inner *= inS[i];
            const totalSlices = outer * inner;
            const g = split2DGrid(totalSlices);
            const values = product && this._activeShapes.get(product.inputs[1]);
            const width = values?.at(-1);
            const fuse = product && D >= 32 && D <= 128 && width >= 16 && width <= 256 &&
              inS.at(-2) >= 8 && values.at(-2) === D && shapesEqual(values.slice(0, -2), inS.slice(0, -2));
            if (product) product.gpuFusedSoftmax = fuse;
            step.pipeline = fuse
              ? this._graphPipeline("softmax_product", "_" + threads, { VALUE_THREADS: threads })
              : this._graphPipeline("softmax_op");
            step.gz = fuse ? ceilDiv(width, threads / 4) : 1;
            const dst = fuse ? allocs.get(product.outputs[0]).offset >>> 2 : dstW;
            const flags = fuse ? (width << 8) | (product.gpuTransposeOutput ? 4 : 0) : isLog;
            const scores = op.gpuScores;
            let params;
            if (scores) {
              const { base, mask, relative, shifted } = scores;
              const rel = this._activeShapes.get(relative);
              scores.enabled = D <= 256 && shapesEqual(this._activeShapes.get(base), inS) &&
                (!rel || shapesEqual(this._activeShapes.get(shifted), inS) && rel.at(-1) >= inS.at(-2) + D - 1);
              if (scores.enabled) {
                const { outD, bS } = compute4dBroadcast(inS, this._activeShapes.get(mask));
                params = [
                  totalSlices, D, outD[1], allocs.get(base).offset >>> 2, dst, flags | 2, outD[2], g.strideX,
                  allocs.get(mask).offset >>> 2, ...bS, allocs.get(relative)?.offset >>> 2, rel?.at(-2) ?? 0, rel?.at(-1) ?? 0,
                ];
              }
            }
            params ??= [totalSlices, D, fuse ? inS.at(-3) ?? 1 : inner, in0W, dst, flags,
              fuse ? inS.at(-2) : in0F16, g.strideX];
            this._writeGraphUniform(uRec, params, scores?.enabled ? scores.alpha : 0,
              fuse ? Number(product.attrs.scale ?? product.attrs.alpha ?? 1) : 0, outScratch,
              fuse ? allocs.get(product.inputs[1]).offset >>> 2 : 0);
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "rel_shift": {
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("rel_shift_op"),
          skip: op.gpuScoreInput ? () => op.gpuScoreInput.enabled : null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const nd = inS.length;
            const T = inS[nd - 2];
            const P = inS[nd - 1];
            const Lout = outS[nd - 1];
            const total = numelOf(outS);
            this._writeGraphUniform(uRec, [total, T, P, Lout, in0W, dstW, in0F16], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "concat": {
        if (op.gpuJoin) {
          const { axis, spans, crop } = op.gpuJoin;
          const output = crop ? crop.outputs[0] : out0Name;
          const params = new Uint32Array(16);
          params[2] = dstW;
          params[3] = dtypeCode(out0.dtype);
          const uRec = this._allocGraphUniform();
          const step = {
            kind: "graph", pipeline: this._graphPipeline("concat_spans"),
            bindGroup: this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf),
            gx: 1, gy: 1, gz: 1,
            update: () => {
              const shape = this._activeShapes.get(output);
              const start = crop ? sliceRange(this._activeShapes.get(out0Name)[axis], crop.attrs)[0] : 0;
              const end = start + shape[axis];
              let inner = 1, pos = 0;
              for (let i = axis + 1; i < shape.length; i++) inner *= shape[i];
              params[0] = numelOf(shape);
              params[1] = shape[axis] * inner;
              for (let i = 0; i < spans.length; i++) {
                const span = spans[i];
                const source = allocs.get(span.src);
                const width = this._activeShapes.get(span.src)[axis];
                const next = pos + this._activeShapes.get(op.inputs[i])[axis];
                const origin = span.crop ? sliceRange(width, span.crop)[0] : 0;
                const left = Math.max(start, pos);
                params[4 + 3*i] = source.offset / source.elemBytes + (origin + left - pos) * inner;
                params[5 + 3*i] = width * inner;
                params[6 + 3*i] = Math.max(0, Math.min(end, next) - left) * inner;
                pos = next;
              }
              this._writeGraphUniform(uRec, params, 0, 0, outScratch);
              step.gx = Math.max(1, ceilDiv(params[0], 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
          if (outIsF16) this._appendF16PostCast(out0, output);
          break;
        }
        const numIn = op.inputs.length;
        const inAllocs = op.inputs.map((n) => allocs.get(n));
        for (let ci = 0; ci < numIn; ci++) {
          const inName = op.inputs[ci];
          const inAlloc = inAllocs[ci];
          const inDt = dtypeCode(inAlloc.dtype);
          const uRec = this._allocGraphUniform();
          const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
          const step = {
            kind: "graph",
            pipeline: this._graphPipeline("concat_copy_op"),
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const s0 = this._activeShapes.get(op.inputs[0]);
              const si = this._activeShapes.get(inName);
              const outS = this._activeShapes.get(out0Name);
              const ax = normalizeAxis(a.axis ?? a.dim ?? -1, s0.length);
              let inner = 1;
              for (let i = ax + 1; i < s0.length; i++) inner *= s0[i];
              let dstAxisOff = 0;
              for (let j = 0; j < ci; j++) {
                dstAxisOff += this._activeShapes.get(op.inputs[j])[ax];
              }
              const totalIn = numelOf(si);
              this._writeGraphUniform(
                uRec,
                [totalIn, si[ax], outS[ax], inner, dstAxisOff, inAlloc.offset >>> 2, dstW, inDt],
                0,
                0,
                outScratch,
              );
              step.gx = Math.max(1, ceilDiv(totalIn, 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "slice": {
        const inDt = dtypeCode(in0.dtype);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("slice_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const ax = normalizeAxis(a.axis ?? a.dim ?? -1, inS.length);
            const dim = inS[ax];
            const [st] = sliceRange(dim, a);
            let inner = 1;
            for (let i = ax + 1; i < inS.length; i++) inner *= inS[i];
            const totalOut = numelOf(outS);
            this._writeGraphUniform(uRec, [totalOut, dim, outS[ax], inner, st, in0W, dstW, inDt], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(totalOut, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "gather": {
        const hasIdxInput = op.inputs.length >= 2;
        const idxName = hasIdxInput ? op.inputs[1] : null;
        const idxAlloc = hasIdxInput ? allocs.get(idxName) : null;
        const idxWeightEntry = !hasIdxInput && w.indices ? this._safetensors.tensors.get(w.indices) : null;
        const idxWeightBuf = !hasIdxInput && w.indices ? this._getGpuWeightRaw(w.indices) : null;
        if (!idxAlloc && !idxWeightEntry) {
          throw new Error(`gather op '${op.id}' requires indices input or weight`);
        }
        const dataDt = dtypeCode(in0.dtype);
        const idxDt = dtypeCode(idxAlloc ? idxAlloc.dtype : idxWeightEntry.dtype);
        const idxFromW0 = hasIdxInput ? 0 : 1;
        const idxWOff = hasIdxInput ? idxAlloc.offset >>> 2 : 0;
        const modeStr = String(a.mode || "").toLowerCase();
        const initIdxShape = hasIdxInput ? idxAlloc.shape : idxWeightEntry.shape;
        const torchMode =
          modeStr === "torch" ||
          (modeStr === "" &&
            in0.shape.length > 1 &&
            initIdxShape.length === in0.shape.length &&
            out0.shape.length === in0.shape.length);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, idxWeightBuf, null, null, outScratchBuf);
        const flags = (dataDt & 0xf) | ((idxDt & 0xf) << 4) | (idxFromW0 << 8);

        if (torchMode) {
          const step = {
            kind: "graph",
            pipeline: this._graphPipeline("gather_torch_op"),
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const ds = this._activeShapes.get(in0Name);
              const os = this._activeShapes.get(out0Name);
              const rank = ds.length;
              if (rank > 4) throw new Error(`gather(torch) supports up to 4D, got ${rank}D`);
              const ax = normalizeAxis(a.axis ?? a.dim ?? 0, rank);
              const pad = 4 - rank;
              const outD = [1, 1, 1, 1];
              const dStrides = [0, 0, 0, 0];
              let st = 1;
              for (let i = rank - 1; i >= 0; i--) {
                dStrides[pad + i] = st;
                st *= ds[i];
                outD[pad + i] = os[i];
              }
              const total = numelOf(os);
              this._writeGraphUniform(
                uRec,
                [
                  total,
                  pad + ax,
                  ds[ax],
                  in0W,
                  idxWOff,
                  dstW,
                  flags,
                  outD[1],
                  outD[2],
                  outD[3],
                  dStrides[0],
                  dStrides[1],
                  dStrides[2],
                  dStrides[3],
                ],
                0,
                0,
                outScratch,
              );
              step.gx = Math.max(1, ceilDiv(total, 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        } else {
          const step = {
            kind: "graph",
            pipeline: this._graphPipeline("gather_take_op"),
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const ds = this._activeShapes.get(in0Name);
              const is = hasIdxInput ? this._activeShapes.get(idxName) : idxWeightEntry.shape;
              const os = this._activeShapes.get(out0Name);
              const ax = normalizeAxis(a.axis ?? a.dim ?? 0, ds.length);
              let inner = 1;
              for (let i = ax + 1; i < ds.length; i++) inner *= ds[i];
              const M = numelOf(is);
              const total = numelOf(os);
              this._writeGraphUniform(uRec, [total, ds[ax], M, inner, in0W, idxWOff, dstW, flags], 0, 0, outScratch);
              step.gx = Math.max(1, ceilDiv(total, 64));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "embedding": {
        const wKey = w.weight || w.qweight_packed || w.qweight;
        const wEntry = this._safetensors.tensors.get(wKey);
        const D = wEntry.dtype === "U8" ? out0.shape[out0.shape.length - 1] : wEntry.shape[1];
        const kPacked = (D + 1) >> 1;
        const scalesKey = w.scales || w.weight_scales;
        let wMode = 0;
        let wBuf = null;
        let sBuf = null;
        let nG = 1;
        let gSize = D;
        if (wEntry.dtype === "U8" && scalesKey) {
          wMode = 4;
          wBuf = this._getGpuWeightRaw(wKey);
          const sEntry = this._safetensors.tensors.get(scalesKey);
          sBuf = this._getGpuWeightF32(scalesKey);
          nG = sEntry.shape.length >= 2 ? sEntry.shape[1] : 1;
          const attrG = Number(a.group_size ?? 0);
          gSize = attrG > 0 ? attrG : Math.max(1, ceilDiv(D, Math.max(1, nG)));
        } else if (wEntry.dtype === "I8" && scalesKey) {
          wMode = 2;
          wBuf = this._getGpuWeightRaw(wKey);
          const sEntry = this._safetensors.tensors.get(scalesKey);
          sBuf = this._getGpuWeightF32(scalesKey);
          nG = sEntry.shape.length >= 2 ? sEntry.shape[1] : 1;
          const attrG = Number(a.group_size ?? 0);
          gSize = attrG > 0 ? attrG : Math.max(1, ceilDiv(D, Math.max(1, nG)));
        } else if (wEntry.dtype === "F16") {
          wMode = 1;
          wBuf = this._getGpuWeightRaw(wKey);
        } else {
          wMode = 0;
          wBuf = this._getGpuWeightF32(wKey);
        }
        const idxDt = dtypeCode(in0.dtype);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, sBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("embedding_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const total = numelOf(this._activeShapes.get(in0Name)) * D;
            this._writeGraphUniform(uRec, [total, D, in0W, dstW, idxDt, wMode, nG, gSize, kPacked], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "constant": {
        const wKey = w.value || w.weight;
        const wEntry = this._safetensors.tensors.get(wKey);
        const wBuf = this._getGpuWeightRaw(wKey);
        const sDt = wEntry.kiriDtype ?? 0;
        const dDt = dtypeCode(out0.dtype) === 2 ? 5 : dtypeCode(out0.dtype) === 3 ? 6 : 0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("constant_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const total = numelOf(this._activeShapes.get(out0Name));
            this._writeGraphUniform(uRec, [total, sDt, dstW, dDt], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "snake1d": {
        const aKey = w.alpha || w.weight;
        const aBuf = this._getGpuWeightF32(aKey);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, aBuf, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("snake1d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const total = numelOf(s);
            const C = s.length === 3 ? s[1] : s[0];
            const L = s.length === 3 ? s[2] : s[1];
            this._writeGraphUniform(uRec, [total, C, L, in0W, dstW, in0F16], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "pad": {
        const rawPads = Array.isArray(a.pads) ? a.pads.map(Number) : [];
        const modeStr = String(a.mode || "constant").toLowerCase();
        const mode = modeStr === "reflect" ? 1 : modeStr === "replicate" ? 2 : modeStr === "circular" ? 3 : 0;
        const padVal = Number(a.value ?? 0.0);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("pad_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const ndim = inS.length;
            if (ndim > 4) throw new Error(`WebGPU pad_op supports up to 4D, got ${ndim}D`);
            const inSh = [1, 1, 1, 1];
            const outSh = [1, 1, 1, 1];
            const pb = [0, 0, 0, 0];
            for (let d = 0; d < ndim; d++) {
              inSh[d] = inS[d];
              outSh[d] = outS[d];
            }
            const pairs = Math.floor(rawPads.length / 2);
            for (let i = 0; i < pairs && i < ndim; i++) {
              pb[ndim - 1 - i] = rawPads[2 * i] | 0;
            }
            const total = numelOf(outS);
            const flags = ndim | (in0F16 << 3) | (mode << 4);
            this._writeGraphUniform(
              uRec,
              [total, flags, in0W, dstW,
                inSh[0], inSh[1], inSh[2], inSh[3],
                outSh[0], outSh[1], outSh[2], outSh[3],
                pb[0] >>> 0, pb[1] >>> 0, pb[2] >>> 0, pb[3] >>> 0],
              padVal, 0, outScratch,
            );
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "e8_embedding": {
        const cKey = w.codes || w.weight_codes || w.qweight;
        const sKey = w.scales || w.weight_scales;
        const srKey = w.scale_row;
        const fwhtKey = w.fwht_signs || w.signs;
        const kLevel = Number(a.k_level ?? a.k ?? 4);
        if (kLevel < 2 || kLevel > 4) {
          throw new Error(`WebGPU e8_embedding supports k_level 2..4, got ${kLevel}`);
        }
        const D = Number(a.embedding_dim ?? out0.shape[out0.shape.length - 1]);
        const Bblk = ceilDiv(D, 8);
        const gBlk = Number(a.group_blocks ?? 0) > 0 ? Math.min(Bblk, Number(a.group_blocks)) : Bblk;
        const nG = ceilDiv(Bblk, gBlk);
        const rowBytes = (Bblk * 4 * kLevel + 7) >> 3;
        const cBuf = this._getGpuWeightRaw(cKey);
        const sEntry = this._safetensors.tensors.get(sKey);
        const sBuf = (sEntry.dtype === "U8" && srKey)
          ? this._getGpuExpandedE8Scales(sKey, srKey, nG)
          : this._getGpuWeightF32(sKey);
        const lutBuf = rt.ensureE8Lut(kLevel);
        const idxDt = dtypeCode(in0.dtype);
        const hasFwht = Boolean(fwhtKey);
        const embScratch = hasFwht ? 1 : outScratch;
        const embDstW = hasFwht ? 0 : dstW;
        const embScratchBuf = hasFwht ? this._gpuProjectionTmpBuf : outScratchBuf;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, cBuf, sBuf, lutBuf, embScratchBuf);
        const embStep = {
          kind: "graph",
          pipeline: this._graphPipeline("e8_embedding_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const total = numelOf(this._activeShapes.get(in0Name)) * D;
            this._writeGraphUniform(
              uRec,
              [total, D, in0W, embDstW, idxDt, kLevel, nG, gBlk, rowBytes],
              0, 0, embScratch,
            );
            embStep.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        embStep.update();
        this._gpuCompiledOps.push(embStep);
        if (hasFwht) {
          const signsBuf = this._getGpuWeightRaw(fwhtKey);
          const blk = Number(a.fwht_block_size ?? a.block_size ?? D);
          const tmpSlice = { buffer: this._gpuProjectionTmpBuf, offset: 0, size: align4(out0.numel * 4) };
          const dstSlice = outIsF16
            ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
            : this._kernelArenaSlice(out0);
          const uFwht = this._allocKernelUniform();
          const fStep = {
            kind: "kernel",
            pipeline: rt._fwhtPipeline(blk, KIRI_DT.F32),
            bindGroup: this._makeKernelBindGroup(uFwht.uBuf, tmpSlice, signsBuf, null, null, null, dstSlice),
            gx: rt._fwhtGroups(D, blk),
            gy: 1,
            gz: 1,
            update: () => {
              const M = numelOf(this._activeShapes.get(in0Name));
              this._writeKernelUniform(uFwht, [M, D, blk, D, D, 1, KIRI_DT.F32, 0]);
              fStep.gy = Math.max(1, M);
            },
          };
          fStep.update();
          this._gpuCompiledOps.push(fStep);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "reduce_sum":
      case "reduce_mean": {
        const isMean = op.op === "reduce_mean" ? 1 : 0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("reduce_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const ax = normalizeAxis(a.axis ?? a.dim ?? -1, inS.length);
            const D = inS[ax];
            let outer = 1;
            for (let i = 0; i < ax; i++) outer *= inS[i];
            let inner = 1;
            for (let i = ax + 1; i < inS.length; i++) inner *= inS[i];
            const totalSlices = outer * inner;
            const g = split2DGrid(totalSlices);
            this._writeGraphUniform(uRec, [totalSlices, D, inner, in0W, dstW, isMean, in0F16, g.strideX], 0, 0, outScratch);
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "argmax": {
        const inDt = dtypeCode(in0.dtype);
        const outIsI32 = out0.dtype === "I32" ? 1 : 0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("argmax_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const ax = normalizeAxis(a.axis ?? a.dim ?? -1, inS.length);
            const D = inS[ax];
            let outer = 1;
            for (let i = 0; i < ax; i++) outer *= inS[i];
            let inner = 1;
            for (let i = ax + 1; i < inS.length; i++) inner *= inS[i];
            const totalSlices = outer * inner;
            const g = split2DGrid(totalSlices);
            this._writeGraphUniform(uRec, [totalSlices, D, inner, in0W, out0W, inDt, outIsI32, g.strideX]);
            step.gx = g.gx;
            step.gy = g.gy;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "kv_cache_update": {
        const ax = normalizeAxis(a.axis ?? 2, in0.shape.length);
        const maxLen = Number(a.max_len ?? out0.shape[ax]);
        const ring = Boolean(a.ring ?? false);
        let maxOuter = 1;
        for (let i = 0; i < ax; i++) maxOuter *= in0.shape[i];
        let maxInner = 1;
        for (let i = ax + 1; i < in0.shape.length; i++) maxInner *= in0.shape[i];
        if (!Number.isSafeInteger(maxLen) || maxLen < 1 || maxLen > out0.shape[ax] ||
            in0.dtype !== out0.dtype || in0.shape.length !== out0.shape.length ||
            in0.shape.some((d, i) => i !== ax && d !== out0.shape[i])) {
          throw new Error("Invalid KV cache shape, capacity or dtype");
        }
        const capBytes = maxOuter * maxLen * align4(maxInner * out0.elemBytes);
        const parent = this._gpuKvSlotByOp.get(op.gpuValueFor);
        const slotBuf = parent?.buf ?? rt.device.createBuffer({
          label: `kiri_kv_slot_${a.slot || op.index}`,
          size: op.gpuRopePair?.v ? 2 * alignUp(capBytes, WEBGPU_ALIGN) : capBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        if (!parent) this._gpuOwnedBufs.push(slotBuf);
        const binding = parent ? { buffer: slotBuf, offset: slotBuf.size / 2, size: slotBuf.size / 2 } : slotBuf;

        const dtMode = out0.dtype === "F16" ? 1 : out0.dtype === "I64" ? 2 : 0;
        const slot = {
          name: String(a.slot || `kv_${op.index}`),
          buf: slotBuf,
          binding,
          curLen: 0,
          start: 0,
          writePos: 0,
          timeAxis: ax === in0.shape.length - 2,
          materialize: false,
          newLen: Math.min(maxLen, in0.shape[ax]),
          tNew: in0.shape[ax],
          maxLen,
          axis: ax,
          ring,
          dtype: out0.dtype,
          elemBytes: out0.elemBytes,
          opIndex: op.index,
        };
        this._gpuKvSlots.push(slot);
        this._gpuKvSlotByOp.set(op.index, slot);
        this._hasKvCacheOps = true;

        this._gpuKvByOutput.set(out0Name, slot);
        const commit = this._allocGraphUniform(true);
        slot.outputName = out0Name;
        slot.commit = commit;
        if (op.gpuRopePair) {
          this._compileRopeCommit(op, slot);
          break;
        }
        const assemble = op.gpuCacheOnly ? null : this._allocGraphUniform();
        const store = {
          kind: "graph",
          pipeline: this._graphPipeline("kv_cache_commit_op"),
          bindGroup: this._makeGraphBindGroup(commit.uBuf, binding, this._gpuArenaBuf, null),
          skip: parent ? () => parent.valuesWritten : null,
          gx: 1, gy: 1, gz: 1,
          update: () => {
            const shape = this._activeShapes.get(in0Name);
            const outer = numelOf(shape.slice(0, ax));
            const inner = numelOf(shape.slice(ax + 1));
            const words = ceilDiv(inner * slot.elemBytes, 4);
            const count = Math.min(slot.tNew, maxLen);
            const total = outer * count * words;
            this._writeGraphUniform(commit, [total, maxLen, count, inner, in0W, dtMode, slot.writePos, slot.tNew, words,
              op.gpuTransposeInput ? shape[1] : 0]);
            store.gx = Math.max(1, ceilDiv(total, 64));
            if (!assemble) return;
            const live = outer * slot.newLen * inner;
            this._writeGraphUniform(assemble, [live, maxLen, slot.newLen, inner, out0W, dtMode, slot.start]);
            read.gx = Math.max(1, ceilDiv(live, dtMode === 1 ? 128 : 64));
          },
        };
        this._gpuCompiledOps.push(store);
        if (!assemble) {
          store.update();
          break;
        }
        const read = {
          kind: "graph",
          pipeline: this._graphPipeline("kv_cache_assemble_op"),
          bindGroup: this._makeGraphBindGroup(assemble.uBuf, this._gpuArenaBuf, slotBuf, null),
          gx: 1, gy: 1, gz: 1,
          update: () => {}, // grid is updated alongside the commit above
          skip: () => !slot.materialize && !(this._gpuOutputReadbacks.has(out0Name) &&
            (!this._requestedOutputs || this._requestedOutputs.has(out0Name))),
        };
        store.update();
        this._gpuCompiledOps.push(read);
        break;
      }
      case "cast": {
        let mode = 2; // F32/I32 -> F32/I32
        if (in0.dtype === "F32" && out0.dtype === "F16") mode = 0;
        else if (in0.dtype === "F16" && out0.dtype === "F32") mode = 1;
        else if (in0.dtype === "F16" && out0.dtype === "F16") mode = 3;
        else if (in0.dtype === "I64" && out0.dtype === "I64") mode = 5;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("cast_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const N = numelOf(this._activeShapes.get(in0Name));
            this._writeGraphUniform(uRec, [N, in0W, out0W, mode]);
            const work = mode === 0 || mode === 3 ? ceilDiv(N, 2) : mode === 5 ? N * 2 : N;
            step.gx = Math.max(1, ceilDiv(work, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "reshape": {
        // WebGPU forbids copyBufferToBuffer(buf, ..., buf, ...); copy via cast_op inside arena
        const copyMode = in0.dtype === "F16" ? 3 : in0.dtype === "I64" ? 5 : 2;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("cast_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const N = numelOf(this._activeShapes.get(in0Name));
            this._writeGraphUniform(uRec, [N, in0W, out0W, copyMode]);
            const work = copyMode === 3 ? ceilDiv(N, 2) : copyMode === 5 ? N * 2 : N;
            step.gx = Math.max(1, ceilDiv(work, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "transpose":
      case "permute": {
        const inDt = dtypeCode(in0.dtype);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("transpose_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const rank = inS.length;
            if (rank > 4) throw new Error(`transpose supports up to 4D tensors, got ${rank}D`);
            const perm = transposeAxes(a, rank);
            const inStrides = new Array(rank);
            let s = 1;
            for (let i = rank - 1; i >= 0; i--) {
              inStrides[i] = s;
              s *= inS[i];
            }
            const pad = 4 - rank;
            const outD = [1, 1, 1, 1];
            const permInS = [0, 0, 0, 0];
            for (let i = 0; i < rank; i++) {
              const p = Number(perm[i]);
              outD[pad + i] = inS[p];
              permInS[pad + i] = inStrides[p];
            }
            const total = numelOf(inS);
            this._writeGraphUniform(
              uRec,
              [
                total,
                in0W,
                dstW,
                inDt,
                outD[0],
                outD[1],
                outD[2],
                outD[3],
                permInS[0],
                permInS[1],
                permInS[2],
                permInS[3],
              ],
              0,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "matmul": {
        const in1Name = op.inputs[1];
        const in1 = allocs.get(in1Name);
        const in1W = in1.offset >>> 2;
        const in1F16 = in1.dtype === "F16" ? 1 : 0;
        const transA = Boolean(a.transpose_a);
        const transB = Boolean(a.transpose_b);
        const scale = Number(a.scale ?? a.alpha ?? 1.0);
        const flags = in0F16 | (in1F16 << 1) | (op.gpuTransposeOutput ? 4 : 0);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          skip: () => op.gpuFusedSoftmax,
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const sa = this._activeShapes.get(in0Name);
            const sb = this._activeShapes.get(in1Name);
            const M = transA ? sa[sa.length - 1] : sa[sa.length - 2];
            const K = transA ? sa[sa.length - 2] : sa[sa.length - 1];
            const columns = transB ? sb[sb.length - 2] : sb[sb.length - 1];
            const crop = op.gpuCrop;
            const N = crop ? this._activeShapes.get(crop.outputs[0]).at(-1) : columns;
            const B0 = Math.max(sa.at(-4) ?? 1, sb.at(-4) ?? 1);
            const B1 = Math.max(sa.at(-3) ?? 1, sb.at(-3) ?? 1);
            const [a0, a1, ar, ac] = matrixStrides(sa, op.gpuAxes[0], transA);
            const [b0, b1, br, bc] = matrixStrides(sb, op.gpuAxes[1], transB);

            this._writeGraphUniform(
              uRec,
              [M, N, K, flags, B1, in0W, in1W + (crop ? sliceRange(columns, crop.attrs)[0] * bc : 0),
               dstW, a0, a1, b0, b1, ar, ac, br, bc],
              scale,
              0,
              outScratch,
            );
            const tiled = M >= 8 && columns >= 16 && K >= 32 &&
              ceilDiv(Math.max(M, columns), 4) <= rt.device.limits.maxComputeWorkgroupsPerDimension;
            step.pipeline = this._graphPipeline(tiled ? "matmul_tiled_op" : "matmul_op");
            step.gx = Math.max(1, ceilDiv(N, tiled ? 4 : 8));
            step.gy = Math.max(1, ceilDiv(M, tiled ? 4 : 8));
            step.gz = Math.max(1, B0 * B1);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "sdpa": {
        const qName = op.inputs[0];
        const kName = op.inputs[1];
        const vName = op.inputs[2];
        const maskName = op.inputs.length >= 4 ? op.inputs[3] : null;
        const kAlloc = allocs.get(kName);
        const vAlloc = allocs.get(vName);
        const maskAlloc = maskName ? allocs.get(maskName) : null;

        const isCausal = Boolean(a.is_causal ?? a.causal ?? false);
        const isBthd = String(a.layout || "bhtd").toLowerCase() === "bthd";
        const qF16 = in0F16;
        const kF16 = kAlloc.dtype === "F16" ? 1 : 0;
        const vF16 = vAlloc.dtype === "F16" ? 1 : 0;
        const mF16 = maskAlloc && maskAlloc.dtype === "F16" ? 1 : 0;
        const maskWeight = w.attn_mask ? this._safetensors.tensors.get(w.attn_mask) : null;
        if (w.attn_mask && (!maskWeight || maskName)) throw new Error("Invalid SDPA mask weight");
        const maskType = (maskWeight ?? maskAlloc)?.dtype;
        const maskByte = maskType === "I8" || maskType === "U8";
        const maskBool = maskByte || maskType === "I32" || maskType === "I64";
        const maskBuf = !maskWeight ? null : maskBool
          ? this._getGpuWeightRaw(w.attn_mask) : this._getGpuWeightF32(w.attn_mask);

        const direct = name => {
          const slot = this._gpuKvByOutput.get(name);
          return slot?.timeAxis && !isBthd ? slot : null;
        };
        const keySlot = direct(kName), valueSlot = direct(vName);
        const uRec = this._allocGraphUniform(keySlot || valueSlot);
        const pair = op.gpuInlineKV;
        let inline;
        if (pair && keySlot && valueSlot && keySlot.buf === valueSlot.buf) {
          const { q, k, v } = pair;
          const rope = this._ropeParams(q.gpuRope);
          const weight = n => this._getGpuWeightF32(n.weights.weight || n.weights.gamma);
          const offset = n => allocs.get(n.inputs[0]).offset >>> 2;
          inline = {
            q: offset(q), k: offset(k), v: offset(v),
            eps: Number(q.attrs.eps ?? 1e-6), rot: q.gpuRope.attrs.rotary_dim, rope,
            bindGroup: this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, weight(q), weight(k), null, keySlot.buf),
            merge: this._makeGraphBindGroup(uRec.uBuf, this._kernelArenaSlice(out0), null, null, null, this._kernelArenaSlice(in0)),
          };
        }
        const scratch = outScratchBuf || this._gpuAttentionBuf;
        const scratchBytes = this._gpuAttentionBuf?.size ?? 0;
        const limits = rt.device.limits;
        const maxWG = Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX);
        // Wider stripes can eliminate the merge. Prefer more parallel
        // partial sums until a long sequence makes merging expensive.
        const stripeSize = (keys, rows) => maxWG >= 512 &&
          ((keys > 32 && keys <= 64) || (keys > 256 && rows <= 32)) ? 64 : 32;
        let decodeKeys = 32, replayLimit = 0;
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, maskBuf, keySlot?.binding, valueSlot?.binding, scratch);
        const merge = {
          kind: "graph", pipeline: this._graphPipeline("sdpa_merge_op"), bindGroup: bg,
          gx: 1, gy: 1, gz: 1, skip: () => step.gz === 1,
          update: () => { merge.gx = step.gx; merge.gy = step.gy; },
        };
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("sdpa_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const qs = this._activeShapes.get(qName);
            const ks = this._activeShapes.get(kName);
            const vs = this._activeShapes.get(vName);
            let B, Hq, Hkv, Tq, Tkv, Dh, Dv;
            if (qs.length === 3) {
              B = 1;
              Hq = qs[0];
              Tq = qs[1];
              Dh = qs[2];
              Hkv = ks[0];
              Tkv = ks[1];
              Dv = vs[2];
            } else if (isBthd) {
              [B, Tq, Hq, Dh] = qs;
              [, Tkv, Hkv] = ks;
              Dv = vs[3];
            } else {
              [B, Hq, Tq, Dh] = qs;
              [, Hkv, Tkv] = ks;
              Dv = vs[3];
            }
            const scale = a.scale !== undefined ? Number(a.scale) : 1.0 / Math.sqrt(Dh);
            const bh = isBthd && qs.length === 4 ? 2 : qs.length - 3;
            const time = isBthd && qs.length === 4 ? 1 : qs.length - 2;
            if (![3, 4].includes(qs.length) || ks.length !== qs.length || vs.length !== qs.length ||
                Hq % Hkv || ks.at(-1) !== Dh || vs[bh] !== Hkv || vs[time] !== Tkv ||
                (qs.length === 4 && (ks[0] !== B || vs[0] !== B))) {
              throw new Error("Incompatible SDPA query, key and value shapes");
            }
            let maskAxes = 0;
            if (maskName || maskWeight) {
              const ms = maskWeight ? maskWeight.shape : this._activeShapes.get(maskName);
              const target = [B, Hq, Tq, Tkv];
              if (!ms.length || ms.length > 4) throw new Error("Invalid SDPA mask rank");
              for (let i = 0; i < ms.length; ++i) {
                const axis = 4 - ms.length + i;
                if (ms[i] === 1) continue;
                if (ms[i] !== target[axis]) throw new Error("SDPA mask cannot broadcast to attention scores");
                maskAxes |= 1 << axis;
              }
            }
            const flags =
              (isCausal ? 1 : 0) |
              (isBthd && qs.length === 4 ? 2 : 0) |
              (maskAlloc || maskWeight ? 4 : 0) |
              (qF16 << 3) |
              (kF16 << 4) |
              (vF16 << 5) |
              (mF16 << 6) |
              (a.causal_alignment === "upper_left" ? 128 : 0) |
              (maskAxes << 8) |
              (maskWeight ? 4096 : 0) |
              (maskBool ? 8192 : 0) |
              (maskType === "I64" ? 16384 : 0) |
              (maskByte ? 32768 : 0);

            const tiled = !maskName && !maskWeight && supportsAttentionTile(Dh, Dv);
            const tail = Dh % 64 ? 1 : 0;
            decodeKeys = stripeSize(Tkv, B * Hq);
            const stripes = ceilDiv(Tkv, decodeKeys);
            const contiguous = (!keySlot && !valueSlot) || (keySlot && valueSlot &&
              keySlot.start + Tkv <= keySlot.maxLen && valueSlot.start + Tkv <= valueSlot.maxLen);
            const maxShards = Math.floor(scratchBytes / (B * Hq * Tq * (Dv + 2) * 4));
            const decode = tiled && contiguous && !isBthd && Tq === 1 && Tkv > 0 && Dh > 0 && Dv > 0 &&
              !qF16 && !kF16 && !vF16 && !outIsF16 && !(isCausal && a.causal_alignment === "upper_left") &&
              (stripes === 1 || stripes <= Math.min(128, maxShards));
            let shards = 1;
            if (decode) shards = stripes;
            else if (tiled && Tkv > 16 && !outIsF16 && scratchBytes) {
              const keys = isCausal && a.causal_alignment === "upper_left" ? Math.min(Tkv, Tq) : Tkv;
              // When rows already fill the grid, merging two partial
              // results costs more than a handful of causal key tiles.
              if (!isCausal || maxShards > 2 || keys > 64) {
                shards = Math.max(1, Math.min(128, maxShards, ceilDiv(keys, 16)));
              }
            }
            // Bound repeated normalization across stripes, and use only
            // the live, private query allocation for the partial rows.
            const rows = B * Hq;
            const inlineCapacity = !inline || rows > 32 ? 1
              : Math.max(1, Math.floor(Math.min(256, in0.size / (4 * (Dv + 2))) / rows));
            const commit = inline && decode && !tail && shards <= inlineCapacity && Dh === Dv && Dh <= 128 &&
              keySlot.valuesWritten && keySlot.tNew === 1 && valueSlot.tNew === 1 &&
              !keySlot.start && !valueSlot.start && keySlot.writePos + 1 === Tkv;
            if (inline) keySlot.inline = Boolean(commit);
            merge.bindGroup = commit ? inline.merge : bg;
            step.bindGroup = commit ? inline.bindGroup : bg;
            if (commit) {
              const { q, k, v, rope, eps, rot } = inline;
              this._writeGraphUniform(uRec, [
                B, Hq, Hkv, 0, Tkv, Dh, Dv, q, k, v, dstW, rope.flags | (rope.posDt << 5), shards,
                keySlot.maxLen, rope.posOffset, rope.posWOff,
              ], scale, rope.theta, in0W + 1, rot ?? Dh);
              uRec.dv.setFloat32(12, eps, true);
            } else this._writeGraphUniform(
              uRec,
              [
                B,
                Hq,
                Hkv,
                Tq,
                Tkv,
                Dh,
                Dv,
                in0W,
                keySlot ? keySlot.start : kAlloc.offset >>> 2,
                valueSlot ? valueSlot.start : vAlloc.offset >>> 2,
                dstW,
                flags,
                maskAlloc ? maskAlloc.offset >>> 2 : shards,
                keySlot?.maxLen ?? 0,
                valueSlot?.maxLen ?? 0,
                op.gpuTransposeOutput ? 1 : 0,
              ],
              scale,
              0,
              outScratch,
            );
            if (decode) {
              const tag = commit ? "_commit_" : keySlot ? "_" : "_arena_";
              step.pipeline = this._graphPipeline("sdpa_decode_op", tag + decodeKeys + (tail ? "_tail" : ""), {
                DECODE_CACHED: keySlot ? 1 : 0, DECODE_INLINE: commit ? 1 : 0,
                DECODE_THREADS: decodeKeys * 8, SDPA_TAIL: tail,
              });
            } else if (tiled) {
              step.pipeline = this._graphPipeline("sdpa_tiled_op", tail ? "_tail" : "", { SDPA_TAIL: tail });
            } else {
              step.pipeline = this._graphPipeline("sdpa_op");
            }
            replayLimit = decode && keySlot && !keySlot.start && !valueSlot.start
              ? decodeKeys * Math.min(commit ? inlineCapacity : 128, Math.max(1, maxShards)) : 0;
            step.gx = Math.max(1, Tq);
            step.gy = Math.max(1, B * Hq);
            step.gz = shards;
            if (step.grid) step.grid[2] = shards;
          },
        };
        if (keySlot || valueSlot) this._kvConsumers.push(() => {
          // Before a ring wraps, only the number of keys and its split
          // count change. Reuse the shape checks and pipeline from update.
          if (!replayLimit || keySlot.start || valueSlot.start || keySlot.curLen !== valueSlot.curLen ||
              !keySlot.curLen || keySlot.curLen > replayLimit || decodeKeys !== stripeSize(keySlot.curLen, step.gy)) {
            const pipeline = step.pipeline, shards = step.gz;
            step.update();
            if (pipeline !== step.pipeline || shards !== step.gz) this._gpuPrepared = null;
            return;
          }
          uRec.dv.setUint32(4 * 4, keySlot.curLen, true);
          const shards = ceilDiv(keySlot.curLen, decodeKeys);
          if (step.gz !== shards) {
            this._gpuPrepared = null;
            step.gz = step.grid[2] = shards;
            uRec.dv.setUint32(12 * 4, shards, true);
          }
        });
        step.update();
        this._gpuCompiledOps.push(step);
        if (!outIsF16 && this._gpuAttentionBuf) {
          merge.update();
          this._gpuCompiledOps.push(merge);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "conv1d": {
        const wEntry = this._safetensors.tensors.get(w.weight);
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const Cout = wEntry.shape[0];
        const Kw = wEntry.shape[2];
        const stride = Number(a.stride ?? 1);
        const pad = Number(a.padding ?? 0);
        const dil = Number(a.dilation ?? 1);
        const groups = Number(a.groups ?? 1);
        const flags = (bBuf ? 1 : 0) | (in0F16 << 1);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("conv1d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const N = inS.length === 3 ? inS[0] : 1;
            const Cin = inS.length === 3 ? inS[1] : inS[0];
            const Lin = inS[inS.length - 1];
            const Lout = outS[outS.length - 1];
            this._writeGraphUniform(
              uRec,
              [N, Cin, Lin, Cout, Lout, Kw, stride, pad, dil, groups, in0W, dstW, flags,
                op.gpuLinearAct ?? 4, op.gpuTransposeOutput ? 1 : 0],
              0,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(Lout, 64));
            step.gy = Math.max(1, Cout);
            step.gz = Math.max(1, N);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "conv_transpose1d": {
        const wEntry = this._safetensors.tensors.get(w.weight);
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const groups = Number(a.groups ?? 1);
        const Cout = wEntry.shape[1] * groups;
        const Kw = wEntry.shape[2];
        const stride = Number(a.stride ?? 1);
        const pad = Number(a.padding ?? 0);
        const dil = Number(a.dilation ?? 1);
        const flags = (bBuf ? 1 : 0) | (in0F16 << 1);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("conv_transpose1d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const B = inS.length === 3 ? inS[0] : 1;
            const Cin = inS.length === 3 ? inS[1] : inS[0];
            const Lin = inS[inS.length - 1];
            const Lout = outS[outS.length - 1];
            this._writeGraphUniform(
              uRec,
              [B, Cin, Lin, Cout, Lout, Kw, stride, pad, dil, groups, in0W, dstW, flags],
              0,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(Lout, 64));
            step.gy = Math.max(1, Cout);
            step.gz = Math.max(1, B);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "avg_pool1d":
      case "max_pool1d": {
        const isAvg = op.op === "avg_pool1d" ? 1 : 0;
        const Kw = Number(a.kernel_size ?? a.kernel_w ?? 1);
        const stride = Number(a.stride ?? a.stride_w ?? Kw);
        const pad = Number(a.padding ?? a.padding_w ?? a.pad_w ?? 0);
        const countPad = Boolean(a.count_include_pad ?? true) ? 1 : 0;
        const flags = isAvg | (countPad << 1) | (in0F16 << 2);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("pool1d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const B = inS.length === 3 ? inS[0] : 1;
            const C = inS.length === 3 ? inS[1] : inS[0];
            const Lin = inS[inS.length - 1];
            const Lout = outS[outS.length - 1];
            this._writeGraphUniform(uRec, [B, C, Lin, Lout, Kw, stride, pad, in0W, dstW, flags], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(Lout, 64));
            step.gy = Math.max(1, C);
            step.gz = Math.max(1, B);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "avg_pool2d":
      case "max_pool2d": {
        const isAvg = op.op === "avg_pool2d" ? 1 : 0;
        let [Kh, Kw] = normalizePair(a.kernel_size, 1);
        if (a.kernel_h !== undefined) Kh = Number(a.kernel_h);
        if (a.kernel_w !== undefined) Kw = Number(a.kernel_w);
        let [sH, sW] = a.stride !== undefined ? normalizePair(a.stride, Kh) : [Kh, Kw];
        if (a.stride_h !== undefined) sH = Number(a.stride_h);
        if (a.stride_w !== undefined) sW = Number(a.stride_w);
        let [pH, pW] = normalizePair(a.padding, 0);
        if (a.pad_h !== undefined) pH = Number(a.pad_h);
        if (a.pad_w !== undefined) pW = Number(a.pad_w);
        if (a.padding_h !== undefined) pH = Number(a.padding_h);
        if (a.padding_w !== undefined) pW = Number(a.padding_w);
        const countPad = Boolean(a.count_include_pad ?? true) ? 1 : 0;
        const flags = isAvg | (countPad << 1) | (in0F16 << 2);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("pool2d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const [B, C, Hin, Win] = this._activeShapes.get(in0Name);
            const [, , Hout, Wout] = this._activeShapes.get(out0Name);
            const p6 = (Kh & 0xffff) | ((Kw & 0xffff) << 16);
            const p7 = (sH & 0xffff) | ((sW & 0xffff) << 16);
            const p8 = (pH & 0xffff) | ((pW & 0xffff) << 16);
            this._writeGraphUniform(uRec, [B, C, Hin, Win, Hout, Wout, p6, p7, p8, in0W, dstW, flags], 0, 0, outScratch);
            step.gx = Math.max(1, ceilDiv(Wout, 8));
            step.gy = Math.max(1, ceilDiv(Hout, 8));
            step.gz = Math.max(1, B * C);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "conv2d": {
        const wEntry = this._safetensors.tensors.get(w.weight);
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const Cout = wEntry.shape[0];
        const Kh = wEntry.shape[2];
        const Kw = wEntry.shape[3];
        let [sH, sW] = normalizePair(a.stride, 1);
        if (a.stride_h !== undefined) sH = Number(a.stride_h);
        if (a.stride_w !== undefined) sW = Number(a.stride_w);
        let [pH, pW] = normalizePair(a.padding, 0);
        if (a.pad_h !== undefined) pH = Number(a.pad_h);
        if (a.pad_w !== undefined) pW = Number(a.pad_w);
        let [dH, dW] = normalizePair(a.dilation, 1);
        if (a.dil_h !== undefined) dH = Number(a.dil_h);
        if (a.dil_w !== undefined) dW = Number(a.dil_w);
        const groups = Number(a.groups ?? 1);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("conv2d_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const [N, Cin, Hin, Win] = this._activeShapes.get(in0Name);
            const [, , Hout, Wout] = this._activeShapes.get(out0Name);
            const p7 = (Kh & 0xffff) | ((Kw & 0xffff) << 16);
            const p8 = (sH & 0xffff) | ((sW & 0xffff) << 16);
            const p9 = (pH & 0xffff) | ((pW & 0xffff) << 16);
            const p10 = (dH & 0xffff) | ((dW & 0xffff) << 16);
            const p13 = (groups & 0xffff) | ((bBuf ? 1 : 0) << 16) | (in0F16 << 17);
            this._writeGraphUniform(
              uRec,
              [N, Cin, Hin, Win, Cout, Hout, Wout, p7, p8, p9, p10, in0W, dstW, p13, op.gpuLinearAct ?? 4],
              0,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(Wout, 8));
            step.gy = Math.max(1, ceilDiv(Hout, 8));
            step.gz = Math.max(1, N * Cout);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "rope": {
        const { theta, posOffset, isBthd, cosBuf, sinBuf, posWOff, posDt, flags } = this._ropeParams(op);
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, cosBuf, sinBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._graphPipeline("rope_op"),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            let B, H, T, D;
            if (s.length === 3) {
              [B, T, D] = s;
              H = 1;
            } else if (isBthd) {
              [B, T, H, D] = s;
            } else {
              [B, H, T, D] = s;
            }
            const rotDim = Number(a.rotary_dim ?? D);
            this._writeGraphUniform(
              uRec,
              [B, H, T, D, rotDim, posOffset, in0W, dstW, flags, posWOff, posDt],
              theta,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(D, 64));
            step.gy = Math.max(1, T);
            step.gz = Math.max(1, B * H);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "linear":
      case "licm_linear": {
        if (!this._plan.retained.has(out0Name)) {
          this._appendDenseProjection(op, w.weight, w.bias, {
            activation: op.gpuLinearAct, accumulate: op.gpuAccum,
          });
          if (outIsF16) this._appendF16PostCast(out0, out0Name);
          break;
        }
        // Retained LICM outputs use a device-side input comparison.
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const uRec = this._allocGraphUniform();
        const comparison = this._licmComparison(in0Name);
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, comparison, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = Math.min(numelOf(inS) / K, op.gpuPrefixRows ?? Infinity);
            const N = outS[outS.length - 1];
            if (M >= 8 && N >= 16 && K >= 32 && ceilDiv(N, 4) <= rt.device.limits.maxComputeWorkgroupsPerDimension) {
              this._writeGraphUniform(uRec, [
                M, N, K, in0F16 | 8 | (bBuf ? 16 : 0) | (comparison ? 32 : 0),
                1, in0W, 0, dstW, 0, 0, 0, 0, K, 1, 1, K,
              ], 1, 0, outScratch);
              step.pipeline = this._graphPipeline("matmul_tiled_op");
              step.gx = ceilDiv(N, 4);
              step.gy = Math.min(ceilDiv(M, 4), ceilDiv(1024, step.gx));
              step.gz = 1;
            } else {
              this._writeGraphUniform(uRec, [M, N, K, in0W, dstW, bBuf ? 1 : 0, in0F16, 0], 0, 0, outScratch);
              const short = K <= 32;
              step.pipeline = this._graphPipeline(short ? "dense_short_op" : "dense_linear");
              step.gx = short ? Math.max(1, ceilDiv(M * N, 64)) : Math.max(1, Math.min(N, 32768));
              step.gy = short ? 1 : Math.max(1, M);
              step.gz = short ? 1 : Math.max(1, ceilDiv(N, 32768));
            }
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "shared_basis_linear": {
        const isCol = String(a.mode || "row").toLowerCase() === "col";
        const firstKey = isCol
          ? (w.coeff || w.C || w.c || w.coeffs)
          : (w.basis_weight || w.basis || w.V || w.v || w.basis_v || w.v_weight);
        const secondKey = isCol
          ? (w.basis || w.U || w.u || w.basis_u || w.u_weight)
          : (w.coeff_weight || w.coeff || w.C || w.c || w.coeffs || w.u_weight || w.U);
        const firstEntry = this._safetensors.tensors.get(firstKey);
        const R = Number(a.rank ?? firstEntry.shape[0]);
        this._appendDenseProjection(op, firstKey, null, { toRank: R });
        this._appendDenseProjection(op, secondKey, w.bias, { fromRank: R });
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "affine_bypass_ffn": {
        const baKey = w.bypass_a;
        const bbKey = w.bypass_b || w.bypass_weight;
        const bBiasKey = w.bypass_bias;
        const w1Key = w.w1 || w.up_weight || w.fc1_weight || w.inner_w1;
        const w2Key = w.w2 || w.down_weight || w.fc2_weight || w.inner_w2;
        const b1Key = w.b1 || w.up_bias || w.fc1_bias || w.inner_b1;
        const b2Key = w.b2 || w.down_bias || w.fc2_bias || w.inner_b2;
        const wgKey = w.w_gate || w.gate_weight || w.inner_w_gate;
        const hasResidual = Boolean(a.residual ?? false);
        const hasInner = Boolean(w1Key && w2Key);
        const actStr = String(a.activation || "silu").toLowerCase();
        const actKind = actStr === "gelu" ? 1 : actStr === "gelu_tanh" ? 2 : actStr === "relu" ? 3 : 0;

        // Omit the zero fill when the inner FFN can write y directly.
        if (baKey && bbKey) {
          const R = this._safetensors.tensors.get(baKey).shape[0];
          this._appendDenseProjection(op, baKey, null, { toRank: R });
          this._appendDenseProjection(op, bbKey, bBiasKey, { fromRank: R });
        } else if (bbKey) {
          this._appendDenseProjection(op, bbKey, bBiasKey);
        } else if (bBiasKey || !hasInner) {
          const bBiasBuf = bBiasKey ? this._getGpuWeightF32(bBiasKey) : null;
          const uFill = this._allocGraphUniform();
          const bgFill = this._makeGraphBindGroup(uFill.uBuf, this._gpuArenaBuf, bBiasBuf, null, null, outScratchBuf);
          const sFill = {
            kind: "graph",
            pipeline: this._graphPipeline("fill_bias_op"),
            bindGroup: bgFill,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const outS = this._activeShapes.get(out0Name);
              const total = numelOf(outS);
              const N = outS[outS.length - 1];
              this._writeGraphUniform(uFill, [total, N, dstW, bBiasBuf ? 1 : 0], 0, 0, outScratch);
              sFill.gx = Math.max(1, ceilDiv(total, 64));
            },
          };
          sFill.update();
          this._gpuCompiledOps.push(sFill);
        }

        // Compute up first. A gate can apply its activation and multiply
        // the up values in place, so no second FFN temporary is needed.
        if (hasInner) {
          const rank = this._safetensors.tensors.get(w1Key).shape[0];
          this._appendDenseProjection(op, w1Key, b1Key, {
            toRank: rank, activation: wgKey ? undefined : actKind,
          });
          if (wgKey) {
            this._appendDenseProjection(op, wgKey, null, {
              toRank: rank, activation: actKind, multiply: true,
            });
          }
          this._appendDenseProjection(op, w2Key, b2Key, {
            fromRank: rank, accumulate: bbKey || bBiasKey ? { alpha: 1 } : null,
          });
        }

        // Optional residual: y += x (when K === N)
        const inK = in0.shape[in0.shape.length - 1];
        const outN = out0.shape[out0.shape.length - 1];
        if (hasResidual && inK === outN) {
          const uRes = this._allocGraphUniform();
          const bgRes = this._makeGraphBindGroup(uRes.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
          const sRes = {
            kind: "graph",
            pipeline: this._graphPipeline("accum_x_op"),
            bindGroup: bgRes,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const total = numelOf(this._activeShapes.get(out0Name));
              this._writeGraphUniform(uRes, [total, in0W, dstW, in0F16], 0, 0, outScratch);
              sRes.gx = Math.max(1, ceilDiv(total, 64));
            },
          };
          sRes.update();
          this._gpuCompiledOps.push(sRes);
        }

        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "shared_fwht":
      case "fwht_block": {
        const blockSize = Number(a.block_size ?? a.fwht_block_size ?? in0.shape[in0.shape.length - 1]);
        const inverse = a.inverse ? 1 : 0;
        const signsKey = w.fwht_signs || w.signs;
        const signsBuf = this._getGpuWeightRaw(signsKey);
        const xDt = in0F16 ? KIRI_DT.F16 : KIRI_DT.F32;
        const uRec = this._allocKernelUniform();
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: out0.offset, size: align4(out0.size) };
        const bg = this._makeKernelBindGroup(uRec.uBuf, this._kernelArenaSlice(in0), signsBuf, null, null, null, outSlice);
        const step = {
          kind: "kernel",
          pipeline: rt._fwhtPipeline(blockSize, xDt),
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const nHead = Number(a.n_head ?? K);
            this._writeKernelUniform(uRec, [M, nHead, blockSize, K, K, inverse, xDt, 0]);
            step.gx = rt._fwhtGroups(nHead, blockSize);
            step.gy = Math.max(1, M);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "e8_linear": {
        const horizontal = op.gpuHorizontal;
        const kLevel = Number(a.k ?? a.k_level ?? 4);
        const groupBlocks = Number(a.group_blocks ?? 0);
        const signsKey = w.fwht_signs || w.signs;
        const preRotated = a.pre_rotated !== undefined ? Boolean(a.pre_rotated) : !signsKey;
        const codesKey = w.codes || w.weight_codes || w.qweight;
        const scalesKey = w.scales || w.weight_scales;
        const codesBuf = horizontal ? horizontal.qweightBuf : this._getGpuWeightRaw(codesKey);
        const scalesEntry = this._safetensors.tensors.get(scalesKey);
        const hasU8Row = !horizontal && scalesEntry.dtype === "U8" && Boolean(w.scale_row);
        const inKForScales = in0.shape[in0.shape.length - 1];
        const bBlk = ceilDiv(inKForScales, 8);
        const gBlkEff = groupBlocks > 0 ? Math.min(bBlk, groupBlocks) : bBlk;
        const nGScales = ceilDiv(bBlk, gBlkEff);
        const scalesBuf = horizontal
          ? horizontal.scalesBuf
          : hasU8Row
            ? this._getGpuExpandedE8Scales(scalesKey, w.scale_row, nGScales)
            : this._getGpuWeightRaw(scalesKey);
        const biasEntry = w.bias ? this._safetensors.tensors.get(w.bias) : null;
        const biasBuf = horizontal ? horizontal.biasBuf : this._getGpuWeightRaw(w.bias);
        const xDt = in0F16 ? KIRI_DT.F16 : KIRI_DT.F32;
        const sDtype = hasU8Row ? KIRI_DT.F32 : scalesEntry.kiriDtype;
        const bDtype = biasEntry ? biasEntry.kiriDtype : KIRI_DT.F32;
        const flags =
          (xDt & 0xf) |
          ((sDtype & 0xf) << 4) |
          ((bDtype & 0xf) << 12) |
          (biasBuf ? 1 << 16 : 0);
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: out0.offset, size: align4(horizontal?.byteLength ?? out0.size) };

        // Rotate once per input, preserving the original arena slice for LRQ.
        const inputSlice = this._kernelArenaSlice(in0);
        const signs = !preRotated && signsKey ? this._getGpuWeightRaw(signsKey) : null;
        const blockSize = Number(a.fwht_block_size ?? a.block_size ?? 128);
        const inKStatic = in0.shape[in0.shape.length - 1];
        const split = signs && this._gpuProjectionTmpBuf &&
          blockSize > 0 && blockSize <= 4096 && (blockSize & (blockSize - 1)) === 0 &&
          inKStatic % blockSize === 0;
        let matrixInput = inputSlice;
        if (split) {
          matrixInput = { buffer: this._gpuProjectionTmpBuf, offset: 0, size: align4(in0.numel * 4) };
          const uFwht = this._allocKernelUniform();
          const rotate = {
            kind: "kernel",
            pipeline: rt._fwhtPipeline(blockSize, xDt),
            bindGroup: this._makeKernelBindGroup(uFwht.uBuf, inputSlice, signs, null, null, null, matrixInput),
            gx: 1, gy: 1, gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              this._writeKernelUniform(uFwht, [M, K, blockSize, K, K, 0, xDt, 0]);
              rotate.gx = rt._fwhtGroups(K, blockSize);
              rotate.gy = M;
            },
          };
          rotate.update();
          this._gpuCompiledOps.push(rotate);
        }

        const fused = signs && !split;
        const matrixDt = split ? KIRI_DT.F32 : xDt;
        const matrixFlags = (flags & ~15) | matrixDt;
        const useGpuLut = !fused && (kLevel === 2 || kLevel === 3 || kLevel === 4);
        const fixedK = typeof this._graph.tensorMeta.get(in0Name).symShape?.at(-1) !== "string";
        const decoder = !fused && fixedK ? rt._e8Decoder(kLevel, inKStatic, matrixDt, useGpuLut) : 0;
        const lut = useGpuLut ? rt._e8Lut(kLevel, decoder) : null;
        const format = rt._linearFormat(matrixFlags, { horizontal, decoder, groupBlocks, activation: op.gpuLinearAct });
        const uRec = this._allocKernelUniform();
        const step = {
          kind: "kernel",
          pipeline: null,
          bindGroup: fused
            ? this._makeKernelBindGroup(uRec.uBuf, inputSlice, signs, codesBuf, scalesBuf, biasBuf, outSlice)
            : this._makeKernelBindGroup(uRec.uBuf, matrixInput, codesBuf, scalesBuf, lut, biasBuf, outSlice),
          gx: 1, gy: 1, gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = horizontal?.totalN ?? outS[outS.length - 1];
            const rowBytes = ceilDiv(ceilDiv(K, 8) * kLevel, 2);
            if (fused) {
              this._writeKernelUniform(uRec, [M, N, K, kLevel, groupBlocks, blockSize, flags, rowBytes]);
            } else if (horizontal) {
              const [n0, n1] = horizontal.widths;
              const f = matrixFlags | (groupBlocks << 17);
              this._writeKernelUniform(uRec, [M, N, K, kLevel, n0, f, n0 + n1, horizontal.maxRows]);
            } else {
              this._writeKernelUniform(uRec, [M, N, K, kLevel, groupBlocks, matrixFlags, rowBytes, 0]);
            }
            const plan = rt._e8Plan(M, N, K, decoder || useGpuLut, matrixDt, fused);
            step.pipeline = rt._linearPipeline(plan, format, null, this._gpuPipelineBatch);
            step.gx = ceilDiv(N, plan.nr);
            step.gy = ceilDiv(M, plan.mr);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);

        // Optional LRQ low-rank residual branch: out += (x @ V^T) @ U^T
        if (w.lrq_u && w.lrq_v) {
          const vEntry = this._safetensors.tensors.get(w.lrq_v);
          const uEntry = this._safetensors.tensors.get(w.lrq_u);
          const R = vEntry.shape[0];
          const lrqUGroupAttr = Number(a.lrq_u_group_size ?? a.lrq_group_size ?? 0);
          const lrqVGroupAttr = Number(a.lrq_v_group_size ?? a.lrq_group_size ?? 0);
          const lrqTmpSlice = { buffer: this._gpuProjectionTmpBuf };

          // Step 2a: h = x @ V^T in the shared projection scratch.
          if ((vEntry.dtype === "I8" || vEntry.dtype === "U8") && w.lrq_v_scales) {
            const bits = vEntry.dtype === "U8" ? 4 : 8;
            const vBuf = this._getGpuWeightRaw(w.lrq_v);
            const vsEntry = this._safetensors.tensors.get(w.lrq_v_scales);
            const vsBuf = this._getGpuWeightRaw(w.lrq_v_scales);
            const vFlags = (xDt & 0xf) | ((vsEntry.kiriDtype & 0xf) << 4) | ((KIRI_DT.F32 & 0xf) << 8) | ((KIRI_DT.F32 & 0xf) << 12);
            const vFormat = rt._linearFormat(vFlags, { groupSize: lrqVGroupAttr });
            const uV = this._allocKernelUniform();
            const bgV = this._makeKernelBindGroup(uV.uBuf, inputSlice, vBuf, vsBuf, null, null, lrqTmpSlice);
            const stepV = {
              kind: "kernel",
              pipeline: null,
              bindGroup: bgV,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                let gV = lrqVGroupAttr;
                if (gV <= 0 && vsEntry.shape.length >= 2 && vsEntry.shape[1] > 1) {
                  gV = ceilDiv(K, vsEntry.shape[1]);
                }
                const group = gV > 0 ? gV : K;
                const kPacked = bits === 4 ? (K + 1) >> 1 : 0;
                this._writeKernelUniform(uV, [M, R, K, group, 1, vFlags, kPacked, 0]);
                const plan = rt._quantPlan(bits, M, R, K, group, xDt);
                stepV.pipeline = rt._linearPipeline(plan, vFormat, null, this._gpuPipelineBatch);
                stepV.gx = ceilDiv(R, plan.nr);
                stepV.gy = ceilDiv(M, plan.mr);
                stepV.gz = 1;
              },
            };
            stepV.update();
            this._gpuCompiledOps.push(stepV);
          } else {
            this._appendDenseProjection(op, w.lrq_v, null, { toRank: R });
          }

          // Step 2b: out += h @ U^T, reusing the packed projections in-place.
          const uBuf = this._getGpuWeightRaw(w.lrq_u);
          const usEntry = w.lrq_u_scales ? this._safetensors.tensors.get(w.lrq_u_scales) : null;
          const usBuf = w.lrq_u_scales ? this._getGpuWeightRaw(w.lrq_u_scales) : null;
          const uMode =
            uEntry.dtype === "I8" && usBuf
              ? KIRI_U_MODE.W8
              : uEntry.dtype === "U8" && usBuf
                ? KIRI_U_MODE.W4
                : KIRI_U_MODE.LINEAR;
          const uWDtype = uEntry.kiriDtype;
          const uSDtype = usEntry ? usEntry.kiriDtype : KIRI_DT.F32;
          let gU = lrqUGroupAttr;
          if (gU <= 0 && usEntry && usEntry.shape.length >= 2 && usEntry.shape[1] > 1) {
            gU = ceilDiv(R, usEntry.shape[1]);
          }
          const uRowBytes = uMode === KIRI_U_MODE.W4 ? (R + 1) >> 1 : R;
          const uFlags =
            (KIRI_DT.F32 & 0xf) |
            ((uWDtype & 0xf) << 4) |
            ((uSDtype & 0xf) << 8) |
            ((KIRI_DT.F32 & 0xf) << 12) |
            ((KIRI_DT.F32 & 0xf) << 16);
          const uFormat = rt._lrqFormat(uMode, uFlags, gU);
          const uRecU = this._allocKernelUniform();
          const bgU = this._makeKernelBindGroup(uRecU.uBuf, lrqTmpSlice, uBuf, usBuf, null, null, outSlice);
          const stepU = {
            kind: "kernel",
            pipeline: null,
            bindGroup: bgU,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const outS = this._activeShapes.get(out0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              const N = outS[outS.length - 1];
              this._writeKernelUniform(uRecU, [M, N, R, uMode, gU, 1, uFlags, uRowBytes]);
              const plan = rt._lrqPlan(uMode, M, N, R, gU, KIRI_DT.F32, uWDtype);
              stepU.pipeline = rt._linearPipeline(plan, uFormat, null, this._gpuPipelineBatch);
              stepU.gx = ceilDiv(N, plan.nr);
              stepU.gy = ceilDiv(M, plan.mr);
            },
          };
          stepU.update();
          this._gpuCompiledOps.push(stepU);
        }

        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "w4_linear":
      case "w8_linear": {
        const horizontal = op.gpuHorizontal;
        const swiGLU = Boolean(horizontal?.swiGLU);
        const accum = op.gpuAccum;
        const parts = horizontal?.accumParts;
        const dst = parts ? horizontal.outputBase : accum?.residual;
        const destination = dst ? this._plan.allocations.get(dst) : out0;
        const bits = op.op === "w4_linear" ? 4 : 8;
        const qwKey = (bits === 4 && w.qweight_packed) || w.qweight || w.weight;
        const scalesKey = w.scales || w.weight_scales;
        const zerosKey = w.zeros || w.qzeros;
        const qwBuf = horizontal ? horizontal.qweightBuf : this._getGpuWeightRaw(qwKey);
        const scalesEntry = this._safetensors.tensors.get(scalesKey);
        const scalesBuf = horizontal ? horizontal.scalesBuf : this._getGpuWeightRaw(scalesKey);
        const zerosEntry = zerosKey ? this._safetensors.tensors.get(zerosKey) : null;
        const zerosBuf = zerosKey ? this._getGpuWeightRaw(zerosKey) : null;
        const biasEntry = w.bias ? this._safetensors.tensors.get(w.bias) : null;
        const biasBuf = horizontal ? horizontal.biasBuf : this._getGpuWeightRaw(w.bias);
        const sym = a.symmetric !== undefined ? Boolean(a.symmetric) : !zerosBuf;
        const hasZeros = Boolean(zerosBuf && !sym);
        const xDt = in0F16 ? KIRI_DT.F16 : KIRI_DT.F32;
        const flags =
          (xDt & 0xf) |
          ((scalesEntry.kiriDtype & 0xf) << 4) |
          (((zerosEntry ? zerosEntry.kiriDtype : KIRI_DT.F32) & 0xf) << 8) |
          (((biasEntry ? biasEntry.kiriDtype : KIRI_DT.F32) & 0xf) << 12) |
          (biasBuf ? 1 << 16 : 0) |
          (hasZeros ? 1 << 17 : 0);
        const format = rt._linearFormat(flags, {
          horizontal, accumulate: accum, activation: op.gpuLinearAct, groupSize: Number(a.group_size ?? 0),
        });
        const uRec = this._allocKernelUniform();
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: destination.offset, size: align4(horizontal?.byteLength ?? destination.size) };
        const inputSlice = parts ? {
          buffer: this._gpuArenaBuf,
          offset: this._plan.allocations.get(horizontal.input).offset,
          size: horizontal.inputByteLength,
        } : this._kernelArenaSlice(in0);
        const bg = this._makeKernelBindGroup(
          uRec.uBuf,
          inputSlice,
          qwBuf,
          scalesBuf,
          zerosBuf,
          biasBuf,
          outSlice,
        );
        const preRms = op.gpuPreRms;
        const rmsBg = preRms ? this._makeKernelBindGroup(
          uRec.uBuf,
          this._kernelArenaSlice(this._plan.allocations.get(preRms.input)),
          qwBuf, scalesBuf, this._getGpuWeightF32(preRms.weight), biasBuf, outSlice,
        ) : null;
        const step = {
          kind: "kernel",
          pipeline: null,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = horizontal?.totalN ?? outS[outS.length - 1];
            const groupSize = Number(a.group_size ?? K);
            if (horizontal) {
              const [n0, n1] = horizontal.widths;
              this._writeKernelUniform(uRec, [M, N, K, groupSize, n0, flags, n0 + n1, horizontal.maxRows]);
            } else {
              const kPacked = bits === 4 ? (K + 1) >> 1 : 0;
              this._writeKernelUniform(uRec, [M, N, K, groupSize, sym ? 1 : 0, flags, kPacked, 0]);
              if (accum) {
                const residual = this._activeShapes.get(accum.residual);
                if (numelOf(residual) !== M * N || !shapesEqual(residual, outS)) {
                  throw new RangeError("In-place quantized residual requires matching shapes");
                }
                uRec.dv.setFloat32(28, accum.alpha, true);
              }
            }
            const plan = rt._quantPlan(bits, M, N, K, groupSize, xDt, swiGLU);
            const fuse = preRms && rt._fusePreRms(plan, M, N, K);
            if (preRms) {
              preRms.enabled = fuse;
              step.bindGroup = fuse ? rmsBg : bg;
            }
            step.pipeline = rt._linearPipeline(plan, format, fuse ? preRms.eps : null, this._gpuPipelineBatch);
            step.gx = ceilDiv(N, plan.nr);
            step.gy = ceilDiv(M, plan.mr);
            step.gz = 1;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      default:
        throw new Error(`Unsupported KIRI WebGPU graph op: '${op.op}'`);
    }
  }

  // --------------------------------------------------------------------------
  // Dynamic Shape Propagation (Zero Arena Reallocation)
  // --------------------------------------------------------------------------

  _advanceKvSlot(slot, tNew) {
    if (!slot.ring && slot.curLen + tNew > slot.maxLen) {
      throw new Error(`kv_cache_update '${slot.name}' overflow: curLen(${slot.curLen}) + tNew(${tNew}) > maxLen(${slot.maxLen})`);
    }
    if (!slot.curLen || tNew >= slot.maxLen) slot.start = 0;
    slot.writePos = tNew >= slot.maxLen ? 0 : (slot.start + slot.curLen) % slot.maxLen;
    slot.newLen = Math.min(slot.maxLen, slot.curLen + tNew);
    slot.tNew = tNew;
    slot.curLen = slot.newLen;
    if (slot.curLen === slot.maxLen) slot.start = (slot.writePos + Math.min(slot.maxLen, tNew)) % slot.maxLen;
  }

  _recomputeActiveShapes(advanceKv = false) {
    if (!this._shapesDirty && !(advanceKv && this._hasKvCacheOps)) return;
    if (!this._shapesDirty && this._kvReplayReady) {
      for (const slot of this._gpuKvSlots) {
        this._advanceKvSlot(slot, slot.tNew);
        this._activeShapes.get(slot.outputName)[slot.axis] = slot.curLen || slot.tNew;
        // Commit grid and input extents are unchanged. Only p6 moves.
        slot.commit.dv.setUint32(6 * 4, slot.writePos, true);
      }
      for (const advance of this._kvConsumers) advance();
      this._flushGraphUniforms(true);
      return;
    }
    this._kvReplayReady = false;
    this._gpuPrepared = null;
    const allocs = this._plan.allocations;

    // 1. Seed active shapes from inputs
    const bindings = new Map();
    for (const inp of this._graph.inputs) {
      const active = this._activeInputShapes.get(inp.name) || inp.shape;
      inp.symShape?.forEach((sym, i) => {
        if (typeof sym !== "string" || !sym) return;
        if (bindings.has(sym) && bindings.get(sym) !== active[i]) throw new Error(`Conflicting symbol '${sym}'`);
        bindings.set(sym, active[i]);
      });
      this._activeShapes.set(inp.name, active.slice());
    }

    // 2. Propagate forward through ops in topological order
    for (const op of this._graph.ops) {
      const inShapes = op.inputs.map((n) => this._activeShapes.get(n));
      const outName = op.outputs[0];
      if (!outName) continue;
      const outAlloc = allocs.get(outName);
      let activeOut;

      if (op.op === "kv_cache_update") {
        const slot = this._gpuKvSlotByOp.get(op.index);
        const inS = inShapes[0];
        const tNew = inS[slot.axis];
        if (advanceKv) {
          if (slot.inputShape?.some((d, i) => i !== slot.axis && d !== inS[i])) slot.curLen = 0;
          slot.inputShape = inS.slice();
          this._advanceKvSlot(slot, tNew);
        }
        activeOut = inS.slice();
        activeOut[slot.axis] = slot.curLen > 0 ? slot.curLen : tNew;
      } else if (op.op === "reshape" && !op.attrs.shape && !op.attrs.target_shape && outAlloc.symShape) {
        activeOut = evalSymShape(outAlloc.symShape, this._symBindings);
      } else {
        activeOut = inferOpOutputShape(
          op.op,
          inShapes,
          op.weights,
          op.attrs,
          this._safetensors.tensors,
          this._symBindings,
          outAlloc.shape,
        );
      }

      const activeBytes = numelOf(activeOut) * outAlloc.elemBytes;
      const logical = op.gpuCacheOnly || op.gpuJoin?.crop || op.gpuCrop || op.gpuPrefixRows;
      const capacity = logical ? outAlloc.numel * outAlloc.elemBytes : outAlloc.size;
      if (activeBytes > capacity) {
        throw new Error(
          `Dynamic shape [${activeOut}] (${activeBytes}B) for tensor '${outName}' exceeds static arena capacity (${capacity}B)`,
        );
      }
      outAlloc.symShape?.forEach((sym, i) => {
        if (typeof sym === "string" && !bindings.has(sym)) this._symBindings[sym] = activeOut[i];
      });
      this._activeShapes.set(outName, activeOut);
    }

    // 3. Update pre-allocated WebGPU uniforms & dispatch grid sizes in-place (ZERO allocations!)
    if (this.backend === "webgpu") {
      for (const step of this._gpuCompiledOps) {
        if (typeof step.update === "function") {
          step.update();
          this._prepareGrid(step);
        }
      }
      this._flushGraphUniforms();
      this._kvReplayReady = advanceKv && this._kvReplay;
    }

    this._shapesDirty = false;
  }

  // --------------------------------------------------------------------------
  // Public Session API
  // --------------------------------------------------------------------------

  /**
   * Human-readable device name for this session's active backend.
   */
  get deviceName() {
    if (this.backend === "wasm" && this._wasm?.exports) {
      const ex = this._wasm.exports;
      if (typeof ex.kiri_backend_device_name === "function") {
        const bid = typeof ex.kiri_session_backend === "function" && this._wasmSessPtr
          ? (ex.kiri_session_backend(this._wasmSessPtr) | 0)
          : 1;
        const p = ex.kiri_backend_device_name(bid) >>> 0;
        if (p) return readCString(this._wasm.memory.buffer, p) || "WASM32";
      }
      return this._wasm.hasSimd128?.() ? "WASM32+SIMD128" : "WASM32";
    }
    const info = this._webgpu?.adapterInfo?.();
    return info?.description || info?.device || "WebGPU";
  }

  /**
   * Return unified v2 session statistics (memory, fusion, and backend dispatch).
   */
  stats() {
    this._ensureAlive();
    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const rc = ex.kiri_session_stats(this._wasmSessPtr, this._wasmCtrlPtr);
      if (rc !== 0) {
        throw new Error(`kiri_session_stats failed with code ${rc}`);
      }
      const dv = new DataView(this._wasm.memory.buffer, this._wasmCtrlPtr, 80);
      const arenaBytes = dv.getUint32(8, true);
      const naiveBytes = dv.getUint32(12, true);
      const weightBytes = dv.getUint32(16, true);
      const scratchBytes = dv.getUint32(20, true);
      const repackedBytes = dv.getUint32(24, true);
      const numTensors = dv.getUint32(28, true);
      const numSlots = dv.getUint32(32, true);
      const opsBefore = dv.getUint32(36, true);
      const opsAfter = dv.getUint32(40, true);
      const zeroCopyReshapes = dv.getUint32(44, true);
      const fusedResidualRms = dv.getUint32(48, true);
      const fusedSwiglu = dv.getUint32(52, true);
      const fusedHorizLinears = dv.getUint32(56, true);
      const gpuOpsDispatched = dv.getUint32(60, true);
      const cpuFallbackOps = dv.getUint32(64, true);
      const runAllocCount = Number(dv.getBigUint64(72, true));
      return {
        backend: "wasm",
        device_name: this.deviceName,
        arena_bytes: arenaBytes,
        scratch_bytes: scratchBytes,
        naive_bytes: naiveBytes,
        weight_bytes: weightBytes,
        repacked_bytes: repackedBytes,
        num_ops: opsAfter,
        ops_before: opsBefore,
        ops_after: opsAfter,
        num_tensors: numTensors,
        num_slots: numSlots,
        zero_copy_reshapes: zeroCopyReshapes,
        fused_residual_rms: fusedResidualRms,
        fused_swiglu: fusedSwiglu,
        fused_horiz_linears: fusedHorizLinears,
        gpu_ops_dispatched: gpuOpsDispatched,
        cpu_fallback_ops: cpuFallbackOps,
        run_alloc_count: runAllocCount,
        readback_bytes: 0,
        savings_ratio: naiveBytes > 0 ? 1.0 - arenaBytes / naiveBytes : 0.0,
      };
    }

    const fusedResiduals = this._plan.residuals.filter(r => r.enabled);
    const skipped = this._graph.ops.filter(op => op.gpuFusedSoftmax || op.gpuScoreInput?.enabled ||
      (op.op === "rms_norm" && op.gpuPreRms?.enabled)).length;
    const opsAfter = this._plan.numOps - this._plan.views.size + this._plan.accumulations -
      fusedResiduals.length - this._plan.grouped.size - this._plan.pairs - skipped -
      this._gpuKvSlots.reduce((n, slot) => n + (slot.inline ? 2 : slot.valuesWritten ? 1 : 0), 0);
    const cacheBytes = Array.from(this._plan.comparisons.values()).reduce((bytes, slot) => bytes + slot.bytes, 0);
    const scratchBytes = cacheBytes + [this._gpuAttentionBuf, this._gpuScratchOutBuf, this._gpuProjectionTmpBuf,
      this._gpuGreedy?.scratch]
      .reduce((bytes, buf) => bytes + (buf?.size ?? 0), 0);
    return {
      backend: this.backend,
      device_name: this.deviceName,
      arena_bytes: this._plan.arenaBytes,
      scratch_bytes: scratchBytes,
      naive_bytes: this._plan.naiveBytes,
      weight_bytes: this._safetensors.totalBytes,
      repacked_bytes: 0,
      num_ops: opsAfter,
      ops_before: this._plan.numOps,
      ops_after: opsAfter,
      num_tensors: this._plan.numTensors,
      num_slots: this._plan.numSlots,
      zero_copy_reshapes: this._plan.reshapes,
      fused_residual_rms: fusedResiduals.filter(r => !r.layer).length,
      fused_swiglu: this._plan.swiglu,
      fused_horiz_linears: this._plan.grouped.size,
      gpu_ops_dispatched: this._gpuCompiledOps.reduce((n, step) => n + (step.skip?.() ? 0 : 1), 0),
      cpu_fallback_ops: 0,
      run_alloc_count: this._runAllocCount,
      readback_bytes: this._readbackBytes,
      savings_ratio:
        this._plan.naiveBytes > 0
          ? 1.0 - this._plan.arenaBytes / this._plan.naiveBytes
          : 0.0,
    };
  }

  /**
   * Return static arena statistics matching `KiriArenaStats`.
   */
  arenaStats() {
    const st = this.stats();
    return {
      backend: st.backend,
      arena_bytes: st.arena_bytes,
      scratch_bytes: st.scratch_bytes,
      naive_bytes: st.naive_bytes,
      weight_bytes: st.weight_bytes,
      num_ops: st.num_ops,
      num_tensors: st.num_tensors,
      num_slots: st.num_slots,
      run_alloc_count: st.run_alloc_count,
      readback_bytes: st.readback_bytes,
      savings_ratio: st.savings_ratio,
    };
  }

  /**
   * Return the current active shape of a graph tensor (reflecting dynamic `setInput` shapes).
   * @param {string} name
   * @returns {number[]}
   */
  getShape(name) {
    this._ensureAlive();
    if (this.backend === "wasm") {
      if (this._wasmOutputs.has(name)) {
        const meta = this._wasmOutputs.get(name);
        const ex = this._wasm.exports;
        const dtCode = SAFETENSORS_DTYPE_TO_KIRI[meta.dtype];
        const rc = ex.kiri_session_get_output(
          this._wasmSessPtr,
          meta.namePtr,
          dtCode,
          this._wasmCtrlPtr + 160,
          this._wasmCtrlPtr + 168,
          this._wasmCtrlPtr + 164,
        );
        if (rc === 0) {
          const dv = new DataView(this._wasm.memory.buffer);
          const ndim = dv.getInt32(this._wasmCtrlPtr + 164, true);
          const shape = [];
          for (let i = 0; i < ndim; i++) {
            shape.push(Number(dv.getBigInt64(this._wasmCtrlPtr + 168 + i * 8, true)));
          }
          this._wasmShapes.set(name, shape);
          return shape;
        }
      }
      const s = this._wasmShapes.get(name);
      if (!s) throw new Error(`Unknown tensor '${name}'`);
      return s.slice();
    }

    if (this._shapesDirty) this._recomputeActiveShapes();
    const s = this._activeShapes.get(name);
    if (!s) throw new Error(`Unknown tensor '${name}'`);
    return s.slice();
  }

  /**
   * Copy caller input data directly into the pre-allocated static arena input slot.
   * Supports dynamic sequence/spatial shapes via `actualShape` (bounded by `max_dims`)
   * with ZERO arena or GPUBuffer reallocations.
   *
   * @param {string} name
   * @param {Float32Array | Uint16Array | BigInt64Array | Int32Array | ArrayLike<number | bigint>} data
   * @param {number[] | null} [actualShape]
   */
  setInput(name, data, actualShape = null) {
    this._ensureAlive();
    this._ensureIdle();

    if (this.backend === "wasm") {
      const meta = this._wasmInputs.get(name);
      if (!meta) {
        throw new Error(`Unknown input tensor '${name}'`);
      }
      const ex = this._wasm.exports;

      const shape = resolveInputShape(name, data, actualShape, meta.maxShape, meta.symShape, this._wasmShapes.get(name));
      const src = typedInput(data, meta.dtype);
      if (src.byteLength > meta.maxBytes || src.byteLength !== numelOf(shape) * SAFETENSORS_DTYPE_BYTES[meta.dtype]) {
        throw new Error(`Invalid byte count for input '${name}'`);
      }
      const buffer = this._wasm.memory.buffer;
      new Uint8Array(buffer, this._wasmStagePtr, src.byteLength)
        .set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
      const shapePtr = this._wasmCtrlPtr + 232;
      const dv = new DataView(buffer);
      for (let i = 0; i < shape.length; ++i) dv.setBigInt64(shapePtr + i * 8, BigInt(shape[i]), true);
      const rc = ex.kiri_session_set_input(
        this._wasmSessPtr,
        meta.namePtr,
        this._wasmStagePtr,
        SAFETENSORS_DTYPE_TO_KIRI[meta.dtype],
        shapePtr,
        shape.length,
      );
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`setInput('${name}') failed: ${msg}`);
      }
      this._wasmShapes.set(name, shape);
      return;
    }

    // WebGPU path
    const alloc = this._plan.allocations.get(name);
    if (!alloc || !this._graph.inputs.some(input => input.name === name)) {
      throw new Error(`Unknown input tensor '${name}'`);
    }
    const resolvedShape = resolveInputShape(name, data, actualShape, alloc.shape, alloc.symShape, this._activeInputShapes.get(name));
    const deviceState = data instanceof DeviceState;
    if (deviceState && (data.device !== this._webgpu.device || data.dtype !== alloc.dtype)) {
      throw new Error(`Incompatible GPU state for '${name}'`);
    }
    const src = deviceState ? data : typedInput(data, alloc.dtype);
    if (alloc.symShape) {
      for (let i = 0; i < alloc.symShape.length; i++) {
        const sym = alloc.symShape[i];
        if (typeof sym === "string" && /^[A-Za-z_][A-Za-z0-9_]*$/.test(sym)) {
          if (this._symBindings[sym] !== resolvedShape[i]) {
            this._symBindings[sym] = resolvedShape[i];
            this._shapesDirty = true;
          }
        }
      }
    }

    const prevShape = this._activeInputShapes.get(name);
    if (!shapesEqual(prevShape, resolvedShape)) {
      this._activeInputShapes.set(name, resolvedShape);
      this._shapesDirty = true;
    }

    this._releaseReadbacks();
    if (deviceState) {
      this._gpuStateInputs.set(name, {
        src: src.buffer, srcOffset: src.offset, offset: alloc.offset, bytes: align4(src.length * alloc.elemBytes),
      });
      return;
    }
    this._gpuStateInputs.delete(name);
    const size = align4(src.byteLength);
    if (size === src.byteLength) {
      this._webgpu.device.queue.writeBuffer(this._gpuArenaBuf, alloc.offset, src.buffer, src.byteOffset, size);
    } else {
      const padded = new Uint8Array(size);
      padded.set(new Uint8Array(src.buffer, src.byteOffset, src.byteLength));
      this._webgpu.device.queue.writeBuffer(this._gpuArenaBuf, alloc.offset, padded);
    }
  }

  /**
   * Execute the full KIRI Graph IR inside the static arena.
   * - On WASM: synchronous C++20 57-op execution with ZERO heap allocations.
   * - On WebGPU: submits a single encoder. Device state buffers are reserved on first use.
   */
  run({ outputs, lastStepOutputs, _deviceStates } = {}) {
    this._ensureAlive();
    if (this._running) return Promise.reject(new Error("Session is already running"));
    if (this._invalidState) throw new Error("Call resetState() after a failed stateful run");
    const known = this.backend === "wasm" ? this._wasmOutputs : this._gpuOutputReadbacks;
    const requested = outputs == null ? null : new Set(outputs);
    const lastStep = lastStepOutputs == null ? null : new Set(lastStepOutputs);
    for (const name of requested || []) {
      if (!known.has(name)) throw new Error(`Unknown output '${name}'`);
    }
    for (const name of lastStep || []) {
      if (!known.has(name) || (requested && !requested.has(name))) throw new Error(`Invalid last step output '${name}'`);
    }
    this._requestedOutputs = requested;
    this._lastStepOutputs = lastStep;
    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const rc = ex.kiri_session_run(this._wasmSessPtr);
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`kiri_session_run failed: ${msg}`);
      }
      return;
    }

    return this._runChecked(_deviceStates);
  }

  async _runChecked(deviceStates, decoder, prefixBatch = 0) {
    this._running = true;
    this._runAllocCount = 0;
    this._readbackBytes = 0;
    this._releaseReadbacks();
    try {
      const dirty = this._shapesDirty;
      if (dirty) {
        await checkedGPU(this._webgpu.device, () =>
          this._buildPipelines(() => this._recomputeActiveShapes(true)));
      }
      return await checkedGPU(this._webgpu.device, () => {
        if (!dirty && this._hasKvCacheOps) this._recomputeActiveShapes(true);
        if (prefixBatch) {
          const queue = this._webgpu.device.queue;
          queue.submit([this._graphEncoder(0, this._gpuPrefixEnd ?? this._gpuCompiledOps.length).finish()]);
          // Bound queued commands for long prompts on a slow device.
          if (prefixBatch % PREFIX_BATCH === 0) return queue.onSubmittedWorkDone();
          return;
        }
        return this._runWebGPU(deviceStates, decoder);
      });
    } catch (error) {
      this._releaseReadbacks();
      this._gpuPrepared = this._gpuTransfers = null;
      this._invalidateLicm();
      this._invalidState = this._hasKvCacheOps || Boolean(deviceStates?.size);
      this._shapesDirty = true;
      throw error;
    } finally {
      this._running = false;
      if (this._destroyPending) this.destroy();
    }
  }

  _invalidateLicm() {
    for (const slot of this._plan.comparisons.values()) {
      this._webgpu.device.queue.writeBuffer(slot.buffer, 4, INVALID_LICM_DIMS);
    }
  }

  _ensureIdle() {
    if (this._running) throw new Error("Session is already running");
  }

  _checkOutput(name) {
    this._ensureIdle();
    if (this._requestedOutputs && !this._requestedOutputs.has(name)) {
      throw new Error(`Output '${name}' was not requested`);
    }
  }

  /**
   * Reset all persistent KV/streaming cache positions to 0 in O(1) without reallocating memory.
   */
  resetState() {
    this._ensureAlive();
    this._ensureIdle();
    this._invalidState = false;
    this._gpuStateInputs.clear();
    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const rc = this._wasm.sessionResetState(this._wasmSessPtr);
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`resetState() failed: ${msg}`);
      }
      return;
    }
    this._releaseReadbacks();
    this._gpuPrepared = this._gpuTransfers = null;
    this._invalidateLicm();
    for (const slot of this._gpuKvSlots) {
      slot.curLen = 0;
      slot.inputShape = null;
      slot.newLen = 0;
      slot.start = 0;
      slot.writePos = 0;
    }
    this._shapesDirty = true;
  }

  /**
   * Read an output tensor as a `Float32Array` (automatically decoding F16/I32/I64 outputs if needed).
   * @param {string} name
   * @returns {Float32Array}
   */
  getOutput(name) {
    this._ensureAlive();
    this._checkOutput(name);
    if (this.backend === "wasm") {
      const raw = this._readWasmOutput(name);
      if (raw instanceof Float32Array) return raw;
      if (raw instanceof Uint16Array) {
        return Float32Array.from(raw, this._wasmOutputs.get(name).dtype === "BF16" ? bf16BitsToF32 : f16BitsToF32);
      }
      return Float32Array.from(raw, Number);
    }

    const raw = this._gpuOutputRawCache.get(name);
    if (!raw) throw new Error(`Output '${name}' not ready; await session.run() first`);
    if (raw instanceof Float32Array) return raw.slice();
    return Float32Array.from(raw, raw instanceof Uint16Array ? f16BitsToF32 : Number);
  }

  /**
   * Read an `i64` output tensor (e.g., from `argmax`) as a `BigInt64Array`.
   * @param {string} name
   * @returns {BigInt64Array}
   */
  getOutputI64(name) {
    this._ensureAlive();
    this._checkOutput(name);
    if (this.backend === "wasm") {
      const meta = this._wasmOutputs.get(name);
      if (!meta) {
        throw new Error(`Unknown output tensor '${name}'`);
      }
      if (meta.dtype !== "I64") {
        throw new Error(`Output '${name}' has dtype '${meta.dtype}', expected 'I64'`);
      }
      return /** @type {BigInt64Array} */ (this._readWasmOutput(name));
    }
    const rb = this._gpuOutputReadbacks.get(name);
    if (!rb) {
      throw new Error(`Unknown output tensor '${name}'`);
    }
    if (rb.dtype !== "I64") {
      throw new Error(`Output '${name}' has dtype '${rb.dtype}', expected 'I64'`);
    }
    const cached = this._gpuOutputRawCache.get(name);
    if (!cached) {
      throw new Error(`Output '${name}' not ready; await session.run() first`);
    }
    return /** @type {BigInt64Array} */ (cached.slice());
  }

  /**
   * Read raw output tensor (`BigInt64Array` for I64, `Uint16Array` for F16, `Float32Array` for F32).
   * @param {string} name
   * @returns {Float32Array | Uint16Array | BigInt64Array}
   */
  getOutputRaw(name) {
    this._ensureAlive();
    this._checkOutput(name);
    if (this.backend === "wasm") return this._readWasmOutput(name);
    return this._rawOutput(name).slice();
  }

  // Internal consumers may borrow the mapped bytes until the next
  // submission. Public getters always return independent arrays.
  _rawOutput(name) {
    if (this.backend === "wasm") return this._readWasmOutput(name);
    const cached = this._gpuOutputRawCache.get(name);
    if (!cached) {
      throw new Error(`Output '${name}' not ready; await session.run() first`);
    }
    return cached;
  }

  // Reading WASM data already returns its shape in the same ABI call.
  _bundleOutput(name, lastStep) {
    const data = this.getOutputRaw(name);
    const shape = this.backend === "wasm" ? this._wasmShapes.get(name) : this._activeShapes.get(name);
    return { data, shape: lastStep && shape.length && data.length ? [shape.at(-1)] : shape };
  }

  _gpuDecoder(tokenInput, posInput, logitsOutput) {
    const token = this._plan.allocations.get(tokenInput);
    const position = posInput ? this._plan.allocations.get(posInput) : null;
    const output = this._gpuOutputReadbacks.get(logitsOutput);
    if (!token) throw new Error("Unknown token input");
    if (!output) throw new Error("Unknown logits output");
    const tokenShape = Array(token.shape.length).fill(1);
    const posShape = position ? Array(position.shape.length).fill(1) : null;
    const setStep = (tok, pos) => {
      this.setInput(tokenInput, [tok], tokenShape);
      if (position) this.setInput(posInput, [pos], posShape);
    };
    const isInt = alloc => alloc.dtype === "I32" || alloc.dtype === "I64";
    const feedback = this._gpuGreedy && (output.dtype === "F32" || output.dtype === "F16") &&
      isInt(token) && (!position || (isInt(position) && token !== position));
    return { token, position, output, logitsOutput, tokenShape, posShape, setStep, feedback };
  }

  // Consume one token at a time on the GPU. A bundle can enter here
  // after a separate prefill while keeping its position and final shape.
  async _greedyTail(decoder, next, start, maxNewTokens, stopSet, lastOnly) {
    if (this._invalidState) throw new Error("Call resetState() after a failed stateful run");
    const { token, position, output, logitsOutput, setStep } = decoder;
    this._requestedOutputs = new Set([logitsOutput]);
    this._lastStepOutputs = lastOnly ? this._requestedOutputs : null;
    const generated = [];
    const batch = this._hasKvCacheOps && !this._kvReplay ? 1 : GREEDY_BATCH;
    while (generated.length < maxNewTokens) {
      setStep(next, start + generated.length);
      const remaining = maxNewTokens - generated.length;
      let count = Math.min(batch, remaining);
      // A stop can truncate a batch only while the cache is append-only.
      // Avoid speculating into a wrapped ring or across a shape change.
      if (stopSet.size) {
        count = Math.min(count, generated.length ? 8 : 2);
        if (!this._kvReplayReady || this._shapesDirty) count = 1;
        for (const slot of this._gpuKvSlots) {
          if (count <= 1) break;
          count = slot.tNew === 1 ? Math.max(1, Math.min(count, slot.maxLen - slot.curLen)) : 1;
        }
      }
      const ids = await this._runChecked(null, {
        token, position, output, logitsOutput, stopSet, count, final: count === remaining,
      });
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        if (stopSet.has(id)) {
          if (i + 1 < ids.length) {
            // Rewind the unpublished suffix, then materialize exactly
            // the stopping position's logits and input. No live key or
            // value was overwritten since this batch started.
            for (const slot of this._gpuKvSlots) slot.curLen -= ids.length - i;
            this._shapesDirty = true;
            setStep(next, start + generated.length);
            await this.run({ outputs: [logitsOutput], lastStepOutputs: lastOnly ? [logitsOutput] : undefined });
          }
          return generated;
        }
        generated.push(id);
        next = id;
      }
    }
    return generated;
  }

  /**
   * Unified autoregressive token generation (native WASM `kiri_session_generate` or WebGPU loop).
   */
  async generate(promptIds, options = {}) {
    this._ensureAlive();
    this._ensureIdle();
    const prompt = Array.from(promptIds || [], (v) => Number(v));
    if (prompt.length === 0) throw new Error("generate() requires non-empty promptIds");
    const tokenInput = options.tokenInput ?? "input_ids";
    const rawPosInput = options.posInput === undefined ? "pos_offset" : options.posInput;
    const logitsOutput = options.logitsOutput ?? "logits";
    const stopIds = Array.from(options.stopIds || [], (v) => Number(v));
    const maxNewTokens = Math.max(0, Number(options.maxNewTokens ?? 64) | 0);
    const temperature = Number(options.temperature ?? 0.0);
    const topP = Number(options.topP ?? 1.0);
    const topK = Math.max(0, Number(options.topK ?? 0) | 0);
    const seed = BigInt(options.seed ?? 0);
    const doReset = options.reset !== false;

    if (doReset) this.resetState();
    if (maxNewTokens === 0) return [];

    const hasPos = Boolean(
      rawPosInput &&
        (this.backend === "wasm"
          ? this._wasmInputs.has(rawPosInput)
          : this._graph.inputs.some((inp) => inp.name === rawPosInput)),
    );
    const posInput = hasPos ? rawPosInput : null;

    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const tokNamePtr = this._wasmInputs.get(tokenInput || "input_ids")?.namePtr;
      const posNamePtr = posInput ? this._wasmInputs.get(posInput).namePtr : 0;
      const logNamePtr = this._wasmOutputs.get(logitsOutput || "logits")?.namePtr;
      if (!tokNamePtr) throw new Error(`Unknown input tensor '${tokenInput}'`);
      if (!logNamePtr) throw new Error(`Unknown output tensor '${logitsOutput}'`);
      const count = prompt.length + stopIds.length;
      this._reserveWasmStage((count + maxNewTokens) * 8);
      const pPtr = this._wasmStagePtr;
      const sPtr = stopIds.length ? pPtr + prompt.length * 8 : 0;
      const outPtr = pPtr + count * 8;
      const ids = new BigInt64Array(this._wasm.memory.buffer, pPtr, count);
      for (let i = 0; i < prompt.length; i++) ids[i] = BigInt(prompt[i]);
      for (let i = 0; i < stopIds.length; i++) ids[prompt.length + i] = BigInt(stopIds[i]);

      const cfgPtr = this._wasmCtrlPtr + 296;
      const outNumPtr = this._wasmCtrlPtr + 344;
      ex.kiri_generate_config_default(cfgPtr);
      const dv = new DataView(this._wasm.memory.buffer);
      dv.setUint32(cfgPtr + 4, tokNamePtr, true);
      dv.setUint32(cfgPtr + 8, posNamePtr, true);
      dv.setUint32(cfgPtr + 12, logNamePtr, true);
      dv.setUint32(cfgPtr + 16, sPtr, true);
      dv.setInt32(cfgPtr + 20, stopIds.length, true);
      dv.setInt32(cfgPtr + 24, maxNewTokens, true);
      dv.setFloat32(cfgPtr + 28, temperature, true);
      dv.setFloat32(cfgPtr + 32, topP, true);
      dv.setInt32(cfgPtr + 36, topK, true);
      dv.setBigUint64(cfgPtr + 40, seed, true);
      dv.setInt32(outNumPtr, 0, true);

      const rc = ex.kiri_session_generate(this._wasmSessPtr, pPtr, prompt.length, cfgPtr, outPtr, outNumPtr);
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`kiri_session_generate failed: ${msg}`);
      }
      const dv2 = new DataView(this._wasm.memory.buffer);
      const produced = dv2.getInt32(outNumPtr, true);
      const outArr = new BigInt64Array(this._wasm.memory.buffer, outPtr, produced);
      this._requestedOutputs = this._lastStepOutputs = null;
      return Array.from(outArr, Number);
    }

    // WebGPU path: single-step autoregressive loop using lastStepOutputs readback
    const stopSet = new Set(stopIds);
    const scratch = {};
    const pickToken = (logits) => {
      if (temperature <= 0) {
        let bestIdx = 0, bestVal = -Infinity;
        for (let i = 0; i < logits.length; i++) {
          if (logits[i] > bestVal) { bestVal = logits[i]; bestIdx = i; }
        }
        return bestIdx;
      }
      if (scratch.scores?.length !== logits.length) scratch.scores = new Float32Array(logits.length);
      const scores = scratch.scores;
      let maxS = -Infinity;
      let hasNaN = false;
      for (let i = 0; i < logits.length; i++) {
        const v = logits[i] / temperature;
        scores[i] = v;
        if (v > maxS) maxS = v;
        if (Number.isNaN(v)) hasNaN = true;
      }
      return sampleScores(scores, maxS, topP, topK, scratch, -Infinity, hasNaN);
    };

    const decoder = this._gpuDecoder(tokenInput, posInput, logitsOutput);
    const { output, position, tokenShape, posShape, setStep } = decoder;
    const runStep = async (tok, pos) => {
      setStep(tok, pos);
      await this.run({ outputs: [logitsOutput], lastStepOutputs: [logitsOutput] });
      return output.dtype === "F32" ? this._rawOutput(logitsOutput) : this.getOutput(logitsOutput);
    };
    // Keep the last token separate so greedy feedback and final-logit
    // shape are unchanged. Never evict keys needed by an earlier query.
    let chunk = 1;
    if (prompt.length >= 4 && this._kvReplay && this._gpuKvSlots.every(slot =>
        slot.curLen === this._gpuKvSlots[0].curLen && slot.curLen + prompt.length <= slot.maxLen)) {
      if (this._prefill?.tokenInput !== tokenInput || this._prefill.posInput !== posInput) {
        this._prefill = { tokenInput, posInput, limit: promptCapacity(this._graph, tokenInput, posInput) };
      }
      chunk = this._prefill.limit;
    }
    if (this._invalidState) throw new Error("Call resetState() after a failed stateful run");
    this._requestedOutputs = this._lastStepOutputs = new Set();
    for (let i = 0, batch = 1; i < prompt.length - 1; i += chunk, ++batch) {
      const count = Math.min(chunk, prompt.length - 1 - i);
      if (count === 1) setStep(prompt[i], i);
      else {
        const shape = tokenShape.slice();
        shape[shape.length - 1] = count;
        this.setInput(tokenInput, prompt.slice(i, i + count), shape);
        if (position) this.setInput(posInput, [i], posShape);
      }
      // No logits are consumed until the last token. Queue order protects
      // KV writes, and the next readback synchronizes outstanding work.
      await this._runChecked(null, null, batch);
    }
    const last = prompt.length - 1;
    if (temperature <= 0 && decoder.feedback) {
      return this._greedyTail(decoder, prompt[last], last, maxNewTokens, stopSet, true);
    }
    const generated = [];
    if (this._gpuGreedy?.sampleBytes && temperature > 0 && Number.isFinite(temperature) &&
        (output.dtype === "F32" || output.dtype === "F16")) {
      this._requestedOutputs = this._lastStepOutputs = new Set([logitsOutput]);
      const sampler = { output, logitsOutput, stopSet, pickToken, temperature, topP, topK, scratch, final: false };
      let next = prompt[last];
      for (let i = 0; i < maxNewTokens; ++i) {
        setStep(next, last + i);
        sampler.final = i + 1 === maxNewTokens;
        next = await this._runChecked(null, sampler);
        if (stopSet.has(next)) break;
        generated.push(next);
      }
      return generated;
    }

    let lastLogits = await runStep(prompt[last], last);
    for (let step = 0; step < maxNewTokens; step++) {
      const next = pickToken(lastLogits);
      if (stopSet.has(next)) break;
      generated.push(next);
      if (step + 1 < maxNewTokens) {
        lastLogits = await runStep(next, prompt.length + step);
      }
    }
    return generated;
  }

  _readWasmOutput(name) {
    const meta = this._wasmOutputs.get(name);
    if (!meta) {
      throw new Error(`Unknown output tensor '${name}'`);
    }
    const ex = this._wasm.exports;
    const rc = ex.kiri_session_get_output(
      this._wasmSessPtr,
      meta.namePtr,
      SAFETENSORS_DTYPE_TO_KIRI[meta.dtype],
      this._wasmCtrlPtr + 160,
      this._wasmCtrlPtr + 168,
      this._wasmCtrlPtr + 164,
    );
    if (rc !== 0) {
      const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
      const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
      throw new Error(`getOutput('${name}') failed: ${msg}`);
    }
    const dv = new DataView(this._wasm.memory.buffer);
    const outPtr = dv.getUint32(this._wasmCtrlPtr + 160, true);
    const ndim = dv.getInt32(this._wasmCtrlPtr + 164, true);
    const shape = [];
    for (let i = 0; i < ndim; i++) {
      shape.push(Number(dv.getBigInt64(this._wasmCtrlPtr + 168 + i * 8, true)));
    }
    this._wasmShapes.set(name, shape);
    const numel = numelOf(shape);
    const count = numel && this._lastStepOutputs?.has(name) ? shape.at(-1) ?? 1 : numel;
    return new RAW_ARRAYS[meta.dtype](this._wasm.memory.buffer, outPtr, numel).slice(numel - count);
  }

  /**
   * Release all WASM linear memory or WebGPU buffers owned by this session.
   */
  destroy() {
    if (this._destroyed) return;
    if (this._running) {
      this._destroyPending = true;
      return;
    }
    this._destroyed = true;

    if (this.backend === "wasm" && this._wasm) {
      const ex = this._wasm.exports;
      if (this._wasmSessPtr && typeof ex.kiri_session_free === "function") {
        ex.kiri_session_free(this._wasmSessPtr);
        this._wasmSessPtr = 0;
      }
      if (typeof ex.kiri_wasm_free === "function") {
        if (this._wasmStagePtr) {
          ex.kiri_wasm_free(this._wasmStagePtr);
          this._wasmStagePtr = 0;
          this._wasmStageCap = 0;
        }
        if (this._wasmNamesPtr) {
          ex.kiri_wasm_free(this._wasmNamesPtr);
          this._wasmNamesPtr = 0;
        }
        if (this._wasmCtrlPtr) {
          ex.kiri_wasm_free(this._wasmCtrlPtr);
          this._wasmCtrlPtr = 0;
        }
      }
      this._wasmInputs.clear();
      this._wasmOutputs.clear();
      this._wasmShapes.clear();
    }

    if (this.backend === "webgpu") {
      this._releaseReadbacks();
      for (const buf of this._gpuOwnedBufs) {
        try {
          buf.destroy();
        } catch {
          // ignore
        }
      }
      this._gpuOwnedBufs.length = 0;
      this._gpuWeightBufs = this._gpuWeightF32Bufs = null;
      this._gpuOutputReadbacks.clear();
      this._gpuReadbackPages.length = 0;
      this._gpuOutputStages = null;
      this._gpuStateInputs.clear();
      this._gpuGreedy = this._gpuGraphProgram = this._gpuPrepared = this._gpuTransfers = null;
      this._gpuCompiledOps.length = 0;
      this._graphUniformPages.length = this._kvUniformPages.length = 0;
      this._kvConsumers.length = 0;
      this._gpuKvSlots.length = 0;
      this._gpuKvSlotByOp.clear();
      this._gpuKvByOutput.clear();
    }
    this._releaseResources();
    this._safetensors = this._wasm = this._webgpu = null;
  }

  _ensureAlive() {
    if (this._destroyed || this._destroyPending) {
      throw new Error("KiriWebSession has been destroyed");
    }
  }

  // --------------------------------------------------------------------------
  // WebGPU Execution Loop (SINGLE GPUCommandEncoder for entire DAG, 0 allocs)
  // --------------------------------------------------------------------------

  // Each dispatch is a separate usage scope within the same compute pass.
  _encodeWebGPU(encoder, tiles = 0, end = this._gpuCompiledOps.length, start = 0) {
    const pass = encoder.beginComputePass();
    let pipeline = null;
    for (let i = start; i < end; ++i) {
      const step = this._gpuCompiledOps[i];
      if (step.skip?.()) continue;
      if (pipeline !== step.pipeline) {
        pipeline = step.pipeline;
        pass.setPipeline(pipeline);
      }
      pass.setBindGroup(0, step.bindGroup);
      pass.dispatchWorkgroups(step.grid[0], step.grid[1], step.grid[2]);
    }
    if (tiles) {
      pass.setPipeline(this._gpuGreedy.tiles);
      pass.setBindGroup(0, this._gpuGreedy.bindGroup);
      pass.dispatchWorkgroups(tiles);
      pass.setPipeline(this._gpuGreedy.feedback);
      pass.dispatchWorkgroups(1);
    }
    pass.end();
  }

  async _runSample(sampler) {
    const device = this._webgpu.device;
    const { uniform, bindGroup, scratch, readback } = this._gpuGreedy;
    const { output, logitsOutput, final, topK } = sampler;
    const shape = this._activeShapes.get(logitsOutput);
    const width = shape.at(-1) ?? 1;
    const total = numelOf(shape);
    let encoder = this._graphEncoder();
    let next;
    if (total && width >= SAMPLE_MIN_VOCAB) {
      const shortList = topK && topK <= SAMPLE_LANES / 2;
      const lanes = shortList ? Math.max(8, 2 ** Math.ceil(Math.log2(2 * topK))) : MASS_LANES;
      const capacity = lanes * SAMPLE_PER_LANE;
      const candidates = (capacity + 1) * 8;
      const bytes = candidates + (shortList ? 0 : MASS_BUCKETS * 12);
      this._writeGraphUniform(uniform, [
        width, output.offset >>> 2, total - width, lanes, output.dtype === "F16" ? 1 : 0, capacity, bytes / 4,
        shortList ? 0 : candidates / 4,
      ], Math.min(1e30, 128 / sampler.temperature));
      device.queue.writeBuffer(uniform.uBuf.buffer, uniform.uBuf.offset, uniform.dv.buffer, uniform.dv.byteOffset, uniform.dv.byteLength);
      const groups = Math.min(256, ceilDiv(width, 1024));
      encoder.clearBuffer(scratch, 0, 4);
      encoder.clearBuffer(scratch, candidates, bytes - candidates + SAMPLE_LANES * 4);
      const pass = encoder.beginComputePass();
      pass.setPipeline(this._graphPipeline("sample_maxima"));
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(this._graphPipeline("sample_candidates"));
      pass.dispatchWorkgroups(groups);
      pass.end();
      encoder.copyBufferToBuffer(scratch, 0, readback, 0, bytes);
      device.queue.submit([encoder.finish()]);
      encoder = null;
      this._readbackBytes += bytes;
      if (!final) this._prepareNextGraph(0);
      await readback.mapAsync(GPUMapMode.READ, 0, bytes);
      try {
        next = sampleCandidates(readback.getMappedRange(0, bytes), capacity, sampler, width);
      } finally {
        readback.unmap();
      }
    }
    if (next === undefined || final || sampler.stopSet.has(next)) {
      await checkedGPU(device, () => this._readWebGPU(encoder ?? device.createCommandEncoder()));
      if (next === undefined) {
        const raw = this._rawOutput(logitsOutput);
        next = sampler.pickToken(output.dtype === "F16" ? Float32Array.from(raw, f16BitsToF32) : raw);
      }
      if (final || sampler.stopSet.has(next)) this._gpuPrepared = null;
    }
    return next;
  }

  async _runGreedyBatch({ token, position, output, logitsOutput, stopSet, count, final }) {
    const device = this._webgpu.device;
    const { uniform, scratch, readback, vocab } = this._gpuGreedy;
    const shape = this._activeShapes.get(logitsOutput);
    const width = shape.at(-1) ?? 1;
    const total = numelOf(shape);
    if (!total || width > vocab) {
      // Dynamic logits may have a larger last dimension than planned.
      await this._readWebGPU(this._graphEncoder());
      const logits = this._rawOutput(logitsOutput);
      let id = 0, best = -Infinity;
      const first = Math.max(0, logits.length - width);
      for (let i = first; i < logits.length; i++) {
        const x = output.dtype === "F16" ? f16BitsToF32(logits[i]) : logits[i];
        if (x > best) { id = i - first; best = x; }
      }
      return [id];
    }
    const tiles = ceilDiv(width, GREEDY_TILE);
    this._writeGraphUniform(uniform, [
      width, output.offset >>> 2, total - width, tiles, output.dtype === "F16" ? 1 : 0,
      token.offset >>> 2, position ? position.offset >>> 2 : 0, position ? 1 : 0, count, GREEDY_BATCH + 1,
      token.dtype === "I64" ? 1 : 0,
    ]);
    device.queue.writeBuffer(uniform.uBuf.buffer, uniform.uBuf.offset, uniform.dv.buffer, uniform.dv.byteOffset, uniform.dv.byteLength);
    let encoder = this._graphEncoder(tiles);
    for (let i = 1; i < count; i++) {
      // Queue the previous token before writing the next set of KV cursors.
      // This also overlaps CPU encoding with GPU execution.
      device.queue.submit([encoder.finish()]);
      encoder = device.createCommandEncoder();
      if (this._hasKvCacheOps) this._recomputeActiveShapes(true);
      this._encodeWebGPU(encoder, tiles);
    }
    const bytes = count * 4;
    encoder.copyBufferToBuffer(scratch, 4, readback, 0, bytes);
    device.queue.submit([encoder.finish()]);
    this._readbackBytes += bytes;
    if (count === 1 && !final) this._prepareNextGraph(tiles);
    await readback.mapAsync(GPUMapMode.READ, 0, bytes);
    let ids;
    try {
      ids = new Uint32Array(readback.getMappedRange(0, bytes)).slice();
    } finally {
      readback.unmap();
    }
    // Preserve synchronous getOutput(logits) on completion without
    // transferring the full vocabulary after every intermediate token.
    if (final || stopSet.has(ids[ids.length - 1])) {
      this._gpuPrepared = null;
      await checkedGPU(device, () => this._readWebGPU(device.createCommandEncoder()));
    }
    return ids;
  }

  // Record the next pass on the CPU while the GPU finishes this one.
  // No commands are submitted and no positions advance until the next
  // run. Dynamic shape or attention grid changes discard the recording.
  _prepareNextGraph(tiles) {
    if (this._destroyPending) return;
    if (this._hasKvCacheOps) {
      if (!this._kvReplayReady || this._gpuKvSlots.some(s => s.tNew !== 1)) return;
    } else if (this._gpuCompiledOps.length < 8) return;
    const transfers = this._gpuTransfers;
    this._gpuPrepared = { tiles, transfers, encoder: this._recordGraph(tiles, transfers) };
  }

  _graphEncoder(tiles = 0, end) {
    const prepared = end === undefined ? this._gpuPrepared : null;
    this._gpuPrepared = null;
    // State pairs often occupy consecutive ranges on both sides.
    // Merge exact neighbours without copying alignment gaps.
    const transfers = this._gpuStateInputs.size ? [] : null;
    if (transfers) {
      for (const next of this._gpuStateInputs.values()) {
        const prev = transfers.at(-1);
        if (prev && prev.src === next.src && prev.offset + prev.bytes === next.offset &&
            (!prev.src || prev.srcOffset + prev.bytes === next.srcOffset)) prev.bytes += next.bytes;
        else transfers.push(next);
      }
      this._gpuStateInputs.clear();
    }
    this._gpuTransfers = transfers;
    if (prepared?.tiles === tiles && prepared.transfers?.length === transfers?.length &&
        (!transfers || transfers.every(({ src, srcOffset, offset, bytes }, i) => {
          const t = prepared.transfers[i];
          return t.src === src && t.srcOffset === srcOffset && t.offset === offset && t.bytes === bytes;
        }))) return prepared.encoder;
    return this._recordGraph(tiles, transfers, end);
  }

  _recordGraph(tiles, transfers, end) {
    const encoder = this._webgpu.device.createCommandEncoder({ label: "kiri_graph_run" });
    if (transfers) {
      for (const { src, srcOffset, offset, bytes } of transfers) {
        if (src) encoder.copyBufferToBuffer(src, srcOffset, this._gpuArenaBuf, offset, bytes);
        else encoder.clearBuffer(this._gpuArenaBuf, offset, bytes);
      }
    }
    if (tiles) encoder.clearBuffer(this._gpuGreedy.scratch, 0, 4);
    if (this._gpuOutputStages && end === undefined) {
      let start = 0;
      for (const stage of this._gpuOutputStages) {
        if (stage.end > start) this._encodeWebGPU(encoder, 0, stage.end, start);
        for (const rb of stage.outputs) {
          if (rb.dest) encoder.copyBufferToBuffer(this._gpuArenaBuf, rb.src, rb.dest, rb.dst, rb.bytes);
        }
        start = stage.end;
      }
    } else {
      this._encodeWebGPU(encoder, tiles, end);
    }
    return encoder;
  }

  _runWebGPU(deviceStates, decoder) {
    if (decoder?.pickToken) return this._runSample(decoder);
    if (decoder) return this._runGreedyBatch(decoder);
    return this._readWebGPU(this._gpuOutputStages ? null : this._graphEncoder(), deviceStates, true);
  }

  _zeroDeviceState(name) {
    const input = this._plan.allocations.get(name);
    return new DeviceState(this._webgpu.device, null, input.dtype, input.shape);
  }

  _reserveDeviceStates(deviceStates) {
    // A separate transfer buffer keeps previous values valid across arena
    // writes, including when earlier outputs reuse the same storage.
    const device = this._webgpu.device;
    const pending = [];
    let bytes = 0;
    const reserve = () => {
      if (!pending.length) return;
      const state = device.createBuffer({
        label: "kiri_recurrent_states", size: bytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
      });
      this._gpuOwnedBufs.push(state);
      this._runAllocCount++;
      for (const rb of pending) rb.state = state;
      pending.length = 0;
      bytes = 0;
    };
    for (const name of deviceStates.keys()) {
      const rb = this._gpuOutputReadbacks.get(name);
      if (!rb || rb.state) continue;
      if (bytes + rb.maxBytes > device.limits.maxBufferSize) reserve();
      rb.stateOffset = bytes;
      bytes += rb.maxBytes;
      pending.push(rb);
    }
    reserve();
  }

  _releaseReadbacks() {
    this._gpuOutputRawCache.clear();
    if (!this._hasMappedOutputs) return;
    this._hasMappedOutputs = false;
    for (const page of this._gpuReadbackPages) {
      if (!page.mapped) continue;
      page.buf.unmap();
      page.mapped = false;
    }
  }

  async _mapReadback(page) {
    await page.buf.mapAsync(GPUMapMode.READ, 0, page.used);
    page.mapped = this._hasMappedOutputs = true;
    const mapped = page.buf.getMappedRange(0, page.used);
    for (const {name, dtype, offset, count} of page.outputs) {
      this._gpuOutputRawCache.set(name, new RAW_ARRAYS[dtype](mapped, offset, count));
    }
  }

  _queueReadback(encoder, rb, src, dest, dst, bytes) {
    if (encoder) {
      encoder.copyBufferToBuffer(this._gpuArenaBuf, src, dest, dst, bytes);
    } else if (rb.dest !== dest || rb.src !== src || rb.dst !== dst || rb.bytes !== bytes) {
      // A previously recorded pass may target a different subset, active
      // shape or destination. Do not submit stale transfers.
      this._gpuPrepared = null;
      rb.src = src;
      rb.dest = dest;
      rb.dst = dst;
      rb.bytes = bytes;
    }
  }

  async _readWebGPU(encoder, deviceStates, recordNext = false) {
    const device = this._webgpu.device;
    for (const page of this._gpuReadbackPages) {
      page.used = 0;
      page.outputs.length = 0;
    }
    // Read back only requested tensors. For FP16 odd offsets include one
    // leading half to satisfy the 4-byte copy alignment, then trim it.
    for (const [name, rb] of this._gpuOutputReadbacks) {
      if (this._requestedOutputs && !this._requestedOutputs.has(name)) {
        if (!encoder && rb.dest) this._queueReadback(null, rb);
        continue;
      }
      const shape = this._activeShapes.get(name);
      const activeNumel = numelOf(shape);
      if (activeNumel === 0) {
        if (!encoder && rb.dest) this._queueReadback(null, rb);
        if (deviceStates?.has(name)) deviceStates.set(name, null);
        this._gpuOutputRawCache.set(name, new RAW_ARRAYS[rb.dtype](0));
        continue;
      }
      if (deviceStates?.has(name)) {
        if (!rb.state) this._reserveDeviceStates(deviceStates);
        this._queueReadback(encoder, rb, rb.offset, rb.state, rb.stateOffset, align4(activeNumel * rb.elemBytes));
        deviceStates.set(name, new DeviceState(device, rb.state, rb.dtype, shape, rb.stateOffset));
        continue;
      }
      const count = this._lastStepOutputs?.has(name) ? shape.at(-1) ?? 1 : activeNumel;
      const start = (activeNumel - count) * rb.elemBytes;
      const skip = start % 4;
      const bytes = align4(skip + count * rb.elemBytes);
      const page = rb.page;
      const offset = alignUp(page.used, 8);
      this._queueReadback(encoder, rb, rb.offset + start - skip, page.buf, offset, bytes);
      this._readbackBytes += bytes;
      page.used = offset + bytes;
      page.outputs.push({name, dtype: rb.dtype, offset: offset + skip, count});
    }
    device.queue.submit([(encoder ?? this._graphEncoder()).finish()]);
    if (recordNext && (this._readbackBytes || deviceStates?.size)) this._prepareNextGraph(0);
    const pages = this._gpuReadbackPages;
    if (pages.length === 1 && pages[0].used) return this._mapReadback(pages[0]);
    const active = pages.filter(page => page.used);
    if (!active.length) return device.queue.onSubmittedWorkDone();
    // Drain every mapping on failure before releasing the run lock.
    const reads = await Promise.allSettled(active.map(page => this._mapReadback(page)));
    for (const result of reads) if (result.status === "rejected") throw result.reason;
  }
}

export { KIRI_DT, KIRI_U_MODE };
