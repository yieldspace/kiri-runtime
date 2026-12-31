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
  const dataLimit = byteOffset + byteLength;
  const tensors = new Map();
  let metadata = {};

  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") {
      metadata = info || {};
      continue;
    }
    if (!info || !Array.isArray(info.data_offsets) || info.data_offsets.length !== 2) {
      throw new Error(`Invalid safetensors entry for '${name}'`);
    }
    const [start, end] = info.data_offsets;
    const absStart = dataBase + start;
    const absEnd = dataBase + end;
    if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end < start || absEnd > dataLimit) {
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
 * Compute concrete output shape for an op given concrete input shapes.
 */
function inferOpOutputShape(op, inputShapes, weights, attrs, weightTensors, symBindings = null, existingOutShape = null) {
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
    const rank = in0.length;
    let perm = attrs.perm || attrs.dims;
    if (!Array.isArray(perm)) {
      perm = Array.from({ length: rank }, (_, i) => i);
      const d0 = ((attrs.dim0 ?? rank - 2) + rank) % rank;
      const d1 = ((attrs.dim1 ?? rank - 1) + rank) % rank;
      const tmp = perm[d0];
      perm[d0] = perm[d1];
      perm[d1] = tmp;
    }
    return perm.map((p) => in0[Number(p)]);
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
    if (!op.inputs.length || op.inputs.some(name => !available.has(name)) ||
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
      firstUse: inputSet.has(name) ? -1 : numOps,
      lastUse: inputSet.has(name) || outputSet.has(name) ? numOps : -1,
    });
  }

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
    naiveBytes += t.alignedBytes;

    let bestIdx = -1;
    let bestSpan = Infinity;
    for (let i = 0; i < freeBlocks.length; i++) {
      const span = freeBlocks[i].end - freeBlocks[i].start;
      if (span >= t.alignedBytes && span < bestSpan) {
        bestSpan = span;
        bestIdx = i;
      }
    }

    let offset;
    if (bestIdx >= 0) {
      const blk = freeBlocks[bestIdx];
      offset = blk.start;
      blk.start += t.alignedBytes;
      if (blk.start >= blk.end) {
        freeBlocks.splice(bestIdx, 1);
      }
    } else {
      offset = arenaBytes;
      arenaBytes += t.alignedBytes;
    }

    let slotId = slotOffsets.get(offset);
    if (slotId === undefined) {
      slotId = nextSlotId++;
      slotOffsets.set(offset, slotId);
    }

    allocations.set(t.name, {
      name: t.name,
      offset,
      size: t.bytes,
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
    if (t.lastUse < numOps) {
      if (!retiring.has(t.lastUse)) retiring.set(t.lastUse, []);
      retiring.get(t.lastUse).push({ offset, end: offset + t.alignedBytes });
    }
  }

  for (const inp of inputs) {
    allocateTensor(tensors.get(inp.name));
  }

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
    pad0: u32,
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
    return max(0.0, x);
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
    wg_reduce[tid] = sum;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let mean = wg_reduce[0] / f32(D);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        let d = arena_load(U.p2, row_base + j, in_f16) - mean;
        vsum = vsum + d * d;
    }
    wg_reduce[tid] = vsum;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(wg_reduce[0] / f32(D) + U.f0);
    let has_w = U.p4 != 0u;
    let has_b = U.p5 != 0u;

    for (var j: u32 = tid; j < D; j = j + 64u) {
        var v = (arena_load(U.p2, row_base + j, in_f16) - mean) * inv_std;
        if (has_w) { v = v * ld_w0_f32(j); }
        if (has_b) { v = v + ld_w1_f32(j); }
        arena_store_f32(U.p3, row_base + j, v);
    }
}

// 2. rms_norm: p0=M, p1=D, p2=in_wOff, p3=out_wOff, p4=has_weight, p6=in_f16, p7=gridX, f0=eps
@compute @workgroup_size(64)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.y * U.p7 + wg.x;
    let M = U.p0;
    let D = U.p1;
    if (row >= M) { return; }
    let tid = lid.x;
    let row_base = row * D;
    let in_f16 = U.p6;

    var vsum: f32 = 0.0;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        let x = arena_load(U.p2, row_base + j, in_f16);
        vsum = vsum + x * x;
    }
    wg_reduce[tid] = vsum;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    let inv_rms = inverseSqrt(wg_reduce[0] / f32(D) + U.f0);
    let has_w = U.p4 != 0u;
    for (var j: u32 = tid; j < D; j = j + 64u) {
        var v = arena_load(U.p2, row_base + j, in_f16) * inv_rms;
        if (has_w) { v = v * ld_w0_f32(j); }
        arena_store_f32(U.p3, row_base + j, v);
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
    if (m == 0u) {
        y = x / (1.0 + exp(-x));
    } else if (m == 1u) {
        y = 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476));
    } else if (m == 2u) {
        let c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        y = 0.5 * x * (1.0 + tanh(c));
    } else if (m == 3u) {
        y = max(0.0, x);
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
    wg_reduce[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var total = wg_reduce[0];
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

// 7. dense_linear_ext: reads x from w1 (F32), weight from w0 [N, K], optional bias from w2 [N],
//    writes (or accumulates if p6!=0) to arena[out_wOff] or scratch_out[out_wOff]
@compute @workgroup_size(64)
fn dense_linear_ext(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.z * 32768u + wg.x;
    let m = wg.y;
    if (n >= U.p1 || m >= U.p0) { return; }
    let K = U.p2;
    let tid = lid.x;
    let x_base = U.p3 + m * K;
    let w_base = n * K;

    var acc: f32 = 0.0;
    for (var j: u32 = tid; j < K; j = j + 64u) {
        acc = fma(ld_w1_f32(x_base + j), ld_w0_f32(w_base + j), acc);
    }
    wg_reduce[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var total = wg_reduce[0];
        if (U.p5 != 0u) { total = total + ld_w2_f32(n); }
        let out_idx = m * U.p1 + n;
        if (U.p6 != 0u) {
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
//    p0=M, p1=N, p2=K, p3=B0, p4=B1, p5=a_wOff, p6=b_wOff, p7=out_wOff
//    p8=a_b0_s, p9=a_b1_s, p10=b_b0_s, p11=b_b1_s, p12=flags, f0=scale
@compute @workgroup_size(8, 8, 1)
fn matmul_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = gid.x;
    let m = gid.y;
    let batch = gid.z;
    let M = U.p0;
    let N = U.p1;
    let K = U.p2;
    let B0 = U.p3;
    let B1 = U.p4;
    if (n >= N || m >= M || batch >= B0 * B1) { return; }

    let b0 = batch / B1;
    let b1 = batch % B1;
    let a_base = b0 * U.p8 + b1 * U.p9;
    let b_base = b0 * U.p10 + b1 * U.p11;
    let trans_a = (U.p12 & 1u) != 0u;
    let trans_b = (U.p12 & 2u) != 0u;
    let a_f16 = (U.p12 >> 2u) & 1u;
    let b_f16 = (U.p12 >> 3u) & 1u;

    var acc: f32 = 0.0;
    for (var k: u32 = 0u; k < K; k = k + 1u) {
        let a_idx = a_base + select(m * K + k, k * M + m, trans_a);
        let b_idx = b_base + select(k * N + n, n * K + k, trans_b);
        acc = fma(arena_load(U.p5, a_idx, a_f16), arena_load(U.p6, b_idx, b_f16), acc);
    }
    let out_idx = batch * (M * N) + m * N + n;
    arena_store_f32(U.p7, out_idx, acc * U.f0);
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

    let q_base = select(
        ((b * Hq + hq) * Tq + tq) * Dh,
        ((b * Tq + tq) * Hq + hq) * Dh,
        is_bthd
    );
    let out_base = select(
        ((b * Hq + hq) * Tq + tq) * Dv,
        ((b * Tq + tq) * Hq + hq) * Dv,
        is_bthd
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
            wg_reduce[tid] = dot_p;
            workgroupBarrier();
            for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
                if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
                workgroupBarrier();
            }

            var score = wg_reduce[0] * U.f0;
            var excluded = false;
            if (has_mask) {
                let mi = select(mask_row, mask_row * Tkv + tk, mask_key);
                if (mask_bool) {
                    if (mask_i64) {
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
    let out_idx = (n * Cout + co) * Lout + lo;
    arena_store_f32(U.p11, out_idx, acc);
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
    arena_store_f32(U.p12, out_idx, acc);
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
    let has_tables = (U.p8 & 4u) != 0u;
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

    var c_val: f32 = 1.0;
    var s_val: f32 = 0.0;
    if (has_tables) {
        let tidx = pos * half + pair;
        c_val = ld_w0_f32(tidx);
        s_val = ld_w1_f32(tidx);
    } else {
        let inv_freq = exp(-2.0 * f32(pair) / f32(rot_dim) * log(U.f0));
        let angle = f32(pos) * inv_freq;
        c_val = cos(angle);
        s_val = sin(angle);
    }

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
    arena_store_f32(U.p2, idx, av / (1.0 + exp(-bv)));
}

// 15. softmax_op: Numerically stable softmax / log_softmax along arbitrary axis
//     p0=total_slices, p1=D, p2=inner, p3=in_wOff, p4=out_wOff, p5=is_log, p6=in_f16, p7=gridX
@compute @workgroup_size(64)
fn softmax_op(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let s = wg.y * U.p7 + wg.x;
    if (s >= U.p0) { return; }
    let D = U.p1;
    let inner = U.p2;
    let tid = lid.x;
    let o = s / inner;
    let in_i = s % inner;
    let base = o * D * inner + in_i;
    let in_f16 = U.p6;

    var mx: f32 = -3.402823466e+38;
    for (var d: u32 = tid; d < D; d = d + 64u) {
        mx = max(mx, arena_load(U.p3, base + d * inner, in_f16));
    }
    wg_reduce[tid] = mx;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { wg_reduce[tid] = max(wg_reduce[tid], wg_reduce[tid + st]); }
        workgroupBarrier();
    }
    let max_val = wg_reduce[0];
    workgroupBarrier();

    var sum: f32 = 0.0;
    for (var d: u32 = tid; d < D; d = d + 64u) {
        sum = sum + exp(arena_load(U.p3, base + d * inner, in_f16) - max_val);
    }
    wg_reduce[tid] = sum;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + st]; }
        workgroupBarrier();
    }
    let total_sum = wg_reduce[0];
    let is_log = U.p5 != 0u;
    let inv_s = 1.0 / total_sum;
    let lse = max_val + log(total_sum);

    for (var d: u32 = tid; d < D; d = d + 64u) {
        let idx = base + d * inner;
        let x = arena_load(U.p3, idx, in_f16);
        let y = select(exp(x - max_val) * inv_s, x - lse, is_log);
        arena_store_f32(U.p4, idx, y);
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
    wg_reduce[tid] = sum;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + st]; }
        workgroupBarrier();
    }
    let mean = wg_reduce[0] / f32(group_n);
    workgroupBarrier();

    var vsum: f32 = 0.0;
    for (var i: u32 = tid; i < group_n; i = i + 64u) {
        let d = arena_load(U.p4, g_base + i, in_f16) - mean;
        vsum = vsum + d * d;
    }
    wg_reduce[tid] = vsum;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + st]; }
        workgroupBarrier();
    }
    let inv_std = inverseSqrt(wg_reduce[0] / f32(group_n) + U.f0);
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
    wg_reduce[tid] = sum;
    workgroupBarrier();
    for (var st: u32 = 32u; st > 0u; st = st >> 1u) {
        if (tid < st) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + st]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var res = wg_reduce[0];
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

// 30. ffn_act_mul_op: In-place h0 = act(h0) * (has_mul ? w0[i] : 1.0) on arena (bound to tmp0)
//     p0=N, p1=act_kind (0=silu,1=gelu,2=gelu_tanh,3=relu), p2=has_mul
@compute @workgroup_size(64)
fn ffn_act_mul_op(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) grid: vec3<u32>) {
    let i = gid.y * grid.x * 64u + gid.x;
    if (i >= U.p0) { return; }
    var v = apply_act_f32(bitcast<f32>(arena[i]), U.p1);
    if (U.p2 != 0u) {
        v = v * ld_w0_f32(i);
    }
    arena[i] = bitcast<u32>(v);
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
    let src_row = o * U.p7 + (U.p7 - U.p2) + t;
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
`;

// ============================================================================
// Scalar / JS math helpers for WASM arena non-quantized ops
// ============================================================================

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
        !["reshape", "embedding", "where", "cast", "transpose", "permute", "slice", "concat", "gather", "kv_cache_update"].includes(opName)) {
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
  constructor(device, buffer, dtype, shape) {
    this.device = device;
    this.buffer = buffer;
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
    this._gpuScratchInBuf = null;
    this._gpuScratchInBytes = 0;
    this._gpuScratchOutBuf = null;
    this._gpuScratchOutFloats = 0;
    this._gpuBasisTmpBuf = null;
    this._gpuFwhtTmpBuf = null;
    this._gpuLrqTmpBuf = null;
    this._gpuFfnTmp0Buf = null;
    this._gpuFfnTmp1Buf = null;
    this._gpuGraphModule = null;
    this._gpuGraphPipelines = null;
    this._gpuGraphBgl = null;
    this._gpuDummyBuf = null;
    this._gpuDummyRwBuf = null;
    /** @type {Array<{name: string, buf: GPUBuffer, curLen: number, prevLen: number, newLen: number, tNew: number, keep: number, srcShift: number, inSkip: number, maxLen: number, axis: number, ring: boolean, dtype: string, elemBytes: number, opIndex: number}>} */
    this._gpuKvSlots = [];
    /** @type {Map<number, object>} */
    this._gpuKvSlotByOp = new Map();
    this._gpuKvByOutput = new Map();
    this._hasKvCacheOps = false;
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightBufs = new Map();
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightF32Bufs = new Map();
    /** @type {Array<GPUBuffer>} */
    this._gpuOwnedBufs = [];
    /** @type {Map<string, {buf: GPUBuffer, maxNumel: number, offset: number, maxBytes: number, dtype: string, elemBytes: number}>} */
    this._gpuOutputReadbacks = new Map();
    /** @type {Map<string, Uint16Array | Float32Array | Int32Array | BigInt64Array>} */
    this._gpuOutputRawCache = new Map();
    this._gpuStateInputs = new Map();
    this._gpuCompiledOps = [];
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

    const graphJsonStr = typeof graphJson === "string" ? graphJson : JSON.stringify(graphJson);
    const rawGraph = typeof graphJson === "string" ? JSON.parse(graphJson) : graphJson;
    const gpuSupportedGraph = canExecuteOnWebGPU(rawGraph);

    // A bundle creates one resource map per safetensors image. Sessions
    // retain independent mutable arenas while sharing immutable weights.
    const resources = options._bundleResources ?? new Map();
    const strictGPU = requested === "webgpu" && options.strictBackend;
    if (strictGPU && !gpuSupportedGraph) throw new Error("Graph is unsupported by the requested WebGPU backend");

    let fallbackReason;
    if (requested !== "wasm" && gpuSupportedGraph) {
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
        session._plan = planStaticArena(session._graph, WEBGPU_ALIGN);
        const limit = Math.min(webgpu.device.limits.maxStorageBufferBindingSize, webgpu.device.limits.maxBufferSize);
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
      session._initWasmSession(graphJsonStr, rawGraph, safetensorsBuffer);
      return session;
    } catch (error) {
      session.destroy();
      throw error;
    }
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

  _initWasmSession(graphJsonStr, rawGraph, safetensorsBuffer) {
    const wasm = this._wasm;
    const ex = wasm.exports;
    if (typeof ex.kiri_session_load_memory !== "function") {
      throw new Error("Loaded WASM module does not export kiri_session_load_memory");
    }

    const enc = new TextEncoder();
    const jsonBytes = enc.encode(graphJsonStr);
    const stSlice = toArrayBufferSlice(safetensorsBuffer);
    const stBytes = new Uint8Array(stSlice.buffer, stSlice.byteOffset, stSlice.byteLength);

    const jsonPtr = ex.kiri_wasm_alloc(jsonBytes.byteLength) >>> 0;
    if (jsonPtr === 0) {
      throw new Error(`kiri_wasm_alloc(${jsonBytes.byteLength}) failed for graph JSON`);
    }
    new Uint8Array(wasm.memory.buffer).set(jsonBytes, jsonPtr);

    let sessPtr;
    try {
      if (!this._shared.weightsPtr) {
        const ptr = ex.kiri_wasm_alloc(stBytes.byteLength) >>> 0;
        if (!ptr) throw new Error("WASM allocation failed for safetensors weights");
        this._shared.weightsPtr = ptr;
        new Uint8Array(wasm.memory.buffer, ptr, stBytes.byteLength).set(stBytes);
      }
      sessPtr = ex.kiri_session_load_memory(
        jsonPtr, jsonBytes.byteLength, this._shared.weightsPtr, stBytes.byteLength,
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

    // Pre-allocate ONE reusable input staging buffer so setInput() does 0 heap allocs
    const stageCap = alignUp(maxInputBytes, WASM_ALIGN);
    const stagePtr = ex.kiri_wasm_alloc(stageCap) >>> 0;
    if (stagePtr === 0) {
      this.destroy();
      throw new Error(`kiri_wasm_alloc(${stageCap}) failed for input staging buffer`);
    }
    this._wasmStagePtr = stagePtr;
    this._wasmStageCap = stageCap;
  }

  // --------------------------------------------------------------------------
  // Initialization: WebGPU Single Contiguous Arena GPUBuffer
  // --------------------------------------------------------------------------

  async _initWebGPU() {
    const rt = this._webgpu;
    const device = rt.device;

    // 1. Compile Core WGSL Graph-Op pipelines
    this._gpuGraphModule = device.createShaderModule({
      label: "kiri_graph_ops_wgsl",
      code: GRAPH_OPS_WGSL,
    });
    if (typeof this._gpuGraphModule.getCompilationInfo === "function") {
      const info = await this._gpuGraphModule.getCompilationInfo();
      const errs = (info.messages || []).filter((m) => m.type === "error");
      if (errs.length > 0) {
        throw new Error(
          `KIRI Graph Ops WGSL error:\n${errs.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join("\n")}`,
        );
      }
    }

    await checkedGPU(device, () => this._compileWebGPUGraph(rt, device));
  }

  _compileWebGPUGraph(rt, device) {
    this._gpuGraphBgl = device.createBindGroupLayout({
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
    const pl = device.createPipelineLayout({
      label: "kiri_graph_ops_pl",
      bindGroupLayouts: [this._gpuGraphBgl],
    });
    this._gpuGraphPipelines = {};
    this._flatPipelines = new Set();
    for (const ep of [
      "layer_norm",
      "rms_norm",
      "unary_op",
      "binary_op",
      "cast_op",
      "dense_linear",
      "dense_linear_ext",
      "matmul_op",
      "sdpa_op",
      "conv1d_op",
      "conv2d_op",
      "rope_op",
      "transpose_op",
      "glu_op",
      "softmax_op",
      "rel_shift_op",
      "batch_norm_op",
      "group_norm_op",
      "concat_copy_op",
      "slice_op",
      "gather_take_op",
      "gather_torch_op",
      "where_op",
      "embedding_op",
      "reduce_op",
      "argmax_op",
      "conv_transpose1d_op",
      "pool1d_op",
      "pool2d_op",
      "ffn_act_mul_op",
      "fill_bias_op",
      "accum_x_op",
      "kv_cache_assemble_op",
      "kv_cache_commit_op",
    ]) {
      this._gpuGraphPipelines[ep] = device.createComputePipeline({
        label: `kiri_graph_${ep}`,
        layout: pl,
        compute: { module: this._gpuGraphModule, entryPoint: ep },
      });
    }

    for (const name of [
      "unary_op",
      "binary_op",
      "cast_op",
      "transpose_op",
      "glu_op",
      "rel_shift_op",
      "batch_norm_op",
      "concat_copy_op",
      "slice_op",
      "gather_take_op",
      "gather_torch_op",
      "where_op",
      "embedding_op",
      "ffn_act_mul_op",
      "fill_bias_op",
      "accum_x_op",
      "kv_cache_assemble_op",
      "kv_cache_commit_op",
    ]) this._flatPipelines.add(this._gpuGraphPipelines[name]);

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

    // 3. Determine max scratch sizes (kernel input copy + F16 output staging + FWHT/shared_basis/LRQ/FFN tmp)
    let maxKernelInBytes = 0;
    let maxFwhtTmpFloats = 0;
    let maxBasisTmpFloats = 0;
    let maxLrqTmpFloats = 0;
    let maxFfnTmp0Floats = 0;
    let maxFfnTmp1Floats = 0;
    let maxF16OutFloats = 0;

    for (const op of this._graph.ops) {
      const outAlloc = this._plan.allocations.get(op.outputs[0]);
      if (
        outAlloc &&
        outAlloc.dtype === "F16" &&
        op.op !== "cast" &&
        op.op !== "reshape" &&
        op.op !== "kv_cache_update"
      ) {
        if (outAlloc.numel > maxF16OutFloats) maxF16OutFloats = outAlloc.numel;
      }

      if (
        op.op === "e8_linear" ||
        op.op === "w4_linear" ||
        op.op === "w8_linear" ||
        op.op === "shared_fwht" ||
        op.op === "fwht_block"
      ) {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        if (inAlloc.size > maxKernelInBytes) maxKernelInBytes = inAlloc.size;
        if (op.op === "e8_linear") {
          const sKey = op.weights.fwht_signs || op.weights.signs;
          const isPreRot = op.attrs.pre_rotated !== undefined ? Boolean(op.attrs.pre_rotated) : !sKey;
          if (!isPreRot && sKey && inAlloc.numel > maxFwhtTmpFloats) {
            maxFwhtTmpFloats = inAlloc.numel;
          }
        }
        if (op.op === "e8_linear" && op.weights.lrq_u && op.weights.lrq_v) {
          const K = inAlloc.shape[inAlloc.shape.length - 1];
          const M = inAlloc.numel / K;
          const vEntry = this._safetensors.tensors.get(op.weights.lrq_v);
          const R = vEntry ? vEntry.shape[0] : 0;
          if (M * R > maxLrqTmpFloats) maxLrqTmpFloats = M * R;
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
        if (M * R > maxBasisTmpFloats) maxBasisTmpFloats = M * R;
      } else if (op.op === "affine_bypass_ffn") {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        const K = inAlloc.shape[inAlloc.shape.length - 1];
        const M = inAlloc.numel / K;
        const w = op.weights;
        const baKey = w.bypass_a;
        const bbKey = w.bypass_b || w.bypass_weight;
        const w1Key = w.w1 || w.up_weight || w.fc1_weight || w.inner_w1;
        const w2Key = w.w2 || w.down_weight || w.fc2_weight || w.inner_w2;
        const wgKey = w.w_gate || w.gate_weight || w.inner_w_gate;
        if (baKey && bbKey) {
          const R = this._safetensors.tensors.get(baKey)?.shape[0] || 0;
          if (M * R > maxFfnTmp0Floats) maxFfnTmp0Floats = M * R;
        }
        if (w1Key && w2Key) {
          const R2 = this._safetensors.tensors.get(w1Key)?.shape[0] || 0;
          if (M * R2 > maxFfnTmp0Floats) maxFfnTmp0Floats = M * R2;
          if (wgKey && M * R2 > maxFfnTmp1Floats) maxFfnTmp1Floats = M * R2;
        }
      }
    }

    if (maxKernelInBytes > 0) {
      this._gpuScratchInBytes = align4(maxKernelInBytes);
      this._gpuScratchInBuf = device.createBuffer({
        label: "kiri_kernel_in_scratch",
        size: this._gpuScratchInBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuScratchInBuf);
    }
    if (maxFwhtTmpFloats > 0) {
      this._gpuFwhtTmpBuf = device.createBuffer({
        label: "kiri_fwht_tmp_scratch",
        size: align4(maxFwhtTmpFloats * 4),
        usage: GPUBufferUsage.STORAGE,
      });
      this._gpuOwnedBufs.push(this._gpuFwhtTmpBuf);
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

    if (maxBasisTmpFloats > 0) {
      this._gpuBasisTmpBuf = device.createBuffer({
        label: "kiri_basis_tmp",
        size: align4(maxBasisTmpFloats * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuBasisTmpBuf);
    }

    if (maxLrqTmpFloats > 0) {
      this._gpuLrqTmpBuf = device.createBuffer({
        label: "kiri_lrq_tmp",
        size: align4(maxLrqTmpFloats * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuLrqTmpBuf);
    }

    if (maxFfnTmp0Floats > 0) {
      this._gpuFfnTmp0Buf = device.createBuffer({
        label: "kiri_ffn_tmp0",
        size: align4(maxFfnTmp0Floats * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuFfnTmp0Buf);
    }

    if (maxFfnTmp1Floats > 0) {
      this._gpuFfnTmp1Buf = device.createBuffer({
        label: "kiri_ffn_tmp1",
        size: align4(maxFfnTmp1Floats * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(this._gpuFfnTmp1Buf);
    }

    // 4. Pre-allocate output readback staging buffers (sized for max shape)
    for (const outName of this._graph.outputs) {
      const alloc = this._plan.allocations.get(outName);
      const rbSize = align4(alloc.size);
      const buf = device.createBuffer({
        label: `kiri_readback_${outName}`,
        size: rbSize,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
      this._gpuOwnedBufs.push(buf);
      this._gpuOutputReadbacks.set(outName, {
        buf,
        maxNumel: alloc.numel,
        offset: alloc.offset,
        maxBytes: rbSize,
        dtype: alloc.dtype,
        elemBytes: alloc.elemBytes,
      });
    }

    // 5. Compile all ops into static pre-bound GPU dispatch descriptors (zero per-run allocations!)
    for (const op of this._graph.ops) {
      op.inputs.forEach((name, i) => {
        const slot = this._gpuKvByOutput.get(name);
        if (slot && !(op.op === "sdpa" && (i === 1 || i === 2) &&
            slot.timeAxis && op.attrs.layout?.toLowerCase() !== "bthd")) slot.materialize = true;
      });
      this._compileWebGpuOp(op);
    }
    for (const step of this._gpuCompiledOps) this._prepareGrid(step);
  }

  _prepareGrid(step) {
    const limit = this._webgpu.device.limits.maxComputeWorkgroupsPerDimension;
    const { gx, gy, gz = 1 } = step;
    if (![gx, gy, gz].every(n => Number.isSafeInteger(n) && n > 0)) {
      throw new RangeError("Invalid WebGPU dispatch dimensions");
    }
    if (gx <= limit && gy <= limit && gz <= limit) {
      step.grid = [gx, gy, gz];
    } else if (this._flatPipelines.has(step.pipeline)) {
      const rows = ceilDiv(gx, limit);
      if (rows > limit) throw new RangeError("WebGPU dispatch exceeds 2D limits");
      step.grid = [ceilDiv(gx, rows), rows, 1];
    } else if (Object.values(this._webgpu._pipelines).includes(step.pipeline)) {
      // Some graph steps pre-split columns at 32768. Keep their X tile
      // boundary while also folding excess rows into Z.
      const [x, y, z] = kernelGrid(gx, gy, limit);
      if (z * gz > limit) throw new RangeError("WebGPU dispatch exceeds 3D limits");
      step.grid = [x, y, z * gz];
    } else {
      throw new RangeError(`WebGPU dispatch [${gx}, ${gy}, ${gz}] exceeds device limit ${limit}`);
    }
  }

  _getGpuWeightRaw(name) {
    if (!name) return null;
    if (this._gpuWeightBufs.has(name)) return this._gpuWeightBufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    const buf = this._webgpu.uploadBuffer(entry.bytes);
    this._gpuWeightBufs.set(name, buf);
    return buf;
  }

  _getGpuWeightF32(name) {
    if (!name) return null;
    if (this._gpuWeightF32Bufs.has(name)) return this._gpuWeightF32Bufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    if (entry.dtype === "F32") return this._getGpuWeightRaw(name);
    const f32 = entry.asFloat32();
    const buf = this._webgpu.uploadBuffer(f32);
    this._gpuWeightF32Bufs.set(name, buf);
    return buf;
  }

  _allocGraphUniform() {
    const uData = new ArrayBuffer(80);
    const uBuf = this._webgpu.device.createBuffer({
      size: 80,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(uBuf);
    return { uBuf, uData, dv: new DataView(uData) };
  }

  _writeGraphUniform(uRec, params, f0 = 0.0, f1 = 0.0, outScratch = 0) {
    const { dv, uBuf, uData } = uRec;
    for (let i = 0; i < 16; i++) {
      dv.setUint32(i * 4, (params[i] ?? 0) >>> 0, true);
    }
    dv.setFloat32(64, f0, true);
    dv.setFloat32(68, f1, true);
    dv.setUint32(72, outScratch >>> 0, true);
    dv.setUint32(76, 0, true);
    this._webgpu.device.queue.writeBuffer(uBuf, 0, uData);
  }

  _allocKernelUniform() {
    const uData = new Uint32Array(8);
    const uBuf = this._webgpu.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(uBuf);
    return { uBuf, uData };
  }

  _writeKernelUniform(uRec, words) {
    for (let i = 0; i < 8; i++) uRec.uData[i] = (words[i] ?? 0) >>> 0;
    this._webgpu.device.queue.writeBuffer(uRec.uBuf, 0, uRec.uData);
  }

  _makeGraphBindGroup(uBuf, arenaBuf, w0Buf, w1Buf, w2Buf = null, scratchOutBuf = null) {
    return this._webgpu.device.createBindGroup({
      layout: this._gpuGraphBgl,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: arenaBuf } },
        { binding: 2, resource: { buffer: w0Buf || this._gpuDummyBuf } },
        { binding: 3, resource: { buffer: w1Buf || this._gpuDummyBuf } },
        { binding: 4, resource: { buffer: w2Buf || this._gpuDummyBuf } },
        { binding: 5, resource: { buffer: scratchOutBuf || this._gpuDummyRwBuf } },
      ],
    });
  }

  _makeKernelBindGroup(uBuf, b1, b2, b3, b4, b5, outSlice) {
    const rt = this._webgpu;
    return rt.device.createBindGroup({
      layout: rt._bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: b1 || rt._dummyBuf } },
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
      pipeline: this._gpuGraphPipelines.cast_op,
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

  _compileWebGpuOp(op) {
    const rt = this._webgpu;
    const allocs = this._plan.allocations;
    const in0 = allocs.get(op.inputs[0]);
    const out0 = allocs.get(op.outputs[0]);
    const in0Name = op.inputs[0];
    const out0Name = op.outputs[0];
    const in0W = in0.offset >>> 2;
    const out0W = out0.offset >>> 2;
    const in0F16 = in0.dtype === "F16" ? 1 : 0;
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
          pipeline: this._gpuGraphPipelines.layer_norm,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const D = s[s.length - 1];
            const M = numelOf(s) / D;
            const g = split2DGrid(M);
            this._writeGraphUniform(uRec, [M, D, in0W, dstW, wBuf ? 1 : 0, bBuf ? 1 : 0, in0F16, g.strideX], eps, 0, outScratch);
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
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.rms_norm,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const s = this._activeShapes.get(in0Name);
            const D = s[s.length - 1];
            const M = numelOf(s) / D;
            const g = split2DGrid(M);
            this._writeGraphUniform(uRec, [M, D, in0W, dstW, wBuf ? 1 : 0, 0, in0F16, g.strideX], eps, 0, outScratch);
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
          pipeline: this._gpuGraphPipelines.batch_norm_op,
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
          pipeline: this._gpuGraphPipelines.group_norm_op,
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
        let mode = 0;
        let alpha = 1.0;
        if (op.op === "silu") mode = 0;
        else if (op.op === "gelu") mode = a.approximate === "tanh" ? 2 : 1;
        else if (op.op === "relu") mode = 3;
        else if (op.op === "scale") {
          mode = 4;
          if (w.scale && this._safetensors.tensors.has(w.scale)) {
            alpha = this._safetensors.tensors.get(w.scale).asFloat32()[0];
          } else {
            alpha = Number(a.alpha ?? a.scale ?? a.factor ?? 1.0);
            if ([a.alpha, a.scale, a.factor].some(v => v != null && Number(v) !== alpha)) {
              throw new Error("Conflicting scale attributes");
            }
          }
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
          pipeline: this._gpuGraphPipelines.unary_op,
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
            pipeline: this._gpuGraphPipelines.binary_op,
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
            pipeline: this._gpuGraphPipelines.unary_op,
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
        if (op.op === "mul") mode = 1;
        else if (op.op === "sub") mode = 2;
        else if (op.op === "div") mode = 3;
        const alpha = op.op === "residual_add" ? Number(a.alpha ?? 1.0) : 1.0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.binary_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const sa = this._activeShapes.get(in0Name);
            const sb = this._activeShapes.get(in1Name);
            const N = numelOf(this._activeShapes.get(out0Name));
            const fastFlat = shapesEqual(sa, sb) ? 1 : 0;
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
          pipeline: this._gpuGraphPipelines.where_op,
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
          pipeline: this._gpuGraphPipelines.glu_op,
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
            this._writeGraphUniform(uRec, [total, in0W, dstW, H, inner, in0F16], 0, 0, outScratch);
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
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.softmax_op,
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
            this._writeGraphUniform(uRec, [totalSlices, D, inner, in0W, dstW, isLog, in0F16, g.strideX], 0, 0, outScratch);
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
          pipeline: this._gpuGraphPipelines.rel_shift_op,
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
            pipeline: this._gpuGraphPipelines.concat_copy_op,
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
          pipeline: this._gpuGraphPipelines.slice_op,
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
            pipeline: this._gpuGraphPipelines.gather_torch_op,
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
            pipeline: this._gpuGraphPipelines.gather_take_op,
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
          pipeline: this._gpuGraphPipelines.embedding_op,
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
      case "reduce_sum":
      case "reduce_mean": {
        const isMean = op.op === "reduce_mean" ? 1 : 0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.reduce_op,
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
          pipeline: this._gpuGraphPipelines.argmax_op,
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
        const slotBuf = rt.device.createBuffer({
          label: `kiri_kv_slot_${a.slot || op.index}`,
          size: capBytes,
          usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        });
        this._gpuOwnedBufs.push(slotBuf);

        const dtMode = out0.dtype === "F16" ? 1 : out0.dtype === "I64" ? 2 : 0;
        const slot = {
          name: String(a.slot || `kv_${op.index}`),
          buf: slotBuf,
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
        const commit = this._allocGraphUniform();
        const assemble = this._allocGraphUniform();
        const store = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.kv_cache_commit_op,
          bindGroup: this._makeGraphBindGroup(commit.uBuf, slotBuf, this._gpuArenaBuf, null),
          gx: 1, gy: 1, gz: 1,
          update: () => {
            const shape = this._activeShapes.get(in0Name);
            const outer = numelOf(shape.slice(0, ax));
            const inner = numelOf(shape.slice(ax + 1));
            const words = ceilDiv(inner * slot.elemBytes, 4);
            const count = Math.min(slot.tNew, maxLen);
            const total = outer * count * words;
            this._writeGraphUniform(commit, [total, maxLen, count, inner, in0W, dtMode, slot.writePos, slot.tNew, words]);
            store.gx = Math.max(1, ceilDiv(total, 64));
            const live = outer * slot.newLen * inner;
            this._writeGraphUniform(assemble, [live, maxLen, slot.newLen, inner, out0W, dtMode, slot.start]);
            read.gx = Math.max(1, ceilDiv(live, dtMode === 1 ? 128 : 64));
          },
        };
        const read = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.kv_cache_assemble_op,
          bindGroup: this._makeGraphBindGroup(assemble.uBuf, this._gpuArenaBuf, slotBuf, null),
          gx: 1, gy: 1, gz: 1,
          update: () => {}, // grid is updated alongside the commit above
          skip: () => !slot.materialize && !(this._gpuOutputReadbacks.has(out0Name) &&
            (!this._requestedOutputs || this._requestedOutputs.has(out0Name))),
        };
        store.update();
        this._gpuCompiledOps.push(store, read);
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
          pipeline: this._gpuGraphPipelines.cast_op,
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
          pipeline: this._gpuGraphPipelines.cast_op,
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
          pipeline: this._gpuGraphPipelines.transpose_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const rank = inS.length;
            if (rank > 4) throw new Error(`transpose supports up to 4D tensors, got ${rank}D`);
            let perm = a.perm || a.dims;
            if (!Array.isArray(perm)) {
              perm = Array.from({ length: rank }, (_, i) => i);
              const d0 = ((a.dim0 ?? rank - 2) + rank) % rank;
              const d1 = ((a.dim1 ?? rank - 1) + rank) % rank;
              const tmp = perm[d0];
              perm[d0] = perm[d1];
              perm[d1] = tmp;
            }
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
        const flags = (transA ? 1 : 0) | (transB ? 2 : 0) | (in0F16 << 2) | (in1F16 << 3);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.matmul_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const sa = this._activeShapes.get(in0Name);
            const sb = this._activeShapes.get(in1Name);
            const M = transA ? sa[sa.length - 1] : sa[sa.length - 2];
            const K = transA ? sa[sa.length - 2] : sa[sa.length - 1];
            const N = transB ? sb[sb.length - 2] : sb[sb.length - 1];
            const aMat = M * K;
            const bMat = K * N;

            const aBatch = sa.slice(0, -2);
            const bBatch = sb.slice(0, -2);
            const aB0 = aBatch.length >= 2 ? aBatch[aBatch.length - 2] : 1;
            const aB1 = aBatch.length >= 1 ? aBatch[aBatch.length - 1] : 1;
            const bB0 = bBatch.length >= 2 ? bBatch[bBatch.length - 2] : 1;
            const bB1 = bBatch.length >= 1 ? bBatch[bBatch.length - 1] : 1;
            const B0 = Math.max(aB0, bB0);
            const B1 = Math.max(aB1, bB1);

            const aB1Stride = aB1 === 1 ? 0 : aMat;
            const aB0Stride = aB0 === 1 ? 0 : aB1 * aMat;
            const bB1Stride = bB1 === 1 ? 0 : bMat;
            const bB0Stride = bB0 === 1 ? 0 : bB1 * bMat;

            this._writeGraphUniform(
              uRec,
              [M, N, K, B0, B1, in0W, in1W, dstW, aB0Stride, aB1Stride, bB0Stride, bB1Stride, flags],
              scale,
              0,
              outScratch,
            );
            step.gx = Math.max(1, ceilDiv(N, 8));
            step.gy = Math.max(1, ceilDiv(M, 8));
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
        const maskBuf = maskWeight ? this._getGpuWeightF32(w.attn_mask) : null;

        const uRec = this._allocGraphUniform();
        const direct = name => {
          const slot = this._gpuKvByOutput.get(name);
          return slot?.timeAxis && !isBthd ? slot : null;
        };
        const keySlot = direct(kName), valueSlot = direct(vName);
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, maskBuf, keySlot?.buf, valueSlot?.buf, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.sdpa_op,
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
              (maskAlloc?.dtype === "I32" || maskAlloc?.dtype === "I64" ? 8192 : 0) |
              (maskAlloc?.dtype === "I64" ? 16384 : 0);

            this._writeGraphUniform(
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
                maskAlloc ? maskAlloc.offset >>> 2 : 0,
                keySlot?.maxLen ?? 0,
                valueSlot?.maxLen ?? 0,
              ],
              scale,
              0,
              outScratch,
            );
            step.gx = Math.max(1, Tq);
            step.gy = Math.max(1, B * Hq);
            step.gz = 1;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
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
          pipeline: this._gpuGraphPipelines.conv1d_op,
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
              [N, Cin, Lin, Cout, Lout, Kw, stride, pad, dil, groups, in0W, dstW, flags],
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
          pipeline: this._gpuGraphPipelines.conv_transpose1d_op,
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
          pipeline: this._gpuGraphPipelines.pool1d_op,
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
          pipeline: this._gpuGraphPipelines.pool2d_op,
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
          pipeline: this._gpuGraphPipelines.conv2d_op,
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
              [N, Cin, Hin, Win, Cout, Hout, Wout, p7, p8, p9, p10, in0W, dstW, p13],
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
        const theta = Number(a.theta ?? a.rope_theta ?? a.base ?? 10000.0);
        const posOffset = Number(a.pos_offset ?? a.offset ?? 0);
        const interleaved = Boolean(a.interleaved ?? false);
        const isBthd = String(a.layout || "bhtd").toLowerCase() === "bthd";
        const cosBuf = w.cos ? this._getGpuWeightF32(w.cos) : null;
        const sinBuf = w.sin ? this._getGpuWeightF32(w.sin) : null;
        const hasTables = Boolean(cosBuf && sinBuf);
        const hasDynPos = op.inputs.length >= 2;
        const posName = hasDynPos ? op.inputs[1] : null;
        const posAlloc = hasDynPos ? allocs.get(posName) : null;
        const posWOff = posAlloc ? (posAlloc.offset >>> 2) : 0;
        const posDt = posAlloc ? dtypeCode(posAlloc.dtype) : 0;
        const flags =
          (interleaved ? 1 : 0) |
          (isBthd ? 2 : 0) |
          (hasTables ? 4 : 0) |
          (in0F16 << 3) |
          (hasDynPos ? 16 : 0);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, cosBuf, sinBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.rope_op,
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
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf, null, outScratchBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.dense_linear,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = outS[outS.length - 1];
            this._writeGraphUniform(uRec, [M, N, K, in0W, dstW, bBuf ? 1 : 0, in0F16, 0], 0, 0, outScratch);
            step.gx = Math.max(1, Math.min(N, 32768));
            step.gy = Math.max(1, M);
            step.gz = Math.max(1, ceilDiv(N, 32768));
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
        const firstBuf = this._getGpuWeightF32(firstKey);
        const secondBuf = this._getGpuWeightF32(secondKey);
        const biasBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;

        // Step 1: tmp = x @ W0^T -> write F32 into _gpuBasisTmpBuf via out_scratch=1 (supports in0F16!)
        const u1 = this._allocGraphUniform();
        const bg1 = this._makeGraphBindGroup(u1.uBuf, this._gpuArenaBuf, firstBuf, null, null, this._gpuBasisTmpBuf);
        const step1 = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.dense_linear,
          bindGroup: bg1,
          gx: R,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            this._writeGraphUniform(u1, [M, R, K, in0W, 0, 0, in0F16, 0], 0, 0, 1);
            step1.gx = Math.max(1, R);
            step1.gy = Math.max(1, M);
          },
        };
        step1.update();
        this._gpuCompiledOps.push(step1);

        // Step 2: y = tmp @ W1^T + bias -> write to arena or _gpuScratchOutBuf
        const u2 = this._allocGraphUniform();
        const bg2 = this._makeGraphBindGroup(u2.uBuf, this._gpuArenaBuf, secondBuf, this._gpuBasisTmpBuf, biasBuf, outScratchBuf);
        const step2 = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.dense_linear_ext,
          bindGroup: bg2,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = outS[outS.length - 1];
            this._writeGraphUniform(u2, [M, N, R, 0, dstW, biasBuf ? 1 : 0, 0], 0, 0, outScratch);
            step2.gx = Math.max(1, Math.min(N, 32768));
            step2.gy = Math.max(1, M);
            step2.gz = Math.max(1, ceilDiv(N, 32768));
          },
        };
        step2.update();
        this._gpuCompiledOps.push(step2);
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

        // 1. Bypass branch into y (dstW / outScratch)
        if (baKey && bbKey) {
          const R = this._safetensors.tensors.get(baKey).shape[0];
          const baBuf = this._getGpuWeightF32(baKey);
          const bbBuf = this._getGpuWeightF32(bbKey);
          const bBiasBuf = bBiasKey ? this._getGpuWeightF32(bBiasKey) : null;

          const uBa = this._allocGraphUniform();
          const bgBa = this._makeGraphBindGroup(uBa.uBuf, this._gpuArenaBuf, baBuf, null, null, this._gpuFfnTmp0Buf);
          const sBa = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.dense_linear,
            bindGroup: bgBa,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              this._writeGraphUniform(uBa, [M, R, K, in0W, 0, 0, in0F16, 0], 0, 0, 1);
              sBa.gx = Math.max(1, R);
              sBa.gy = Math.max(1, M);
            },
          };
          sBa.update();
          this._gpuCompiledOps.push(sBa);

          const uBb = this._allocGraphUniform();
          const bgBb = this._makeGraphBindGroup(uBb.uBuf, this._gpuArenaBuf, bbBuf, this._gpuFfnTmp0Buf, bBiasBuf, outScratchBuf);
          const sBb = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.dense_linear_ext,
            bindGroup: bgBb,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const outS = this._activeShapes.get(out0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              const N = outS[outS.length - 1];
              this._writeGraphUniform(uBb, [M, N, R, 0, dstW, bBiasBuf ? 1 : 0, 0], 0, 0, outScratch);
              sBb.gx = Math.max(1, Math.min(N, 32768));
              sBb.gy = Math.max(1, M);
              sBb.gz = Math.max(1, ceilDiv(N, 32768));
            },
          };
          sBb.update();
          this._gpuCompiledOps.push(sBb);
        } else if (bbKey) {
          const bbBuf = this._getGpuWeightF32(bbKey);
          const bBiasBuf = bBiasKey ? this._getGpuWeightF32(bBiasKey) : null;
          const uBb = this._allocGraphUniform();
          const bgBb = this._makeGraphBindGroup(uBb.uBuf, this._gpuArenaBuf, bbBuf, bBiasBuf, null, outScratchBuf);
          const sBb = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.dense_linear,
            bindGroup: bgBb,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const outS = this._activeShapes.get(out0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              const N = outS[outS.length - 1];
              this._writeGraphUniform(uBb, [M, N, K, in0W, dstW, bBiasBuf ? 1 : 0, in0F16, 0], 0, 0, outScratch);
              sBb.gx = Math.max(1, Math.min(N, 32768));
              sBb.gy = Math.max(1, M);
              sBb.gz = Math.max(1, ceilDiv(N, 32768));
            },
          };
          sBb.update();
          this._gpuCompiledOps.push(sBb);
        } else {
          const bBiasBuf = bBiasKey ? this._getGpuWeightF32(bBiasKey) : null;
          const uFill = this._allocGraphUniform();
          const bgFill = this._makeGraphBindGroup(uFill.uBuf, this._gpuArenaBuf, bBiasBuf, null, null, outScratchBuf);
          const sFill = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.fill_bias_op,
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

        // 2. Optional inner FFN: y += act(x @ w_gate^T) * (x @ w1^T + b1) @ w2^T + b2  OR  act(x @ w1^T + b1) @ w2^T + b2
        if (hasInner) {
          const R2 = this._safetensors.tensors.get(w1Key).shape[0];
          const w1Buf = this._getGpuWeightF32(w1Key);
          const w2Buf = this._getGpuWeightF32(w2Key);
          const b1Buf = b1Key ? this._getGpuWeightF32(b1Key) : null;
          const b2Buf = b2Key ? this._getGpuWeightF32(b2Key) : null;

          if (wgKey) {
            const wgBuf = this._getGpuWeightF32(wgKey);
            // h0 = x @ w_gate^T -> tmp0
            const uG = this._allocGraphUniform();
            const bgG = this._makeGraphBindGroup(uG.uBuf, this._gpuArenaBuf, wgBuf, null, null, this._gpuFfnTmp0Buf);
            const sG = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.dense_linear,
              bindGroup: bgG,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                this._writeGraphUniform(uG, [M, R2, K, in0W, 0, 0, in0F16, 0], 0, 0, 1);
                sG.gx = Math.max(1, R2);
                sG.gy = Math.max(1, M);
              },
            };
            sG.update();
            this._gpuCompiledOps.push(sG);

            // h1 = x @ w1^T + b1 -> tmp1
            const u1 = this._allocGraphUniform();
            const bg1 = this._makeGraphBindGroup(u1.uBuf, this._gpuArenaBuf, w1Buf, b1Buf, null, this._gpuFfnTmp1Buf);
            const s1 = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.dense_linear,
              bindGroup: bg1,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                this._writeGraphUniform(u1, [M, R2, K, in0W, 0, b1Buf ? 1 : 0, in0F16, 0], 0, 0, 1);
                s1.gx = Math.max(1, R2);
                s1.gy = Math.max(1, M);
              },
            };
            s1.update();
            this._gpuCompiledOps.push(s1);

            // tmp0 = act(tmp0) * tmp1
            const uAct = this._allocGraphUniform();
            const bgAct = this._makeGraphBindGroup(uAct.uBuf, this._gpuFfnTmp0Buf, this._gpuFfnTmp1Buf, null, null);
            const sAct = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.ffn_act_mul_op,
              bindGroup: bgAct,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const M = numelOf(inS) / inS[inS.length - 1];
                const total = M * R2;
                this._writeGraphUniform(uAct, [total, actKind, 1]);
                sAct.gx = Math.max(1, ceilDiv(total, 64));
              },
            };
            sAct.update();
            this._gpuCompiledOps.push(sAct);
          } else {
            // h0 = x @ w1^T + b1 -> tmp0
            const u1 = this._allocGraphUniform();
            const bg1 = this._makeGraphBindGroup(u1.uBuf, this._gpuArenaBuf, w1Buf, b1Buf, null, this._gpuFfnTmp0Buf);
            const s1 = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.dense_linear,
              bindGroup: bg1,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                this._writeGraphUniform(u1, [M, R2, K, in0W, 0, b1Buf ? 1 : 0, in0F16, 0], 0, 0, 1);
                s1.gx = Math.max(1, R2);
                s1.gy = Math.max(1, M);
              },
            };
            s1.update();
            this._gpuCompiledOps.push(s1);

            // tmp0 = act(tmp0)
            const uAct = this._allocGraphUniform();
            const bgAct = this._makeGraphBindGroup(uAct.uBuf, this._gpuFfnTmp0Buf, null, null, null);
            const sAct = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.ffn_act_mul_op,
              bindGroup: bgAct,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const M = numelOf(inS) / inS[inS.length - 1];
                const total = M * R2;
                this._writeGraphUniform(uAct, [total, actKind, 0]);
                sAct.gx = Math.max(1, ceilDiv(total, 64));
              },
            };
            sAct.update();
            this._gpuCompiledOps.push(sAct);
          }

          // y += tmp0 @ w2^T + b2 (accum = 1)
          const u2 = this._allocGraphUniform();
          const bg2 = this._makeGraphBindGroup(u2.uBuf, this._gpuArenaBuf, w2Buf, this._gpuFfnTmp0Buf, b2Buf, outScratchBuf);
          const s2 = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.dense_linear_ext,
            bindGroup: bg2,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const outS = this._activeShapes.get(out0Name);
              const M = numelOf(inS) / inS[inS.length - 1];
              const N = outS[outS.length - 1];
              this._writeGraphUniform(u2, [M, N, R2, 0, dstW, b2Buf ? 1 : 0, 1], 0, 0, outScratch);
              s2.gx = Math.max(1, Math.min(N, 32768));
              s2.gy = Math.max(1, M);
              s2.gz = Math.max(1, ceilDiv(N, 32768));
            },
          };
          s2.update();
          this._gpuCompiledOps.push(s2);
        }

        // 3. Optional residual: y += x (when K === N)
        const inK = in0.shape[in0.shape.length - 1];
        const outN = out0.shape[out0.shape.length - 1];
        if (hasResidual && inK === outN) {
          const uRes = this._allocGraphUniform();
          const bgRes = this._makeGraphBindGroup(uRes.uBuf, this._gpuArenaBuf, null, null, null, outScratchBuf);
          const sRes = {
            kind: "graph",
            pipeline: this._gpuGraphPipelines.accum_x_op,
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
        const bg = this._makeKernelBindGroup(uRec.uBuf, this._gpuScratchInBuf, signsBuf, null, null, null, outSlice);
        const step = {
          kind: "kernel",
          copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
          pipeline: rt._pipelines.fwht_block,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const nHead = Number(a.n_head ?? K);
            step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
            this._writeKernelUniform(uRec, [M, nHead, blockSize, K, K, inverse, xDt, 0]);
            step.gx = Math.max(1, Math.floor(nHead / blockSize));
            step.gy = Math.max(1, M);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "e8_linear": {
        const kLevel = Number(a.k ?? a.k_level ?? 4);
        const groupBlocks = Number(a.group_blocks ?? 0);
        const signsKey = w.fwht_signs || w.signs;
        const preRotated = a.pre_rotated !== undefined ? Boolean(a.pre_rotated) : !signsKey;
        const codesKey = w.codes || w.weight_codes || w.qweight;
        const scalesKey = w.scales || w.weight_scales;
        const codesBuf = this._getGpuWeightRaw(codesKey);
        const scalesEntry = this._safetensors.tensors.get(scalesKey);
        const scalesBuf = this._getGpuWeightRaw(scalesKey);
        const biasEntry = w.bias ? this._safetensors.tensors.get(w.bias) : null;
        const biasBuf = w.bias ? this._getGpuWeightRaw(w.bias) : null;
        const xDt = in0F16 ? KIRI_DT.F16 : KIRI_DT.F32;
        const sDtype = scalesEntry.kiriDtype;
        const bDtype = biasEntry ? biasEntry.kiriDtype : KIRI_DT.F32;
        const flags =
          (xDt & 0xf) |
          ((sDtype & 0xf) << 4) |
          ((bDtype & 0xf) << 12) |
          (biasBuf ? 1 << 16 : 0);
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: out0.offset, size: align4(out0.size) };

        const useGpuLut = kLevel === 2 || kLevel === 3 || kLevel === 4;
        if (!preRotated && signsKey) {
          const signsBuf = this._getGpuWeightRaw(signsKey);
          const blockSize = Number(a.fwht_block_size ?? a.block_size ?? 128);
          const inKStatic = in0.shape[in0.shape.length - 1];
          const canSplitFwht =
            this._gpuFwhtTmpBuf &&
            blockSize > 0 &&
            blockSize <= 256 &&
            (blockSize & (blockSize - 1)) === 0 &&
            (inKStatic % blockSize) === 0;

          if (canSplitFwht) {
            // Fast 2-step path: run FWHT ONCE into _gpuFwhtTmpBuf (keeping unrotated x in _gpuScratchInBuf for LRQ),
            // then run the tiled GPU LUT E8 kernel (avoids recomputing FWHT N times!).
            const uFwht = this._allocKernelUniform();
            const fwhtOutSlice = {
              buffer: this._gpuFwhtTmpBuf,
              offset: 0,
              size: align4(in0.numel * 4),
            };
            const bgFwht = this._makeKernelBindGroup(
              uFwht.uBuf,
              this._gpuScratchInBuf,
              signsBuf,
              null,
              null,
              null,
              fwhtOutSlice,
            );
            const stepFwht = {
              kind: "kernel",
              copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
              pipeline: rt._pipelines.fwht_block,
              bindGroup: bgFwht,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                stepFwht.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
                this._writeKernelUniform(uFwht, [M, K, blockSize, K, K, 0, xDt, 0]);
                stepFwht.gx = Math.max(1, Math.floor(K / blockSize));
                stepFwht.gy = Math.max(1, M);
                stepFwht.gz = 1;
              },
            };
            stepFwht.update();
            this._gpuCompiledOps.push(stepFwht);

            const rotFlags =
              (KIRI_DT.F32 & 0xf) |
              ((sDtype & 0xf) << 4) |
              ((bDtype & 0xf) << 12) |
              (biasBuf ? 1 << 16 : 0);
            const uRec = this._allocKernelUniform();
            const lutBuf = useGpuLut ? rt.ensureE8Lut(kLevel) : null;
            const bg = this._makeKernelBindGroup(
              uRec.uBuf,
              this._gpuFwhtTmpBuf,
              codesBuf,
              scalesBuf,
              lutBuf,
              biasBuf,
              outSlice,
            );
            const step = {
              kind: "kernel",
              pipeline: rt._pipelines.e8_linear,
              bindGroup: bg,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const outS = this._activeShapes.get(out0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                const N = outS[outS.length - 1];
                const B = (K + 7) >> 3;
                const rowBytes = (B * 4 * kLevel + 7) >> 3;
                const useTiled = useGpuLut && M >= 4 && N >= 32;
                step.pipeline = rt._pipelines[useTiled ? "e8_linear_lut_tiled" : useGpuLut ? "e8_linear_lut" : "e8_linear"];
                this._writeKernelUniform(uRec, [M, N, K, kLevel, groupBlocks, rotFlags, rowBytes, 0]);
                if (useTiled) {
                  step.gx = Math.max(1, ceilDiv(N, 32));
                  step.gy = Math.max(1, ceilDiv(M, 32));
                  step.gz = 1;
                } else {
                  step.gx = Math.max(1, Math.min(N, 32768));
                  step.gy = Math.max(1, ceilDiv(M, 4));
                  step.gz = Math.max(1, ceilDiv(N, 32768));
                }
              },
            };
            step.update();
            this._gpuCompiledOps.push(step);
          } else {
            const uRec = this._allocKernelUniform();
            const bg = this._makeKernelBindGroup(
              uRec.uBuf,
              this._gpuScratchInBuf,
              signsBuf,
              codesBuf,
              scalesBuf,
              biasBuf,
              outSlice,
            );
            const step = {
              kind: "kernel",
              copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
              pipeline: rt._pipelines.fwht_e8_linear,
              bindGroup: bg,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const outS = this._activeShapes.get(out0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                const N = outS[outS.length - 1];
                const B = (K + 7) >> 3;
                const rowBytes = (B * 4 * kLevel + 7) >> 3;
                step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
                this._writeKernelUniform(uRec, [M, N, K, kLevel, groupBlocks, blockSize, flags, rowBytes]);
                step.gx = Math.max(1, Math.min(N, 32768));
                step.gy = Math.max(1, M);
                step.gz = Math.max(1, ceilDiv(N, 32768));
              },
            };
            step.update();
            this._gpuCompiledOps.push(step);
          }
        } else {
          const uRec = this._allocKernelUniform();
          const lutBuf = useGpuLut ? rt.ensureE8Lut(kLevel) : null;
          const bg = this._makeKernelBindGroup(
            uRec.uBuf,
            this._gpuScratchInBuf,
            codesBuf,
            scalesBuf,
            lutBuf,
            biasBuf,
            outSlice,
          );
          const step = {
            kind: "kernel",
            copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
            pipeline: rt._pipelines.e8_linear,
            bindGroup: bg,
            gx: 1,
            gy: 1,
            gz: 1,
            update: () => {
              const inS = this._activeShapes.get(in0Name);
              const outS = this._activeShapes.get(out0Name);
              const K = inS[inS.length - 1];
              const M = numelOf(inS) / K;
              const N = outS[outS.length - 1];
              const B = (K + 7) >> 3;
              const rowBytes = (B * 4 * kLevel + 7) >> 3;
              const useTiled = useGpuLut && M >= 4 && N >= 32;
              step.pipeline = rt._pipelines[useTiled ? "e8_linear_lut_tiled" : useGpuLut ? "e8_linear_lut" : "e8_linear"];
              step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
              this._writeKernelUniform(uRec, [M, N, K, kLevel, groupBlocks, flags, rowBytes, 0]);
              if (useTiled) {
                step.gx = Math.max(1, ceilDiv(N, 32));
                step.gy = Math.max(1, ceilDiv(M, 32));
                step.gz = 1;
              } else {
                step.gx = Math.max(1, Math.min(N, 32768));
                step.gy = Math.max(1, ceilDiv(M, 4));
                step.gz = Math.max(1, ceilDiv(N, 32768));
              }
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        }

        // Optional LRQ low-rank residual branch: out += (x @ V^T) @ U^T
        if (w.lrq_u && w.lrq_v) {
          const vEntry = this._safetensors.tensors.get(w.lrq_v);
          const uEntry = this._safetensors.tensors.get(w.lrq_u);
          const R = vEntry.shape[0];
          const lrqUGroupAttr = Number(a.lrq_u_group_size ?? a.lrq_group_size ?? 0);
          const lrqVGroupAttr = Number(a.lrq_v_group_size ?? a.lrq_group_size ?? 0);
          const lrqTmpSlice = { buffer: this._gpuLrqTmpBuf, offset: 0, size: this._gpuLrqTmpBuf.size };

          // Step 2a: h = x @ V^T -> _gpuLrqTmpBuf [M, R] (F32)
          if (vEntry.dtype === "I8" && w.lrq_v_scales) {
            const vBuf = this._getGpuWeightRaw(w.lrq_v);
            const vsEntry = this._safetensors.tensors.get(w.lrq_v_scales);
            const vsBuf = this._getGpuWeightRaw(w.lrq_v_scales);
            const vFlags = (xDt & 0xf) | ((vsEntry.kiriDtype & 0xf) << 4) | ((KIRI_DT.F32 & 0xf) << 8) | ((KIRI_DT.F32 & 0xf) << 12);
            const uV = this._allocKernelUniform();
            const bgV = this._makeKernelBindGroup(uV.uBuf, this._gpuScratchInBuf, vBuf, vsBuf, null, null, lrqTmpSlice);
            const stepV = {
              kind: "kernel",
              pipeline: rt._pipelines.w8_linear,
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
                this._writeKernelUniform(uV, [M, R, K, gV > 0 ? gV : K, 1, vFlags, 0, 0]);
                stepV.gx = Math.max(1, R);
                stepV.gy = Math.max(1, ceilDiv(M, 4));
              },
            };
            stepV.update();
            this._gpuCompiledOps.push(stepV);
          } else if (vEntry.dtype === "U8" && w.lrq_v_scales) {
            const vBuf = this._getGpuWeightRaw(w.lrq_v);
            const vsEntry = this._safetensors.tensors.get(w.lrq_v_scales);
            const vsBuf = this._getGpuWeightRaw(w.lrq_v_scales);
            const vFlags = (xDt & 0xf) | ((vsEntry.kiriDtype & 0xf) << 4) | ((KIRI_DT.F32 & 0xf) << 8) | ((KIRI_DT.F32 & 0xf) << 12);
            const uV = this._allocKernelUniform();
            const bgV = this._makeKernelBindGroup(uV.uBuf, this._gpuScratchInBuf, vBuf, vsBuf, null, null, lrqTmpSlice);
            const stepV = {
              kind: "kernel",
              pipeline: rt._pipelines.w4_linear,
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
                const kPacked = (K + 1) >> 1;
                this._writeKernelUniform(uV, [M, R, K, gV > 0 ? gV : K, 1, vFlags, kPacked, 0]);
                stepV.gx = Math.max(1, R);
                stepV.gy = Math.max(1, ceilDiv(M, 4));
              },
            };
            stepV.update();
            this._gpuCompiledOps.push(stepV);
          } else {
            // Dense F16 / F32 / BF16 lrq_v
            const vBuf = this._getGpuWeightF32(w.lrq_v);
            const uV = this._allocGraphUniform();
            const bgV = this._makeGraphBindGroup(uV.uBuf, this._gpuArenaBuf, vBuf, null, null, this._gpuLrqTmpBuf);
            const stepV = {
              kind: "graph",
              pipeline: this._gpuGraphPipelines.dense_linear,
              bindGroup: bgV,
              gx: 1,
              gy: 1,
              gz: 1,
              update: () => {
                const inS = this._activeShapes.get(in0Name);
                const K = inS[inS.length - 1];
                const M = numelOf(inS) / K;
                this._writeGraphUniform(uV, [M, R, K, in0W, 0, 0, in0F16, 0], 0, 0, 1);
                stepV.gx = Math.max(1, R);
                stepV.gy = Math.max(1, M);
              },
            };
            stepV.update();
            this._gpuCompiledOps.push(stepV);
          }

          // Step 2b: out += h @ U^T in-place via kernels.wgsl `lrq_u_add` (W8 / W4 / dense F16/F32)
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
          const uRecU = this._allocKernelUniform();
          const bgU = this._makeKernelBindGroup(uRecU.uBuf, this._gpuLrqTmpBuf, uBuf, usBuf, null, null, outSlice);
          const stepU = {
            kind: "kernel",
            pipeline: rt._pipelines.lrq_u_add,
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
              stepU.gx = Math.max(1, ceilDiv(N, 64));
              stepU.gy = Math.max(1, M);
            },
          };
          stepU.update();
          this._gpuCompiledOps.push(stepU);
        }

        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "w4_linear": {
        const qwKey = w.qweight_packed || w.qweight || w.weight;
        const scalesKey = w.scales || w.weight_scales;
        const zerosKey = w.zeros || w.qzeros;
        const qwBuf = this._getGpuWeightRaw(qwKey);
        const scalesEntry = this._safetensors.tensors.get(scalesKey);
        const scalesBuf = this._getGpuWeightRaw(scalesKey);
        const zerosEntry = zerosKey ? this._safetensors.tensors.get(zerosKey) : null;
        const zerosBuf = zerosKey ? this._getGpuWeightRaw(zerosKey) : null;
        const biasEntry = w.bias ? this._safetensors.tensors.get(w.bias) : null;
        const biasBuf = w.bias ? this._getGpuWeightRaw(w.bias) : null;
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
        const uRec = this._allocKernelUniform();
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: out0.offset, size: align4(out0.size) };
        const bg = this._makeKernelBindGroup(
          uRec.uBuf,
          this._gpuScratchInBuf,
          qwBuf,
          scalesBuf,
          zerosBuf,
          biasBuf,
          outSlice,
        );
        const step = {
          kind: "kernel",
          copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
          pipeline: rt._pipelines.w4_linear,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = outS[outS.length - 1];
            const groupSize = Number(a.group_size ?? K);
            const kPacked = (K + 1) >> 1;
            step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
            this._writeKernelUniform(uRec, [M, N, K, groupSize, sym ? 1 : 0, flags, kPacked, 0]);
            step.gx = Math.max(1, Math.min(N, 32768));
            step.gy = Math.max(1, ceilDiv(M, 4));
            step.gz = Math.max(1, ceilDiv(N, 32768));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "w8_linear": {
        const qwKey = w.qweight || w.weight;
        const scalesKey = w.scales || w.weight_scales;
        const zerosKey = w.zeros || w.qzeros;
        const qwBuf = this._getGpuWeightRaw(qwKey);
        const scalesEntry = this._safetensors.tensors.get(scalesKey);
        const scalesBuf = this._getGpuWeightRaw(scalesKey);
        const zerosEntry = zerosKey ? this._safetensors.tensors.get(zerosKey) : null;
        const zerosBuf = zerosKey ? this._getGpuWeightRaw(zerosKey) : null;
        const biasEntry = w.bias ? this._safetensors.tensors.get(w.bias) : null;
        const biasBuf = w.bias ? this._getGpuWeightRaw(w.bias) : null;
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
        const uRec = this._allocKernelUniform();
        const outSlice = outIsF16
          ? { buffer: this._gpuScratchOutBuf, offset: 0, size: align4(out0.numel * 4) }
          : { buffer: this._gpuArenaBuf, offset: out0.offset, size: align4(out0.size) };
        const bg = this._makeKernelBindGroup(
          uRec.uBuf,
          this._gpuScratchInBuf,
          qwBuf,
          scalesBuf,
          zerosBuf,
          biasBuf,
          outSlice,
        );
        const step = {
          kind: "kernel",
          copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
          pipeline: rt._pipelines.w8_linear,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const outS = this._activeShapes.get(out0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            const N = outS[outS.length - 1];
            const groupSize = Number(a.group_size ?? K);
            step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
            this._writeKernelUniform(uRec, [M, N, K, groupSize, sym ? 1 : 0, flags, 0, 0]);
            step.gx = Math.max(1, Math.min(N, 32768));
            step.gy = Math.max(1, ceilDiv(M, 4));
            step.gz = Math.max(1, ceilDiv(N, 32768));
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

  _recomputeActiveShapes(advanceKv = false) {
    if (!this._shapesDirty && !(advanceKv && this._hasKvCacheOps)) return;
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
      if (activeBytes > outAlloc.size) {
        throw new Error(
          `Dynamic shape [${activeOut}] (${activeBytes}B) for tensor '${outName}' exceeds static arena capacity (${outAlloc.size}B)`,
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

    const scratchBytes = [this._gpuScratchInBuf, this._gpuScratchOutBuf, this._gpuBasisTmpBuf,
      this._gpuFwhtTmpBuf, this._gpuLrqTmpBuf, this._gpuFfnTmp0Buf, this._gpuFfnTmp1Buf]
      .reduce((bytes, buf) => bytes + (buf?.size ?? 0), 0);
    return {
      backend: this.backend,
      device_name: this.deviceName,
      arena_bytes: this._plan.arenaBytes,
      scratch_bytes: scratchBytes,
      naive_bytes: this._plan.naiveBytes,
      weight_bytes: this._safetensors.totalBytes,
      repacked_bytes: 0,
      num_ops: this._plan.numOps,
      ops_before: this._plan.numOps,
      ops_after: this._plan.numOps,
      num_tensors: this._plan.numTensors,
      num_slots: this._plan.numSlots,
      zero_copy_reshapes: 0,
      fused_residual_rms: 0,
      fused_swiglu: 0,
      fused_horiz_linears: 0,
      gpu_ops_dispatched: this._plan.numOps,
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

    this._gpuOutputRawCache.clear();
    if (deviceState) {
      this._gpuStateInputs.set(name, { src: src.buffer, offset: alloc.offset, bytes: align4(src.length * alloc.elemBytes) });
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

  async _runChecked(deviceStates) {
    this._running = true;
    this._runAllocCount = 0;
    this._readbackBytes = 0;
    this._gpuOutputRawCache.clear();
    try {
      await checkedGPU(this._webgpu.device, () => {
        if (this._shapesDirty || this._hasKvCacheOps) this._recomputeActiveShapes(true);
        return this._runWebGPU(deviceStates);
      });
    } catch (error) {
      this._gpuOutputRawCache.clear();
      this._invalidState = this._hasKvCacheOps || Boolean(deviceStates?.size);
      this._shapesDirty = true;
      throw error;
    } finally {
      this._running = false;
      if (this._destroyPending) this.destroy();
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
    this._gpuOutputRawCache.clear();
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

  // A mapped GPU output is already a standalone copy. Bundle calls can
  // return it directly, as later submissions always create fresh arrays.
  _rawOutput(name) {
    if (this.backend === "wasm") return this._readWasmOutput(name);
    const cached = this._gpuOutputRawCache.get(name);
    if (!cached) {
      throw new Error(`Output '${name}' not ready; await session.run() first`);
    }
    return cached;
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
      const enc = new TextEncoder();
      const allocs = [];
      const allocBytes = (n) => {
        const p = ex.kiri_wasm_alloc(Math.max(8, n)) >>> 0;
        if (!p) throw new Error(`kiri_wasm_alloc(${n}) failed in generate()`);
        allocs.push(p);
        return p;
      };
      const writeCStr = (s) => {
        const b = enc.encode(s);
        const p = allocBytes(b.byteLength + 1);
        const heap = new Uint8Array(this._wasm.memory.buffer);
        heap.set(b, p);
        heap[p + b.byteLength] = 0;
        return p;
      };
      try {
        const pPtr = allocBytes(prompt.length * 8);
        new BigInt64Array(this._wasm.memory.buffer, pPtr, prompt.length).set(prompt.map(BigInt));
        let sPtr = 0;
        if (stopIds.length > 0) {
          sPtr = allocBytes(stopIds.length * 8);
          new BigInt64Array(this._wasm.memory.buffer, sPtr, stopIds.length).set(stopIds.map(BigInt));
        }
        const outPtr = allocBytes(maxNewTokens * 8);
        const tokNamePtr = writeCStr(tokenInput);
        const posNamePtr = posInput ? writeCStr(posInput) : 0;
        const logNamePtr = writeCStr(logitsOutput);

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
        return Array.from(outArr, Number);
      } finally {
        for (let i = allocs.length - 1; i >= 0; i--) {
          ex.kiri_wasm_free(allocs[i]);
        }
      }
    }

    // WebGPU path: single-step autoregressive loop using lastStepOutputs readback
    const stopSet = new Set(stopIds);
    const pickToken = (logits) => {
      let bestIdx = 0;
      let bestVal = -Infinity;
      for (let i = 0; i < logits.length; i++) {
        if (logits[i] > bestVal) { bestVal = logits[i]; bestIdx = i; }
      }
      if (temperature <= 0.0) return bestIdx;
      const scores = new Float32Array(logits.length);
      let maxS = -Infinity;
      for (let i = 0; i < logits.length; i++) {
        const v = logits[i] / temperature;
        scores[i] = v;
        if (v > maxS) maxS = v;
      }
      const order = Array.from({ length: scores.length }, (_, i) => i).sort((a, b) => scores[b] - scores[a]);
      const kLim = topK > 0 ? Math.min(topK, order.length) : order.length;
      const probs = new Float64Array(kLim);
      let sum = 0.0;
      for (let i = 0; i < kLim; i++) {
        const p = Math.exp(scores[order[i]] - maxS);
        probs[i] = p;
        sum += p;
      }
      let cut = kLim;
      if (topP > 0.0 && topP < 1.0 && sum > 0.0) {
        let acc = 0.0;
        let newSum = 0.0;
        for (let i = 0; i < kLim; i++) {
          acc += probs[i];
          newSum += probs[i];
          if (acc >= topP * sum) { cut = i + 1; break; }
        }
        sum = newSum;
      }
      let r = Math.random() * sum;
      let acc = 0.0;
      for (let i = 0; i < cut; i++) {
        acc += probs[i];
        if (r <= acc) return order[i];
      }
      return order[cut - 1];
    };

    const runStep = async (tok, pos) => {
      const tokAlloc = this._plan.allocations.get(tokenInput);
      const tokShape = Array(tokAlloc.shape.length).fill(1);
      this.setInput(tokenInput, [tok], tokShape);
      if (posInput) {
        const pAlloc = this._plan.allocations.get(posInput);
        this.setInput(posInput, [pos], Array(pAlloc.shape.length).fill(1));
      }
      await this.run({ outputs: [logitsOutput], lastStepOutputs: [logitsOutput] });
      return this.getOutput(logitsOutput);
    };

    let lastLogits = null;
    for (let i = 0; i < prompt.length; i++) {
      lastLogits = await runStep(prompt[i], i);
    }
    const generated = [];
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
      this._gpuStateInputs.clear();
      this._gpuOutputRawCache.clear();
      this._gpuCompiledOps.length = 0;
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

  async _runWebGPU(deviceStates) {
    const device = this._webgpu.device;
    const encoder = device.createCommandEncoder({ label: "kiri_graph_run" });
    for (const { src, offset, bytes } of this._gpuStateInputs.values()) {
      encoder.copyBufferToBuffer(src, 0, this._gpuArenaBuf, offset, bytes);
    }
    this._gpuStateInputs.clear();

    for (const step of this._gpuCompiledOps) {
      if (step.skip?.()) continue;
      if (step.copyIn) {
        encoder.copyBufferToBuffer(
          this._gpuArenaBuf,
          step.copyIn.srcOffset,
          this._gpuScratchInBuf,
          0,
          step.copyIn.size,
        );
      }
      const pass = encoder.beginComputePass();
      pass.setPipeline(step.pipeline);
      pass.setBindGroup(0, step.bindGroup);
      pass.dispatchWorkgroups(...step.grid);
      pass.end();
    }

    // Read back only requested tensors. For FP16 odd offsets include one
    // leading half to satisfy the 4-byte copy alignment, then trim it.
    const plan = [];
    for (const [name, rb] of this._gpuOutputReadbacks) {
      if (this._requestedOutputs && !this._requestedOutputs.has(name)) continue;
      const shape = this._activeShapes.get(name);
      const activeNumel = numelOf(shape);
      if (activeNumel === 0) {
        if (deviceStates?.has(name)) deviceStates.set(name, null);
        this._gpuOutputRawCache.set(name, new RAW_ARRAYS[rb.dtype](0));
        continue;
      }
      if (deviceStates?.has(name)) {
        if (!rb.state) {
          rb.state = device.createBuffer({
            label: `kiri_state_${name}`,
            size: rb.maxBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
          });
          this._gpuOwnedBufs.push(rb.state);
          this._runAllocCount++;
        }
        encoder.copyBufferToBuffer(this._gpuArenaBuf, rb.offset, rb.state, 0, align4(activeNumel * rb.elemBytes));
        deviceStates.set(name, new DeviceState(device, rb.state, rb.dtype, shape));
        continue;
      }
      const count = this._lastStepOutputs?.has(name) ? shape.at(-1) ?? 1 : activeNumel;
      const start = (activeNumel - count) * rb.elemBytes;
      const skip = start % 4;
      const bytes = align4(skip + count * rb.elemBytes);
      encoder.copyBufferToBuffer(this._gpuArenaBuf, rb.offset + start - skip, rb.buf, 0, bytes);
      this._readbackBytes += bytes;
      plan.push({ name, rb, count, bytes, skip });
    }
    device.queue.submit([encoder.finish()]);
    if (!plan.length) await device.queue.onSubmittedWorkDone();
    // Drain *all* mappings on failure before releasing the run lock.
    const reads = await Promise.allSettled(plan.map(async ({ name, rb, count, bytes, skip }) => {
      await rb.buf.mapAsync(GPUMapMode.READ, 0, bytes);
      try {
        const mapped = rb.buf.getMappedRange(0, bytes);
        return [name, new RAW_ARRAYS[rb.dtype](mapped, skip, count).slice()];
      } finally {
        rb.buf.unmap();
      }
    }));
    for (const read of reads) {
      if (read.status === "rejected") throw read.reason;
      this._gpuOutputRawCache.set(...read.value);
    }
  }
}

export { KIRI_DT, KIRI_U_MODE };
