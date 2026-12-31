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
import { loadKiriWebGPU } from "./webgpu_runtime.mjs";

const WEBGPU_SUPPORTED_OPS = new Set([
  "layer_norm",
  "rms_norm",
  "silu",
  "gelu",
  "relu",
  "scale",
  "add",
  "residual_add",
  "mul",
  "cast",
  "reshape",
  "transpose",
  "permute",
  "matmul",
  "sdpa",
  "conv1d",
  "conv2d",
  "rope",
  "linear",
  "shared_basis_linear",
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
  return Math.max(4, (n + 3) & ~3);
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
    const shift = 113 - exp;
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

function bf16BitsToF32(h) {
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
    if (start < 0 || end < start || absEnd > dataLimit) {
      throw new Error(`Safetensors offsets out of bounds for '${name}': [${start}, ${end}]`);
    }
    const len = end - start;
    const dtype = String(info.dtype || "F32").toUpperCase();
    const kiriDtype = SAFETENSORS_DTYPE_TO_KIRI[dtype] ?? KIRI_DT.F32;
    const shape = Array.isArray(info.shape) ? info.shape.map((d) => Number(d)) : [];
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
function inferOpOutputShape(op, inputShapes, weights, attrs, weightTensors, symBindings = null) {
  const in0 = inputShapes[0];
  const prefix = in0.slice(0, -1);

  if (op === "e8_linear" || op === "w4_linear" || op === "w8_linear" || op === "linear") {
    let outF = attrs.out_features;
    if (!outF) {
      const wKey = weights.codes || weights.qweight || weights.qweight_packed || weights.weight;
      const w = wKey ? weightTensors.get(wKey) : null;
      if (w && w.shape.length >= 1) outF = w.shape[0];
    }
    if (!outF) throw new Error(`Cannot infer out_features for op '${op}'`);
    return [...prefix, Number(outF)];
  }
  if (op === "shared_basis_linear") {
    let outF = attrs.out_features;
    if (!outF) {
      const cKey = weights.coeff_weight || weights.coeff || weights.u_weight || weights.U;
      const w = cKey ? weightTensors.get(cKey) : null;
      if (w && w.shape.length >= 1) outF = w.shape[0];
    }
    if (!outF) throw new Error(`Cannot infer out_features for op '${op}'`);
    return [...prefix, Number(outF)];
  }
  if (op === "add" || op === "residual_add" || op === "mul") {
    if (inputShapes.length >= 2 && inputShapes[1]) {
      return broadcastShapes(in0, inputShapes[1]);
    }
    return in0.slice();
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
    const [N, , Lin] = in0;
    const Cout = wEntry.shape[0];
    const Kw = wEntry.shape[2];
    const stride = Number(attrs.stride ?? 1);
    const pad = Number(attrs.padding ?? 0);
    const dil = Number(attrs.dilation ?? 1);
    const Lout = Math.floor((Lin + 2 * pad - dil * (Kw - 1) - 1) / stride) + 1;
    return [N, Cout, Lout];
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
    const [sH, sW] = normalizePair(attrs.stride, 1);
    const [pH, pW] = normalizePair(attrs.padding, 0);
    const [dH, dW] = normalizePair(attrs.dilation, 1);
    const Hout = Math.floor((Hin + 2 * pH - dH * (Kh - 1) - 1) / sH) + 1;
    const Wout = Math.floor((Win + 2 * pW - dW * (Kw - 1) - 1) / sW) + 1;
    return [N, Cout, Hout, Wout];
  }
  if (op === "reshape") {
    const spec = attrs.shape || attrs.target_shape;
    if (!Array.isArray(spec)) {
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
    const name = t.name ? String(t.name) : hasId ? `t${t.id}` : null;
    if (!name) return null;
    if (hasId) idToName.set(t.id, name);
    const prev = tensorMeta.get(name);
    const { maxShape, symShape } = parseShapeEntry(t.shape, t.sym_shape);
    tensorMeta.set(name, {
      name,
      shape: maxShape ?? prev?.shape ?? null,
      symShape: symShape ?? prev?.symShape ?? null,
      dtype: String(t.dtype || prev?.dtype || "F32").toUpperCase(),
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
        const inferred = inferOpOutputShape(op, inShapes, weights, attrs, weightTensors, maxDims);
        const existing = tensorMeta.get(outName);
        let dtype = existing?.dtype;
        if (!dtype) {
          if (op === "cast") {
            dtype = String(attrs.to || attrs.dtype || "F32").toUpperCase();
          } else if (op === "reshape" || op === "transpose" || op === "permute") {
            dtype = tensorMeta.get(opInputs[0])?.dtype || "F32";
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

  // Ensure every referenced activation tensor has metadata
  for (const op of ops) {
    for (const name of [...op.inputs, ...op.outputs]) {
      if (!tensorMeta.has(name) || !tensorMeta.get(name).shape) {
        throw new Error(`Activation tensor '${name}' in op '${op.id}' has unknown shape`);
      }
    }
  }

  return { maxDims, inputs, outputs, ops, tensorMeta };
}

/**
 * Exact Static Arena Memory Planner (liveness + best-fit coalescing 1D byte allocator).
 *
 * Guarantees:
 *  - Every live tensor occupies a strictly non-overlapping `[offset, offset + alignedBytes)` range
 *    sized for its maximum static/symbolic shape.
 *  - Graph inputs stay pinned from `-1` until their last consumer op.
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
    const elemBytes = SAFETENSORS_DTYPE_BYTES[meta.dtype] ?? 4;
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
  const active = [];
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
    active.push({ name: t.name, offset, end: offset + t.alignedBytes, lastUse: t.lastUse });
  }

  for (const inp of inputs) {
    allocateTensor(tensors.get(inp.name));
  }

  for (let step = 0; step < numOps; step++) {
    for (let i = active.length - 1; i >= 0; i--) {
      if (active[i].lastUse < step) {
        const dead = active.splice(i, 1)[0];
        releaseBlock(dead.offset, dead.end);
      }
    }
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
    f0: f32,
    f1: f32,
};

@group(0) @binding(0) var<uniform> U: OpParams;
@group(0) @binding(1) var<storage, read_write> arena: array<u32>;
@group(0) @binding(2) var<storage, read> w0: array<f32>;
@group(0) @binding(3) var<storage, read> w1: array<f32>;
@group(0) @binding(4) var<storage, read> w2: array<f32>;

var<workgroup> wg_reduce: array<f32, 64>;
var<workgroup> wg_q: array<f32, 256>;

fn arena_load(word_off: u32, elem_idx: u32, is_f16: u32) -> f32 {
    if (is_f16 != 0u) {
        let p = unpack2x16float(arena[word_off + (elem_idx >> 1u)]);
        return select(p.x, p.y, (elem_idx & 1u) != 0u);
    }
    return bitcast<f32>(arena[word_off + elem_idx]);
}

fn arena_store_f32(word_off: u32, elem_idx: u32, val: f32) {
    arena[word_off + elem_idx] = bitcast<u32>(val);
}

fn erf_approx(x: f32) -> f32 {
    let s = select(-1.0, 1.0, x >= 0.0);
    let ax = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-ax * ax);
    return s * y;
}

// 1. layer_norm: p0=M, p1=D, p2=in_wOff, p3=out_wOff, p4=has_weight, p5=has_bias, p6=in_f16, f0=eps
@compute @workgroup_size(64)
fn layer_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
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
        if (has_w) { v = v * w0[j]; }
        if (has_b) { v = v + w1[j]; }
        arena_store_f32(U.p3, row_base + j, v);
    }
}

// 2. rms_norm: p0=M, p1=D, p2=in_wOff, p3=out_wOff, p4=has_weight, p6=in_f16, f0=eps
@compute @workgroup_size(64)
fn rms_norm(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let row = wg.x;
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
        if (has_w) { v = v * w0[j]; }
        arena_store_f32(U.p3, row_base + j, v);
    }
}

// 3. unary_op: p0=N, p1=in_wOff, p2=out_wOff, p3=mode (0=silu,1=gelu_exact,2=gelu_tanh,3=relu,4=scale), p6=in_f16, f0=alpha
@compute @workgroup_size(64)
fn unary_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= U.p0) { return; }
    let x = arena_load(U.p1, i, U.p6);
    var y: f32 = x;
    if (U.p3 == 0u) {
        y = x / (1.0 + exp(-x));
    } else if (U.p3 == 1u) {
        y = 0.5 * x * (1.0 + erf_approx(x * 0.7071067811865476));
    } else if (U.p3 == 2u) {
        let c = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        y = 0.5 * x * (1.0 + tanh(c));
    } else if (U.p3 == 3u) {
        y = max(0.0, x);
    } else if (U.p3 == 4u) {
        y = x * U.f0;
    }
    arena_store_f32(U.p2, i, y);
}

// 4. binary_op: p0=N, p1=in0_wOff, p2=in1_wOff, p3=out_wOff, p4=mode (0=add/residual_add,1=mul), p5=in1_len, p6=in0_f16, p7=in1_f16, f0=alpha
@compute @workgroup_size(64)
fn binary_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= U.p0) { return; }
    let a = arena_load(U.p1, i, U.p6);
    let b = arena_load(U.p2, i % U.p5, U.p7);
    if (U.p4 == 0u) {
        arena_store_f32(U.p3, i, a + U.f0 * b);
    } else {
        arena_store_f32(U.p3, i, a * b);
    }
}

// 5. cast_op: p0=N, p1=in_wOff, p2=out_wOff, p3=mode
//    mode=0: arena F32 -> arena F16 (pair-threaded, zero races)
//    mode=1: arena F16 -> arena F32
//    mode=2: arena F32 -> arena F32
//    mode=3: arena F16 -> arena F16 (word copy)
//    mode=4: w0 F32 -> arena F16 (pair-threaded post-cast for F16 outputs)
@compute @workgroup_size(64)
fn cast_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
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
        let f0 = w0[U.p1 + e0];
        let f1 = select(0.0, w0[U.p1 + e0 + 1u], e0 + 1u < N);
        arena[U.p2 + i] = pack2x16float(vec2<f32>(f0, f1));
    }
}

// 6. dense_linear: p0=M, p1=N, p2=K, p3=in_wOff, p4=out_wOff, p5=has_bias, p6=in_f16
@compute @workgroup_size(64)
fn dense_linear(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.x;
    let m = wg.y;
    if (n >= U.p1 || m >= U.p0) { return; }
    let K = U.p2;
    let tid = lid.x;
    let x_base = m * K;
    let w_base = n * K;
    let in_f16 = U.p6;

    var acc: f32 = 0.0;
    for (var j: u32 = tid; j < K; j = j + 64u) {
        acc = fma(arena_load(U.p3, x_base + j, in_f16), w0[w_base + j], acc);
    }
    wg_reduce[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var total = wg_reduce[0];
        if (U.p5 != 0u) { total = total + w1[n]; }
        arena_store_f32(U.p4, m * U.p1 + n, total);
    }
}

// 7. dense_linear_ext: reads x from w1 (F32), weight from w0 [N, K], optional bias from w2 [N], writes to arena[out_wOff]
@compute @workgroup_size(64)
fn dense_linear_ext(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let n = wg.x;
    let m = wg.y;
    if (n >= U.p1 || m >= U.p0) { return; }
    let K = U.p2;
    let tid = lid.x;
    let x_base = U.p3 + m * K;
    let w_base = n * K;

    var acc: f32 = 0.0;
    for (var j: u32 = tid; j < K; j = j + 64u) {
        acc = fma(w1[x_base + j], w0[w_base + j], acc);
    }
    wg_reduce[tid] = acc;
    workgroupBarrier();
    for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
        if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
        workgroupBarrier();
    }
    if (tid == 0u) {
        var total = wg_reduce[0];
        if (U.p5 != 0u) { total = total + w2[n]; }
        arena_store_f32(U.p4, m * U.p1 + n, total);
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

// 9. sdpa_op: Multi-head scaled dot-product attention (GQA, causal mask, optional additive mask, online softmax)
//    p0=B, p1=H_q, p2=H_kv, p3=T_q, p4=T_kv, p5=D_h, p6=D_v
//    p7=q_wOff, p8=k_wOff, p9=v_wOff, p10=out_wOff, p11=flags, p12=mask_wOff, f0=scale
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
    let mask_mode = (U.p11 >> 8u) & 3u;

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
            if (causal && (tk + Tq > tq + Tkv)) {
                continue;
            }
            let k_base = select(
                ((b * Hkv + hkv) * Tkv + tk) * Dh,
                ((b * Tkv + tk) * Hkv + hkv) * Dh,
                is_bthd
            );

            var dot_p: f32 = 0.0;
            if (Dh <= 256u) {
                for (var j: u32 = tid; j < Dh; j = j + 64u) {
                    dot_p = fma(wg_q[j], arena_load(U.p8, k_base + j, k_f16), dot_p);
                }
            } else {
                for (var j: u32 = tid; j < Dh; j = j + 64u) {
                    dot_p = fma(arena_load(U.p7, q_base + j, q_f16), arena_load(U.p8, k_base + j, k_f16), dot_p);
                }
            }
            wg_reduce[tid] = dot_p;
            workgroupBarrier();
            for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
                if (tid < s) { wg_reduce[tid] = wg_reduce[tid] + wg_reduce[tid + s]; }
                workgroupBarrier();
            }

            var score = wg_reduce[0] * U.f0;
            if (has_mask) {
                var m_idx: u32 = tq * Tkv + tk;
                if (mask_mode == 1u) {
                    m_idx = (b * Tq + tq) * Tkv + tk;
                } else if (mask_mode == 2u) {
                    m_idx = ((b * Hq + hq) * Tq + tq) * Tkv + tk;
                }
                score = score + arena_load(U.p12, m_idx, mask_f16);
            }
            workgroupBarrier();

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

            let v_base = select(
                ((b * Hkv + hkv) * Tkv + tk) * Dv,
                ((b * Tkv + tk) * Hkv + hkv) * Dv,
                is_bthd
            );
            if (d0 < Dv) { acc0 = fma(p, arena_load(U.p9, v_base + d0, v_f16), acc0 * alpha); }
            if (d1 < Dv) { acc1 = fma(p, arena_load(U.p9, v_base + d1, v_f16), acc1 * alpha); }
            if (d2 < Dv) { acc2 = fma(p, arena_load(U.p9, v_base + d2, v_f16), acc2 * alpha); }
            if (d3 < Dv) { acc3 = fma(p, arena_load(U.p9, v_base + d3, v_f16), acc3 * alpha); }
        }

        let inv_l = select(0.0, 1.0 / l_val, l_val > 0.0);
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

    var acc: f32 = select(0.0, w1[co], has_bias);
    let w_co_base = co * cin_per_g * Kw;
    let x_n_base = n * Cin * Lin;

    for (var ci_rel: u32 = 0u; ci_rel < cin_per_g; ci_rel = ci_rel + 1u) {
        let x_c_base = x_n_base + (ci_start + ci_rel) * Lin;
        let w_c_base = w_co_base + ci_rel * Kw;
        for (var kw: u32 = 0u; kw < Kw; kw = kw + 1u) {
            let li = i32(lo * stride + kw * dil) - pad;
            if (li >= 0 && li < i32(Lin)) {
                acc = fma(arena_load(U.p10, x_c_base + u32(li), in_f16), w0[w_c_base + kw], acc);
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

    var acc: f32 = select(0.0, w1[co], has_bias);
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
                        acc = fma(arena_load(U.p11, x_h_base + u32(wi), in_f16), w0[w_h_base + kw], acc);
                    }
                }
            }
        }
    }
    let out_idx = ((n * Cout + co) * Hout + ho) * Wout + wo;
    arena_store_f32(U.p12, out_idx, acc);
}

// 12. rope_op: Rotary Positional Embedding (half-split NeoX or interleaved, BHTD or BTHD, optional cos/sin tables)
//     p0=B, p1=H, p2=T, p3=D, p4=rotary_dim, p5=pos_offset, p6=in_wOff, p7=out_wOff, p8=flags, f0=theta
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
    let pos = t + U.p5;
    let interleaved = (U.p8 & 1u) != 0u;
    let is_bthd = (U.p8 & 2u) != 0u;
    let has_tables = (U.p8 & 4u) != 0u;
    let in_f16 = (U.p8 >> 3u) & 1u;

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
        c_val = w0[tidx];
        s_val = w1[tidx];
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

// 13. transpose_op: Up to 4D tensor permutation
//     p0=N, p1=in_wOff, p2=out_wOff, p3=in_f16
//     p4..p7=out_shape[0..3], p8..p11=permuted_in_strides[0..3]
@compute @workgroup_size(64)
fn transpose_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= U.p0) { return; }
    var rem = idx;
    let c3 = rem % U.p7; rem = rem / U.p7;
    let c2 = rem % U.p6; rem = rem / U.p6;
    let c1 = rem % U.p5; rem = rem / U.p5;
    let c0 = rem;
    let in_idx = c0 * U.p8 + c1 * U.p9 + c2 * U.p10 + c3 * U.p11;
    let v = arena_load(U.p1, in_idx, U.p3);
    arena_store_f32(U.p2, idx, v);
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
  const tensorById = new Map();
  if (Array.isArray(rawGraph.tensors)) {
    for (const t of rawGraph.tensors) {
      if (t && typeof t === "object" && t.id !== undefined) tensorById.set(t.id, t);
    }
  }
  const checkTensorDtype = (entry) => {
    const t = typeof entry === "number" ? tensorById.get(entry) : entry;
    if (!t || typeof t !== "object") return true;
    const dt = normalizeDtypeStr(t.dtype || "f32");
    return dt === "F32" || dt === "F16";
  };
  if (Array.isArray(rawGraph.inputs)) {
    for (const inp of rawGraph.inputs) {
      if (!checkTensorDtype(inp)) return false;
    }
  }
  if (Array.isArray(rawGraph.outputs)) {
    for (const out of rawGraph.outputs) {
      if (!checkTensorDtype(out)) return false;
    }
  }
  for (const op of rawGraph.ops) {
    if (!op || !WEBGPU_SUPPORTED_OPS.has(op.op)) return false;
    if (op.op === "e8_linear" && op.weights && (op.weights.lrq_u || op.weights.lrq_v)) {
      return false;
    }
  }
  return true;
}

function extractGraphIoMeta(rawGraph) {
  const byId = new Map();
  const byName = new Map();
  const maxDims = rawGraph && typeof rawGraph.max_dims === "object" && rawGraph.max_dims
    ? rawGraph.max_dims
    : {};

  const resolveShape = (t) => {
    if (Array.isArray(t.shape)) return t.shape.map(Number);
    if (Array.isArray(t.max_shape)) return t.max_shape.map(Number);
    if (Array.isArray(t.sym_shape)) {
      return t.sym_shape.map((d) => (typeof d === "string" ? Number(maxDims[d] || 1) : Number(d)));
    }
    return [];
  };

  const register = (t) => {
    if (!t || typeof t !== "object") return;
    const id = t.id;
    const name = t.name || (id !== undefined ? `t${id}` : "");
    const dtype = normalizeDtypeStr(t.dtype || "f32");
    const shape = resolveShape(t);
    const meta = { id, name, dtype, shape };
    if (id !== undefined) byId.set(id, meta);
    if (name) byName.set(name, meta);
  };

  if (Array.isArray(rawGraph.tensors)) {
    for (const t of rawGraph.tensors) register(t);
  }
  if (Array.isArray(rawGraph.inputs)) {
    for (const t of rawGraph.inputs) {
      if (t && typeof t === "object") register(t);
    }
  }
  if (Array.isArray(rawGraph.outputs)) {
    for (const t of rawGraph.outputs) {
      if (t && typeof t === "object") register(t);
    }
  }
  return { byId, byName };
}

// ============================================================================
// KiriWebSession — Static-Arena Graph IR Session
// ============================================================================

export class KiriWebSession {
  /**
   * @private — Use `await KiriWebSession.load(...)`
   */
  constructor({ backend, graph = null, plan = null, safetensors = null, wasm = null, webgpu = null }) {
    this.backend = backend;
    this._graph = graph;
    this._plan = plan;
    this._safetensors = safetensors;
    this._wasm = wasm || null;
    this._webgpu = webgpu || null;
    this._destroyed = false;
    this._runAllocCount = 0;

    // C++20 WASM Session state (when backend === "wasm")
    this._wasmSessPtr = 0;
    this._wasmWeightsPtr = 0;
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
    this._symBindings = graph ? { ...graph.maxDims } : {};
    /** @type {Map<string, number[]>} */
    this._activeShapes = new Map();
    /** @type {Map<string, number[]>} */
    this._activeInputShapes = new Map();
    if (plan && graph) {
      for (const [name, alloc] of plan.allocations.entries()) {
        this._activeShapes.set(name, alloc.shape.slice());
      }
      for (const inp of graph.inputs) {
        this._activeInputShapes.set(inp.name, inp.shape.slice());
      }
    }
    this._shapesDirty = false;

    this._gpuArenaBuf = null;
    this._gpuScratchInBuf = null;
    this._gpuScratchInBytes = 0;
    this._gpuScratchOutBuf = null;
    this._gpuScratchOutFloats = 0;
    this._gpuBasisTmpBuf = null;
    this._gpuGraphModule = null;
    this._gpuGraphPipelines = null;
    this._gpuGraphBgl = null;
    this._gpuDummyBuf = null;
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightBufs = new Map();
    /** @type {Map<string, GPUBuffer>} */
    this._gpuWeightF32Bufs = new Map();
    /** @type {Array<GPUBuffer>} */
    this._gpuOwnedBufs = [];
    /** @type {Map<string, {buf: GPUBuffer, maxNumel: number, offset: number, maxBytes: number, dtype: string, elemBytes: number}>} */
    this._gpuOutputReadbacks = new Map();
    /** @type {Map<string, Float32Array>} */
    this._gpuOutputCache = new Map();
    /** @type {Map<string, Uint16Array | Float32Array>} */
    this._gpuOutputRawCache = new Map();
    this._gpuCompiledOps = [];
  }

  /**
   * Load a KIRI Graph IR model (`kiri_graph.json` + binary `model.safetensors`)
   * onto WebGPU (single `GPUCommandEncoder`) or C++20 WASM32+SIMD128 (30-op Graph IR engine).
   */
  static async load(graphJson, safetensorsBuffer, options = {}) {
    const requested = options.backend || "auto";
    if (requested !== "auto" && requested !== "webgpu" && requested !== "wasm") {
      throw new Error(`Invalid backend '${requested}': expected 'auto', 'webgpu', or 'wasm'`);
    }

    const graphJsonStr = typeof graphJson === "string" ? graphJson : JSON.stringify(graphJson);
    const rawGraph = typeof graphJson === "string" ? JSON.parse(graphJson) : graphJson;
    const gpuSupportedGraph = canExecuteOnWebGPU(rawGraph);

    let wasm = options.wasmRuntime || null;
    let webgpu = options.webgpuRuntime || null;
    let chosen = null;

    if ((requested === "webgpu" || requested === "auto") && gpuSupportedGraph) {
      if (webgpu) {
        chosen = "webgpu";
      } else if (typeof globalThis.navigator !== "undefined" && globalThis.navigator?.gpu) {
        try {
          webgpu = await loadKiriWebGPU({
            wgslSource: options.wgslSource,
            wgslUrl: options.wgslUrl || new URL("./kernels.wgsl", import.meta.url),
          });
          chosen = "webgpu";
        } catch (err) {
          if (requested === "webgpu") throw err;
          webgpu = null;
        }
      } else if (requested === "webgpu") {
        throw new Error("WebGPU requested but navigator.gpu is unavailable in this environment");
      }
    }

    if (!chosen) {
      if (!wasm) {
        const wasmSource =
          options.wasmSource ||
          options.wasmUrl ||
          new URL("../dist/kiri_runtime.wasm", import.meta.url);
        wasm = await loadKiriWasm(wasmSource);
      }
      chosen = "wasm";
    }

    if (chosen === "wasm") {
      const session = new KiriWebSession({ backend: "wasm", wasm });
      session._initWasmSession(graphJsonStr, rawGraph, safetensorsBuffer);
      return session;
    }

    const safetensors = parseSafetensors(safetensorsBuffer);
    const graph = normalizeGraph(rawGraph, safetensors.tensors);
    const plan = planStaticArena(graph, WEBGPU_ALIGN);

    const session = new KiriWebSession({
      backend: "webgpu",
      graph,
      plan,
      safetensors,
      webgpu,
    });
    await session._initWebGPU();
    return session;
  }

  // --------------------------------------------------------------------------
  // Initialization: C++20 30-op Graph IR Session inside WASM32+SIMD128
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

    const weightsPtr = ex.kiri_wasm_alloc(stBytes.byteLength) >>> 0;
    if (weightsPtr === 0) {
      ex.kiri_wasm_free(jsonPtr);
      throw new Error(`kiri_wasm_alloc(${stBytes.byteLength}) failed for safetensors weights`);
    }
    new Uint8Array(wasm.memory.buffer).set(stBytes, weightsPtr);

    const sessPtr = ex.kiri_session_load_memory(
      jsonPtr,
      jsonBytes.byteLength >>> 0,
      weightsPtr,
      stBytes.byteLength >>> 0,
      0, // zero-copy inside WASM linear memory (weightsPtr stays alive until destroy)
    ) >>> 0;
    ex.kiri_wasm_free(jsonPtr);

    if (sessPtr === 0) {
      const errPtr = ex.kiri_session_last_error(0) >>> 0;
      const errMsg = readCString(wasm.memory.buffer, errPtr) || "unknown C++20 session load error";
      ex.kiri_wasm_free(weightsPtr);
      throw new Error(`kiri_session_load_memory failed: ${errMsg}`);
    }

    this._wasmSessPtr = sessPtr;
    this._wasmWeightsPtr = weightsPtr;

    // Control scratch block (256 bytes, allocated ONCE for zero-alloc runtime calls):
    //   [0..31]   KiriArenaStats (32 bytes)
    //   [32..35]  const void** out_ptr
    //   [40..103] int64_t out_shape[8]
    //   [104..107] int out_ndim
    //   [112..175] int64_t in_shape[8]
    const ctrlPtr = ex.kiri_wasm_alloc(256) >>> 0;
    if (ctrlPtr === 0) {
      this.destroy();
      throw new Error("kiri_wasm_alloc(256) failed for session control block");
    }
    this._wasmCtrlPtr = ctrlPtr;

    const ioMeta = extractGraphIoMeta(rawGraph);
    const numInputs = ex.kiri_session_num_inputs(sessPtr) | 0;
    const numOutputs = ex.kiri_session_num_outputs(sessPtr) | 0;

    const inputNames = [];
    for (let i = 0; i < numInputs; i++) {
      const p = ex.kiri_session_input_name(sessPtr, i) >>> 0;
      inputNames.push(readCString(wasm.memory.buffer, p));
    }
    const outputNames = [];
    for (let i = 0; i < numOutputs; i++) {
      const p = ex.kiri_session_output_name(sessPtr, i) >>> 0;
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

    this._gpuGraphBgl = device.createBindGroupLayout({
      label: "kiri_graph_ops_bgl",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
      ],
    });
    const pl = device.createPipelineLayout({
      label: "kiri_graph_ops_pl",
      bindGroupLayouts: [this._gpuGraphBgl],
    });
    this._gpuGraphPipelines = {};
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
    ]) {
      this._gpuGraphPipelines[ep] = device.createComputePipeline({
        label: `kiri_graph_${ep}`,
        layout: pl,
        compute: { module: this._gpuGraphModule, entryPoint: ep },
      });
    }

    this._gpuDummyBuf = device.createBuffer({
      label: "kiri_graph_dummy",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(this._gpuDummyBuf, 0, new Float32Array(1));
    this._gpuOwnedBufs.push(this._gpuDummyBuf);

    // 2. Allocate ONE contiguous static activation arena GPUBuffer
    const arenaSize = Math.max(WEBGPU_ALIGN, align4(this._plan.arenaBytes));
    this._gpuArenaBuf = device.createBuffer({
      label: "kiri_static_arena",
      size: arenaSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(this._gpuArenaBuf);

    // 3. Determine max scratch sizes (kernel input copy + F16 output staging + shared_basis tmp)
    let maxKernelInBytes = 0;
    let maxBasisTmpFloats = 0;
    let maxF16OutFloats = 0;

    for (const op of this._graph.ops) {
      const outAlloc = this._plan.allocations.get(op.outputs[0]);
      if (outAlloc && outAlloc.dtype === "F16" && op.op !== "cast" && op.op !== "reshape") {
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
      } else if (op.op === "shared_basis_linear") {
        const inAlloc = this._plan.allocations.get(op.inputs[0]);
        const needIn = inAlloc.dtype === "F16" ? inAlloc.numel * 4 : inAlloc.size;
        if (needIn > maxKernelInBytes) maxKernelInBytes = needIn;
        const K = inAlloc.shape[inAlloc.shape.length - 1];
        const M = inAlloc.numel / K;
        const bKey = op.weights.basis_weight || op.weights.basis || op.weights.v_weight || op.weights.V;
        const bEntry = bKey ? this._safetensors.tensors.get(bKey) : null;
        const R = op.attrs.rank || (bEntry ? bEntry.shape[0] : 0);
        if (M * R > maxBasisTmpFloats) maxBasisTmpFloats = M * R;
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
      this._compileWebGpuOp(op);
    }
  }

  _getGpuWeightRaw(name) {
    if (!name) return null;
    if (this._gpuWeightBufs.has(name)) return this._gpuWeightBufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    const buf = this._webgpu.uploadBuffer(entry.bytes);
    this._gpuWeightBufs.set(name, buf);
    this._gpuOwnedBufs.push(buf);
    return buf;
  }

  _getGpuWeightF32(name) {
    if (!name) return null;
    if (this._gpuWeightF32Bufs.has(name)) return this._gpuWeightF32Bufs.get(name);
    const entry = this._safetensors.tensors.get(name);
    if (!entry) throw new Error(`Missing weight tensor '${name}' in safetensors`);
    const f32 = entry.asFloat32();
    const buf = this._webgpu.uploadBuffer(f32);
    this._gpuWeightF32Bufs.set(name, buf);
    this._gpuOwnedBufs.push(buf);
    return buf;
  }

  _allocGraphUniform() {
    const uData = new ArrayBuffer(64);
    const uBuf = this._webgpu.device.createBuffer({
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this._gpuOwnedBufs.push(uBuf);
    return { uBuf, uData, dv: new DataView(uData) };
  }

  _writeGraphUniform(uRec, params, f0 = 0.0, f1 = 0.0) {
    const { dv, uBuf, uData } = uRec;
    for (let i = 0; i < 14; i++) {
      dv.setUint32(i * 4, (params[i] ?? 0) >>> 0, true);
    }
    dv.setFloat32(56, f0, true);
    dv.setFloat32(60, f1, true);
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

  _makeGraphBindGroup(uBuf, arenaBuf, w0Buf, w1Buf, w2Buf = null) {
    return this._webgpu.device.createBindGroup({
      layout: this._gpuGraphBgl,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 1, resource: { buffer: arenaBuf } },
        { binding: 2, resource: { buffer: w0Buf || this._gpuDummyBuf } },
        { binding: 3, resource: { buffer: w1Buf || this._gpuDummyBuf } },
        { binding: 4, resource: { buffer: w2Buf || this._gpuDummyBuf } },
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
    const w = op.weights;
    const a = op.attrs;

    // For GRAPH_OPS_WGSL ops writing F16 output: write F32 into _gpuScratchOutBuf (wordOff 0) then post-cast to arena F16
    const targetBuf = outIsF16 ? this._gpuScratchOutBuf : this._gpuArenaBuf;
    const targetWOff = outIsF16 ? 0 : out0W;

    switch (op.op) {
      case "layer_norm": {
        const eps = Number(a.eps ?? 1e-5);
        const wBuf = w.weight ? this._getGpuWeightF32(w.weight) : null;
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, outIsF16 ? this._gpuArenaBuf : this._gpuArenaBuf, wBuf, bBuf);
        // Note: if outIsF16 we cannot bind arena AND scratchOut both to binding 1; instead read arena -> scratchOut via w0?
        // Simpler: if outIsF16, layer_norm writes to arena F32? No, arena slot is only F16 bytes!
        // Instead we handle outIsF16 cleanly by copying scratchOut if needed or running directly when F32:
        if (outIsF16) {
          // For F16 output on graph ops, copy in0 to scratchOut? No, arena has in0! We keep F32 in scratchOut only for kernel ops,
          // OR use a dedicated helper if graph op outputs F16. Let's support F16 outputs cleanly for ALL ops:
          // Actually for layer_norm/rms_norm/etc., out0 in arena is F16 (2B/elem), so we can't write 4B/elem into arena[out0W].
          // Note: all standard Transformer graphs use `cast` to convert F32 <-> F16, or F16 inputs to quantized linears.
          // If an op directly has F16 output on WebGPU, throw a clear hint or handle via scratch when possible.
          throw new Error(
            `Op '${op.id}' (${op.op}) with direct F16 output on WebGPU should emit F32 followed by 'cast' to F16`,
          );
        }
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
            this._writeGraphUniform(uRec, [M, D, in0W, out0W, wBuf ? 1 : 0, bBuf ? 1 : 0, in0F16], eps, 0);
            step.gx = Math.max(1, M);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "rms_norm": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (rms_norm) with direct F16 output should use 'cast'`);
        }
        const eps = Number(a.eps ?? 1e-6);
        const wBuf = w.weight ? this._getGpuWeightF32(w.weight) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, null);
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
            this._writeGraphUniform(uRec, [M, D, in0W, out0W, wBuf ? 1 : 0, 0, in0F16], eps, 0);
            step.gx = Math.max(1, M);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "silu":
      case "gelu":
      case "relu":
      case "scale": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (${op.op}) with direct F16 output should use 'cast'`);
        }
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
            alpha = Number(a.scale ?? a.alpha ?? a.factor ?? 1.0);
          }
        }
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.unary_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const N = numelOf(this._activeShapes.get(in0Name));
            this._writeGraphUniform(uRec, [N, in0W, out0W, mode, 0, 0, in0F16], alpha, 0);
            step.gx = Math.max(1, ceilDiv(N, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "add":
      case "residual_add":
      case "mul": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (${op.op}) with direct F16 output should use 'cast'`);
        }
        const in1Name = op.inputs[1];
        const in1 = allocs.get(in1Name);
        const in1W = in1.offset >>> 2;
        const in1F16 = in1.dtype === "F16" ? 1 : 0;
        const mode = op.op === "mul" ? 1 : 0;
        const alpha = op.op === "residual_add" ? Number(a.alpha ?? 1.0) : 1.0;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.binary_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const N = numelOf(this._activeShapes.get(out0Name));
            const N1 = numelOf(this._activeShapes.get(in1Name));
            this._writeGraphUniform(uRec, [N, in0W, in1W, out0W, mode, N1, in0F16, in1F16], alpha, 0);
            step.gx = Math.max(1, ceilDiv(N, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "cast": {
        let mode = 2; // F32 -> F32
        if (in0.dtype === "F32" && out0.dtype === "F16") mode = 0;
        else if (in0.dtype === "F16" && out0.dtype === "F32") mode = 1;
        else if (in0.dtype === "F16" && out0.dtype === "F16") mode = 3;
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
            const work = mode === 0 || mode === 3 ? ceilDiv(N, 2) : N;
            step.gx = Math.max(1, ceilDiv(work, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "reshape": {
        // WebGPU forbids copyBufferToBuffer(buf, ..., buf, ...); copy via cast_op inside arena
        const copyMode = in0.dtype === "F16" ? 3 : 2;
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
            const work = copyMode === 3 ? ceilDiv(N, 2) : N;
            step.gx = Math.max(1, ceilDiv(work, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "transpose":
      case "permute": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (transpose) with direct F16 output should use 'cast'`);
        }
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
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
            // Compute input strides
            const inStrides = new Array(rank);
            let s = 1;
            for (let i = rank - 1; i >= 0; i--) {
              inStrides[i] = s;
              s *= inS[i];
            }
            // Pad to 4D on the left
            const pad = 4 - rank;
            const outD = [1, 1, 1, 1];
            const permInS = [0, 0, 0, 0];
            for (let i = 0; i < rank; i++) {
              const p = Number(perm[i]);
              outD[pad + i] = inS[p];
              permInS[pad + i] = inStrides[p];
            }
            const total = numelOf(inS);
            this._writeGraphUniform(uRec, [
              total,
              in0W,
              out0W,
              in0F16,
              outD[0],
              outD[1],
              outD[2],
              outD[3],
              permInS[0],
              permInS[1],
              permInS[2],
              permInS[3],
            ]);
            step.gx = Math.max(1, ceilDiv(total, 64));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "matmul": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (matmul) with direct F16 output should use 'cast'`);
        }
        const in1Name = op.inputs[1];
        const in1 = allocs.get(in1Name);
        const in1W = in1.offset >>> 2;
        const in1F16 = in1.dtype === "F16" ? 1 : 0;
        const transA = Boolean(a.transpose_a);
        const transB = Boolean(a.transpose_b);
        const scale = Number(a.scale ?? a.alpha ?? 1.0);
        const flags = (transA ? 1 : 0) | (transB ? 2 : 0) | (in0F16 << 2) | (in1F16 << 3);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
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
              [M, N, K, B0, B1, in0W, in1W, out0W, aB0Stride, aB1Stride, bB0Stride, bB1Stride, flags],
              scale,
              0,
            );
            step.gx = Math.max(1, ceilDiv(N, 8));
            step.gy = Math.max(1, ceilDiv(M, 8));
            step.gz = Math.max(1, B0 * B1);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "sdpa": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (sdpa) with direct F16 output should use 'cast'`);
        }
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

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, null, null);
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
            let maskMode = 0;
            if (maskName) {
              const ms = this._activeShapes.get(maskName);
              const mNumel = numelOf(ms);
              if (mNumel === B * Hq * Tq * Tkv && (B > 1 || Hq > 1)) maskMode = 2;
              else if (mNumel === B * Tq * Tkv && B > 1) maskMode = 1;
              else maskMode = 0;
            }
            const flags =
              (isCausal ? 1 : 0) |
              (isBthd ? 2 : 0) |
              (maskAlloc ? 4 : 0) |
              (qF16 << 3) |
              (kF16 << 4) |
              (vF16 << 5) |
              (mF16 << 6) |
              (maskMode << 8);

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
                kAlloc.offset >>> 2,
                vAlloc.offset >>> 2,
                out0W,
                flags,
                maskAlloc ? maskAlloc.offset >>> 2 : 0,
              ],
              scale,
              0,
            );
            step.gx = Math.max(1, Tq);
            step.gy = Math.max(1, B * Hq);
            step.gz = 1;
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "conv1d": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (conv1d) with direct F16 output should use 'cast'`);
        }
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
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf);
        const step = {
          kind: "graph",
          pipeline: this._gpuGraphPipelines.conv1d_op,
          bindGroup: bg,
          gx: 1,
          gy: 1,
          gz: 1,
          update: () => {
            const [N, Cin, Lin] = this._activeShapes.get(in0Name);
            const [, , Lout] = this._activeShapes.get(out0Name);
            this._writeGraphUniform(uRec, [
              N,
              Cin,
              Lin,
              Cout,
              Lout,
              Kw,
              stride,
              pad,
              dil,
              groups,
              in0W,
              out0W,
              flags,
            ]);
            step.gx = Math.max(1, ceilDiv(Lout, 64));
            step.gy = Math.max(1, Cout);
            step.gz = Math.max(1, N);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "conv2d": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (conv2d) with direct F16 output should use 'cast'`);
        }
        const wEntry = this._safetensors.tensors.get(w.weight);
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const Cout = wEntry.shape[0];
        const Kh = wEntry.shape[2];
        const Kw = wEntry.shape[3];
        const [sH, sW] = normalizePair(a.stride, 1);
        const [pH, pW] = normalizePair(a.padding, 0);
        const [dH, dW] = normalizePair(a.dilation, 1);
        const groups = Number(a.groups ?? 1);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf);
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
            this._writeGraphUniform(uRec, [N, Cin, Hin, Win, Cout, Hout, Wout, p7, p8, p9, p10, in0W, out0W, p13]);
            step.gx = Math.max(1, ceilDiv(Wout, 8));
            step.gy = Math.max(1, ceilDiv(Hout, 8));
            step.gz = Math.max(1, N * Cout);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "rope": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (rope) with direct F16 output should use 'cast'`);
        }
        const theta = Number(a.theta ?? a.rope_theta ?? a.base ?? 10000.0);
        const posOffset = Number(a.pos_offset ?? a.offset ?? 0);
        const interleaved = Boolean(a.interleaved ?? false);
        const isBthd = String(a.layout || "bhtd").toLowerCase() === "bthd";
        const cosBuf = w.cos ? this._getGpuWeightF32(w.cos) : null;
        const sinBuf = w.sin ? this._getGpuWeightF32(w.sin) : null;
        const hasTables = Boolean(cosBuf && sinBuf);
        const flags = (interleaved ? 1 : 0) | (isBthd ? 2 : 0) | (hasTables ? 4 : 0) | (in0F16 << 3);

        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, cosBuf, sinBuf);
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
            this._writeGraphUniform(uRec, [B, H, T, D, rotDim, posOffset, in0W, out0W, flags], theta, 0);
            step.gx = Math.max(1, ceilDiv(D, 64));
            step.gy = Math.max(1, T);
            step.gz = Math.max(1, B * H);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "linear": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (linear) with direct F16 output should use 'cast'`);
        }
        const wBuf = this._getGpuWeightF32(w.weight);
        const bBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;
        const uRec = this._allocGraphUniform();
        const bg = this._makeGraphBindGroup(uRec.uBuf, this._gpuArenaBuf, wBuf, bBuf);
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
            this._writeGraphUniform(uRec, [M, N, K, in0W, out0W, bBuf ? 1 : 0, in0F16]);
            step.gx = Math.max(1, N);
            step.gy = Math.max(1, M);
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        break;
      }
      case "shared_basis_linear": {
        if (outIsF16) {
          throw new Error(`Op '${op.id}' (shared_basis_linear) with direct F16 output should use 'cast'`);
        }
        const bKey = w.basis_weight || w.basis || w.v_weight || w.V;
        const cKey = w.coeff_weight || w.coeff || w.u_weight || w.U;
        const basisEntry = this._safetensors.tensors.get(bKey);
        const R = Number(a.rank ?? basisEntry.shape[0]);
        const basisBuf = this._getGpuWeightF32(bKey);
        const coeffBuf = this._getGpuWeightF32(cKey);
        const biasBuf = w.bias ? this._getGpuWeightF32(w.bias) : null;

        const u1 = this._allocGraphUniform();
        const bg1 = this._makeGraphBindGroup(u1.uBuf, this._gpuBasisTmpBuf, basisBuf, this._gpuScratchInBuf, null);
        const step1 = {
          kind: "kernel",
          copyIn: { srcOffset: in0.offset, size: align4(in0.size) },
          pipeline: this._gpuGraphPipelines.dense_linear_ext,
          bindGroup: bg1,
          gx: R,
          gy: 1,
          gz: 1,
          update: () => {
            const inS = this._activeShapes.get(in0Name);
            const K = inS[inS.length - 1];
            const M = numelOf(inS) / K;
            step1.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
            this._writeGraphUniform(u1, [M, R, K, 0, 0, 0]);
            step1.gx = Math.max(1, R);
            step1.gy = Math.max(1, M);
          },
        };
        step1.update();
        this._gpuCompiledOps.push(step1);

        const u2 = this._allocGraphUniform();
        const bg2 = this._makeGraphBindGroup(u2.uBuf, this._gpuArenaBuf, coeffBuf, this._gpuBasisTmpBuf, biasBuf);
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
            this._writeGraphUniform(u2, [M, N, R, 0, out0W, biasBuf ? 1 : 0]);
            step2.gx = Math.max(1, N);
            step2.gy = Math.max(1, M);
          },
        };
        step2.update();
        this._gpuCompiledOps.push(step2);
        break;
      }
      case "shared_fwht":
      case "fwht_block": {
        const blockSize = Number(a.block_size ?? in0.shape[in0.shape.length - 1]);
        const inverse = a.inverse ? 1 : 0;
        const signsBuf = this._getGpuWeightRaw(w.signs);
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
            step.copyIn.size = align4(numelOf(inS) * in0.elemBytes);
            this._writeKernelUniform(uRec, [M, K, blockSize, K, K, inverse, xDt, 0]);
            step.gx = Math.max(1, Math.floor(K / blockSize));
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
        const preRotated = a.pre_rotated !== undefined ? Boolean(a.pre_rotated) : !w.signs;
        const codesBuf = this._getGpuWeightRaw(w.codes);
        const scalesEntry = this._safetensors.tensors.get(w.scales);
        const scalesBuf = this._getGpuWeightRaw(w.scales);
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

        if (!preRotated && w.signs) {
          const signsBuf = this._getGpuWeightRaw(w.signs);
          const blockSize = Number(a.block_size ?? 128);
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
              step.gx = Math.max(1, N);
              step.gy = Math.max(1, M);
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        } else {
          const uRec = this._allocKernelUniform();
          const useGpuLut = kLevel === 2 || kLevel === 3 || kLevel === 4;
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
              step.gx = Math.max(1, useTiled ? ceilDiv(N, 32) : N);
              step.gy = Math.max(1, useTiled ? ceilDiv(M, 32) : ceilDiv(M, 4));
            },
          };
          step.update();
          this._gpuCompiledOps.push(step);
        }
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "w4_linear": {
        const qwKey = w.qweight_packed || w.qweight || w.weight;
        const qwBuf = this._getGpuWeightRaw(qwKey);
        const scalesEntry = this._safetensors.tensors.get(w.scales);
        const scalesBuf = this._getGpuWeightRaw(w.scales);
        const zerosEntry = w.zeros ? this._safetensors.tensors.get(w.zeros) : null;
        const zerosBuf = w.zeros ? this._getGpuWeightRaw(w.zeros) : null;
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
            step.gx = Math.max(1, N);
            step.gy = Math.max(1, ceilDiv(M, 4));
          },
        };
        step.update();
        this._gpuCompiledOps.push(step);
        if (outIsF16) this._appendF16PostCast(out0, out0Name);
        break;
      }
      case "w8_linear": {
        const qwKey = w.qweight || w.weight;
        const qwBuf = this._getGpuWeightRaw(qwKey);
        const scalesEntry = this._safetensors.tensors.get(w.scales);
        const scalesBuf = this._getGpuWeightRaw(w.scales);
        const zerosEntry = w.zeros ? this._safetensors.tensors.get(w.zeros) : null;
        const zerosBuf = w.zeros ? this._getGpuWeightRaw(w.zeros) : null;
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
            step.gx = Math.max(1, N);
            step.gy = Math.max(1, ceilDiv(M, 4));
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

  _recomputeActiveShapes() {
    if (!this._shapesDirty) return;
    const allocs = this._plan.allocations;

    // 1. Seed active shapes from inputs
    for (const inp of this._graph.inputs) {
      const active = this._activeInputShapes.get(inp.name) || inp.shape;
      this._activeShapes.set(inp.name, active.slice());
    }

    // 2. Propagate forward through ops in topological order
    for (const op of this._graph.ops) {
      const inShapes = op.inputs.map((n) => this._activeShapes.get(n));
      const outName = op.outputs[0];
      if (!outName) continue;
      const outAlloc = allocs.get(outName);
      let activeOut;
      if (op.op === "reshape" && !op.attrs.shape && !op.attrs.target_shape && outAlloc.symShape) {
        activeOut = evalSymShape(outAlloc.symShape, this._symBindings);
      } else {
        activeOut = inferOpOutputShape(
          op.op,
          inShapes,
          op.weights,
          op.attrs,
          this._safetensors.tensors,
          this._symBindings,
        );
      }
      const activeBytes = numelOf(activeOut) * outAlloc.elemBytes;
      if (activeBytes > outAlloc.size) {
        throw new Error(
          `Dynamic shape [${activeOut}] (${activeBytes}B) for tensor '${outName}' exceeds static arena capacity (${outAlloc.size}B)`,
        );
      }
      this._activeShapes.set(outName, activeOut);
    }

    // 3. Update pre-allocated WebGPU uniforms & dispatch grid sizes in-place (ZERO allocations!)
    if (this.backend === "webgpu") {
      for (const step of this._gpuCompiledOps) {
        if (typeof step.update === "function") {
          step.update();
        }
      }
    }

    this._shapesDirty = false;
  }

  // --------------------------------------------------------------------------
  // Public Session API
  // --------------------------------------------------------------------------

  /**
   * Return static arena statistics matching `KiriArenaStats`.
   */
  arenaStats() {
    this._ensureAlive();
    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const rc = ex.kiri_session_arena_stats(this._wasmSessPtr, this._wasmCtrlPtr);
      if (rc !== 0) {
        throw new Error(`kiri_session_arena_stats failed with code ${rc}`);
      }
      const dv = new DataView(this._wasm.memory.buffer, this._wasmCtrlPtr, 32);
      const arenaBytes = dv.getUint32(0, true);
      const naiveBytes = dv.getUint32(4, true);
      const weightBytes = dv.getUint32(8, true);
      const numOps = dv.getUint32(12, true);
      const numTensors = dv.getUint32(16, true);
      const numSlots = dv.getUint32(20, true);
      const runAllocCount = Number(dv.getBigUint64(24, true));
      return {
        backend: "wasm",
        arena_bytes: arenaBytes,
        naive_bytes: naiveBytes,
        weight_bytes: weightBytes,
        num_ops: numOps,
        num_tensors: numTensors,
        num_slots: numSlots,
        run_alloc_count: runAllocCount,
        savings_ratio: naiveBytes > 0 ? 1.0 - arenaBytes / naiveBytes : 0.0,
      };
    }

    return {
      backend: this.backend,
      arena_bytes: this._plan.arenaBytes,
      naive_bytes: this._plan.naiveBytes,
      weight_bytes: this._safetensors.totalBytes,
      num_ops: this._plan.numOps,
      num_tensors: this._plan.numTensors,
      num_slots: this._plan.numSlots,
      run_alloc_count: this._runAllocCount,
      savings_ratio:
        this._plan.naiveBytes > 0
          ? 1.0 - this._plan.arenaBytes / this._plan.naiveBytes
          : 0.0,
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
        const fn =
          meta.dtype === "I64"
            ? ex.kiri_session_get_output_i64
            : meta.dtype === "F16"
              ? ex.kiri_session_get_output_f16
              : ex.kiri_session_get_output_f32;
        const rc = fn(
          this._wasmSessPtr,
          meta.namePtr,
          this._wasmCtrlPtr + 32,
          this._wasmCtrlPtr + 40,
          this._wasmCtrlPtr + 104,
        );
        if (rc === 0) {
          const dv = new DataView(this._wasm.memory.buffer);
          const ndim = dv.getInt32(this._wasmCtrlPtr + 104, true);
          const shape = [];
          for (let i = 0; i < ndim; i++) {
            shape.push(Number(dv.getBigInt64(this._wasmCtrlPtr + 40 + i * 8, true)));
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

    if (this.backend === "wasm") {
      const meta = this._wasmInputs.get(name);
      if (!meta) {
        throw new Error(`Unknown input tensor '${name}'`);
      }
      const ex = this._wasm.exports;

      let rawBytes;
      if (meta.dtype === "I64") {
        let i64;
        if (data instanceof BigInt64Array) {
          i64 = data;
        } else {
          i64 = new BigInt64Array(data.length);
          for (let i = 0; i < data.length; i++) i64[i] = BigInt(data[i]);
        }
        rawBytes = new Uint8Array(i64.buffer, i64.byteOffset, i64.byteLength);
      } else if (meta.dtype === "F16") {
        let u16;
        if (data instanceof Uint16Array) {
          u16 = data;
        } else {
          u16 = new Uint16Array(data.length);
          for (let i = 0; i < data.length; i++) u16[i] = f32ToF16Bits(Number(data[i]));
        }
        rawBytes = new Uint8Array(u16.buffer, u16.byteOffset, u16.byteLength);
      } else {
        const f32 = data instanceof Float32Array ? data : Float32Array.from(data, Number);
        rawBytes = new Uint8Array(f32.buffer, f32.byteOffset, f32.byteLength);
      }

      if (rawBytes.byteLength > this._wasmStageCap) {
        const newCap = alignUp(rawBytes.byteLength, WASM_ALIGN);
        const newPtr = ex.kiri_wasm_alloc(newCap) >>> 0;
        if (newPtr === 0) {
          throw new Error(`kiri_wasm_alloc(${newCap}) failed for input '${name}'`);
        }
        if (this._wasmStagePtr) ex.kiri_wasm_free(this._wasmStagePtr);
        this._wasmStagePtr = newPtr;
        this._wasmStageCap = newCap;
      }

      new Uint8Array(this._wasm.memory.buffer).set(rawBytes, this._wasmStagePtr);

      let shapePtr = 0;
      let ndim = 0;
      if (actualShape != null) {
        if (!Array.isArray(actualShape) || actualShape.length > 8) {
          throw new Error(`Input '${name}' invalid actualShape: ${actualShape}`);
        }
        ndim = actualShape.length;
        shapePtr = this._wasmCtrlPtr + 112;
        const dv = new DataView(this._wasm.memory.buffer);
        for (let i = 0; i < ndim; i++) {
          dv.setBigInt64(shapePtr + i * 8, BigInt(actualShape[i]), true);
        }
      }

      let rc;
      if (meta.dtype === "I64") {
        rc = ex.kiri_session_set_input_i64(this._wasmSessPtr, meta.namePtr, this._wasmStagePtr, shapePtr, ndim);
      } else if (meta.dtype === "F16") {
        rc = ex.kiri_session_set_input_f16(this._wasmSessPtr, meta.namePtr, this._wasmStagePtr, shapePtr, ndim);
      } else {
        rc = ex.kiri_session_set_input_f32(this._wasmSessPtr, meta.namePtr, this._wasmStagePtr, shapePtr, ndim);
      }
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`setInput('${name}') failed: ${msg}`);
      }
      this._wasmShapes.set(name, actualShape ? actualShape.map(Number) : meta.maxShape.slice());
      return;
    }

    // WebGPU path
    const alloc = this._plan.allocations.get(name);
    if (!alloc) {
      throw new Error(`Unknown input tensor '${name}'`);
    }

    let resolvedShape;
    if (actualShape != null) {
      if (!Array.isArray(actualShape) || actualShape.length !== alloc.shape.length) {
        throw new Error(
          `Input '${name}' rank mismatch: got [${actualShape}], expected rank ${alloc.shape.length}`,
        );
      }
      resolvedShape = actualShape.map(Number);
      for (let i = 0; i < resolvedShape.length; i++) {
        if (!Number.isInteger(resolvedShape[i]) || resolvedShape[i] <= 0 || resolvedShape[i] > alloc.shape[i]) {
          throw new Error(
            `Input '${name}' dim[${i}]=${resolvedShape[i]} out of static bounds [1..${alloc.shape[i]}]`,
          );
        }
      }
      const expectedNumel = numelOf(resolvedShape);
      if (data.length !== expectedNumel) {
        throw new Error(
          `Input '${name}' length ${data.length} does not match actualShape [${resolvedShape}] (${expectedNumel})`,
        );
      }
    } else {
      const curShape = this._activeInputShapes.get(name) || alloc.shape;
      if (data.length === numelOf(curShape)) {
        resolvedShape = curShape.slice();
      } else if (data.length === alloc.numel) {
        resolvedShape = alloc.shape.slice();
      } else if (alloc.symShape) {
        const dynAxes = [];
        let fixedProd = 1;
        for (let i = 0; i < alloc.symShape.length; i++) {
          if (typeof alloc.symShape[i] === "string") dynAxes.push(i);
          else fixedProd *= alloc.shape[i];
        }
        if (dynAxes.length === 1 && data.length % fixedProd === 0) {
          resolvedShape = alloc.shape.slice();
          const inferred = data.length / fixedProd;
          if (inferred <= 0 || inferred > alloc.shape[dynAxes[0]]) {
            throw new Error(`Input '${name}' inferred dim ${inferred} exceeds max ${alloc.shape[dynAxes[0]]}`);
          }
          resolvedShape[dynAxes[0]] = inferred;
        } else {
          throw new Error(
            `Input '${name}' length mismatch: got ${data.length}, expected ${alloc.numel} (or pass actualShape)`,
          );
        }
      } else {
        throw new Error(`Input '${name}' length mismatch: got ${data.length}, expected ${alloc.numel}`);
      }
    }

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

    const activeNumel = numelOf(resolvedShape);

    if (alloc.dtype === "F16") {
      let u16;
      if (data instanceof Uint16Array) {
        u16 = data;
      } else {
        u16 = new Uint16Array(activeNumel);
        for (let i = 0; i < activeNumel; i++) u16[i] = f32ToF16Bits(Number(data[i]));
      }
      const byteLen = align4(u16.byteLength);
      if (byteLen === u16.byteLength) {
        this._webgpu.device.queue.writeBuffer(
          this._gpuArenaBuf,
          alloc.offset,
          u16.buffer,
          u16.byteOffset,
          byteLen,
        );
      } else {
        const padded = new Uint8Array(byteLen);
        padded.set(new Uint8Array(u16.buffer, u16.byteOffset, u16.byteLength));
        this._webgpu.device.queue.writeBuffer(this._gpuArenaBuf, alloc.offset, padded);
      }
      return;
    }

    const src = data instanceof Float32Array ? data : new Float32Array(data);
    this._webgpu.device.queue.writeBuffer(
      this._gpuArenaBuf,
      alloc.offset,
      src.buffer,
      src.byteOffset,
      src.byteLength,
    );
  }

  /**
   * Execute the full KIRI Graph IR inside the static arena.
   * - On WASM: synchronous C++20 30-op execution with ZERO heap allocations.
   * - On WebGPU: submits ONE `GPUCommandEncoder` for the entire DAG with zero per-run GPUBuffer allocations.
   */
  run() {
    this._ensureAlive();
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

    this._runAllocCount = 0;
    if (this._shapesDirty) {
      this._recomputeActiveShapes();
    }
    return this._runWebGPU();
  }

  /**
   * Reset all persistent KV/streaming cache positions to 0 in O(1) without reallocating memory.
   */
  resetState() {
    this._ensureAlive();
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
    this._shapesDirty = true;
  }

  /**
   * Read an output tensor as a `Float32Array` (automatically decoding F16 outputs if needed).
   * @param {string} name
   * @returns {Float32Array}
   */
  getOutput(name) {
    this._ensureAlive();
    if (this.backend === "wasm") {
      const raw = this._readWasmOutput(name);
      if (raw instanceof Uint16Array) {
        const out = new Float32Array(raw.length);
        for (let i = 0; i < raw.length; i++) out[i] = f16BitsToF32(raw[i]);
        return out;
      }
      if (raw instanceof BigInt64Array) {
        const out = new Float32Array(raw.length);
        for (let i = 0; i < raw.length; i++) out[i] = Number(raw[i]);
        return out;
      }
      return raw;
    }

    const cached = this._gpuOutputCache.get(name);
    if (!cached) {
      throw new Error(`Output '${name}' not ready; await session.run() first`);
    }
    return cached.slice();
  }

  /**
   * Read an `i64` output tensor (e.g., from `argmax`) as a `BigInt64Array`.
   * @param {string} name
   * @returns {BigInt64Array}
   */
  getOutputI64(name) {
    this._ensureAlive();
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
    throw new Error(`getOutputI64('${name}') is only supported for I64 outputs on the WASM backend`);
  }

  /**
   * Read raw output tensor (`BigInt64Array` for I64, `Uint16Array` for F16, `Float32Array` for F32).
   * @param {string} name
   * @returns {Float32Array | Uint16Array | BigInt64Array}
   */
  getOutputRaw(name) {
    this._ensureAlive();
    if (this.backend === "wasm") {
      return this._readWasmOutput(name);
    }

    const cached = this._gpuOutputRawCache.get(name);
    if (!cached) {
      throw new Error(`Output '${name}' not ready; await session.run() first`);
    }
    return cached.slice();
  }

  _readWasmOutput(name) {
    const meta = this._wasmOutputs.get(name);
    if (!meta) {
      throw new Error(`Unknown output tensor '${name}'`);
    }
    const ex = this._wasm.exports;
    const isI64 = meta.dtype === "I64";
    const isF16 = meta.dtype === "F16";
    const rc = isI64
      ? this._wasm.sessionGetOutputI64(
          this._wasmSessPtr,
          meta.namePtr,
          this._wasmCtrlPtr + 32,
          this._wasmCtrlPtr + 40,
          this._wasmCtrlPtr + 104,
        )
      : (isF16 ? ex.kiri_session_get_output_f16 : ex.kiri_session_get_output_f32)(
          this._wasmSessPtr,
          meta.namePtr,
          this._wasmCtrlPtr + 32,
          this._wasmCtrlPtr + 40,
          this._wasmCtrlPtr + 104,
        );
    if (rc !== 0) {
      const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
      const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
      throw new Error(`getOutput('${name}') failed: ${msg}`);
    }
    const dv = new DataView(this._wasm.memory.buffer);
    const outPtr = dv.getUint32(this._wasmCtrlPtr + 32, true);
    const ndim = dv.getInt32(this._wasmCtrlPtr + 104, true);
    const shape = [];
    for (let i = 0; i < ndim; i++) {
      shape.push(Number(dv.getBigInt64(this._wasmCtrlPtr + 40 + i * 8, true)));
    }
    this._wasmShapes.set(name, shape);
    const numel = numelOf(shape);
    if (isI64) {
      return new BigInt64Array(this._wasm.memory.buffer, outPtr, numel).slice();
    }
    if (isF16) {
      return new Uint16Array(this._wasm.memory.buffer, outPtr, numel).slice();
    }
    return new Float32Array(this._wasm.memory.buffer, outPtr, numel).slice();
  }

  /**
   * Release all WASM linear memory or WebGPU buffers owned by this session.
   */
  destroy() {
    if (this._destroyed) return;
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
        if (this._wasmWeightsPtr) {
          ex.kiri_wasm_free(this._wasmWeightsPtr);
          this._wasmWeightsPtr = 0;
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
      this._gpuWeightBufs.clear();
      this._gpuWeightF32Bufs.clear();
      this._gpuOutputReadbacks.clear();
      this._gpuOutputCache.clear();
      this._gpuOutputRawCache.clear();
      this._gpuCompiledOps.length = 0;
    }
  }

  _ensureAlive() {
    if (this._destroyed) {
      throw new Error("KiriWebSession has been destroyed");
    }
  }

  // --------------------------------------------------------------------------
  // WebGPU Execution Loop (SINGLE GPUCommandEncoder for entire DAG, 0 allocs)
  // --------------------------------------------------------------------------

  async _runWebGPU() {
    const device = this._webgpu.device;
    const encoder = device.createCommandEncoder({ label: "kiri_graph_run" });

    for (const step of this._gpuCompiledOps) {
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
      pass.dispatchWorkgroups(step.gx, step.gy, step.gz || 1);
      pass.end();
    }

    // Copy active bytes of all graph outputs to pre-allocated staging buffers in the SAME encoder
    const readbackPlan = [];
    for (const [name, rb] of this._gpuOutputReadbacks.entries()) {
      const activeNumel = numelOf(this._activeShapes.get(name));
      const copyBytes = align4(activeNumel * rb.elemBytes);
      encoder.copyBufferToBuffer(this._gpuArenaBuf, rb.offset, rb.buf, 0, copyBytes);
      readbackPlan.push({ name, rb, activeNumel, copyBytes });
    }

    device.queue.submit([encoder.finish()]);

    for (const { name, rb, activeNumel, copyBytes } of readbackPlan) {
      await rb.buf.mapAsync(GPUMapMode.READ, 0, copyBytes);
      const mapped = rb.buf.getMappedRange(0, copyBytes);
      if (rb.dtype === "F16") {
        const u16 = new Uint16Array(mapped.slice(0, activeNumel * 2));
        const f32 = new Float32Array(activeNumel);
        for (let i = 0; i < activeNumel; i++) f32[i] = f16BitsToF32(u16[i]);
        this._gpuOutputRawCache.set(name, u16);
        this._gpuOutputCache.set(name, f32);
      } else {
        const f32 = new Float32Array(mapped.slice(0, activeNumel * 4));
        this._gpuOutputRawCache.set(name, f32);
        this._gpuOutputCache.set(name, f32);
      }
      rb.buf.unmap();
    }
  }
}

export { KIRI_DT, KIRI_U_MODE };
