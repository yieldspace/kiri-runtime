/**
 * KIRI Graph IR Static-Arena Executor for Browser Web (WASM32+SIMD128 + Core WGSL WebGPU).
 *
 * Pure Browser ES Module using standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).
 *
 * Features:
 *  - WASM backend: delegates 100% of graph loading, static arena planning, dynamic shape propagation,
 *    and all 57 ops directly to the freestanding C++20 `kiri_session_*` engine inside `kiri_runtime.wasm`
 *    (optional paged KV growth at run boundaries).
 *  - WebGPU backend: a planned GPU buffer arena + single `GPUCommandEncoder` per `run()`
 *    using Core WGSL (`requiredFeatures: []`), with automatic fallback to the C++20 57-op WASM engine
 *    when WebGPU is unavailable or when a graph uses ops outside the WebGPU shader set.
 */

import { KIRI_DT, KIRI_U_MODE, loadKiriWasm } from "./wasm_runtime.mjs";
import {
  WASM_ALIGN, SAFETENSORS_DTYPE_BYTES, SAFETENSORS_DTYPE_TO_KIRI, RAW_ARRAYS, alignUp, countWeightUses, evalSymDim,
  floatValues, numelOf, tensorLayout, toArrayBufferSlice, normalizeDtypeStr, resolveInputShape, typedInput,
} from "./graph_common.mjs";

export { bf16BitsToF32, f16BitsToF32, f32ToBF16Bits, f32ToF16Bits, parseSafetensors, planStaticArena, sampleScores } from "./graph_common.mjs";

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
  "zipf_embedding",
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
  "trellis_linear",
  "w4_linear",
  "w8_linear",
]);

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

function readCString(memBuf, ptr) {
  if (!ptr) return "";
  const u8 = new Uint8Array(memBuf);
  let end = ptr;
  while (end < u8.length && u8[end] !== 0) end++;
  return new TextDecoder().decode(u8.subarray(ptr, end));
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
        inputs.some(t => rank(t) > 4)) {
      if (opName === "gather" || opName === "matmul") return false;
      const axes = new Set();
      for (const t of inputs) {
        const shape = t?.sym_shape || t?.shape || [];
        for (let i = 0; i < shape.length; i++) if (shape[i] !== 1) axes.add(shape.length - i);
      }
      if (axes.size > 4) return false;
    }
    if (opName === "trellis_linear") {
      const cbMode = String(attrs.codebook_mode ?? op.codebook_mode ?? "ih4").toLowerCase();
      const w = op.weights || op.params || {};
      if (cbMode !== "ih4" || w.col_perm || w.lrq_u || w.lrq_v) return false;
    }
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
        !["reshape", "embedding", "e8_embedding", "zipf_embedding", "where", "cast", "transpose", "permute", "slice", "concat", "gather", "kv_cache_update"].includes(opName)) {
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
    const declared = t.shape ?? t.max_shape;
    const symShape = t.sym_shape ?? (declared?.some(d => typeof d === "string") ? declared : prev?.symShape ?? null);
    const dims = declared ?? prev?.shape ?? symShape;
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

// ============================================================================
// KiriWebSession — Static-Arena Graph IR Session
// ============================================================================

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

    if (backend === "wasm") {
      this._wasmSessPtr = this._wasmCtrlPtr = 0;
      this._wasmStagePtr = this._wasmStageCap = 0;
      this._wasmInputs = new Map();
      this._wasmOutputs = new Map();
      this._wasmShapes = new Map();
    }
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

    const original = typeof graphJson === "string" ? JSON.parse(graphJson) : graphJson;
    let rawGraph = original;
    if (options.kvCache != null || options.ropeScaling != null || options.maxContextLength != null ||
        options.prefillChunkSize != null) {
      const { configureContext } = await import("./context.mjs");
      const context = configureContext(original, extractGraphIoMeta(original), options);
      options = { ...options, _cacheMode: context.mode };
      rawGraph = context.graph;
    }
    const gpuSupportedGraph = requested !== "wasm" && canExecuteOnWebGPU(rawGraph);

    // A bundle creates one resource map per safetensors image. Sessions
    // retain independent mutable arenas while sharing immutable weights.
    const resources = options._bundleResources ?? new Map();
    const strictGPU = requested === "webgpu" && options.strictBackend;
    if (strictGPU && !gpuSupportedGraph) throw new Error("Graph is unsupported by the requested WebGPU backend");

    let fallbackReason;
    if (gpuSupportedGraph) {
      try {
        if (!options.webgpuRuntime && !resources.has("webgpu") && !globalThis.navigator?.gpu) {
          throw new Error("WebGPU adapter unavailable");
        }
        // Defer shader source and the graph compiler until a GPU is needed.
        const { WebGpuGraphSession } = await import("./webgpu_graph.mjs");
        return await WebGpuGraphSession.create(rawGraph, safetensorsBuffer, options, resources);
      } catch (error) {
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
      if (options._cacheMode > 0 && options.kvCache?.pageTokens && options.kvCache.pageTokens !== 64)
        throw new RangeError("WASM KV pages contain 64 tokens");
      const graphJsonStr = rawGraph === original && typeof graphJson === "string" ? graphJson : JSON.stringify(rawGraph);
      let source = safetensorsBuffer;
      if (!shared.weightsPtr && source !== shared.runtime.memory.buffer && source?.buffer !== shared.runtime.memory.buffer) {
        const parsed = resources.get("webgpu")?.safetensors;
        source = wasmWeightSubset(parsed, options._bundleGraphs, original) ?? source;
      }
      await session._initWasmSession(graphJsonStr, rawGraph, source, options._cacheMode);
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
    for (const cache of [shared.raw, shared.f32, shared.packed]) {
      if (!cache) continue;
      for (const buf of cache.values()) buf.destroy();
      cache.clear();
    }
    if (shared.owned) shared.runtime.destroy();
  }

  // --------------------------------------------------------------------------
  // Initialization: C++20 Static-Arena Graph IR Session inside WASM32+SIMD128
  // --------------------------------------------------------------------------

  async _initWasmSession(graphJsonStr, rawGraph, safetensorsBuffer, cacheMode = -1) {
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

    if (cacheMode > 0 && !ex.kiri_session_kv_cache_stats) throw new Error("Paged KV requires a newer WASM runtime");
    const jsonSize = alignUp(jsonBytes.byteLength, 8);
    const jsonPtr = ex.kiri_wasm_alloc(jsonSize + (cacheMode > 0 ? 36 : 0)) >>> 0;
    if (jsonPtr === 0) {
      throw new Error(`kiri_wasm_alloc(${jsonBytes.byteLength}) failed for graph JSON`);
    }
    new Uint8Array(wasm.memory.buffer).set(jsonBytes, jsonPtr);

    let sessPtr;
    try {
      const opts = cacheMode > 0 ? jsonPtr + jsonSize : 0;
      if (opts) {
        ex.kiri_session_options_default(opts);
        new DataView(wasm.memory.buffer).setInt32(opts + 28, cacheMode, true);
      }
      sessPtr = ex.kiri_session_load_memory(
        jsonPtr, jsonBytes.byteLength, this._shared.weightsPtr, this._shared.weightBytes,
        0, // keep the shared backing store alive until the final session is freed
        opts,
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
    //   [352..399] KiriKvCacheStats
    const ctrlPtr = ex.kiri_wasm_alloc(512) >>> 0;
    if (ctrlPtr === 0) {
      this.destroy();
      throw new Error("kiri_wasm_alloc(512) failed for session control block");
    }
    this._wasmCtrlPtr = ctrlPtr;

    const ioMeta = extractGraphIoMeta(rawGraph);
    // KiriTensorInfo.name points into the session's immutable tensor table.
    // Keep its wasm32 offset, which stays valid across memory growth.
    const info = new DataView(wasm.memory.buffer, ctrlPtr + 80, 80);
    let maxInputBytes = 64;
    const register = (count, getInfo, tensors) => {
      for (let i = 0; i < count; i++) {
        if (getInfo(sessPtr, i, ctrlPtr + 80) !== 0) throw new Error(`Cannot read session tensor info at index ${i}`);
        const namePtr = info.getUint32(0, true);
        const name = readCString(wasm.memory.buffer, namePtr);
        const { dtype, shape, symShape } = ioMeta.byName.get(name) ?? { dtype: "F32", shape: [] };
        const meta = { namePtr, name, dtype, shape, symShape };
        if (tensors === this._wasmInputs) {
          const width = SAFETENSORS_DTYPE_BYTES[dtype] || 4;
          meta.maxBytes = Math.max(1, numelOf(shape)) * width;
          maxInputBytes = Math.max(maxInputBytes, meta.maxBytes);
        }
        tensors.set(name, meta);
        this._wasmShapes.set(name, shape);
      }
    };
    register(ex.kiri_session_num_inputs(sessPtr), ex.kiri_session_input_info, this._wasmInputs);
    register(ex.kiri_session_num_outputs(sessPtr), ex.kiri_session_output_info, this._wasmOutputs);

    // setInput and generate never use the staging area concurrently.
    // Reserve room for short token sequences even for a single-token input.
    for (const meta of this._wasmInputs.values()) {
      if (meta.dtype === "I64") maxInputBytes = Math.max(4096, maxInputBytes);
    }
    this._reserveWasmStage(maxInputBytes);
  }

  // Bundle functions reuse the declared I/O without walking all intermediate tensors again.
  _ioMeta() {
    if (this.backend === "wasm") {
      return { inputs: [...this._wasmInputs.values()], outputs: [...this._wasmOutputs.values()] };
    }
    const { inputs, outputs, tensorMeta } = this._graph;
    return { inputs, outputs: outputs.map(name => tensorMeta.get(name)) };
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

  // Payload capacity is independent of the activation arena. Page counts
  // sum over slots (keys and values each own their storage).
  kvCacheStats() {
    this._ensureAlive();
    if (this.backend === "webgpu") return this._kvStats();
    const ex = this._wasm.exports;
    const ptr = this._wasmCtrlPtr + 352;
    if (!ex.kiri_session_kv_cache_stats || ex.kiri_session_kv_cache_stats(this._wasmSessPtr, ptr) !== 0)
      throw new Error("KV statistics unavailable in this WASM runtime");
    const v = new DataView(this._wasm.memory.buffer, ptr, 48);
    const bytes = i => Number(v.getBigUint64(i, true));
    const mode = v.getInt32(36, true);
    return { capacity_bytes: bytes(0), live_bytes: bytes(8), table_bytes: bytes(16),
      page_tokens: v.getUint32(24, true), capacity_pages: v.getUint32(28, true), live_pages: v.getUint32(32, true),
      dtype: mode === 3 ? "int8" : mode === 7 ? "int4" : "auto", position: bytes(40) };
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
      const naiveBytes = Number(ex.kiri_wasm_session_naive_bytes?.(this._wasmSessPtr) ?? dv.getUint32(12, true));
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
      gpu_ops_dispatched: this._gpuCompiledOps.reduce((n, step) => n + (step.skip?.() ? 0 : (step.dispatches?.length ?? 1)), 0),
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

      const shape = resolveInputShape(name, data, actualShape, meta.shape, meta.symShape, this._wasmShapes.get(name));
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

    return this._setGpuInput(name, data, actualShape);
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
   * Reset KV and streaming positions. A paged cache releases its live pages.
   */
  resetState() {
    this._ensureAlive();
    this._ensureIdle();
    this._invalidState = false;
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
    this._resetWebGPU();
  }

  /**
   * Truncate all persistent KV cache slots to `newLen` in O(layers) time with zero allocations.
   * Used by lossless speculative decoding to roll back rejected draft tokens.
   * @param {number} newLen
   */
  kvTruncate(newLen) {
    this._ensureAlive();
    this._ensureIdle();
    const target = Math.trunc(Number(newLen));
    if (!Number.isFinite(target) || target < 0) {
      throw new RangeError(`kvTruncate() requires a non-negative integer, got ${newLen}`);
    }
    if (target === 0) this._invalidState = false;
    if (this.backend === "wasm") {
      const ex = this._wasm.exports;
      const rc = this._wasm.sessionKvTruncate(this._wasmSessPtr, target);
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`kvTruncate(${target}) failed: ${msg}`);
      }
      return;
    }
    this._kvTruncateWebGPU(target);
  }

  /**
   * Read an output tensor as a `Float32Array` (automatically decoding F16/I32/I64 outputs if needed).
   * @param {string} name
   * @returns {Float32Array}
   */
  getOutput(name) {
    this._ensureAlive();
    this._checkOutput(name);
    const raw = this._rawOutput(name);
    if (raw instanceof Float32Array) return raw.slice();
    const outputs = this.backend === "wasm" ? this._wasmOutputs : this._gpuOutputReadbacks;
    return floatValues(raw, outputs.get(name).dtype);
  }

  /**
   * Read an `i64` output tensor (e.g., from `argmax`) as a `BigInt64Array`.
   * @param {string} name
   * @returns {BigInt64Array}
   */
  getOutputI64(name) {
    this._ensureAlive();
    this._checkOutput(name);
    const outputs = this.backend === "wasm" ? this._wasmOutputs : this._gpuOutputReadbacks;
    const meta = outputs.get(name);
    if (!meta) throw new Error(`Unknown output tensor '${name}'`);
    if (meta.dtype !== "I64") throw new Error(`Output '${name}' has dtype '${meta.dtype}', expected 'I64'`);
    return /** @type {BigInt64Array} */ (this._rawOutput(name).slice());
  }

  /**
   * Read raw output tensor (`BigInt64Array` for I64, `Uint16Array` for F16, `Float32Array` for F32).
   * @param {string} name
   * @returns {Float32Array | Uint16Array | BigInt64Array}
   */
  getOutputRaw(name) {
    this._ensureAlive();
    this._checkOutput(name);
    return this._rawOutput(name).slice();
  }

  // Borrow the WASM arena or mapped GPU bytes only while reading the
  // output. Public getters return independent arrays.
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

    return this._generateWebGPU({ prompt, tokenInput, posInput, logitsOutput, stopIds, maxNewTokens, temperature, topP, topK });
  }

  /**
   * Lossless speculative decoding (Prompt/N-gram Lookup + Self-Speculative Draft + Batched Verify).
   * Guaranteed bit-identical greedy output to `generate(..., { temperature: 0 })` across WASM & WebGPU.
   *
   * - On WASM (target & optional draft on same WASM runtime): executes the native C++20
   *   `kiri_session_generate_speculative` loop directly inside linear memory.
   * - On WebGPU (or mixed WebGPU + WASM): runs the identical algorithm asynchronously using
   *   batched GPU verify (`M = K+1`) and O(layers) `kvTruncate` rollbacks.
   */
  async generateSpeculative(promptIds, options = {}) {
    this._ensureAlive();
    this._ensureIdle();
    const prompt = Array.from(promptIds || [], (v) => Number(v));
    if (prompt.length === 0) throw new Error("generateSpeculative() requires non-empty promptIds");

    const draftSession = options.draftSession ?? null;
    if (draftSession) {
      draftSession._ensureAlive();
      draftSession._ensureIdle();
    }
    const maxNewTokens = Math.max(0, Number(options.maxNewTokens ?? 64) | 0);
    const draftTokens = Math.max(1, Number(options.draftTokens ?? 4) | 0);
    const ngramMax = Math.max(0, Number(options.ngramMax ?? 4) | 0);
    const stopIds = Array.from(options.stopIds || [], (v) => Number(v));
    const tokenInput = options.tokenInput ?? "input_ids";
    const rawPosInput = options.posInput === undefined ? "pos_offset" : options.posInput;
    const logitsOutput = options.logitsOutput ?? "logits";
    const doReset = options.reset !== false;
    const rawShortlist = options.shortlistIds ?? null;
    const shortlist = rawShortlist
      ? (rawShortlist instanceof Int32Array ? rawShortlist : Int32Array.from(rawShortlist, (v) => Number(v) | 0))
      : null;

    const hasPos = Boolean(
      rawPosInput &&
        (this.backend === "wasm"
          ? this._wasmInputs.has(rawPosInput)
          : this._graph.inputs.some((inp) => inp.name === rawPosInput)),
    );
    const posInput = hasPos ? rawPosInput : null;

    // Fast path: native C++20 WASM `kiri_session_generate_speculative`
    const canNativeWasm =
      this.backend === "wasm" &&
      typeof this._wasm.exports.kiri_session_generate_speculative === "function" &&
      (!draftSession || (draftSession.backend === "wasm" && draftSession._wasm === this._wasm));

    if (canNativeWasm) {
      const ex = this._wasm.exports;
      const tokNamePtr = this._wasmInputs.get(tokenInput)?.namePtr;
      const posNamePtr = posInput ? this._wasmInputs.get(posInput).namePtr : 0;
      const logNamePtr = this._wasmOutputs.get(logitsOutput)?.namePtr;
      if (!tokNamePtr) throw new Error(`Unknown input tensor '${tokenInput}'`);
      if (!logNamePtr) throw new Error(`Unknown output tensor '${logitsOutput}'`);

      const slLen = shortlist ? shortlist.length : 0;
      const outCap = Math.max(1, maxNewTokens);
      // Layout inside _wasmStagePtr (all 8-byte aligned):
      // [prompt: 8*P][stopIds: 8*S][outTokens: 8*outCap][shortlist: 4*slLen (aligned 8)][cfg: 48][stats: 24][outNum: 8]
      const offPrompt = 0;
      const offStop = offPrompt + prompt.length * 8;
      const offOut = offStop + stopIds.length * 8;
      const offSl = offOut + outCap * 8;
      const offCfg = alignUp(offSl + slLen * 4, 8);
      const offStats = offCfg + 48;
      const offNum = offStats + 24;
      const totalBytes = offNum + 8;

      this._reserveWasmStage(totalBytes);
      const base = this._wasmStagePtr;
      const memBuf = this._wasm.memory.buffer;
      const pArr = new BigInt64Array(memBuf, base + offPrompt, prompt.length);
      for (let i = 0; i < prompt.length; i++) pArr[i] = BigInt(prompt[i]);
      if (stopIds.length) {
        const sArr = new BigInt64Array(memBuf, base + offStop, stopIds.length);
        for (let i = 0; i < stopIds.length; i++) sArr[i] = BigInt(stopIds[i]);
      }
      if (slLen > 0) {
        new Int32Array(memBuf, base + offSl, slLen).set(shortlist);
      }

      const cfgPtr = base + offCfg;
      const statsPtr = base + offStats;
      const outNumPtr = base + offNum;
      ex.kiri_speculative_config_default(cfgPtr);
      const dv = new DataView(this._wasm.memory.buffer);
      dv.setInt32(cfgPtr + 0, maxNewTokens, true);
      dv.setInt32(cfgPtr + 4, draftTokens, true);
      dv.setInt32(cfgPtr + 8, ngramMax, true);
      dv.setInt32(cfgPtr + 12, doReset ? 1 : 0, true);
      dv.setUint32(cfgPtr + 16, stopIds.length ? (base + offStop) : 0, true);
      dv.setInt32(cfgPtr + 20, stopIds.length, true);
      dv.setUint32(cfgPtr + 24, tokNamePtr, true);
      dv.setUint32(cfgPtr + 28, posNamePtr, true);
      dv.setUint32(cfgPtr + 32, logNamePtr, true);
      dv.setUint32(cfgPtr + 36, slLen > 0 ? (base + offSl) : 0, true);
      dv.setInt32(cfgPtr + 40, slLen, true);
      dv.setInt32(outNumPtr, 0, true);
      for (let i = 0; i < 6; i++) dv.setInt32(statsPtr + i * 4, 0, true);

      const rc = ex.kiri_session_generate_speculative(
        this._wasmSessPtr,
        draftSession ? draftSession._wasmSessPtr : 0,
        base + offPrompt,
        prompt.length,
        cfgPtr,
        base + offOut,
        outNumPtr,
        statsPtr,
      );
      if (rc !== 0) {
        const errPtr = ex.kiri_session_last_error(this._wasmSessPtr) >>> 0;
        const msg = readCString(this._wasm.memory.buffer, errPtr) || `status ${rc}`;
        throw new Error(`kiri_session_generate_speculative failed: ${msg}`);
      }
      const dv2 = new DataView(this._wasm.memory.buffer);
      const produced = dv2.getInt32(outNumPtr, true);
      const outArr = new BigInt64Array(this._wasm.memory.buffer, base + offOut, produced);
      const genTokens = dv2.getInt32(statsPtr + 0, true);
      const verifyCalls = dv2.getInt32(statsPtr + 4, true);
      const draftCalls = dv2.getInt32(statsPtr + 8, true);
      const ngramHits = dv2.getInt32(statsPtr + 12, true);
      const totalProposed = dv2.getInt32(statsPtr + 16, true);
      const totalAccepted = dv2.getInt32(statsPtr + 20, true);
      this._requestedOutputs = this._lastStepOutputs = null;
      return {
        tokens: Array.from(outArr, Number),
        stats: {
          generated_tokens: genTokens,
          verify_calls: verifyCalls,
          draft_calls: draftCalls,
          ngram_hits: ngramHits,
          total_proposed: totalProposed,
          total_accepted: totalAccepted,
          acceptance_rate: totalProposed > 0 ? totalAccepted / totalProposed : 0.0,
          tokens_per_verify: verifyCalls > 0 ? genTokens / verifyCalls : 0.0,
        },
      };
    }

    // Unified async driver for WebGPU (and mixed WebGPU + WASM sessions)
    return this._generateSpeculativeAsync({
      prompt,
      draftSession,
      maxNewTokens,
      draftTokens,
      ngramMax,
      stopIds,
      tokenInput,
      posInput,
      logitsOutput,
      shortlist,
      doReset,
    });
  }

  async _generateSpeculativeAsync({
    prompt,
    draftSession,
    maxNewTokens,
    draftTokens,
    ngramMax,
    stopIds,
    tokenInput,
    posInput,
    logitsOutput,
    shortlist,
    doReset,
  }) {
    if (doReset) {
      this.resetState();
      if (draftSession) draftSession.resetState();
    }

    const stopSet = new Set(stopIds);
    const getIoMeta = (sess) => {
      const meta = sess._ioMeta();
      const tokMeta = meta.inputs.find((t) => t.name === tokenInput);
      const posMeta = posInput ? meta.inputs.find((t) => t.name === posInput) : null;
      const logMeta = meta.outputs.find((t) => t.name === logitsOutput);
      if (!tokMeta) throw new Error(`Unknown input tensor '${tokenInput}'`);
      if (!logMeta) throw new Error(`Unknown output tensor '${logitsOutput}'`);
      const tokRank = Math.max(1, tokMeta.shape.length);
      const maxSeq = Math.max(1, Number(tokMeta.shape[tokRank - 1] || 1));
      const posShape = posMeta ? Array(Math.max(1, posMeta.shape.length)).fill(1) : null;
      const vocab = Math.max(1, Number(logMeta.shape[logMeta.shape.length - 1] || 1));
      return { tokRank, maxSeq, posShape, vocab };
    };

    const tMeta = getIoMeta(this);
    const dMeta = draftSession ? getIoMeta(draftSession) : null;

    const makeTokShape = (rank, n) => {
      const s = Array(rank).fill(1);
      s[rank - 1] = n;
      return s;
    };

    const runChunk = async (sess, meta, toks, posVal, needLogits = true, lastOnly = false) => {
      sess.setInput(tokenInput, toks, makeTokShape(meta.tokRank, toks.length));
      if (meta.posShape) sess.setInput(posInput, [posVal], meta.posShape);
      const runOpts = needLogits
        ? (lastOnly ? { outputs: [logitsOutput], lastStepOutputs: [logitsOutput] } : { outputs: [logitsOutput] })
        : { outputs: [] };
      await sess.run(runOpts);
      if (!needLogits) return null;
      const raw = sess._rawOutput(logitsOutput);
      return raw instanceof Float32Array ? raw : sess.getOutput(logitsOutput);
    };

    const argmaxRow = (logits, rowOffset, vocab) => {
      let bestIdx = 0;
      let bestVal = logits[rowOffset];
      for (let i = 1; i < vocab; i++) {
        const v = logits[rowOffset + i];
        if (v > bestVal) {
          bestVal = v;
          bestIdx = i;
        }
      }
      return bestIdx;
    };

    const getKvLen = (sess) => (sess.backend === "webgpu" ? sess._kvLengthWebGPU() : (sess.kvCacheStats?.().position ?? 0));
    const getKvCap = (sess) => (sess.backend === "webgpu" ? sess._kvCapacityWebGPU() : 1000000);

    const startPos = getKvLen(this);
    let fed = 0;
    let prefillLogits = null;
    while (fed < prompt.length) {
      const n = Math.min(tMeta.maxSeq, prompt.length - fed);
      const isLast = fed + n >= prompt.length;
      prefillLogits = await runChunk(this, tMeta, prompt.slice(fed, fed + n), startPos + fed, isLast, isLast);
      fed += n;
    }

    const stats = {
      generated_tokens: 0,
      verify_calls: 0,
      draft_calls: 0,
      ngram_hits: 0,
      total_proposed: 0,
      total_accepted: 0,
      acceptance_rate: 0.0,
      tokens_per_verify: 0.0,
    };
    if (maxNewTokens <= 0) return { tokens: [], stats };

    const history = prompt.slice();
    const outTokens = [];
    const firstBase = prefillLogits.length >= tMeta.vocab ? prefillLogits.length - tMeta.vocab : 0;
    const firstTok = argmaxRow(prefillLogits, firstBase, tMeta.vocab);
    outTokens.push(firstTok);
    history.push(firstTok);
    if (stopSet.has(firstTok) || outTokens.length >= maxNewTokens) {
      stats.generated_tokens = outTokens.length;
      return { tokens: outTokens, stats };
    }

    let curKv = startPos + prompt.length;
    let draftKv = draftSession ? getKvLen(draftSession) : 0;
    const kvCap = getKvCap(this);
    let neuralEma = 0.65;
    let neuralCooldown = 0;

    while (outTokens.length < maxNewTokens) {
      const remToks = maxNewTokens - outTokens.length;
      const remKv = kvCap - curKv - 1;
      let K = tMeta.maxSeq > 1 ? Math.min(draftTokens, tMeta.maxSeq - 1) : 0;
      if (remToks - 1 < K) K = remToks - 1;
      if (remKv < K) K = remKv;
      if (K < 0) K = 0;

      if (K === 0) {
        const logits = await runChunk(this, tMeta, [history[history.length - 1]], curKv, true, true);
        stats.verify_calls += 1;
        curKv += 1;
        const base = logits.length >= tMeta.vocab ? logits.length - tMeta.vocab : 0;
        const nt = argmaxRow(logits, base, tMeta.vocab);
        outTokens.push(nt);
        history.push(nt);
        if (stopSet.has(nt)) break;
        continue;
      }

      const draftBuf = [];
      let usedNeural = false;

      // Fast Path A: Zero-cost Prompt / History N-gram Lookup
      if (ngramMax >= 2 && history.length >= 3) {
        const hlen = history.length;
        const maxN = Math.min(ngramMax, hlen - 1);
        for (let n = maxN; n >= 2 && draftBuf.length === 0; n--) {
          for (let pos = hlen - n - 1; pos >= 0; pos--) {
            let match = true;
            for (let k = 0; k < n; k++) {
              if (history[pos + k] !== history[hlen - n + k]) {
                match = false;
                break;
              }
            }
            if (match) {
              const ngCap = n >= 3 ? K : Math.min(K, 3);
              const take = Math.min(ngCap, hlen - (pos + n));
              for (let j = 0; j < take; j++) draftBuf.push(history[pos + n + j]);
              if (draftBuf.length > 0) stats.ngram_hits += 1;
              break;
            }
          }
        }
      }

      // Fast Path B: Adaptive Neural Self-Speculative Draft
      if (draftBuf.length === 0 && draftSession) {
        let effK = 0;
        if (neuralCooldown > 0) {
          neuralCooldown -= 1;
        } else if (neuralEma >= 0.65) {
          effK = K;
        } else if (neuralEma >= 0.40) {
          effK = Math.min(K, 3);
        } else {
          effK = Math.min(K, 2);
        }
        if (effK > 0) {
          usedNeural = true;
          if (draftKv > curKv) {
            draftSession.kvTruncate(curKv);
            draftKv = curKv;
          }
          while (draftKv < curKv) {
            const syncN = Math.min(dMeta.maxSeq, curKv - draftKv);
            const histOff = draftKv - startPos;
            await runChunk(draftSession, dMeta, history.slice(histOff, histOff + syncN), draftKv, false, false);
            draftKv += syncN;
          }
          let dIn = history[history.length - 1];
          for (let j = 0; j < effK; j++) {
            const dLogits = await runChunk(draftSession, dMeta, [dIn], draftKv, true, true);
            draftKv += 1;
            stats.draft_calls += 1;
            const dBase = dLogits.length >= dMeta.vocab ? dLogits.length - dMeta.vocab : 0;
            let pred = argmaxRow(dLogits, dBase, dMeta.vocab);
            if (shortlist && pred >= 0 && pred < shortlist.length) pred = shortlist[pred];
            draftBuf.push(pred);
            dIn = pred;
            if (stopSet.has(pred)) break;
          }
        }
      }

      if (draftBuf.length === 0) {
        const logits = await runChunk(this, tMeta, [history[history.length - 1]], curKv, true, true);
        stats.verify_calls += 1;
        curKv += 1;
        const base = logits.length >= tMeta.vocab ? logits.length - tMeta.vocab : 0;
        const nt = argmaxRow(logits, base, tMeta.vocab);
        outTokens.push(nt);
        history.push(nt);
        if (stopSet.has(nt)) break;
        continue;
      }

      // Single-shot Batched Verify: [lastTok, draft[0], ..., draft[m-1]] (m + 1 tokens)
      const m = draftBuf.length;
      const verifyToks = [history[history.length - 1], ...draftBuf];
      const vLogits = await runChunk(this, tMeta, verifyToks, curKv, true, false);
      stats.verify_calls += 1;
      stats.total_proposed += m;

      const nRows = Math.floor(vLogits.length / tMeta.vocab);
      if (nRows < m + 1) {
        throw new Error(`verify function returned ${nRows} logit rows, expected at least ${m + 1}`);
      }

      let nAccept = 0;
      let mismatched = false;
      let hitStop = false;
      for (let j = 0; j < m; j++) {
        const targetTok = argmaxRow(vLogits, j * tMeta.vocab, tMeta.vocab);
        if (targetTok === draftBuf[j]) {
          outTokens.push(targetTok);
          history.push(targetTok);
          nAccept += 1;
          stats.total_accepted += 1;
          if (stopSet.has(targetTok) || outTokens.length >= maxNewTokens) {
            hitStop = true;
            break;
          }
        } else {
          outTokens.push(targetTok);
          history.push(targetTok);
          mismatched = true;
          if (stopSet.has(targetTok) || outTokens.length >= maxNewTokens) hitStop = true;
          break;
        }
      }
      if (!mismatched && !hitStop && outTokens.length < maxNewTokens) {
        const bonusTok = argmaxRow(vLogits, m * tMeta.vocab, tMeta.vocab);
        outTokens.push(bonusTok);
        history.push(bonusTok);
        if (stopSet.has(bonusTok)) hitStop = true;
      }

      if (usedNeural && m > 0) {
        neuralEma = 0.65 * neuralEma + 0.35 * (nAccept / m);
        if (neuralEma < 0.20) neuralCooldown = 8;
      }

      const newKv = curKv + nAccept + 1;
      this.kvTruncate(newKv);
      curKv = newKv;
      if (draftSession && draftKv > newKv) {
        draftSession.kvTruncate(newKv);
        draftKv = newKv;
      }
      if (hitStop) break;
    }

    stats.generated_tokens = outTokens.length;
    stats.acceptance_rate = stats.total_proposed > 0 ? stats.total_accepted / stats.total_proposed : 0.0;
    stats.tokens_per_verify = stats.verify_calls > 0 ? stats.generated_tokens / stats.verify_calls : 0.0;
    return { tokens: outTokens, stats };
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
    const ArrayType = RAW_ARRAYS[meta.dtype];
    return new ArrayType(this._wasm.memory.buffer, outPtr + (numel - count) * ArrayType.BYTES_PER_ELEMENT, count);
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
        if (this._wasmCtrlPtr) {
          ex.kiri_wasm_free(this._wasmCtrlPtr);
          this._wasmCtrlPtr = 0;
        }
      }
      this._wasmInputs.clear();
      this._wasmOutputs.clear();
      this._wasmShapes.clear();
    }

    if (this.backend === "webgpu") this._destroyWebGPU();
    this._releaseResources();
    this._safetensors = this._wasm = this._webgpu = null;
  }

  _ensureAlive() {
    if (this._destroyed || this._destroyPending) {
      throw new Error("KiriWebSession has been destroyed");
    }
  }

}

export { KIRI_DT, KIRI_U_MODE };
