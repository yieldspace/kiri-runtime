/**
 * Browser-only Multi-Function Graph IR v2 `KiriBundleSession` and generic dynamic pipeline drivers.
 *
 * Pure ES Module using only standard Web APIs (`fetch`, `URL`, `ArrayBuffer`, `TypedArray`,
 * `BigInt64Array`, `TextDecoder`, `JSON`). Zero Node.js or Deno dependencies.
 */

import { KiriWebSession, parseSafetensors } from "./graph_session.mjs";
import { RAW_ARRAYS, floatValues, normalizeDtypeStr, numelOf, sampleScores } from "./graph_common.mjs";

const deviceState = Symbol("deviceState");

function _hasOwn(object, key) {
  return object != null && Object.prototype.hasOwnProperty.call(object, key);
}

async function _resolveGraphJson(graphUrlOrJson) {
  if (typeof graphUrlOrJson === "string" && graphUrlOrJson.trimStart().startsWith("{")) {
    return JSON.parse(graphUrlOrJson);
  }
  if (typeof graphUrlOrJson === "string" || graphUrlOrJson instanceof URL) {
    const resp = await fetch(graphUrlOrJson);
    if (!resp.ok) {
      throw new Error(`Failed to fetch kiri_graph.json from '${graphUrlOrJson}': HTTP ${resp.status}`);
    }
    return resp.json();
  }
  if (graphUrlOrJson instanceof ArrayBuffer || ArrayBuffer.isView(graphUrlOrJson)) {
    return JSON.parse(new TextDecoder().decode(graphUrlOrJson));
  }
  if (graphUrlOrJson && typeof graphUrlOrJson === "object" && !Array.isArray(graphUrlOrJson)) {
    return graphUrlOrJson;
  }
  throw new TypeError("graphUrlOrJson must be a URL, JSON string, ArrayBuffer/TypedArray, or object");
}

// Chunked, compressed and CORS responses may not expose a usable decoded
// length. Retain only the header and its final partial chunk. Reading the
// prefix before allocating keeps truncated length fields cheap to reject.
async function _weightPrefix(body, chunks) {
  const reader = body.getReader();
  let received = 0;
  async function prefix(size) {
    while (received < size) {
      const { done, value } = await reader.read();
      if (done) throw new Error("Truncated safetensors header");
      chunks.push(value);
      received += value.byteLength;
    }
    if (chunks[0].byteLength >= size) return chunks[0].subarray(0, size);
    const bytes = new Uint8Array(size);
    let offset = 0;
    for (const chunk of chunks) {
      const part = chunk.subarray(0, size - offset);
      bytes.set(part, offset);
      offset += part.byteLength;
    }
    return bytes;
  }
  try {
    const word = await prefix(8);
    const size = Number(new DataView(word.buffer, word.byteOffset, 8).getBigUint64(0, true)) + 8;
    const header = await prefix(size);
    const length = size + KiriWebSession._safetensorsPayloadSize(header.subarray(8));
    if (length <= 0x7fffffff) return length;
    // For noncanonical or very large images, use the received length
    // instead of reserving space based on unconfirmed offsets.
    for (;;) {
      const { done, value } = await reader.read();
      if (done) return prefix(received);
      chunks.push(value);
      received += value.byteLength;
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  } finally {
    reader.releaseLock();
  }
}

async function _resolveWeightsBuffer(weightsUrlOrBuf) {
  if (typeof weightsUrlOrBuf === "string" || weightsUrlOrBuf instanceof URL) {
    const resp = await fetch(weightsUrlOrBuf);
    if (!resp.ok) {
      throw new Error(`Failed to fetch model.safetensors from '${weightsUrlOrBuf}': HTTP ${resp.status}`);
    }
    if (!resp.body?.getReader) return resp.arrayBuffer();
    const encoding = resp.headers?.get?.("content-encoding");
    let length = Number(resp.headers?.get?.("content-length"));
    const declared = resp.type !== "cors" && (!encoding || encoding === "identity") &&
      Number.isSafeInteger(length) && length > 0;
    const chunks = [];
    if (!declared) {
      length = await _weightPrefix(resp.body, chunks);
      if (length instanceof Uint8Array) return length;
    } else if (length > 0x7fffffff) return resp.arrayBuffer();
    return {
      byteLength: length,
      async readInto(destination) {
        const reader = resp.body.getReader();
        let offset = 0, target;
        const append = value => {
          if (value.byteLength > length - offset) {
            if (declared) throw new Error("Safetensors response exceeds Content-Length");
            // As in the binary parser, ignore bytes beyond all tensors.
            value = value.subarray(0, length - offset);
          }
          // WASM memory growth during a pending read can detach this view.
          if (!target?.byteLength) target = destination();
          target.set(value, offset);
          offset += value.byteLength;
        };
        try {
          for (const chunk of chunks) append(chunk);
          chunks.length = 0;
          for (;;) {
            const { done, value } = await reader.read();
            if (done) break;
            append(value);
          }
          if (offset !== length) throw new Error("Truncated safetensors response");
        } catch (error) {
          await reader.cancel().catch(() => {});
          throw error;
        } finally {
          reader.releaseLock();
        }
      },
    };
  }
  if (weightsUrlOrBuf instanceof ArrayBuffer || ArrayBuffer.isView(weightsUrlOrBuf)) {
    return weightsUrlOrBuf;
  }
  throw new TypeError("weightsUrlOrBuf must be a URL or ArrayBuffer/ArrayBufferView");
}

function _normalizeBundleDoc(doc) {
  if (!doc || typeof doc !== "object") {
    throw new Error("Graph IR document must be a JSON object");
  }
  const multi = Number(doc.version) === 2 || (doc.functions && typeof doc.functions === "object");
  const rawFunctions = multi ? doc.functions || {} : { main: doc };
  const names = Object.keys(rawFunctions);
  if (!names.length) {
    throw new Error("Graph IR v2 bundle must contain a non-empty 'functions' object");
  }
  const defaultFn = multi ? String(doc.default_function || names[0]) : "main";
  if (!_hasOwn(rawFunctions, defaultFn)) {
    throw new Error(`default_function '${defaultFn}' not found in functions [${names.join(", ")}]`);
  }
  // Function subgraphs inherit the canonical Graph IR v2 envelope so WASM
  // `parse_graph_ir` never rejects stale per-function version stamps.
  const functions = Object.create(null);
  for (const name of names) {
    const spec = rawFunctions[name];
    if (spec && typeof spec === "object" && "version" in spec && Number(spec.version) !== 2) {
      const normalized = { ...spec };
      delete normalized.version;
      functions[name] = normalized;
    } else {
      functions[name] = spec;
    }
  }
  return {
    functions,
    default_function: defaultFn,
    pipeline: multi && doc.pipeline && typeof doc.pipeline === "object"
      ? { ...doc.pipeline } : { type: "single", function: defaultFn },
    metadata: doc.metadata && typeof doc.metadata === "object" ? { ...doc.metadata } : {},
  };
}

function _extractIOSpecs(meta) {
  const specs = tensors => Object.fromEntries(tensors.map(t => [
    t.name, { name: t.name, dtype: t.dtype.toLowerCase(), shape: t.shape, sym_shape: t.symShape },
  ]));
  return {
    inputs: specs(meta.inputs), inputOrder: meta.inputs.map(t => t.name),
    outputs: specs(meta.outputs), outputOrder: meta.outputs.map(t => t.name),
  };
}

function _attachMeta(arr, shape, dtype) {
  arr.shape = shape ? [...shape] : [];
  arr.dtype = dtype;
  return arr;
}

function _makeZeroTensor(spec, gpuSession) {
  if (gpuSession) return { [deviceState]: gpuSession._zeroDeviceState(spec.name) };
  const shape = spec.shape || [];
  const dt = String(spec.dtype || "f32").toLowerCase();
  const ArrayType = RAW_ARRAYS[normalizeDtypeStr(dt)] ?? Float32Array;
  return _attachMeta(new ArrayType(numelOf(shape)), shape, dt);
}

// Leave conversion to setInput so integer bounds are checked before narrowing.
function _formatPromptTensor(promptIds, spec, defaultRank = 2) {
  const shape = new Array(spec?.shape?.length ?? defaultRank).fill(1);
  if (shape.length) shape[shape.length - 1] = promptIds.length;
  return { data: promptIds, shape };
}

function _unwrapInput(val, spec, sourceDtype = val?.dtype) {
  if (val?.[deviceState]) return { data: val[deviceState], shape: val[deviceState].shape };
  if (val && typeof val === "object" && !ArrayBuffer.isView(val) && !Array.isArray(val) && "data" in val) {
    const inner = _unwrapInput(val.data, spec, sourceDtype);
    return {
      data: inner.data,
      shape: Array.isArray(val.shape) ? val.shape.map(Number) : inner.shape,
    };
  }
  if (ArrayBuffer.isView(val)) {
    // State outputs carry raw half bits. Preserve them only when the
    // consumer also expects that format, including across prefill and step.
    const half = val instanceof Uint16Array && _halfType(sourceDtype);
    const data = half && spec && half !== _halfType(spec.dtype)
      ? floatValues(val, half.toUpperCase()) : val;
    return {
      data,
      shape: Array.isArray(val.shape) ? val.shape.map(Number) : null,
    };
  }
  if (Array.isArray(val)) {
    const scalar = val.length === 1 && (typeof val[0] === "number" || typeof val[0] === "bigint");
    return { data: scalar ? val : val.flat(Infinity), shape: null };
  }
  throw new TypeError("Unsupported tensor input value; expected TypedArray, Array, or { data, shape }");
}

function _halfType(dtype) {
  switch (dtype?.toLowerCase()) {
    case "f16": case "float16": return "f16";
    case "bf16": case "bfloat16": return "bf16";
  }
}

function _argmaxRange(arr, start, end) {
  if (start < 0 || end <= start || end > arr.length) throw new RangeError("Invalid logits range");
  let bestIdx = 0;
  if (arr instanceof Uint16Array) {
    // Half formats use sign-magnitude ordering. Skip NaNs, tie signed
    // zeros and leave the index at 0 for a row of -Infinity/NaNs.
    const infinity = _halfType(arr.dtype) === "bf16" ? 0x7f80 : 0x7c00;
    let best = -infinity;
    for (let i = start; i < end; ++i) {
      const bits = arr[i], magnitude = bits & 0x7fff;
      const value = bits & 0x8000 ? -magnitude : magnitude;
      if (magnitude <= infinity && value > best) {
        best = value;
        bestIdx = i - start;
      }
    }
    return bestIdx;
  }
  let bestVal = -Infinity;
  for (let i = start; i < end; i += 1) {
    const v = Number(arr[i]);
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i - start;
    }
  }
  return bestIdx;
}

function _nowMs() {
  return typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function"
    ? globalThis.performance.now()
    : Date.now();
}

function _sampleLastStepToken(logitsArr, { temperature = 0, topP = 1.0, topK = 0, repetitionPenalty = 1.0, seenTokens = null, scratch = {} } = {}) {
  const hasRepPen = repetitionPenalty !== 1.0 && repetitionPenalty > 0 && seenTokens && seenTokens.size > 0;
  const vocab = logitsArr.shape?.length > 1 ? logitsArr.shape.at(-1) : logitsArr.length;
  const start = logitsArr.length - vocab;
  if (!(temperature > 0) && !hasRepPen) return _argmaxRange(logitsArr, start, logitsArr.length);
  if (scratch.scores?.length !== vocab) scratch.scores = new Float32Array(vocab);
  const scores = scratch.scores;
  floatValues(start ? logitsArr.subarray(start) : logitsArr, normalizeDtypeStr(logitsArr.dtype), scores);

  if (hasRepPen) {
    for (const tid of seenTokens) {
      if (tid >= 0 && tid < vocab) {
        scores[tid] = scores[tid] > 0 ? scores[tid] / repetitionPenalty : scores[tid] * repetitionPenalty;
      }
    }
  }

  if (!(temperature > 0)) {
    return _argmaxRange(scores, 0, vocab);
  }

  const invT = 1.0 / temperature;
  let maxScaled = -Infinity;
  for (let i = 0; i < vocab; i += 1) {
    const v = scores[i] * invT;
    scores[i] = v;
    if (v > maxScaled) maxScaled = v;
  }

  // Prune numerically negligible tail (exp(-20) < 2.1e-9) before sorting for fast large-vocab sampling
  return sampleScores(scores, maxScaled, topP, topK, scratch, maxScaled - 20.0) ?? _argmaxRange(scores, 0, vocab);
}

function _resolveFramesView(encFrames, fallbackSpec) {
  const data = ArrayBuffer.isView(encFrames) ? encFrames : encFrames?.data;
  if (!data) {
    throw new TypeError("encFrames must be a TypedArray (with .shape) or { data, shape }");
  }
  const shape = Array.isArray(encFrames.shape) ? encFrames.shape.map(Number) : null;

  let T;
  let D;
  let ndim;
  if (shape && shape.length === 3) {
    if (shape[0] !== 1) throw new Error("TDT / RNN-T decoding requires batch size 1");
    T = shape[1];
    D = shape[2];
    ndim = 3;
  } else if (shape && shape.length === 2) {
    T = shape[0];
    D = shape[1];
    ndim = 2;
  } else if (!shape && fallbackSpec && Array.isArray(fallbackSpec.shape) && fallbackSpec.shape.length >= 1) {
    D = fallbackSpec.shape[fallbackSpec.shape.length - 1];
    T = Math.floor(data.length / D);
    ndim = fallbackSpec.shape.length;
  } else {
    throw new Error("Cannot infer [T, D] from encFrames; provide .shape or { data, shape }");
  }
  if (!Number.isSafeInteger(D) || D <= 0 || !Number.isSafeInteger(T) || T < 0 || data.length !== T * D) {
    throw new Error("Invalid encoder frame shape");
  }
  const frameShape = fallbackSpec?.shape && numelOf(fallbackSpec.shape) === D
    ? fallbackSpec.shape : ndim === 3 ? [1, 1, D] : [1, D];
  const half = data instanceof Uint16Array && (_halfType(encFrames.dtype ?? data.dtype) || "f16");
  return {
    T,
    frame(t) {
      const slice = data.subarray(t * D, (t + 1) * D);
      // Keep a matching half-precision frame in its native format.
      // _unwrapInput converts it only if the joint graph needs another dtype.
      const values = half || slice instanceof Float32Array ? slice : floatValues(slice);
      return _attachMeta(values, frameShape, half || "f32");
    },
  };
}

function _alignTensorShape(tensor, targetSpec) {
  if (targetSpec?.shape?.length && numelOf(targetSpec.shape) === tensor.length) {
    tensor.shape = [...targetSpec.shape];
  }
  return tensor;
}

function _resolvePreferredBackend(fnSpec, options) {
  const pref = String(fnSpec.preferred_backend || "auto").toLowerCase();
  const rawOpt = String(options.device ?? options.backend ?? "auto").toLowerCase();
  const optBackend = rawOpt === "cpu" ? "wasm" : rawOpt;
  if ((options.strictBackend || options.overridePreferredBackend) && optBackend !== "auto") {
    return optBackend;
  }
  if (pref === "cpu" || pref === "wasm") {
    return "wasm";
  }
  if (pref === "webgpu") {
    return options.strictBackend || options.webgpuRuntime || globalThis.navigator?.gpu ? "webgpu" : "wasm";
  }
  return optBackend;
}

export class KiriBundleSession {
  /**
   * @param {object} bundleDoc Normalized v2 bundle IR document.
   * @param {Map<string, KiriWebSession>} sessions Loaded per-function sessions.
   * @param {Map<string, object>} ioSpecs Per-function input/output metadata.
   */
  constructor(bundleDoc, sessions, ioSpecs, shortlistIds = null) {
    this._doc = bundleDoc;
    this._sessions = sessions;
    this._ioSpecs = ioSpecs;
    this._shortlistIds = shortlistIds;
    this._destroyed = false;
    this._streamingStates = null;
    this._decodeState = new Map();
    this._streamingTdtState = null;
  }

  /**
   * Fetch/parse ONE `kiri_graph.json` (v1 or v2) and ONE `model.safetensors`,
   * and instantiate one `KiriWebSession` per function honoring `preferred_backend`.
   */
  static async load(graphUrlOrJson, weightsUrlOrBuf, options = {}) {
    const [rawDoc, source] = await Promise.all([
      _resolveGraphJson(graphUrlOrJson),
      _resolveWeightsBuffer(weightsUrlOrBuf),
    ]);
    // The sessions own their compiled graphs. Keep only the pipeline
    // configuration and I/O specs after loading, not the original IR.
    const { functions: specs, ...bundleDoc } = _normalizeBundleDoc(rawDoc);
    const sessions = new Map(Object.keys(specs).map(name => [name, null]));
    const ioSpecs = new Map();
    const resources = new Map();
    // Resolve GPU candidates first so the shared WASM image can omit
    // GPU-only weights. Keep public session order identical to the IR.
    const functions = Object.entries(specs).map(([name, spec]) =>
      [name, spec, _resolvePreferredBackend(spec, options)]);
    functions.sort((a, b) => Number(a[2] === "wasm") - Number(b[2] === "wasm"));
    const graphs = functions.map(([, spec]) => spec);
    // A WASM-only bundle can stream directly to its shared linear memory.
    // Mixed backends need one stable host image during all GPU uploads.
    let weightsBuf = source;
    if (source !== weightsUrlOrBuf && source.readInto && functions[0][2] !== "wasm" &&
        (options.webgpuRuntime || globalThis.navigator?.gpu)) {
      weightsBuf = new Uint8Array(source.byteLength);
      await source.readInto(() => weightsBuf);
    }

    try {
      for (const [fnName, fnSpec, backend] of functions) {
        const fnOpts = { ...options, backend, device: backend, _bundleResources: resources, _bundleGraphs: graphs };
        const sess = await KiriWebSession.load(fnSpec, weightsBuf, fnOpts);
        sessions.set(fnName, sess);
        const io = _extractIOSpecs(sess._ioMeta());
        if (options.prefillChunkSize) {
          for (const op of fnSpec.ops) {
            if (op.op !== "kv_cache_update") continue;
            io.prefillChunkSize = options.prefillChunkSize;
            if (op.attrs?.ring ?? op.ring) {
              const capacity = options.maxContextLength ?? op.attrs?.max_len ?? op.max_len ?? 1;
              io.ringCapacity = Math.min(io.ringCapacity ?? Infinity, capacity);
            }
          }
        }
        ioSpecs.set(fnName, io);
      }
    } catch (err) {
      for (const sess of sessions.values()) {
        try {
          sess?.destroy();
        } catch (_) {
          // ignore cleanup failure
        }
      }
      sessions.clear();
      throw err;
    }

    // Extract optional draft shortlist_ids I32 table before host weights are released.
    let shortlistIds = null;
    const slKey = bundleDoc.pipeline?.speculative?.shortlist_ids_weight;
    if (typeof slKey === "string" && slKey.length > 0) {
      let entry = resources.get("webgpu")?.safetensors?.tensors?.get(slKey) ?? null;
      if (!entry && (weightsBuf instanceof ArrayBuffer || ArrayBuffer.isView(weightsBuf))) {
        try {
          const parsed = parseSafetensors(weightsBuf);
          entry = parsed.tensors.get(slKey) ?? null;
        } catch (_) {
          // ignore if streaming-only buffer
        }
      }
      if (!entry && resources.get("wasm")?.weightsPtr && resources.get("wasm")?.weightBytes) {
        try {
          const wShared = resources.get("wasm");
          const view = new Uint8Array(wShared.runtime.memory.buffer, wShared.weightsPtr, wShared.weightBytes);
          const parsed = parseSafetensors(view);
          entry = parsed.tensors.get(slKey) ?? null;
        } catch (_) {
          // ignore
        }
      }
      if (entry && entry.bytes && entry.bytes.byteLength >= 4) {
        const copy = entry.bytes.slice();
        shortlistIds = new Int32Array(copy.buffer, copy.byteOffset, Math.floor(copy.byteLength / 4));
      }
    }

    KiriWebSession._releaseHostWeights(resources);
    return new KiriBundleSession(bundleDoc, sessions, ioSpecs, shortlistIds);
  }

  // --------------------------------------------------------------------------
  // Properties & Introspection
  // --------------------------------------------------------------------------

  get functionNames() {
    return Array.from(this._sessions.keys());
  }

  get defaultFunction() {
    return this._doc.default_function;
  }

  get backend() {
    return this.getSession(this.defaultFunction).backend;
  }

  get deviceName() {
    return this.getSession(this.defaultFunction).deviceName;
  }

  get pipeline() {
    return { ...this._doc.pipeline };
  }

  get metadata() {
    return { ...this._doc.metadata };
  }

  getSession(fnName) {
    this._ensureAlive();
    const sess = this._sessions.get(fnName);
    if (!sess) {
      throw new Error(`Unknown bundle function '${fnName}'; available: [${this.functionNames.join(", ")}]`);
    }
    return sess;
  }

  stats() {
    return this._stats(false);
  }

  arenaStats() {
    return this._stats(true);
  }

  _stats(arenaOnly) {
    this._ensureAlive();
    const totals = {
      total_arena_bytes: 0, total_naive_bytes: 0, weight_bytes: 0,
      total_run_alloc_count: 0, functions: {},
    };
    if (arenaOnly) {
      totals.total_num_ops = 0;
    } else {
      totals.backend = this.backend;
      totals.device_name = this.deviceName;
      totals.total_repacked_bytes = totals.total_ops_before = totals.total_ops_after = 0;
      totals.total_gpu_ops_dispatched = totals.total_cpu_fallback_ops = 0;
    }
    for (const [name, sess] of this._sessions) {
      const st = arenaOnly ? sess.arenaStats() : sess.stats();
      totals.functions[name] = st;
      totals.total_arena_bytes += Number(st.arena_bytes || 0);
      totals.total_naive_bytes += Number(st.naive_bytes || 0);
      totals.weight_bytes = Math.max(totals.weight_bytes, Number(st.weight_bytes || 0));
      totals.total_run_alloc_count += Number(st.run_alloc_count || 0);
      if (arenaOnly) {
        totals.total_num_ops += Number(st.num_ops || 0);
      } else {
        totals.total_repacked_bytes += Number(st.repacked_bytes || 0);
        totals.total_ops_before += Number(st.ops_before || st.num_ops || 0);
        totals.total_ops_after += Number(st.ops_after || st.num_ops || 0);
        totals.total_gpu_ops_dispatched += Number(st.gpu_ops_dispatched || 0);
        totals.total_cpu_fallback_ops += Number(st.cpu_fallback_ops || 0);
      }
    }
    return totals;
  }

  // --------------------------------------------------------------------------
  // Core Execution & Lifecycle
  // --------------------------------------------------------------------------

  async call(fnName, inputs, options) {
    if (this._pipelineRunning) throw new Error("Bundle pipeline is already running");
    return this._call(fnName, inputs, options);
  }

  async _call(fnName, inputs, { outputs: requested, lastStepOutputs, _deviceStates } = {}) {
    const sess = this.getSession(fnName);
    const io = this._ioSpecs.get(fnName);

    for (const name of io.inputOrder) {
      if (!_hasOwn(inputs, name)) {
        throw new Error(`Missing input '${name}' for function '${fnName}'`);
      }
    }
    for (const inName of Object.keys(inputs || {})) {
      const { data, shape } = _unwrapInput(inputs[inName], io.inputs[inName]);
      sess.setInput(inName, data, shape);
    }

    // The WASM backend completes synchronously. Copy its outputs before
    // yielding so a second call cannot replace them in the same arena.
    const run = sess.run({ outputs: requested, lastStepOutputs, _deviceStates });
    if (run) await run;
    const outputs = {};
    for (const outName of requested ?? io.outputOrder) {
      const state = _deviceStates?.get(outName);
      if (state) {
        outputs[outName] = { [deviceState]: state };
        continue;
      }
      const { data, shape } = sess._bundleOutput(outName, lastStepOutputs?.includes(outName));
      outputs[outName] = _attachMeta(data, shape, io.outputs[outName]?.dtype || "f32");
    }
    return outputs;
  }

  resetState() {
    this._ensureIdle();
    this._resetState();
  }

  /**
   * Truncate KV cache slots to `newLen` in O(layers) time with zero allocations.
   * If `fnName` is omitted, truncates all functions in the bundle.
   * @param {number} newLen
   * @param {string | null} [fnName=null]
   */
  kvTruncate(newLen, fnName = null) {
    this._ensureIdle();
    if (fnName != null) {
      this.getSession(fnName).kvTruncate(newLen);
    } else {
      for (const sess of this._sessions.values()) {
        sess.kvTruncate(newLen);
      }
    }
    if (Number(newLen) === 0) {
      this._streamingStates = null;
      this._decodeState.clear();
      this._streamingTdtState = null;
    }
  }

  _resetState() {
    for (const sess of this._sessions.values()) {
      sess.resetState();
    }
    this._streamingStates = null;
    this._decodeState.clear();
    this._streamingTdtState = null;
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    for (const sess of this._sessions.values()) {
      sess.destroy();
    }
    this._sessions.clear();
    this._streamingStates = null;
    this._decodeState.clear();
    this._streamingTdtState = null;
  }

  _ensureIdle() {
    this._ensureAlive();
    if (this._pipelineRunning) throw new Error("Bundle pipeline is already running");
    for (const session of this._sessions.values()) session._ensureIdle();
  }

  _ensureAlive() {
    if (this._destroyed) {
      throw new Error("KiriBundleSession has been destroyed");
    }
  }

  // --------------------------------------------------------------------------
  // TDT / RNN-T Incremental Greedy Decoder
  // --------------------------------------------------------------------------

  _resolveTdtConfig(config = null) {
    if (config && typeof config === "object") {
      return { ...config };
    }
    const pipe = this._doc.pipeline;
    if (pipe.type === "streaming_cached" && pipe.decoder && typeof pipe.decoder === "object") {
      return { ...pipe.decoder };
    }
    return { ...pipe };
  }

  async initTdtState(config = null) {
    return this._withPipeline(this._initTdtState, config);
  }

  _tdtPredictor(cfg, states, init) {
    const fn = String(cfg.prednet_function || "prednet_step");
    const input = String(cfg.pred_token_input || "token");
    const output = String(cfg.pred_output || "pred_proj");
    const pairs = Array.isArray(cfg.pred_state_pairs) ? cfg.pred_state_pairs : [];
    const specs = this._ioSpecs.get(fn)?.inputs || {};
    const names = new Set([output]);
    for (const [name, out] of pairs) {
      names.add(String(out));
      if (!init) continue;
      if (!specs[name]) throw new Error(`pred_state_pairs input '${name}' not found in function '${fn}'`);
      states[name] = _makeZeroTensor(specs[name]);
    }
    const token = _formatPromptTensor([0], specs[input]);
    const data = { ...states };
    const plan = { outputs: [...names] };
    return async label => {
      token.data[0] = label;
      data[input] = token;
      const result = await this._call(fn, data, plan);
      for (const [name, out] of pairs) states[name] = data[name] = result[out];
      return result[output];
    };
  }

  async _initTdtState(config) {
    const cfg = this._resolveTdtConfig(config);
    const blankId = Number(cfg.blank_id);
    const states = {};
    const predict = this._tdtPredictor(cfg, states, true);
    const predProj = await predict(blankId);
    return {
      pred_proj: predProj,
      states,
      last_token: blankId,
      time_offset: 0,
      skip_frames: 0,
      symbols_on_frame: 0,
      tokens: [],
      timestamps: [],
    };
  }

  async tdtDecodeFrames(encFrames, state = null, config = null) {
    return this._withPipeline(this._tdtDecodeFrames, encFrames, state, config);
  }

  async _tdtDecodeFrames(encFrames, state, config, commitFrames) {
    const cfg = this._resolveTdtConfig(config);
    const st = state || (await this._initTdtState(cfg));

    const pipeType = String(cfg.type || "tdt_greedy").toLowerCase();
    const jointFn = String(cfg.joint_function || "joint_step");
    const blankId = Number(cfg.blank_id);
    const durations = Array.isArray(cfg.durations)
      ? cfg.durations.map((d) => Number(d))
      : (pipeType === "rnnt_greedy" ? [1] : [0, 1, 2, 3, 4]);
    const maxSymbols = Number(cfg.max_symbols ?? 10);

    const jointEncIn = String(cfg.joint_enc_input || "enc_proj");
    const jointPredIn = String(cfg.joint_pred_input || "pred_proj");
    const jointOutName = String(cfg.joint_output || "logits");
    const predict = this._tdtPredictor(cfg, st.states, false);
    const jointSpecs = this._ioSpecs.get(jointFn)?.inputs || {};
    const jointEncSpec = jointSpecs[jointEncIn] || null;
    const jointPredSpec = jointSpecs[jointPredIn] || null;

    const framesView = _resolveFramesView(encFrames, jointEncSpec);
    // A duration can skip many frames. Convert only the frames actually
    // visited, without first expanding a committed prefix to float32.
    const totalT = Math.max(0, Math.min(commitFrames ?? framesView.T, framesView.T));
    if (!Number.isInteger(totalT)) throw new Error("Invalid encoder frame shape");
    let t = Number(st.skip_frames || 0);
    st.skip_frames = 0;
    const timeOffset = Number(st.time_offset || 0);
    let symbolsOnFrame = Number(st.symbols_on_frame || 0);
    let predProj = st.pred_proj;

    const newTokens = [];
    const newTimestamps = [];
    const useTdtDurations = durations.length > 1;
    const vocabEnd = blankId + 1;

    const jointPlan = { outputs: [jointOutName] };
    const jointInputs = {};
    let frameIndex = -1;
    while (t < totalT) {
      if (frameIndex !== t) {
        frameIndex = t;
        jointInputs[jointEncIn] = framesView.frame(t);
      }
      if (jointInputs[jointPredIn] !== predProj) {
        jointInputs[jointPredIn] = _alignTensorShape(predProj, jointPredSpec);
      }
      const jointOut = await this._call(jointFn, jointInputs, jointPlan);
      const logits = jointOut[jointOutName];
      const label = _argmaxRange(logits, 0, vocabEnd);

      let dur;
      if (useTdtDurations) {
        const durIdx = _argmaxRange(logits, vocabEnd, vocabEnd + durations.length);
        dur = durations[durIdx];
      } else {
        dur = label === blankId ? (durations.length > 0 ? durations[0] : 1) : 0;
      }

      if (label !== blankId) {
        newTokens.push(label);
        newTimestamps.push(timeOffset + t);
        predProj = await predict(label);
        st.last_token = label;
        if (dur === 0 && ++symbolsOnFrame < maxSymbols) continue;
      }
      t += dur === 0 ? 1 : dur;
      symbolsOnFrame = 0;
    }

    st.pred_proj = predProj;
    st.time_offset = timeOffset + totalT;
    st.skip_frames = Math.max(0, t - totalT);
    st.symbols_on_frame = symbolsOnFrame;
    st.tokens.push(...newTokens);
    st.timestamps.push(...newTimestamps);

    return {
      tokens: newTokens,
      timestamps: newTimestamps,
      state: st,
    };
  }

  // --------------------------------------------------------------------------
  // Streaming Cached Chunk Step
  // --------------------------------------------------------------------------

  async stepChunk(inputs, options = {}) {
    return this._withPipeline(this._stepChunk, inputs, options, true);
  }

  async _stepChunk(inputs, options, includeHistory) {
    if (options.reset) {
      this._resetState();
    }

    const cfg = options.config || this._doc.pipeline;
    const commitFrames = cfg.commit_frames;
    const chunkFn = String(cfg.chunk_function || "encoder_chunk");
    const statePairs = Array.isArray(cfg.state_pairs) ? cfg.state_pairs : [];
    const chunkSpecs = this._ioSpecs.get(chunkFn)?.inputs || {};
    const sess = this.getSession(chunkFn);
    const selected = options.outputs ?? cfg.outputs;
    const requested = selected == null ? null : new Set(selected);
    const keepStates = (options.gpuState ?? cfg.gpuState) !== false && sess.backend === "webgpu";

    if (this._streamingStates === null) {
      this._streamingStates = {};
      for (const pair of statePairs) {
        const inName = String(pair[0]);
        if (!chunkSpecs[inName]) {
          throw new Error(`streaming_cached state_pairs input '${inName}' not found in function '${chunkFn}'`);
        }
        this._streamingStates[inName] = _makeZeroTensor(chunkSpecs[inName], keepStates && sess);
      }
    }

    const callInputs = { ...this._streamingStates, ...(inputs || {}) };
    const decCfg = cfg.decoder && typeof cfg.decoder === "object" ? cfg.decoder : null;
    const encOutKey = decCfg ? String(cfg.chunk_output || decCfg.encoder_output || "enc_proj") : null;
    let plan;
    if (requested) {
      const names = new Set(requested);
      if (encOutKey) names.add(encOutKey);
      const specs = this._ioSpecs.get(chunkFn).outputs;
      const deviceStates = new Map();
      for (const [input, output] of statePairs) {
        if (keepStates && !names.has(output)) deviceStates.set(output, null);
        if (chunkSpecs[input]?.dtype !== specs[output]?.dtype) deviceStates.delete(output);
        names.add(output);
      }
      plan = { outputs: Array.from(names), _deviceStates: deviceStates.size ? deviceStates : null };
    }
    const chunkOut = await this._call(chunkFn, callInputs, plan);
    const outputs = requested ? Object.fromEntries(Array.from(requested, name => [name, chunkOut[name]])) : chunkOut;

    for (const pair of statePairs) {
      const inName = String(pair[0]);
      const outName = String(pair[1]);
      this._streamingStates[inName] = chunkOut[outName];
    }

    if (decCfg) {
      const decType = String(decCfg.type || "tdt_greedy").toLowerCase();
      if (decType !== "tdt_greedy" && decType !== "rnnt_greedy") {
        throw new Error(`Unsupported streaming_cached decoder type '${decType}'`);
      }
      if (this._streamingTdtState === null) {
        this._streamingTdtState = await this._initTdtState(decCfg);
      }
      const decRes = await this._tdtDecodeFrames(chunkOut[encOutKey], this._streamingTdtState, decCfg, commitFrames);
      return {
        outputs,
        tokens: decRes.tokens,
        timestamps: decRes.timestamps,
        all_tokens: includeHistory ? [...this._streamingTdtState.tokens] : undefined,
      };
    }

    return { outputs };
  }

  // --------------------------------------------------------------------------
  // Generic Dynamic Pipeline Driver
  // --------------------------------------------------------------------------

  async _runAutoregressive(inputs, cfg) {
    const prefillFn = cfg.prefill_function ? String(cfg.prefill_function) : null;
    const stepFn = String(
      cfg.step_function || (this._sessions.has("decode_step") ? "decode_step" : this.defaultFunction),
    );
    const tokenInput = String(cfg.token_input || cfg.tokenInput || "input_ids");
    const posInputRaw = cfg.pos_input ?? cfg.posInput ?? null;
    const posInput = posInputRaw ? String(posInputRaw) : null;
    const logitsOutput = String(cfg.logits_output || cfg.logitsOutput || "logits");
    const bosRaw = cfg.bos_id ?? cfg.bosId ?? null;
    const bosId = bosRaw !== null && bosRaw !== undefined ? Number(bosRaw) : null;
    const eosRaw = cfg.eos_id ?? cfg.eosId ?? null;
    const stopSet = new Set();
    if (eosRaw !== null && eosRaw !== undefined) {
      stopSet.add(Number(eosRaw));
    }
    const rawStopIds = cfg.stopIds ?? cfg.stop_ids ?? null;
    if (rawStopIds && typeof rawStopIds[Symbol.iterator] === "function") {
      for (const sid of rawStopIds) {
        stopSet.add(Number(sid));
      }
    }

    const maxTokens = Number(cfg.maxTokens ?? cfg.max_tokens ?? 64);
    const temperature = Number(cfg.temperature ?? 0);
    const topP = Number(cfg.topP ?? cfg.top_p ?? 1.0);
    const topK = Number(cfg.topK ?? cfg.top_k ?? 0);
    const repetitionPenalty = Number(cfg.repetitionPenalty ?? cfg.repetition_penalty ?? 1.0);
    const onToken = typeof (cfg.onToken ?? cfg.on_token) === "function" ? (cfg.onToken ?? cfg.on_token) : null;
    const signal = cfg.signal ?? null;
    // Awaiting a synchronous WASM run drains only microtasks. Periodically
    // let UI events and abort signals run, even during a long prompt.
    let lastYield = _nowMs();
    let sinceYield = 0;
    const shouldYield = () => ++sinceYield >= 32 || _nowMs() - lastYield >= 12;
    const yieldTask = async () => {
      if (globalThis.scheduler?.yield) await globalThis.scheduler.yield();
      else await new Promise(resolve => setTimeout(resolve, 0));
      sinceYield = 0;
      lastYield = _nowMs();
    };

    const statePairs = Array.isArray(cfg.state_pairs) ? cfg.state_pairs : [];
    // Keep recurrent tensors off the host only when every participating
    // function can consume them without a device or dtype conversion.
    const stateLogits = statePairs.some(([, out]) => out === logitsOutput);
    const lastStepOutputs = cfg.lastLogitsOnly && !stateLogits ? [logitsOutput] : undefined;
    const functions = prefillFn && prefillFn !== stepFn ? [stepFn, prefillFn] : [stepFn];
    const stepSession = this.getSession(stepFn);
    const device = stepSession._webgpu?.device;
    const sameDevice = device && cfg.gpuState !== false &&
      functions.every(fn => this.getSession(fn)._webgpu?.device === device);
    const canShare = (input, dtype) => sameDevice && functions.every(fn => {
      const spec = this._ioSpecs.get(fn).inputs[input];
      return !spec || spec.dtype === dtype;
    });
    if (cfg.reset === undefined || cfg.reset) this._resetState();

    const { inputs: stepSpecs, outputs: stepOutputs } = this._ioSpecs.get(stepFn);
    const logitSpec = stepOutputs[logitsOutput];
    const stepTokSpec = stepSpecs[tokenInput];
    const stepPosSpec = posInput && stepSpecs[posInput];

    // Absolute position counts tokens actually consumed by the graph.
    const previous = this._decodeState.get(stepFn);
    let start = previous?.position ?? 0;
    if (posInput && _hasOwn(inputs, posInput)) {
      const { data } = _unwrapInput(inputs[posInput], stepPosSpec);
      if (data.length !== 1 || !Number.isSafeInteger(Number(data[0])) || Number(data[0]) < 0) {
        throw new Error("Position input must contain a single nonnegative integer");
      }
      start = Number(data[0]);
    }
    const states = {};
    const progress = { states, position: start };
    const consumed = count => {
      progress.position = start + count;
      this._decodeState.set(stepFn, progress);
    };
    for (const [input] of statePairs) {
      if (_hasOwn(inputs, input)) {
        states[input] = inputs[input];
      } else if (previous && _hasOwn(previous.states, input)) {
        states[input] = previous.states[input];
      } else {
        const fn = prefillFn && this._ioSpecs.get(prefillFn).inputs[input] ? prefillFn : stepFn;
        const spec = this._ioSpecs.get(fn).inputs[input];
        if (!spec) throw new Error(`state_pairs input '${input}' not found in graph IR`);
        states[input] = _makeZeroTensor(spec, canShare(input, spec.dtype) && this.getSession(fn));
      }
    }

    let promptIds;
    if (_hasOwn(inputs, tokenInput)) {
      const unwrapped = _unwrapInput(inputs[tokenInput], stepTokSpec);
      promptIds = Array.from(unwrapped.data, (v) => Number(v));
    } else if (bosId !== null) {
      promptIds = [bosId];
    } else {
      throw new Error(`autoregressive pipeline requires input '${tokenInput}' or config 'bos_id'`);
    }

    if (promptIds.length === 0) {
      throw new Error("autoregressive pipeline requires at least 1 prompt or BOS token");
    }

    if (signal?.aborted) {
      return { tokens: [], logits: null, aborted: true };
    }

    // Build each function's input bindings and output selection once.
    // Reuse token and position containers for all single-token calls.
    const prepare = fn => {
      const io = this._ioSpecs.get(fn);
      const data = {};
      const recurring = [];
      for (const name of io.inputOrder) {
        if (name === tokenInput || name === posInput) continue;
        if (_hasOwn(states, name)) recurring.push(name);
        else if (_hasOwn(inputs, name)) data[name] = inputs[name];
      }
      const token = io.inputs[tokenInput] && _formatPromptTensor([0], io.inputs[tokenInput]);
      const pos = posInput && io.inputs[posInput] && _formatPromptTensor([0], io.inputs[posInput], 1);
      const outputs = new Set([logitsOutput]);
      const deviceStates = new Map();
      for (const [input, output] of statePairs) {
        if (!io.outputs[output]) continue;
        // A mismatch on any consumer requires a host read for this output.
        if (!outputs.has(output)) deviceStates.set(output, null);
        if (!canShare(input, io.outputs[output].dtype)) deviceStates.delete(output);
        outputs.add(output);
      }
      const plan = { outputs: [...outputs], lastStepOutputs, _deviceStates: deviceStates.size ? deviceStates : null };
      // An abort can return the latest logits even partway through a prompt.
      const prefix = signal || stateLogits ? plan : { ...plan, outputs: plan.outputs.slice(1), lastStepOutputs: undefined };
      return async (ids, offset, intermediate = false) => {
        for (const name of recurring) data[name] = states[name];
        const batch = Array.isArray(ids);
        if (token) {
          if (!batch) token.data[0] = ids;
          data[tokenInput] = batch ? _formatPromptTensor(ids, io.inputs[tokenInput]) : token;
        }
        if (pos) {
          pos.data[0] = start + offset;
          data[posInput] = pos;
        }
        const out = await this._call(fn, data, intermediate ? prefix : plan);
        consumed(offset + (batch ? ids.length : 1));
        for (const [input, output] of statePairs) {
          if (_hasOwn(out, output)) states[input] = out[output];
        }
        return out[logitsOutput];
      };
    };
    const advance = prepare(stepFn);
    const seenTokens = repetitionPenalty !== 1.0 ? new Set(promptIds) : null;
    const sampleOpts = { temperature, topP, topK, repetitionPenalty, seenTokens, scratch: {} };
    const tStart = _nowMs();
    const promptLen = promptIds.length;
    const io = this._ioSpecs.get(prefillFn || stepFn);
    const tok = io.inputs[tokenInput];
    const dim = tok?.sym_shape?.at(-1);
    const capacity = typeof dim === "string" && dim ? tok.shape.at(-1) : 0;
    // A ring appends the whole chunk before attention. Near rollover
    // only single-token writes preserve every earlier query's keys.
    const chunk = io.prefillChunkSize && capacity > 0
      ? (start + promptLen > io.ringCapacity ? 1 : Math.min(promptLen, capacity, io.prefillChunkSize))
      : promptLen;
    // When the last prompt token runs as a single step, start feedback
    // on that same invocation. Only the finishing logits need a readback.
    const greedy = device && !onToken && !signal && !seenTokens && temperature <= 0 && !statePairs.length &&
      maxTokens > 1 && Number.isSafeInteger(maxTokens) && start + promptLen + maxTokens <= 0x7fffffff &&
      stepTokSpec && (!posInput || stepPosSpec) && logitSpec &&
      Object.keys(stepSpecs).every(name => name === tokenInput || name === posInput);
    const decoder = greedy && stepSession._gpuDecoder(tokenInput, posInput, logitsOutput);
    const finishGreedy = async (token, offset, tokens) => {
      const remaining = maxTokens - tokens.length;
      const tail = await stepSession._greedyTail(decoder, token, start + offset, remaining, stopSet, Boolean(lastStepOutputs));
      // A stop consumes its input without emitting a token.
      consumed(offset + tail.length + Number(tail.length < remaining));
      const { data, shape } = stepSession._bundleOutput(logitsOutput, Boolean(lastStepOutputs));
      return { tokens: tokens.concat(tail), logits: _attachMeta(data, shape, logitSpec.dtype) };
    };
    let lastLogits = null;
    if (prefillFn || (promptLen > 1 && capacity >= chunk)) {
      const prefill = prefillFn && prefillFn !== stepFn ? prepare(prefillFn) : advance;
      for (let i = 0; i < promptLen; i += chunk) {
        if (i && shouldYield()) await yieldTask();
        if (signal?.aborted) return { tokens: [], logits: lastLogits, aborted: true };
        const ids = chunk === promptLen ? promptIds : promptIds.slice(i, i + chunk);
        lastLogits = await prefill(ids, i, i + chunk < promptLen);
      }
    } else {
      for (let i = 0; i < promptLen; i++) {
        if (promptLen > 1 && shouldYield()) await yieldTask();
        if (signal?.aborted) return { tokens: [], logits: lastLogits, aborted: true };
        const last = i + 1 === promptLen;
        if (last && decoder?.feedback && !logitSpec.sym_shape) {
          return finishGreedy(promptIds[i], i, []);
        }
        lastLogits = await advance(promptIds[i], i, !last);
      }
    }

    const tDecodeStart = _nowMs();
    let nextTok = _sampleLastStepToken(lastLogits, sampleOpts);
    const generated = [];
    if (maxTokens <= 0 || signal?.aborted) {
      return { tokens: generated, logits: lastLogits, ...(signal?.aborted ? { aborted: true } : {}) };
    }
    if (decoder?.feedback && !stopSet.has(nextTok)) {
      return finishGreedy(nextTok, promptLen, [nextTok]);
    }

    // 2. Autoregressive decode loop
    let step = 0;
    while (true) {
      if (shouldYield()) await yieldTask();
      if (signal?.aborted) {
        return { tokens: generated, logits: lastLogits, aborted: true };
      }
      if (stopSet.has(nextTok)) {
        break;
      }
      generated.push(nextTok);
      if (seenTokens !== null) {
        seenTokens.add(nextTok);
      }

      if (onToken !== null) {
        const now = _nowMs();
        const elapsedMs = Math.max(0, now - tStart);
        const isPrefill = step === 0;
        const decodeElapsed = Math.max(0, now - tDecodeStart);
        const tokPerSec = isPrefill
          ? (elapsedMs > 0 ? (promptLen * 1000) / elapsedMs : 0)
          : (decodeElapsed > 0 ? (step * 1000) / decodeElapsed : 0);
        await onToken(nextTok, { step, elapsedMs, tokPerSec, isPrefill });
      }

      if (generated.length >= maxTokens || signal?.aborted) {
        break;
      }

      lastLogits = await advance(nextTok, promptLen + step);
      nextTok = _sampleLastStepToken(lastLogits, sampleOpts);
      step += 1;
    }

    return {
      tokens: generated,
      logits: lastLogits,
      ...(signal?.aborted ? { aborted: true } : {}),
    };
  }

  async generate(promptIds, options = {}) {
    return this._withPipeline(this._generate, promptIds, options);
  }

  async _generate(promptIds, options = {}) {
    const pipe = this._doc.pipeline;
    const prefillFn = pipe.prefill_function ? String(pipe.prefill_function) : null;
    const statePairs = Array.isArray(pipe.state_pairs) ? pipe.state_pairs : [];
    const stepFn = String(
      pipe.step_function || (this._sessions.has("decode_step") ? "decode_step" : this.defaultFunction),
    );
    const tokenInput = String(options.tokenInput ?? pipe.token_input ?? "input_ids");
    const posInputRaw = options.posInput !== undefined ? options.posInput : (pipe.pos_input ?? "pos_offset");
    const logitsOutput = String(options.logitsOutput ?? pipe.logits_output ?? "logits");
    const stopIds = options.stopIds !== undefined
      ? Array.from(options.stopIds, Number)
      : Array.from(pipe.stop_ids || [], Number);
    if (options.stopIds === undefined && pipe.eos_id !== undefined && pipe.eos_id !== null) {
      const eos = Number(pipe.eos_id);
      if (!stopIds.includes(eos)) stopIds.push(eos);
    }
    const maxNewTokens = Number(options.maxNewTokens ?? 64);
    const temperature = Number(options.temperature ?? 0.0);
    const topP = Number(options.topP ?? 1.0);
    const topK = Number(options.topK ?? 0);
    const repetitionPenalty = Number(options.repetitionPenalty ?? 1.0);
    const seed = options.seed ?? 0;
    const doReset = options.reset !== false;

    const stepSess = this.getSession(stepFn);
    const stepInputs = this._ioSpecs.get(stepFn)?.inputs || {};
    const posInput = posInputRaw && _hasOwn(stepInputs, posInputRaw)
      ? String(posInputRaw)
      : null;

    if (!prefillFn && statePairs.length === 0 && repetitionPenalty === 1.0 && !options.onToken && !options.signal) {
      if (doReset) this._resetState();
      const prompt = promptIds?.length == null ? Array.from(promptIds ?? []) : promptIds;
      const length = prompt.length;
      const tokens = await stepSess.generate(prompt, {
        tokenInput, posInput, logitsOutput, stopIds, maxNewTokens, temperature, topP, topK, seed, reset: false,
      });
      // Preserve the cursor for a following runPipeline(reset:false). The
      // last prediction is unconsumed at the limit or on a returned stop.
      const limit = maxNewTokens | 0;
      if (limit > 0) {
        const pending = tokens.length === limit || stopIds.includes(tokens.at(-1));
        const position = (this._decodeState.get(stepFn)?.position ?? 0) + length + tokens.length - Number(pending);
        this._decodeState.set(stepFn, { position, states: {} });
      }
      return tokens;
    }

    const res = await this._runAutoregressive(
      { [tokenInput]: promptIds },
      {
        ...pipe,
        type: "autoregressive",
        token_input: tokenInput,
        pos_input: posInput,
        logits_output: logitsOutput,
        stop_ids: stopIds,
        max_tokens: maxNewTokens,
        temperature,
        top_p: topP,
        top_k: topK,
        repetition_penalty: repetitionPenalty,
        lastLogitsOnly: true,
        reset: doReset,
      },
    );
    return res.tokens;
  }

  /**
   * Lossless speculative decoding (Prompt/N-gram Lookup + Self-Speculative Draft + Batched Verify).
   * Guaranteed bit-identical greedy output to `generate(..., { temperature: 0 })` across WASM and WebGPU.
   * Automatically resolves `pipeline.speculative` (`verify_function`, `draft_function`, `shortlist_ids_weight`).
   */
  async generateSpeculative(promptIds, options = {}) {
    return this._withPipeline(this._generateSpeculative, promptIds, options);
  }

  async _generateSpeculative(promptIds, options = {}) {
    const pipe = this._doc.pipeline || {};
    const specMeta = pipe.speculative && typeof pipe.speculative === "object" ? pipe.speculative : {};
    const verifyFn = String(
      options.verifyFn ?? options.verify_fn ?? specMeta.verify_function ?? pipe.step_function ?? this.defaultFunction,
    );
    const useDraft = options.useDraft ?? options.use_draft ?? true;
    const rawDraftFn = useDraft ? (options.draftFn ?? options.draft_fn ?? specMeta.draft_function ?? null) : null;
    const draftFn = rawDraftFn && this._sessions.has(String(rawDraftFn)) ? String(rawDraftFn) : null;

    const verifySess = this.getSession(verifyFn);
    const draftSess = draftFn ? this.getSession(draftFn) : null;

    const tokenInput = String(options.tokenInput ?? options.token_input ?? pipe.token_input ?? "input_ids");
    const posInput = options.posInput !== undefined
      ? options.posInput
      : (options.pos_input !== undefined ? options.pos_input : (pipe.pos_input ?? "pos_offset"));
    const logitsOutput = String(options.logitsOutput ?? options.logits_output ?? pipe.logits_output ?? "logits");
    const maxNewTokens = Number(options.maxNewTokens ?? options.max_new_tokens ?? 64);
    const draftTokens = Number(options.draftTokens ?? options.draft_tokens ?? 4);
    const ngramMax = Number(options.ngramMax ?? options.ngram_max ?? 4);
    const doReset = options.reset !== false;

    const stopIds = [];
    const rawStops = options.stopIds ?? options.stop_ids ?? null;
    if (rawStops != null) {
      for (const s of rawStops) stopIds.push(Number(s));
    } else if (pipe.eos_id !== undefined && pipe.eos_id !== null) {
      stopIds.push(Number(pipe.eos_id));
    }

    const shortlistIds = options.shortlistIds ?? options.shortlist_ids ?? this._shortlistIds ?? null;

    if (doReset) {
      this._decodeState.clear();
    }

    return await verifySess.generateSpeculative(promptIds, {
      draftSession: draftSess,
      maxNewTokens,
      draftTokens,
      ngramMax,
      stopIds,
      tokenInput,
      posInput,
      logitsOutput,
      shortlistIds,
      reset: doReset,
    });
  }

  async runPipeline(inputs, options = {}) {
    return this._withPipeline(this._executePipeline, inputs, options);
  }

  async _withPipeline(fn, ...args) {
    this._ensureIdle();
    this._pipelineRunning = true;
    try {
      return await fn.call(this, ...args);
    } finally {
      this._pipelineRunning = false;
    }
  }

  async _executePipeline(inputs, options) {
    const cfg = { ...this._doc.pipeline, ...options };
    const pipeType = String(cfg.type || "single").toLowerCase();

    if (pipeType === "single") {
      const fnName = String(cfg.function || this.defaultFunction);
      return await this._call(fnName, inputs);
    }

    if (pipeType === "autoregressive") {
      const result = await this._runAutoregressive(inputs, cfg);
      // Logits reused as recurrent state must retain their full shape.
      const logits = result.logits;
      if (cfg.lastLogitsOnly && logits?.length && logits.shape.length > 1) {
        const width = logits.shape.at(-1);
        result.logits = _attachMeta(logits.slice(-width), [width], logits.dtype);
      }
      return result;
    }

    if (pipeType === "tdt_greedy" || pipeType === "rnnt_greedy") {
      const encFn = String(cfg.encoder_function || "encoder");
      const encOutKey = String(cfg.encoder_output || "enc_proj");
      const encOut = await this._call(encFn, inputs);
      const encFrames = encOut[encOutKey];
      const dec = await this._tdtDecodeFrames(encFrames, null, cfg);
      return {
        tokens: dec.tokens,
        timestamps: dec.timestamps,
        encoder_outputs: encOut,
      };
    }

    if (pipeType === "streaming_cached") {
      if (cfg.reset === undefined || cfg.reset) this._resetState();
      const chunks = Array.isArray(inputs) ? inputs : Array.isArray(inputs?.chunks) ? inputs.chunks : [inputs];
      const start = this._streamingTdtState?.tokens.length || 0;
      const chunkOutputs = [];
      const options = { config: cfg };
      for (const chunk of chunks) {
        const { outputs } = await this._stepChunk(chunk, options);
        chunkOutputs.push(outputs);
      }
      if (cfg.decoder && typeof cfg.decoder === "object") {
        const state = this._streamingTdtState;
        return {
          tokens: state?.tokens.slice(start) ?? [],
          timestamps: state?.timestamps.slice(start) ?? [],
          chunk_outputs: chunkOutputs,
        };
      }
      return {
        chunk_outputs: chunkOutputs,
        outputs: chunkOutputs.at(-1) ?? {},
      };
    }

    throw new Error(
      `Unsupported pipeline type '${pipeType}'; expected one of 'single', 'autoregressive', 'tdt_greedy', 'rnnt_greedy', 'streaming_cached'`,
    );
  }
}
