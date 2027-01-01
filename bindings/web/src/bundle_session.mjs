/**
 * Browser-only Multi-Function Graph IR v2 `KiriBundleSession` and generic dynamic pipeline drivers.
 *
 * Pure ES Module using only standard Web APIs (`fetch`, `URL`, `ArrayBuffer`, `TypedArray`,
 * `BigInt64Array`, `TextDecoder`, `JSON`). Zero Node.js or Deno dependencies.
 */

import { KiriWebSession, bf16BitsToF32, extractGraphIoMeta, f16BitsToF32, sampleScores } from "./graph_session.mjs";

function _product(shape) {
  let n = 1;
  for (let i = 0; i < shape.length; i += 1) {
    n *= shape[i];
  }
  return n;
}

function _isPlainObject(val) {
  return val !== null && typeof val === "object" && !Array.isArray(val) && !ArrayBuffer.isView(val) && !(val instanceof ArrayBuffer) && !(val instanceof URL);
}

async function _resolveGraphJson(graphUrlOrJson) {
  if (typeof graphUrlOrJson === "string") {
    const trimmed = graphUrlOrJson.trimStart();
    if (trimmed.startsWith("{")) {
      return JSON.parse(graphUrlOrJson);
    }
    const resp = await fetch(graphUrlOrJson);
    if (!resp.ok) {
      throw new Error(`Failed to fetch kiri_graph.json from '${graphUrlOrJson}': HTTP ${resp.status}`);
    }
    return await resp.json();
  }
  if (graphUrlOrJson instanceof URL) {
    const resp = await fetch(graphUrlOrJson);
    if (!resp.ok) {
      throw new Error(`Failed to fetch kiri_graph.json from '${graphUrlOrJson}': HTTP ${resp.status}`);
    }
    return await resp.json();
  }
  if (graphUrlOrJson instanceof ArrayBuffer || ArrayBuffer.isView(graphUrlOrJson)) {
    const bytes = graphUrlOrJson instanceof ArrayBuffer
      ? new Uint8Array(graphUrlOrJson)
      : new Uint8Array(graphUrlOrJson.buffer, graphUrlOrJson.byteOffset, graphUrlOrJson.byteLength);
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  if (_isPlainObject(graphUrlOrJson)) {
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
        let offset = 0;
        const append = value => {
          if (value.byteLength > length - offset) {
            if (declared) throw new Error("Safetensors response exceeds Content-Length");
            // As in the binary parser, ignore bytes beyond all tensors.
            value = value.subarray(0, length - offset);
          }
          destination().set(value, offset);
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
  const version = Number(doc.version ?? 1);
  if (version === 2 || (doc.functions && typeof doc.functions === "object")) {
    const fnNames = Object.keys(doc.functions || {});
    if (fnNames.length === 0) {
      throw new Error("Graph IR v2 bundle must contain a non-empty 'functions' object");
    }
    const defaultFn = String(doc.default_function || fnNames[0]);
    if (!Object.prototype.hasOwnProperty.call(doc.functions, defaultFn)) {
      throw new Error(`default_function '${defaultFn}' not found in functions [${fnNames.join(", ")}]`);
    }
    const pipeline = (doc.pipeline && typeof doc.pipeline === "object")
      ? { ...doc.pipeline }
      : { type: "single", function: defaultFn };
    const metadata = (doc.metadata && typeof doc.metadata === "object") ? { ...doc.metadata } : {};
    return {
      format: String(doc.format || "kiri_graph_ir"),
      version: 2,
      name: String(doc.name || "bundle"),
      default_function: defaultFn,
      functions: { ...doc.functions },
      pipeline,
      metadata,
    };
  }

  // Backward-compatible v1 single-function graph
  const metadata = (doc.metadata && typeof doc.metadata === "object") ? { ...doc.metadata } : {};
  return {
    format: String(doc.format || "kiri_graph_ir"),
    version: 1,
    name: String(doc.name || "model"),
    default_function: "main",
    functions: { main: doc },
    pipeline: { type: "single", function: "main" },
    metadata,
  };
}

function _extractIOSpecs(fnDoc) {
  const meta = extractGraphIoMeta(fnDoc);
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

function _makeZeroTensor(spec) {
  const shape = spec.shape || [];
  const n = _product(shape);
  const dt = String(spec.dtype || "f32").toLowerCase();
  let arr;
  if (dt === "i64" || dt === "int64") {
    arr = new BigInt64Array(n);
  } else if (dt === "f16" || dt === "float16") {
    arr = new Uint16Array(n);
  } else if (dt === "i32" || dt === "int32") {
    arr = new Int32Array(n);
  } else if (dt === "i8" || dt === "int8") {
    arr = new Int8Array(n);
  } else if (dt === "u8" || dt === "uint8") {
    arr = new Uint8Array(n);
  } else {
    arr = new Float32Array(n);
  }
  return _attachMeta(arr, shape, dt);
}

// Leave conversion to setInput so integer bounds are checked before narrowing.
function _formatPromptTensor(promptIds, spec, defaultRank = 2) {
  const shape = new Array(spec?.shape?.length ?? defaultRank).fill(1);
  if (shape.length) shape[shape.length - 1] = promptIds.length;
  return { data: promptIds, shape };
}

function _formatTokenTensor(tokenId, spec) {
  return _formatPromptTensor([tokenId], spec);
}

function _formatPosTensor(posVal, spec) {
  return _formatPromptTensor([posVal], spec, 1);
}

const deviceState = Symbol("deviceState");

function _unwrapInput(val, spec, sourceDtype = val?.dtype) {
  if (val?.[deviceState]) return { data: val[deviceState], shape: val[deviceState].shape };
  if (val && typeof val === "object" && !ArrayBuffer.isView(val) && !Array.isArray(val) && "data" in val) {
    const inner = _unwrapInput(val.data, spec, sourceDtype);
    return {
      data: inner.data,
      shape: Array.isArray(val.shape) ? val.shape.map((d) => Number(d)) : inner.shape,
    };
  }
  if (ArrayBuffer.isView(val)) {
    // State outputs carry raw half bits. Preserve them only when the
    // consumer also expects that format, including across prefill and step.
    const half = val instanceof Uint16Array && _halfType(sourceDtype);
    const data = half && spec && half !== _halfType(spec.dtype)
      ? Float32Array.from(val, _decoder(val, half)) : val;
    return {
      data,
      shape: Array.isArray(val.shape) ? val.shape.map((d) => Number(d)) : null,
    };
  }
  if (Array.isArray(val)) {
    return { data: val.flat(Infinity), shape: null };
  }
  throw new TypeError("Unsupported tensor input value; expected TypedArray, Array, or { data, shape }");
}

function _halfType(dtype) {
  switch (dtype?.toLowerCase()) {
    case "f16": case "float16": return "f16";
    case "bf16": case "bfloat16": return "bf16";
  }
}

// Tensor state is stored in its raw dtype. Decode only the numeric region
// consumed by sampling / transcription, keeping all other outputs untouched.
function _decoder(arr, dtype = arr.dtype) {
  if (!(arr instanceof Uint16Array)) return Number;
  return _halfType(dtype) === "bf16" ? bf16BitsToF32 : f16BitsToF32;
}

function _argmaxRange(arr, start, end) {
  if (start < 0 || end <= start || end > arr.length) throw new RangeError("Invalid logits range");
  const decode = _decoder(arr);
  let bestIdx = 0;
  let bestVal = -Infinity;
  for (let i = start; i < end; i += 1) {
    const v = decode(arr[i]);
    if (v > bestVal) {
      bestVal = v;
      bestIdx = i - start;
    }
  }
  return bestIdx;
}

function _lastStepArgmax(logitsArr) {
  const shape = Array.isArray(logitsArr.shape) ? logitsArr.shape : null;
  if (!shape || shape.length <= 1) {
    return _argmaxRange(logitsArr, 0, logitsArr.length);
  }
  const vocab = shape[shape.length - 1];
  const start = logitsArr.length - vocab;
  return _argmaxRange(logitsArr, start, logitsArr.length);
}

function _nowMs() {
  return typeof globalThis.performance !== "undefined" && typeof globalThis.performance.now === "function"
    ? globalThis.performance.now()
    : Date.now();
}

function _sampleLastStepToken(logitsArr, { temperature = 0, topP = 1.0, topK = 0, repetitionPenalty = 1.0, seenTokens = null, scratch = {} } = {}) {
  const hasRepPen = repetitionPenalty !== 1.0 && repetitionPenalty > 0 && seenTokens && seenTokens.size > 0;
  if (!(temperature > 0) && !hasRepPen) {
    return _lastStepArgmax(logitsArr);
  }

  const shape = Array.isArray(logitsArr.shape) ? logitsArr.shape : null;
  const vocab = shape && shape.length > 1 ? shape[shape.length - 1] : logitsArr.length;
  const start = logitsArr.length - vocab;
  if (scratch.scores?.length !== vocab) scratch.scores = new Float32Array(vocab);
  const scores = scratch.scores;
  const decode = _decoder(logitsArr);
  for (let i = 0; i < vocab; i += 1) {
    scores[i] = decode(logitsArr[start + i]);
  }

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
  let data;
  let shape;
  if (encFrames && typeof encFrames === "object" && !ArrayBuffer.isView(encFrames) && "data" in encFrames) {
    data = encFrames.data;
    shape = Array.isArray(encFrames.shape) ? encFrames.shape.map((d) => Number(d)) : null;
  } else if (ArrayBuffer.isView(encFrames)) {
    data = encFrames;
    shape = Array.isArray(encFrames.shape) ? encFrames.shape.map((d) => Number(d)) : null;
  } else {
    throw new TypeError("encFrames must be a TypedArray (with .shape) or { data, shape }");
  }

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
  return { data, T, D, ndim, shape, decode: _decoder(data, encFrames.dtype ?? data.dtype) };
}

function _extractEncFrame(framesView, t, targetSpec) {
  const { data, D, ndim } = framesView;
  const slice = data.subarray(t * D, (t + 1) * D);
  const frame = slice instanceof Float32Array ? slice : Float32Array.from(slice, framesView.decode);
  let shape;
  if (targetSpec && Array.isArray(targetSpec.shape) && _product(targetSpec.shape) === D) {
    shape = [...targetSpec.shape];
  } else {
    shape = ndim === 3 ? [1, 1, D] : [1, D];
  }
  return _attachMeta(frame, shape, "f32");
}

function _alignTensorShape(tensor, targetSpec) {
  if (!targetSpec || !Array.isArray(targetSpec.shape) || targetSpec.shape.length === 0) {
    return tensor;
  }
  if (_product(targetSpec.shape) === tensor.length) {
    const out = tensor;
    out.shape = [...targetSpec.shape];
    return out;
  }
  return tensor;
}

function _sliceLeadingFrames(encFrames, count) {
  const view = _resolveFramesView(encFrames, null);
  const take = Math.max(0, Math.min(count, view.T));
  const slice = view.data.subarray(0, take * view.D);
  const sub = slice instanceof Float32Array ? slice : Float32Array.from(slice, view.decode);
  const shape = view.ndim === 3 ? [1, take, view.D] : [take, view.D];
  return _attachMeta(sub, shape, "f32");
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
    const hasGpu = typeof globalThis.navigator !== "undefined" && Boolean(globalThis.navigator?.gpu);
    if (hasGpu || options.webgpuRuntime) {
      return "webgpu";
    }
    return options.strictBackend ? "webgpu" : "wasm";
  }
  return optBackend;
}

export class KiriBundleSession {
  /**
   * @param {object} bundleDoc Normalized v2 bundle IR document.
   * @param {Map<string, KiriWebSession>} sessions Loaded per-function sessions.
   * @param {Map<string, object>} ioSpecs Per-function input/output metadata.
   */
  constructor(bundleDoc, sessions, ioSpecs) {
    this._doc = bundleDoc;
    this._sessions = sessions;
    this._ioSpecs = ioSpecs;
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
    const bundleDoc = _normalizeBundleDoc(rawDoc);
    const sessions = new Map(Object.keys(bundleDoc.functions).map(name => [name, null]));
    const ioSpecs = new Map();
    const resources = new Map();
    // Resolve GPU candidates first so the shared WASM image can omit
    // GPU-only weights. Keep public session order identical to the IR.
    const functions = Object.entries(bundleDoc.functions).map(([name, spec]) =>
      [name, spec, _resolvePreferredBackend(spec, options)]);
    functions.sort((a, b) => Number(a[2] === "wasm") - Number(b[2] === "wasm"));
    const graphs = functions.map(([, spec]) => spec);
    // A WASM-only bundle can stream directly to its shared linear memory.
    // Mixed backends need one stable host image during all GPU uploads.
    let weightsBuf = source;
    if (source !== weightsUrlOrBuf && source.readInto && functions.some(([, , backend]) => backend !== "wasm")) {
      weightsBuf = new Uint8Array(source.byteLength);
      await source.readInto(() => weightsBuf);
    }

    try {
      for (const [fnName, fnSpec, backend] of functions) {
        const fnOpts = { ...options, backend, device: backend, _bundleResources: resources, _bundleGraphs: graphs };
        const sess = await KiriWebSession.load(fnSpec, weightsBuf, fnOpts);
        sessions.set(fnName, sess);
        ioSpecs.set(fnName, _extractIOSpecs(fnSpec));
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

    KiriWebSession._releaseHostWeights(resources);
    return new KiriBundleSession(bundleDoc, sessions, ioSpecs);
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
    this._ensureAlive();
    const functions = {};
    let totalArenaBytes = 0;
    let totalNaiveBytes = 0;
    let totalRepackedBytes = 0;
    let weightBytes = 0;
    let totalOpsBefore = 0;
    let totalOpsAfter = 0;
    let totalGpuOps = 0;
    let totalCpuFallback = 0;
    let totalRunAllocCount = 0;

    for (const [fnName, sess] of this._sessions.entries()) {
      const st = sess.stats();
      functions[fnName] = st;
      totalArenaBytes += Number(st.arena_bytes || 0);
      totalNaiveBytes += Number(st.naive_bytes || 0);
      totalRepackedBytes += Number(st.repacked_bytes || 0);
      weightBytes = Math.max(weightBytes, Number(st.weight_bytes || 0));
      totalOpsBefore += Number(st.ops_before || st.num_ops || 0);
      totalOpsAfter += Number(st.ops_after || st.num_ops || 0);
      totalGpuOps += Number(st.gpu_ops_dispatched || 0);
      totalCpuFallback += Number(st.cpu_fallback_ops || 0);
      totalRunAllocCount += Number(st.run_alloc_count || 0);
    }

    return {
      backend: this.backend,
      device_name: this.deviceName,
      total_arena_bytes: totalArenaBytes,
      total_naive_bytes: totalNaiveBytes,
      total_repacked_bytes: totalRepackedBytes,
      weight_bytes: weightBytes,
      total_ops_before: totalOpsBefore,
      total_ops_after: totalOpsAfter,
      total_gpu_ops_dispatched: totalGpuOps,
      total_cpu_fallback_ops: totalCpuFallback,
      total_run_alloc_count: totalRunAllocCount,
      functions,
    };
  }

  arenaStats() {
    this._ensureAlive();
    const functions = {};
    let totalArenaBytes = 0;
    let totalNaiveBytes = 0;
    let weightBytes = 0;
    let totalNumOps = 0;
    let totalRunAllocCount = 0;

    for (const [fnName, sess] of this._sessions.entries()) {
      const st = sess.arenaStats();
      functions[fnName] = st;
      totalArenaBytes += Number(st.arena_bytes || 0);
      totalNaiveBytes += Number(st.naive_bytes || 0);
      weightBytes = Math.max(weightBytes, Number(st.weight_bytes || 0));
      totalNumOps += Number(st.num_ops || 0);
      totalRunAllocCount += Number(st.run_alloc_count || 0);
    }

    return {
      total_arena_bytes: totalArenaBytes,
      total_naive_bytes: totalNaiveBytes,
      weight_bytes: weightBytes,
      total_num_ops: totalNumOps,
      total_run_alloc_count: totalRunAllocCount,
      functions,
    };
  }

  // --------------------------------------------------------------------------
  // Core Execution & Lifecycle
  // --------------------------------------------------------------------------

  async call(fnName, inputs, options) {
    if (this._pipelineRunning) throw new Error("Bundle pipeline is already running");
    return this._call(fnName, inputs, options);
  }

  async _call(fnName, inputs, { outputs: requested, lastStepOutputs, _deviceStates } = {}) {
    this._ensureAlive();
    const sess = this.getSession(fnName);
    const io = this._ioSpecs.get(fnName);

    for (const name of io.inputOrder) {
      if (!Object.prototype.hasOwnProperty.call(inputs || {}, name)) {
        throw new Error(`Missing input '${name}' for function '${fnName}'`);
      }
    }
    for (const [inName, rawVal] of Object.entries(inputs || {})) {
      const spec = io?.inputs?.[inName] || null;
      const { data, shape } = _unwrapInput(rawVal, spec);
      sess.setInput(inName, data, shape);
    }

    // The WASM backend completes synchronously. Copy its outputs before
    // yielding so a second call cannot replace them in the same arena.
    const run = sess.run({ outputs: requested, lastStepOutputs, _deviceStates });
    if (run) await run;
    const outputs = {};
    for (const outName of requested ?? io.outputOrder) {
      if (_deviceStates?.get(outName)) {
        outputs[outName] = { [deviceState]: _deviceStates.get(outName) };
        continue;
      }
      const outSpec = io.outputs[outName];
      const outDt = outSpec?.dtype || "f32";
      const { data, shape } = sess._bundleOutput(outName, lastStepOutputs?.includes(outName));
      outputs[outName] = _attachMeta(data, shape, outDt);
    }
    return outputs;
  }

  resetState() {
    this._ensureIdle();
    this._resetState();
  }

  _resetState() {
    for (const sess of this._sessions.values()) {
      sess.resetState();
    }
    this._streamingStates = null;
    this._decodeState = new Map();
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
    this._decodeState = new Map();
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

  async _initTdtState(config) {
    const cfg = this._resolveTdtConfig(config);
    const predFn = String(cfg.prednet_function || "prednet_step");
    const predTokIn = String(cfg.pred_token_input || "token");
    const predOutName = String(cfg.pred_output || "pred_proj");
    const blankId = Number(cfg.blank_id);
    const predStatePairs = Array.isArray(cfg.pred_state_pairs) ? cfg.pred_state_pairs : [];

    const predSpecs = this._ioSpecs.get(predFn)?.inputs || {};
    const states = {};
    for (const pair of predStatePairs) {
      const inName = String(pair[0]);
      if (!predSpecs[inName]) {
        throw new Error(`pred_state_pairs input '${inName}' not found in function '${predFn}'`);
      }
      states[inName] = _makeZeroTensor(predSpecs[inName]);
    }

    const tokArr = _formatTokenTensor(blankId, predSpecs[predTokIn]);
    const predOut = await this._call(predFn, { ...states, [predTokIn]: tokArr });
    const predProj = predOut[predOutName];
    for (const pair of predStatePairs) {
      const inName = String(pair[0]);
      const outName = String(pair[1]);
      states[inName] = predOut[outName];
    }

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

  async _tdtDecodeFrames(encFrames, state, config) {
    const cfg = this._resolveTdtConfig(config);
    const st = state || (await this._initTdtState(cfg));

    const pipeType = String(cfg.type || "tdt_greedy").toLowerCase();
    const predFn = String(cfg.prednet_function || "prednet_step");
    const jointFn = String(cfg.joint_function || "joint_step");
    const blankId = Number(cfg.blank_id);
    const durations = Array.isArray(cfg.durations)
      ? cfg.durations.map((d) => Number(d))
      : (pipeType === "rnnt_greedy" ? [1] : [0, 1, 2, 3, 4]);
    const maxSymbols = Number(cfg.max_symbols ?? 10);

    const predTokIn = String(cfg.pred_token_input || "token");
    const predOutName = String(cfg.pred_output || "pred_proj");
    const jointEncIn = String(cfg.joint_enc_input || "enc_proj");
    const jointPredIn = String(cfg.joint_pred_input || "pred_proj");
    const jointOutName = String(cfg.joint_output || "logits");
    const predStatePairs = Array.isArray(cfg.pred_state_pairs) ? cfg.pred_state_pairs : [];

    const predSpecs = this._ioSpecs.get(predFn)?.inputs || {};
    const jointSpecs = this._ioSpecs.get(jointFn)?.inputs || {};
    const jointEncSpec = jointSpecs[jointEncIn] || null;
    const jointPredSpec = jointSpecs[jointPredIn] || null;
    const predTokSpec = predSpecs[predTokIn] || null;

    const framesView = _resolveFramesView(encFrames, jointEncSpec);
    const totalT = framesView.T;
    let t = Number(st.skip_frames || 0);
    st.skip_frames = 0;
    const timeOffset = Number(st.time_offset || 0);
    let symbolsOnFrame = Number(st.symbols_on_frame || 0);
    let predProj = st.pred_proj;
    const states = st.states;

    const newTokens = [];
    const newTimestamps = [];
    const useTdtDurations = durations.length > 1;
    const vocabEnd = blankId + 1;

    const jointPlan = { outputs: [jointOutName] };
    let frameIndex = -1, encT;
    while (t < totalT) {
      if (frameIndex !== t) {
        frameIndex = t;
        encT = _extractEncFrame(framesView, t, jointEncSpec);
      }
      const predT = _alignTensorShape(predProj, jointPredSpec);
      const jointOut = await this._call(jointFn, {
        [jointEncIn]: encT,
        [jointPredIn]: predT,
      }, jointPlan);
      const logits = jointOut[jointOutName];
      const label = _argmaxRange(logits, 0, vocabEnd);

      let dur;
      if (useTdtDurations) {
        const durIdx = _argmaxRange(logits, vocabEnd, vocabEnd + durations.length);
        dur = durations[durIdx];
      } else {
        dur = label === blankId ? (durations.length > 0 ? durations[0] : 1) : 0;
      }

      if (label === blankId) {
        if (dur === 0) dur = 1;
        t += dur;
        symbolsOnFrame = 0;
      } else {
        newTokens.push(label);
        newTimestamps.push(timeOffset + t);

        const tokArr = _formatTokenTensor(label, predTokSpec);
        const predOut = await this._call(predFn, { ...states, [predTokIn]: tokArr });
        predProj = predOut[predOutName];
        for (const pair of predStatePairs) {
          const inName = String(pair[0]);
          const outName = String(pair[1]);
          states[inName] = predOut[outName];
        }
        st.last_token = label;

        if (dur === 0) {
          symbolsOnFrame += 1;
          if (symbolsOnFrame >= maxSymbols) {
            t += 1;
            symbolsOnFrame = 0;
          }
        } else {
          t += dur;
          symbolsOnFrame = 0;
        }
      }
    }

    st.pred_proj = predProj;
    st.states = states;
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
    return this._withPipeline(this._stepChunk, inputs, options);
  }

  async _stepChunk(inputs, options) {
    if (options.reset) {
      this._resetState();
    }

    const cfg = options.config ? { ...options.config } : { ...this._doc.pipeline };
    const chunkFn = String(cfg.chunk_function || "encoder_chunk");
    const statePairs = Array.isArray(cfg.state_pairs) ? cfg.state_pairs : [];
    const chunkSpecs = this._ioSpecs.get(chunkFn)?.inputs || {};
    const sess = this.getSession(chunkFn);
    const selected = options.outputs ?? cfg.outputs;
    const requested = selected == null ? null : new Set(selected);
    const keepStates = requested && (options.gpuState ?? cfg.gpuState) !== false && sess.backend === "webgpu";

    if (this._streamingStates === null) {
      this._streamingStates = {};
      for (const pair of statePairs) {
        const inName = String(pair[0]);
        if (!chunkSpecs[inName]) {
          throw new Error(`streaming_cached state_pairs input '${inName}' not found in function '${chunkFn}'`);
        }
        this._streamingStates[inName] = keepStates
          ? { [deviceState]: sess._zeroDeviceState(inName) }
          : _makeZeroTensor(chunkSpecs[inName]);
      }
    }

    const callInputs = { ...this._streamingStates, ...(inputs || {}) };
    const decCfg = cfg.decoder && typeof cfg.decoder === "object" ? cfg.decoder : null;
    const encOutKey = decCfg ? String(cfg.chunk_output || decCfg.encoder_output || "enc_proj") : null;
    let plan;
    if (requested) {
      const names = new Set(requested);
      if (encOutKey) names.add(encOutKey);
      const host = new Set(names);
      const specs = this._ioSpecs.get(chunkFn).outputs;
      const deviceStates = new Map();
      for (const [input, output] of statePairs) {
        names.add(output);
        if (!keepStates || host.has(output) || chunkSpecs[input]?.dtype !== specs[output]?.dtype) {
          host.add(output);
          deviceStates.delete(output);
        } else {
          deviceStates.set(output, null);
        }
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
      let frames = chunkOut[encOutKey];
      if (cfg.commit_frames !== undefined && cfg.commit_frames !== null) {
        frames = _sliceLeadingFrames(frames, Number(cfg.commit_frames));
      }
      const decRes = await this._tdtDecodeFrames(frames, this._streamingTdtState, decCfg);
      return {
        outputs,
        tokens: decRes.tokens,
        timestamps: decRes.timestamps,
        all_tokens: [...this._streamingTdtState.tokens],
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
    const lastStepOutputs = cfg.lastLogitsOnly && !statePairs.some(([, out]) => out === logitsOutput)
      ? [logitsOutput] : undefined;
    const functions = [...new Set([stepFn, prefillFn].filter(Boolean))];
    const device = this.getSession(stepFn)._webgpu?.device;
    const sameDevice = device && cfg.gpuState !== false &&
      functions.every(fn => this.getSession(fn)._webgpu?.device === device);
    const plans = new Map();
    for (const fn of functions) {
      const specs = this._ioSpecs.get(fn).outputs;
      const outputs = new Set([logitsOutput]);
      const deviceStates = new Map();
      for (const [input, output] of statePairs) {
        if (!specs[output]) continue;
        // A single output can feed several inputs. A mismatch on any
        // consumer requires a host read for the entire output.
        if (sameDevice && !outputs.has(output)) deviceStates.set(output, null);
        outputs.add(output);
        if (deviceStates.has(output) && functions.some(name => {
          const spec = this._ioSpecs.get(name).inputs[input];
          return spec && spec.dtype !== specs[output].dtype;
        })) deviceStates.delete(output);
      }
      plans.set(fn, {
        outputs: Array.from(outputs), lastStepOutputs,
        _deviceStates: deviceStates.size ? deviceStates : null,
      });
    }
    const decodeCall = (fn, data) => this._call(fn, data, plans.get(fn));
    const doReset = cfg.reset !== undefined ? Boolean(cfg.reset) : true;

    if (doReset) {
      this._resetState();
    }

    const stepSpecs = this._ioSpecs.get(stepFn)?.inputs || {};
    const stepTokSpec = stepSpecs[tokenInput] || null;
    const stepPosSpec = posInput ? (stepSpecs[posInput] || null) : null;
    const stateInNames = new Set(statePairs.map((p) => String(p[0])));

    // Absolute position counts tokens actually consumed by the graph.
    const previous = this._decodeState.get(stepFn);
    let start = previous?.position ?? 0;
    if (posInput && Object.prototype.hasOwnProperty.call(inputs, posInput)) {
      const { data } = _unwrapInput(inputs[posInput], stepPosSpec);
      if (data.length !== 1 || !Number.isSafeInteger(Number(data[0])) || Number(data[0]) < 0) {
        throw new Error("Position input must contain a single nonnegative integer");
      }
      start = Number(data[0]);
    }
    const states = {};
    const consumed = (count) => this._decodeState.set(stepFn, { states, position: start + count });
    for (const pair of statePairs) {
      const inName = String(pair[0]);
      if (Object.prototype.hasOwnProperty.call(inputs, inName)) {
        states[inName] = inputs[inName];
      } else if (Object.prototype.hasOwnProperty.call(previous?.states ?? {}, inName)) {
        states[inName] = previous.states[inName];
      } else {
        const initSpec = (prefillFn ? this._ioSpecs.get(prefillFn)?.inputs?.[inName] : null) || stepSpecs[inName];
        if (!initSpec) {
          throw new Error(`state_pairs input '${inName}' not found in graph IR`);
        }
        states[inName] = _makeZeroTensor(initSpec);
      }
    }

    const extraInputs = {};
    for (const [k, v] of Object.entries(inputs || {})) {
      if (k !== tokenInput && k !== posInput && !stateInNames.has(k)) {
        extraInputs[k] = v;
      }
    }

    let promptIds;
    if (Object.prototype.hasOwnProperty.call(inputs || {}, tokenInput)) {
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

    const filterInputsFor = (fnName, baseIn) => {
      const fnSpecs = this._ioSpecs.get(fnName)?.inputs;
      if (!fnSpecs) return baseIn;
      const filtered = {};
      for (const [k, v] of Object.entries(baseIn)) {
        if (Object.prototype.hasOwnProperty.call(fnSpecs, k)) {
          filtered[k] = v;
        }
      }
      return filtered;
    };

    const seenTokens = repetitionPenalty !== 1.0 ? new Set(promptIds) : null;
    const sampleOpts = { temperature, topP, topK, repetitionPenalty, seenTokens, scratch: {} };
    const tStart = _nowMs();

    // 1. Prefill phase
    let lastLogits = null;
    if (prefillFn !== null) {
      const pfSpecs = this._ioSpecs.get(prefillFn)?.inputs || {};
      const pfTokSpec = pfSpecs[tokenInput] || null;
      const pfPosSpec = posInput ? (pfSpecs[posInput] || null) : null;
      const pfTokArr = _formatPromptTensor(promptIds, pfTokSpec);
      const pfBase = { ...extraInputs, ...states, [tokenInput]: pfTokArr };
      if (posInput !== null) {
        pfBase[posInput] = _formatPosTensor(start, pfPosSpec);
      }
      const pfIn = filterInputsFor(prefillFn, pfBase);
      const pfOut = await decodeCall(prefillFn, pfIn);
      consumed(promptIds.length);
      for (const pair of statePairs) {
        const inName = String(pair[0]);
        const outName = String(pair[1]);
        if (Object.prototype.hasOwnProperty.call(pfOut, outName)) {
          states[inName] = pfOut[outName];
        }
      }
      lastLogits = pfOut[logitsOutput];
    } else {
      let canBatchPrefill = promptIds.length === 1;
      if (!canBatchPrefill && stepTokSpec) {
        const dim = stepTokSpec.sym_shape?.at(-1);
        const hasSym = typeof dim === "string" && dim.length > 0;
        const maxSeq = stepTokSpec.shape.length > 0 ? stepTokSpec.shape[stepTokSpec.shape.length - 1] : 1;
        if (hasSym && maxSeq >= promptIds.length) {
          canBatchPrefill = true;
        }
      }

      if (canBatchPrefill) {
        const pArr = _formatPromptTensor(promptIds, stepTokSpec);
        const baseIn = { ...extraInputs, ...states, [tokenInput]: pArr };
        if (posInput !== null) {
          baseIn[posInput] = _formatPosTensor(start, stepPosSpec);
        }
        const out = await decodeCall(stepFn, filterInputsFor(stepFn, baseIn));
        consumed(promptIds.length);
        for (const pair of statePairs) {
          const inName = String(pair[0]);
          const outName = String(pair[1]);
          if (Object.prototype.hasOwnProperty.call(out, outName)) {
            states[inName] = out[outName];
          }
        }
        lastLogits = out[logitsOutput];
      } else {
        for (let pIdx = 0; pIdx < promptIds.length; pIdx += 1) {
          if (shouldYield()) await yieldTask();
          if (signal?.aborted) {
            return { tokens: [], logits: lastLogits, aborted: true };
          }
          const tokArr = _formatTokenTensor(promptIds[pIdx], stepTokSpec);
          const baseIn = { ...extraInputs, ...states, [tokenInput]: tokArr };
          if (posInput !== null) {
            baseIn[posInput] = _formatPosTensor(start + pIdx, stepPosSpec);
          }
          const out = await decodeCall(stepFn, filterInputsFor(stepFn, baseIn));
          consumed(pIdx + 1);
          for (const pair of statePairs) {
            const inName = String(pair[0]);
            const outName = String(pair[1]);
            if (Object.prototype.hasOwnProperty.call(out, outName)) {
              states[inName] = out[outName];
            }
          }
          lastLogits = out[logitsOutput];
        }
      }
    }

    const tDecodeStart = _nowMs();
    let nextTok = _sampleLastStepToken(lastLogits, sampleOpts);
    const generated = [];

    if (maxTokens <= 0 || signal?.aborted) {
      return { tokens: generated, logits: lastLogits, ...(signal?.aborted ? { aborted: true } : {}) };
    }

    const promptLen = promptIds.length;

    // The token-only greedy path needs no intermediate host logits.
    // Keep the ordinary loop for callbacks, cancellation, external states
    // or positions that would overflow the GPU feedback counter.
    if (device && !onToken && !signal && !seenTokens && temperature <= 0 && !statePairs.length &&
        maxTokens > 1 && Number.isSafeInteger(maxTokens) && start + promptLen + maxTokens <= 0x7fffffff &&
        !stopSet.has(nextTok) && stepTokSpec && (!posInput || stepPosSpec) &&
        Object.keys(stepSpecs).every(name => name === tokenInput || name === posInput)) {
      const session = this.getSession(stepFn);
      const decoder = session._gpuDecoder(tokenInput, posInput, logitsOutput);
      if (decoder.feedback) {
        const tail = await session._greedyTail(decoder, nextTok, start + promptLen, maxTokens - 1,
          stopSet, Boolean(lastStepOutputs));
        // A stop consumes its input without emitting a token.
        consumed(promptLen + tail.length + Number(tail.length < maxTokens - 1));
        const { data, shape } = session._bundleOutput(logitsOutput, Boolean(lastStepOutputs));
        const dtype = this._ioSpecs.get(stepFn).outputs[logitsOutput].dtype;
        return { tokens: [nextTok].concat(tail), logits: _attachMeta(data, shape, dtype) };
      }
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

      const tokArr = _formatTokenTensor(nextTok, stepTokSpec);
      const stepBase = { ...extraInputs, ...states, [tokenInput]: tokArr };
      if (posInput !== null) {
        stepBase[posInput] = _formatPosTensor(start + promptLen + step, stepPosSpec);
      }
      const stepIn = filterInputsFor(stepFn, stepBase);
      const stepOut = await decodeCall(stepFn, stepIn);
      consumed(promptLen + step + 1);
      for (const pair of statePairs) {
        const inName = String(pair[0]);
        const outName = String(pair[1]);
        if (Object.prototype.hasOwnProperty.call(stepOut, outName)) {
          states[inName] = stepOut[outName];
        }
      }
      lastLogits = stepOut[logitsOutput];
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
    const posInput = posInputRaw && Object.prototype.hasOwnProperty.call(stepInputs, posInputRaw)
      ? String(posInputRaw)
      : null;

    if (!prefillFn && statePairs.length === 0 && repetitionPenalty === 1.0 && !options.onToken && !options.signal) {
      if (doReset) this._resetState();
      return await stepSess.generate(promptIds, {
        tokenInput, posInput, logitsOutput, stopIds, maxNewTokens, temperature, topP, topK, seed, reset: false,
      });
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
        reset: doReset,
      },
    );
    return res.tokens;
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
      const state = await this._initTdtState(cfg);
      const dec = await this._tdtDecodeFrames(encFrames, state, cfg);
      return {
        tokens: dec.tokens,
        timestamps: dec.timestamps,
        encoder_outputs: encOut,
      };
    }

    if (pipeType === "streaming_cached") {
      const doReset = cfg.reset !== undefined ? Boolean(cfg.reset) : true;
      if (doReset) {
        this._resetState();
      }
      let chunks;
      if (Array.isArray(inputs)) {
        chunks = inputs;
      } else if (inputs && typeof inputs === "object" && Array.isArray(inputs.chunks)) {
        chunks = inputs.chunks;
      } else {
        chunks = [inputs];
      }

      const hasDecoder = Boolean(cfg.decoder && typeof cfg.decoder === "object");
      const chunkOutputs = [];
      const allTokens = [];
      const allTimestamps = [];

      for (const ch of chunks) {
        const res = await this._stepChunk(ch, { reset: false, config: cfg });
        chunkOutputs.push(res.outputs);
        if (hasDecoder) {
          allTokens.push(...res.tokens);
          allTimestamps.push(...res.timestamps);
        }
      }

      if (hasDecoder) {
        return {
          tokens: allTokens,
          timestamps: allTimestamps,
          chunk_outputs: chunkOutputs,
        };
      }
      return {
        chunk_outputs: chunkOutputs,
        outputs: chunkOutputs.length > 0 ? chunkOutputs[chunkOutputs.length - 1] : {},
      };
    }

    throw new Error(
      `Unsupported pipeline type '${pipeType}'; expected one of 'single', 'autoregressive', 'tdt_greedy', 'rnnt_greedy', 'streaming_cached'`,
    );
  }
}
