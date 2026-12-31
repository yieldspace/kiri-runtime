/**
 * Browser-only Multi-Function Graph IR v2 `KiriBundleSession` and generic dynamic pipeline drivers.
 *
 * Pure ES Module using only standard Web APIs (`fetch`, `URL`, `ArrayBuffer`, `TypedArray`,
 * `BigInt64Array`, `TextDecoder`, `JSON`). Zero Node.js or Deno dependencies.
 */

import { KiriWebSession } from "./graph_session.mjs";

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

async function _resolveWeightsBuffer(weightsUrlOrBuf) {
  if (typeof weightsUrlOrBuf === "string" || weightsUrlOrBuf instanceof URL) {
    const resp = await fetch(weightsUrlOrBuf);
    if (!resp.ok) {
      throw new Error(`Failed to fetch model.safetensors from '${weightsUrlOrBuf}': HTTP ${resp.status}`);
    }
    return await resp.arrayBuffer();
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
  const byId = new Map();
  for (const td of fnDoc.tensors || []) {
    if (td && td.id !== undefined) {
      byId.set(Number(td.id), td);
    }
  }
  const inputs = {};
  const inputOrder = [];
  for (let i = 0; i < (fnDoc.inputs || []).length; i += 1) {
    const td = byId.get(Number(fnDoc.inputs[i]));
    if (!td) continue;
    const name = String(td.name || `input_${i}`);
    const spec = {
      name,
      dtype: String(td.dtype || "f32").toLowerCase(),
      shape: Array.isArray(td.shape) ? td.shape.map((d) => Number(d)) : [],
      sym_shape: Array.isArray(td.sym_shape) ? [...td.sym_shape] : null,
    };
    inputs[name] = spec;
    inputOrder.push(name);
  }
  const outputs = {};
  const outputOrder = [];
  for (let i = 0; i < (fnDoc.outputs || []).length; i += 1) {
    const td = byId.get(Number(fnDoc.outputs[i]));
    if (!td) continue;
    const name = String(td.name || `output_${i}`);
    const spec = {
      name,
      dtype: String(td.dtype || "f32").toLowerCase(),
      shape: Array.isArray(td.shape) ? td.shape.map((d) => Number(d)) : [],
      sym_shape: Array.isArray(td.sym_shape) ? [...td.sym_shape] : null,
    };
    outputs[name] = spec;
    outputOrder.push(name);
  }
  return { inputs, inputOrder, outputs, outputOrder };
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

function _formatTokenTensor(tokenId, spec) {
  const dt = spec ? String(spec.dtype || "i64").toLowerCase() : "i64";
  const rank = spec && Array.isArray(spec.shape) ? spec.shape.length : 2;
  const shape = rank > 0 ? new Array(rank).fill(1) : [];
  let arr;
  if (dt === "i64" || dt === "int64") {
    arr = new BigInt64Array([BigInt(tokenId)]);
  } else if (dt === "i32" || dt === "int32") {
    arr = new Int32Array([Number(tokenId)]);
  } else {
    arr = new Float32Array([Number(tokenId)]);
  }
  return _attachMeta(arr, shape, dt);
}

function _formatPosTensor(posVal, spec) {
  const dt = spec ? String(spec.dtype || "i64").toLowerCase() : "i64";
  const rank = spec && Array.isArray(spec.shape) ? spec.shape.length : 1;
  const shape = rank > 0 ? new Array(rank).fill(1) : [];
  let arr;
  if (dt === "i32" || dt === "int32") {
    arr = new Int32Array([Number(posVal) | 0]);
  } else if (dt === "f32" || dt === "float32") {
    arr = new Float32Array([Number(posVal)]);
  } else {
    arr = new BigInt64Array([BigInt(posVal)]);
  }
  return _attachMeta(arr, shape, dt);
}

function _formatPromptTensor(promptIds, spec) {
  const dt = spec ? String(spec.dtype || "i64").toLowerCase() : "i64";
  const rank = spec && Array.isArray(spec.shape) ? spec.shape.length : 2;
  const shape = rank === 1 ? [promptIds.length] : [1, promptIds.length];
  let arr;
  if (dt === "i64" || dt === "int64") {
    arr = BigInt64Array.from(promptIds, (v) => BigInt(v));
  } else if (dt === "i32" || dt === "int32") {
    arr = Int32Array.from(promptIds, (v) => Number(v));
  } else {
    arr = Float32Array.from(promptIds, (v) => Number(v));
  }
  return _attachMeta(arr, shape, dt);
}

function _unwrapInput(val, spec) {
  if (val && typeof val === "object" && !ArrayBuffer.isView(val) && !Array.isArray(val) && "data" in val) {
    const inner = _unwrapInput(val.data, spec);
    return {
      data: inner.data,
      shape: Array.isArray(val.shape) ? val.shape.map((d) => Number(d)) : inner.shape,
    };
  }
  if (ArrayBuffer.isView(val)) {
    return {
      data: val,
      shape: Array.isArray(val.shape) ? val.shape.map((d) => Number(d)) : null,
    };
  }
  if (Array.isArray(val)) {
    const dt = spec ? String(spec.dtype || "f32").toLowerCase() : "f32";
    const flat = val.flat(Infinity);
    const data = (dt === "i64" || dt === "int64")
      ? BigInt64Array.from(flat, (v) => BigInt(v))
      : Float32Array.from(flat, (v) => Number(v));
    return { data, shape: null };
  }
  throw new TypeError("Unsupported tensor input value; expected TypedArray, Array, or { data, shape }");
}

function _argmaxRange(arr, start, end) {
  let bestIdx = 0;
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

function _sampleLastStepToken(logitsArr, { temperature = 0, topP = 1.0, topK = 0, repetitionPenalty = 1.0, seenTokens = null } = {}) {
  const hasRepPen = repetitionPenalty !== 1.0 && repetitionPenalty > 0 && seenTokens && seenTokens.size > 0;
  if (!(temperature > 0) && !hasRepPen) {
    return _lastStepArgmax(logitsArr);
  }

  const shape = Array.isArray(logitsArr.shape) ? logitsArr.shape : null;
  const vocab = shape && shape.length > 1 ? shape[shape.length - 1] : logitsArr.length;
  const start = logitsArr.length - vocab;
  const scores = new Float32Array(vocab);
  for (let i = 0; i < vocab; i += 1) {
    scores[i] = Number(logitsArr[start + i]);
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
  const cutoff = maxScaled - 20.0;
  const cands = [];
  for (let i = 0; i < vocab; i += 1) {
    const v = scores[i];
    if (v >= cutoff) {
      cands.push([i, v]);
    }
  }
  if (cands.length === 0) {
    return _argmaxRange(scores, 0, vocab);
  }

  cands.sort((a, b) => b[1] - a[1]);
  const limitK = topK > 0 && topK < cands.length ? topK : cands.length;

  let probSum = 0.0;
  const probs = new Float64Array(limitK);
  for (let i = 0; i < limitK; i += 1) {
    const p = Math.exp(cands[i][1] - maxScaled);
    probs[i] = p;
    probSum += p;
  }

  let activeCount = limitK;
  if (topP > 0 && topP < 1.0 && probSum > 0) {
    const target = topP * probSum;
    let cum = 0.0;
    activeCount = 0;
    let newSum = 0.0;
    for (let i = 0; i < limitK; i += 1) {
      cum += probs[i];
      newSum += probs[i];
      activeCount = i + 1;
      if (cum >= target) break;
    }
    probSum = newSum;
  }

  const r = Math.random() * probSum;
  let acc = 0.0;
  for (let i = 0; i < activeCount; i += 1) {
    acc += probs[i];
    if (r <= acc) {
      return cands[i][0];
    }
  }
  return cands[activeCount - 1][0];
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
    T = shape[1];
    D = shape[2];
    ndim = 3;
  } else if (shape && shape.length === 2) {
    T = shape[0];
    D = shape[1];
    ndim = 2;
  } else if (fallbackSpec && Array.isArray(fallbackSpec.shape) && fallbackSpec.shape.length >= 1) {
    D = fallbackSpec.shape[fallbackSpec.shape.length - 1];
    T = Math.floor(data.length / D);
    ndim = fallbackSpec.shape.length;
  } else {
    throw new Error("Cannot infer [T, D] from encFrames; provide .shape or { data, shape }");
  }
  return { data, T, D, ndim, shape };
}

function _extractEncFrame(framesView, t, targetSpec) {
  const { data, D, ndim } = framesView;
  const slice = data.subarray(t * D, (t + 1) * D);
  const copy = new Float32Array(slice);
  let shape;
  if (targetSpec && Array.isArray(targetSpec.shape) && _product(targetSpec.shape) === D) {
    shape = [...targetSpec.shape];
  } else {
    shape = ndim === 3 ? [1, 1, D] : [1, D];
  }
  return _attachMeta(copy, shape, "f32");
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
  const sub = new Float32Array(view.data.subarray(0, take * view.D));
  const shape = view.ndim === 3 ? [1, take, view.D] : [take, view.D];
  return _attachMeta(sub, shape, "f32");
}

function _resolvePreferredBackend(fnSpec, options) {
  const pref = String(fnSpec.preferred_backend || "auto").toLowerCase();
  const optBackend = options.backend || "auto";
  if (options.overridePreferredBackend && optBackend !== "auto") {
    return optBackend;
  }
  if (pref === "cpu" || pref === "wasm") {
    return "wasm";
  }
  if (pref === "webgpu") {
    const hasGpu = typeof globalThis.navigator !== "undefined" && Boolean(globalThis.navigator?.gpu);
    if (hasGpu) {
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
    this._streamingTdtState = null;
  }

  /**
   * Fetch/parse ONE `kiri_graph.json` (v1 or v2) and ONE `model.safetensors`,
   * and instantiate one `KiriWebSession` per function honoring `preferred_backend`.
   */
  static async load(graphUrlOrJson, weightsUrlOrBuf, options = {}) {
    const [rawDoc, weightsBuf] = await Promise.all([
      _resolveGraphJson(graphUrlOrJson),
      _resolveWeightsBuffer(weightsUrlOrBuf),
    ]);
    const bundleDoc = _normalizeBundleDoc(rawDoc);
    const sessions = new Map();
    const ioSpecs = new Map();

    try {
      for (const [fnName, fnSpec] of Object.entries(bundleDoc.functions)) {
        const backend = _resolvePreferredBackend(fnSpec, options);
        const fnOpts = { ...options, backend };
        let sess;
        try {
          sess = await KiriWebSession.load(fnSpec, weightsBuf, fnOpts);
        } catch (err) {
          if (backend === "webgpu" && !options.strictBackend) {
            sess = await KiriWebSession.load(fnSpec, weightsBuf, { ...options, backend: "wasm" });
          } else {
            throw err;
          }
        }
        sessions.set(fnName, sess);
        ioSpecs.set(fnName, _extractIOSpecs(fnSpec));
      }
    } catch (err) {
      for (const sess of sessions.values()) {
        try {
          sess.destroy();
        } catch (_) {
          // ignore cleanup failure
        }
      }
      sessions.clear();
      throw err;
    }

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

  async call(fnName, inputs) {
    this._ensureAlive();
    const sess = this.getSession(fnName);
    const io = this._ioSpecs.get(fnName);

    for (const [inName, rawVal] of Object.entries(inputs || {})) {
      const spec = io?.inputs?.[inName] || null;
      const { data, shape } = _unwrapInput(rawVal, spec);
      sess.setInput(inName, data, shape);
    }

    await sess.run();

    const outputs = {};
    for (const outName of io?.outputOrder || []) {
      const outSpec = io.outputs[outName];
      const outDt = outSpec?.dtype || "f32";
      const shape = sess.getShape(outName);
      if (outDt === "i64" || outDt === "int64") {
        const raw = typeof sess.getOutputI64 === "function"
          ? sess.getOutputI64(outName)
          : sess.getOutputRaw(outName);
        outputs[outName] = _attachMeta(new BigInt64Array(raw), shape, "i64");
      } else if (outDt === "f16" || outDt === "float16") {
        const raw = sess.getOutputRaw(outName);
        const copy = raw instanceof Uint16Array ? new Uint16Array(raw) : new Float32Array(raw);
        outputs[outName] = _attachMeta(copy, shape, raw instanceof Uint16Array ? "f16" : "f32");
      } else {
        const raw = sess.getOutput(outName);
        outputs[outName] = _attachMeta(new Float32Array(raw), shape, "f32");
      }
    }
    return outputs;
  }

  resetState() {
    this._ensureAlive();
    for (const sess of this._sessions.values()) {
      sess.resetState();
    }
    this._streamingStates = null;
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
    this._streamingTdtState = null;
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
    this._ensureAlive();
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
    const predOut = await this.call(predFn, { ...states, [predTokIn]: tokArr });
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
    this._ensureAlive();
    const cfg = this._resolveTdtConfig(config);
    const st = state || (await this.initTdtState(cfg));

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

    while (t < totalT) {
      const encT = _extractEncFrame(framesView, t, jointEncSpec);
      const predT = _alignTensorShape(predProj, jointPredSpec);
      const jointOut = await this.call(jointFn, {
        [jointEncIn]: encT,
        [jointPredIn]: predT,
      });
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
        const predOut = await this.call(predFn, { ...states, [predTokIn]: tokArr });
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
    this._ensureAlive();
    if (options.reset) {
      this.resetState();
    }

    const cfg = options.config ? { ...options.config } : { ...this._doc.pipeline };
    const chunkFn = String(cfg.chunk_function || "encoder_chunk");
    const statePairs = Array.isArray(cfg.state_pairs) ? cfg.state_pairs : [];
    const chunkSpecs = this._ioSpecs.get(chunkFn)?.inputs || {};

    if (this._streamingStates === null) {
      this._streamingStates = {};
      for (const pair of statePairs) {
        const inName = String(pair[0]);
        if (!chunkSpecs[inName]) {
          throw new Error(`streaming_cached state_pairs input '${inName}' not found in function '${chunkFn}'`);
        }
        this._streamingStates[inName] = _makeZeroTensor(chunkSpecs[inName]);
      }
    }

    const callInputs = { ...this._streamingStates, ...(inputs || {}) };
    const chunkOut = await this.call(chunkFn, callInputs);

    for (const pair of statePairs) {
      const inName = String(pair[0]);
      const outName = String(pair[1]);
      this._streamingStates[inName] = chunkOut[outName];
    }

    if (cfg.decoder && typeof cfg.decoder === "object") {
      const decCfg = cfg.decoder;
      const decType = String(decCfg.type || "tdt_greedy").toLowerCase();
      if (decType !== "tdt_greedy" && decType !== "rnnt_greedy") {
        throw new Error(`Unsupported streaming_cached decoder type '${decType}'`);
      }
      if (this._streamingTdtState === null) {
        this._streamingTdtState = await this.initTdtState(decCfg);
      }
      const encOutKey = String(cfg.chunk_output || decCfg.encoder_output || "enc_proj");
      let frames = chunkOut[encOutKey];
      if (cfg.commit_frames !== undefined && cfg.commit_frames !== null) {
        frames = _sliceLeadingFrames(frames, Number(cfg.commit_frames));
      }
      const decRes = await this.tdtDecodeFrames(frames, this._streamingTdtState, decCfg);
      return {
        outputs: chunkOut,
        tokens: decRes.tokens,
        timestamps: decRes.timestamps,
        all_tokens: [...this._streamingTdtState.tokens],
      };
    }

    return { outputs: chunkOut };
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

    const statePairs = Array.isArray(cfg.state_pairs) ? cfg.state_pairs : [];
    const doReset = cfg.reset !== undefined ? Boolean(cfg.reset) : true;

    if (doReset) {
      this.resetState();
    }

    const stepSpecs = this._ioSpecs.get(stepFn)?.inputs || {};
    const stepTokSpec = stepSpecs[tokenInput] || null;
    const stepPosSpec = posInput ? (stepSpecs[posInput] || null) : null;
    const stateInNames = new Set(statePairs.map((p) => String(p[0])));

    const states = {};
    for (const pair of statePairs) {
      const inName = String(pair[0]);
      if (Object.prototype.hasOwnProperty.call(inputs, inName)) {
        states[inName] = inputs[inName];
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
    const sampleOpts = { temperature, topP, topK, repetitionPenalty, seenTokens };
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
        pfBase[posInput] = _formatPosTensor(0, pfPosSpec);
      }
      const pfIn = filterInputsFor(prefillFn, pfBase);
      const pfOut = await this.call(prefillFn, pfIn);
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
        const hasSym = Boolean(stepTokSpec.sym_shape);
        const maxSeq = stepTokSpec.shape.length > 0 ? stepTokSpec.shape[stepTokSpec.shape.length - 1] : 1;
        if (hasSym && maxSeq >= promptIds.length) {
          canBatchPrefill = true;
        }
      }

      if (canBatchPrefill) {
        const pArr = _formatPromptTensor(promptIds, stepTokSpec);
        const baseIn = { ...extraInputs, ...states, [tokenInput]: pArr };
        if (posInput !== null) {
          baseIn[posInput] = _formatPosTensor(0, stepPosSpec);
        }
        const out = await this.call(stepFn, filterInputsFor(stepFn, baseIn));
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
          if (signal?.aborted) {
            return { tokens: [], logits: lastLogits, aborted: true };
          }
          const tokArr = _formatTokenTensor(promptIds[pIdx], stepTokSpec);
          const baseIn = { ...extraInputs, ...states, [tokenInput]: tokArr };
          if (posInput !== null) {
            baseIn[posInput] = _formatPosTensor(pIdx, stepPosSpec);
          }
          const out = await this.call(stepFn, filterInputsFor(stepFn, baseIn));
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

    // 2. Autoregressive decode loop
    let step = 0;
    while (true) {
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
        stepBase[posInput] = _formatPosTensor(promptLen + step, stepPosSpec);
      }
      const stepIn = filterInputsFor(stepFn, stepBase);
      const stepOut = await this.call(stepFn, stepIn);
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

  async runPipeline(inputs, options = {}) {
    this._ensureAlive();
    const cfg = { ...this._doc.pipeline, ...options };
    const pipeType = String(cfg.type || "single").toLowerCase();

    if (pipeType === "single") {
      const fnName = String(cfg.function || this.defaultFunction);
      return await this.call(fnName, inputs);
    }

    if (pipeType === "autoregressive") {
      return await this._runAutoregressive(inputs, cfg);
    }

    if (pipeType === "tdt_greedy" || pipeType === "rnnt_greedy") {
      const encFn = String(cfg.encoder_function || "encoder");
      const encOutKey = String(cfg.encoder_output || "enc_proj");
      const encOut = await this.call(encFn, inputs);
      const encFrames = encOut[encOutKey];
      const state = await this.initTdtState(cfg);
      const dec = await this.tdtDecodeFrames(encFrames, state, cfg);
      return {
        tokens: dec.tokens,
        timestamps: dec.timestamps,
        encoder_outputs: encOut,
      };
    }

    if (pipeType === "streaming_cached") {
      const doReset = cfg.reset !== undefined ? Boolean(cfg.reset) : true;
      if (doReset) {
        this.resetState();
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
        const res = await this.stepChunk(ch, { reset: false, config: cfg });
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
