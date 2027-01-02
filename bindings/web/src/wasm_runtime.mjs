/**
 * KIRI Zero-Dependency Browser WebAssembly Runtime (ES Module)
 *
 * Uses pure standard Browser Web APIs (`fetch`, `WebAssembly.instantiate`, `URL`, TypedArrays)
 * and expects zero WASM host imports (`{}`).
 *
 * A `memory.grow()` in any WASM call can detach the previous views.
 * Re-check the current memory buffer before reading or writing via TypedArrays.
 */

/** @type {Readonly<{NONE: -1, F32: 0, F16: 1, BF16: 2, I8: 3, U8: 4, I32: 5, I64: 6}>} */
export const KIRI_DT = Object.freeze({
  NONE: -1,
  F32: 0,
  F16: 1,
  BF16: 2,
  I8: 3,
  U8: 4,
  I32: 5,
  I64: 6,
});

/** @type {Readonly<{W4: 0, W8: 1, LINEAR: 2}>} */
export const KIRI_U_MODE = Object.freeze({
  W4: 0,
  W8: 1,
  LINEAR: 2,
});

/**
 * Return element byte width for a KIRI dtype code.
 * @param {number} dtype
 * @returns {number}
 */
function dtypeBytes(dtype) {
  switch (dtype) {
    case KIRI_DT.F32:
      return 4;
    case KIRI_DT.F16:
    case KIRI_DT.BF16:
      return 2;
    case KIRI_DT.I8:
      return 1;
    default:
      throw new TypeError(`Unsupported KIRI dtype code: ${dtype}`);
  }
}

/**
 * Convert an ArrayBuffer or ArrayBufferView into a zero-copy Uint8Array view.
 * @param {ArrayBuffer | ArrayBufferView} input
 * @returns {Uint8Array}
 */
function toBytes(input) {
  if (input instanceof Uint8Array) {
    return input;
  }
  if (ArrayBuffer.isView(input)) {
    return new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  }
  if (input instanceof ArrayBuffer) {
    return new Uint8Array(input);
  }
  throw new TypeError("Expected ArrayBuffer or ArrayBufferView");
}

/**
 * Wrap a freshly copied byte buffer into a TypedArray matching `dtype`.
 * @param {Uint8Array} bytes
 * @param {number} dtype
 * @param {boolean} rawOutput
 * @returns {Float32Array | Uint16Array | Int8Array | Uint8Array}
 */
function wrapOutput(bytes, dtype, rawOutput) {
  if (rawOutput) {
    return bytes;
  }
  if (dtype === KIRI_DT.F32) {
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 2);
  }
  if (dtype === KIRI_DT.F16 || dtype === KIRI_DT.BF16) {
    return new Uint16Array(bytes.buffer, bytes.byteOffset, bytes.byteLength >>> 1);
  }
  if (dtype === KIRI_DT.I8) {
    return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }
  return bytes;
}

function validateFwht({ x, signs, M, strideIn, strideOut, nHead, blockSize, xDtype }) {
  if (![M, strideIn, strideOut, nHead, blockSize].every(n => Number.isInteger(n) && n >= 0 && n <= 0x7fffffff) ||
      ![KIRI_DT.F32, KIRI_DT.F16, KIRI_DT.BF16].includes(xDtype) ||
      ![16, 32, 64, 128, 256, 512, 1024].includes(blockSize) || nHead % blockSize ||
      nHead > strideIn || nHead > strideOut || M * strideOut * dtypeBytes(xDtype) > 0x7fffffff) {
    throw new RangeError("Invalid FWHT dimensions or dtype");
  }
  if (M && nHead && (toBytes(x).byteLength < ((M - 1) * strideIn + nHead) * dtypeBytes(xDtype) ||
      toBytes(signs).byteLength < nHead)) throw new RangeError("Insufficient FWHT input or signs");
}

// Reject changed endpoints before comparing long shared prefixes.
function bytesEqual(a, b) {
  const len = a.byteLength;
  if (len !== b.byteLength || a[0] !== b[0] || a[len - 1] !== b[len - 1]) return false;
  let i = 0;
  if (((a.byteOffset | b.byteOffset) & 3) === 0) {
    const words = Math.floor(len / 4);
    const ua = new Uint32Array(a.buffer, a.byteOffset, words);
    const ub = new Uint32Array(b.buffer, b.byteOffset, words);
    for (; i < words; i++) if (ua[i] !== ub[i]) return false;
    i *= 4;
  }
  for (; i < len; i++) if (a[i] !== b[i]) return false;
  return true;
}

/**
 * Bounded, scoped ring cache for shared FWHT-rotated activations across
 * sibling projections (e.g. Q/K/V or gate/up linear layers sharing `x`).
 *
 * Check metadata first, then compare input bytes against detached snapshots
 * so mutated caller buffers never produce stale hits.
 */
export class SharedFwhtCache {
  /**
   * @param {number} [capacity=4] Maximum cached entries per active scope.
   */
  constructor(capacity = 4) {
    this.capacity = Math.max(1, capacity | 0);
    /** @type {Array<{entries: Array<object>, head: number}>} */
    this._scopes = [{ entries: [], head: 0 }];
    this._hits = 0;
    this._misses = 0;
    this._evictions = 0;
  }

  /** @returns {{entries: Array<object>, head: number}} */
  _active() {
    return this._scopes[this._scopes.length - 1];
  }

  /** Push a new isolated cache scope. */
  pushScope() {
    this._scopes.push({ entries: [], head: 0 });
  }

  /** Pop the current cache scope (never pops the root scope). */
  popScope() {
    if (this._scopes.length > 1) {
      this._scopes.pop();
    } else {
      this.clear();
    }
  }

  /** Clear entries in the active scope. */
  clear() {
    const scope = this._active();
    scope.entries.length = 0;
    scope.head = 0;
  }

  /** Reset hit/miss/eviction counters. */
  resetStats() {
    this._hits = 0;
    this._misses = 0;
    this._evictions = 0;
  }

  /**
   * Return cache statistics snapshot.
   * @returns {{hits: number, misses: number, evictions: number, size: number, capacity: number, scopeDepth: number}}
   */
  stats() {
    const scope = this._active();
    return {
      hits: this._hits,
      misses: this._misses,
      evictions: this._evictions,
      size: scope.entries.length,
      capacity: this.capacity,
      scopeDepth: this._scopes.length,
    };
  }

  /**
   * Look up a cached FWHT output by metadata and exact input bytes.
   * @param {object} meta
   * @param {Uint8Array} xBytes
   * @returns {Uint8Array | null}
   */
  get(meta, xBytes) {
    const scope = this._active();
    const entries = scope.entries;
    for (let i = entries.length - 1; i >= 0; i--) {
      const e = entries[i];
      if (
        e.M === meta.M &&
        e.K === meta.K &&
        e.strideOut === meta.strideOut &&
        e.nHead === meta.nHead &&
        e.seed === meta.seed &&
        e.blockSize === meta.blockSize &&
        e.inverse === meta.inverse &&
        e.xDtype === meta.xDtype &&
        e.cacheKey === meta.cacheKey &&
        (meta.signs ? e.signs && bytesEqual(e.signs, meta.signs) : !e.signs) &&
        bytesEqual(e.xCopy, xBytes)
      ) {
        this._hits += 1;
        return e.yCopy.slice();
      }
    }
    this._misses += 1;
    return null;
  }

  /**
   * Store a detached snapshot of `(xBytes -> yBytes)` in the active ring cache.
   * @param {object} meta
   * @param {Uint8Array} xBytes
   * @param {Uint8Array} yBytes
   */
  set(meta, xBytes, yBytes) {
    const scope = this._active();
    const entry = {
      M: meta.M,
      K: meta.K,
      strideOut: meta.strideOut,
      signs: meta.signs ? new Uint8Array(meta.signs) : null,
      nHead: meta.nHead,
      seed: meta.seed,
      blockSize: meta.blockSize,
      inverse: meta.inverse,
      xDtype: meta.xDtype,
      cacheKey: meta.cacheKey,
      xCopy: new Uint8Array(xBytes),
      yCopy: new Uint8Array(yBytes),
    };
    if (scope.entries.length < this.capacity) {
      scope.entries.push(entry);
    } else {
      scope.entries[scope.head] = entry;
      scope.head = (scope.head + 1) % this.capacity;
      this._evictions += 1;
    }
  }

  /**
   * Return cached bytes or compute, store, and return fresh bytes.
   * @param {object} meta
   * @param {Uint8Array} xBytes
   * @param {() => Uint8Array} computeFn
   * @returns {Uint8Array}
   */
  getOrCompute(meta, xBytes, computeFn) {
    const hit = this.get(meta, xBytes);
    if (hit !== null) {
      return hit;
    }
    const computed = computeFn();
    this.set(meta, xBytes, computed);
    return computed;
  }
}

/**
 * High-level runtime wrapper around an instantiated KIRI WASM32 module.
 */
export class KiriWasmRuntime {
  /**
   * @param {WebAssembly.Instance} instance
   * @param {WebAssembly.Module | null} [module=null]
   * @param {{fwhtCacheCapacity?: number}} [options={}]
   */
  constructor(instance, module = null, options = {}) {
    if (!instance || !instance.exports) {
      throw new TypeError("Invalid WebAssembly.Instance");
    }
    this.instance = instance;
    this.module = module;
    /** @type {Record<string, any>} */
    this.exports = instance.exports;
    if (!(this.exports.memory instanceof WebAssembly.Memory)) {
      throw new Error("KIRI WASM module does not export linear memory");
    }
    this.fwhtCache = new SharedFwhtCache(options.fwhtCacheCapacity ?? 4);
    if (typeof this.exports.kiri_cpu_init === "function") {
      this.exports.kiri_cpu_init();
    }
  }

  /** @returns {WebAssembly.Memory} */
  get memory() {
    return this.exports.memory;
  }

  // Refresh every view together, and only when an allocation grew memory.
  _heap() {
    const buffer = this.memory.buffer;
    if (this._views?.u8.buffer !== buffer) {
      this._views = {
        u8: new Uint8Array(buffer), f32: new Float32Array(buffer),
        u16: new Uint16Array(buffer), i8: new Int8Array(buffer),
      };
    }
    return this._views;
  }

  // Stage host inputs and output in one allocation. Capture resident view
  // offsets before any allocation because memory.grow detaches old views.
  // The final array element is reserved for the output.
  _stage(args, outBytes, tracker, init = false) {
    if (!Number.isInteger(outBytes) || outBytes < 0 || outBytes > 0xffffffff) {
      throw new RangeError(`Invalid WASM32 output size: ${outBytes}`);
    }
    const original = this.memory.buffer;
    const end = args.length - 1;
    const alignedOut = Math.ceil(outBytes / 16) * 16;
    let total = alignedOut;
    for (let i = 0; i < end; i++) {
      const data = args[i];
      if (data == null) {
        args[i] = 0;
      } else {
        if (!ArrayBuffer.isView(data) && !(data instanceof ArrayBuffer)) {
          throw new TypeError("Expected ArrayBuffer or ArrayBufferView");
        }
        if (!data.byteLength) {
          args[i] = 0;
        } else if (data.buffer === original && data.byteOffset && !(data.byteOffset & 15)) {
          args[i] = data.byteOffset;
        } else {
          if (data.buffer === original || data === original) args[i] = new Uint8Array(toBytes(data));
          total += Math.ceil(data.byteLength / 16) * 16;
        }
      }
    }
    if (init !== false && init !== true) {
      if (init.byteLength < outBytes) throw new RangeError("Insufficient initial output data");
      if (init.buffer === original || init === original) init = new Uint8Array(toBytes(init));
    }
    if (total > 0xffffffff) throw new RangeError("Kernel buffers exceed WASM32 address space");
    const base = total ? this.exports.kiri_wasm_alloc(total) >>> 0 : 0;
    if (base) tracker.push(base);
    let next = base + alignedOut;
    let heap = this._heap();
    for (let i = 0; i < end; i++) {
      const data = args[i];
      if (typeof data === "number") continue;
      // When the heap is fragmented, individual buffers can still fit.
      const ptr = base ? next : this._allocate(data.byteLength, tracker);
      if (!base) heap = this._heap();
      this._store(heap, data, ptr);
      args[i] = ptr;
      next += Math.ceil(data.byteLength / 16) * 16;
    }
    const out = outBytes ? base || this._allocate(outBytes, tracker) : 0;
    if (!base) heap = this._heap();
    if (init === true) heap.u8.fill(0, out, out + outBytes);
    else if (init !== false) {
      if (init.byteLength === outBytes) this._store(heap, init, out);
      else heap.u8.set(toBytes(init).subarray(0, outBytes), out);
    }
    args[end] = out;
    return args;
  }

  _store(heap, data, ptr) {
    if (data instanceof Float32Array) heap.f32.set(data, ptr >>> 2);
    else if (data instanceof Uint8Array) heap.u8.set(data, ptr);
    else if (data instanceof Int8Array) heap.i8.set(data, ptr);
    else if (data instanceof Uint16Array) heap.u16.set(data, ptr >>> 1);
    else heap.u8.set(toBytes(data), ptr);
  }

  _allocate(size, tracker) {
    const ptr = this.exports.kiri_wasm_alloc(size) >>> 0;
    if (!ptr) throw new Error(`kiri_wasm_alloc(${size}) returned null`);
    tracker.push(ptr);
    return ptr;
  }

  _readOut(ptr, bytes, dtype, raw) {
    const heap = this._heap();
    if (raw) return heap.u8.slice(ptr, ptr + bytes);
    if (dtype === KIRI_DT.F32) return heap.f32.slice(ptr / 4, (ptr + bytes) / 4);
    if (dtype === KIRI_DT.I8) return heap.i8.slice(ptr, ptr + bytes);
    return heap.u16.slice(ptr / 2, (ptr + bytes) / 2);
  }

  _freeAll(tracker) {
    const free = this.exports.kiri_wasm_free;
    if (typeof free === "function") {
      for (let i = tracker.length - 1; i >= 0; --i) free(tracker[i]);
    }
  }

  /** @returns {number} Current live bytes on the WASM allocator heap. */
  heapBytes() {
    return this.exports.kiri_wasm_heap_bytes() >>> 0;
  }

  /** @returns {boolean} Whether the compiled module has SIMD128 enabled. */
  hasSimd128() {
    return Boolean(this.exports.kiri_wasm_has_simd128());
  }

  /** @returns {number} ABI version reported by the WASM module. */
  abiVersion() {
    return this.exports.kiri_wasm_abi_version() | 0;
  }

  /** @returns {number} */
  numThreads() {
    return this.exports.kiri_cpu_num_threads() | 0;
  }

  /** @param {number} n */
  setNumThreads(n) {
    this.exports.kiri_cpu_set_num_threads(n | 0);
  }

  /**
   * Reset all persistent KV/streaming cache positions for a Graph IR session in O(1).
   * @param {number} sessPtr
   * @returns {number} KIRI status code (0 on success).
   */
  sessionResetState(sessPtr) {
    if (typeof this.exports.kiri_session_reset_state !== "function") {
      throw new Error("Loaded WASM module does not export kiri_session_reset_state");
    }
    return this.exports.kiri_session_reset_state(sessPtr >>> 0) | 0;
  }

  /**
   * Truncate all KV cache slots to `newLen` in O(layers) time with zero allocations.
   * @param {number} sessPtr
   * @param {number | bigint} newLen
   * @returns {number} KIRI status code (0 on success).
   */
  sessionKvTruncate(sessPtr, newLen) {
    if (typeof this.exports.kiri_session_kv_truncate !== "function") {
      throw new Error("Loaded WASM module does not export kiri_session_kv_truncate");
    }
    return this.exports.kiri_session_kv_truncate(sessPtr >>> 0, BigInt(newLen)) | 0;
  }

  /**
   * Low-level wrapper for `kiri_session_get_output` (I64) (zero-copy i64 output pointer & shape).
   * @param {number} sessPtr
   * @param {number} namePtr
   * @param {number} outPtrAddr
   * @param {number} shapePtr
   * @param {number} ndimPtr
   * @returns {number} KIRI status code (0 on success).
   */
  sessionGetOutputI64(sessPtr, namePtr, outPtrAddr, shapePtr, ndimPtr) {
    if (typeof this.exports.kiri_session_get_output !== "function") {
      throw new Error("Loaded WASM module does not export kiri_session_get_output");
    }
    return (
      this.exports.kiri_session_get_output(
        sessPtr >>> 0,
        namePtr >>> 0,
        KIRI_DT.I64,
        outPtrAddr >>> 0,
        shapePtr >>> 0,
        ndimPtr >>> 0,
      ) | 0
    );
  }

  /** @returns {string[]} */
  exportNames() {
    return Object.keys(this.exports);
  }

  /** @returns {WebAssembly.ModuleImportDescriptor[]} */
  imports() {
    if (!this.module) {
      return [];
    }
    return WebAssembly.Module.imports(this.module);
  }

  /** @returns {{hits: number, misses: number, evictions: number, size: number, capacity: number, scopeDepth: number}} */
  cacheStats() {
    return this.fwhtCache.stats();
  }

  /** Reset cache entries and stats. */
  resetCache() {
    this.fwhtCache.clear();
    this.fwhtCache.resetStats();
  }

  /** Clear entries in the active FWHT cache scope. */
  clearCache() {
    this.fwhtCache.clear();
  }

  /** Push a new FWHT cache scope. */
  pushCacheScope() {
    this.fwhtCache.pushScope();
  }

  /** Pop the active FWHT cache scope. */
  popCacheScope() {
    this.fwhtCache.popScope();
  }

  // W4 and W8 use the same staging and argument layout.
  w4Linear(params) { return this._quantLinear(4, params); }
  w8Linear(params) { return this._quantLinear(8, params); }

  _quantLinear(bits, {
    M,
    N,
    K,
    x,
    xDtype = KIRI_DT.F32,
    qw,
    scales,
    sDtype = xDtype,
    zeros = null,
    zDtype = KIRI_DT.NONE,
    bias = null,
    bDtype = KIRI_DT.NONE,
    groupSize = K,
    symmetric = true,
    rawOutput = false,
  }) {
    const outBytes = M * N * dtypeBytes(xDtype);
    if (M === 0 || N === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    const useSym = Boolean(symmetric) || zeros == null;
    const effZDtype = useSym ? KIRI_DT.NONE : (zDtype === KIRI_DT.NONE ? sDtype : zDtype);
    const effBDtype = bias == null ? KIRI_DT.NONE : (bDtype === KIRI_DT.NONE ? xDtype : bDtype);
    /** @type {number[]} */
    const allocs = [];
    try {
      const ptr = this._stage(
        [x, qw, scales, useSym ? null : zeros, bias, null], outBytes, allocs,
      );
      const outPtr = ptr[5];
      const fn = bits === 4 ? this.exports.kiri_cpu_w4_linear : this.exports.kiri_cpu_w8_linear;
      const rc = fn.call(this.exports,
        M | 0, N | 0, K | 0,
        ptr[0], xDtype | 0, ptr[1],
        ptr[2], sDtype | 0,
        ptr[3], effZDtype | 0,
        ptr[4], effBDtype | 0,
        outPtr, groupSize | 0, useSym ? 1 : 0,
      );
      if (rc !== 0) {
        throw new Error(`kiri_cpu_w${bits}_linear failed with error code ${rc}`);
      }
      return this._readOut(outPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }

  /**
   * Fused zero-materialization E8 Voronoi ladder linear (`k in {3, 4, 5, 6}`).
   */
  e8Linear({
    M,
    N,
    K,
    x,
    xDtype = KIRI_DT.F32,
    codes,
    scales,
    sDtype = xDtype,
    bias = null,
    bDtype = KIRI_DT.NONE,
    k = 4,
    groupBlocks = 0,
    rawOutput = false,
  }) {
    const outBytes = M * N * dtypeBytes(xDtype);
    if (M === 0 || N === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    const effBDtype = bias == null ? KIRI_DT.NONE : (bDtype === KIRI_DT.NONE ? xDtype : bDtype);
    /** @type {number[]} */
    const allocs = [];
    try {
      const [xPtr, cPtr, sPtr, bPtr, outPtr] = this._stage(
        [x, codes, scales, bias, null], outBytes, allocs,
      );
      const rc = this.exports.kiri_cpu_e8_linear(
        M | 0, N | 0, K | 0,
        xPtr, xDtype | 0,
        cPtr,
        sPtr, sDtype | 0,
        bPtr, effBDtype | 0,
        outPtr,
        k | 0, groupBlocks | 0,
      );
      if (rc !== 0) {
        throw new Error(`kiri_cpu_e8_linear failed with error code ${rc}`);
      }
      return this._readOut(outPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }

  /**
   * Fused block-FWHT transform.
   */
  fwhtBlock({
    x,
    signs,
    M,
    strideIn,
    strideOut = strideIn,
    nHead = strideIn,
    blockSize = 128,
    inverse = false,
    xDtype = KIRI_DT.F32,
    rawOutput = false,
  }) {
    validateFwht({ x, signs, M, strideIn, strideOut, nHead, blockSize, xDtype });
    const effOutStride = strideOut | 0;
    const effHead = nHead | 0;
    const outBytes = M * effOutStride * dtypeBytes(xDtype);
    if (M === 0 || effHead === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    /** @type {number[]} */
    const allocs = [];
    try {
      const [xPtr, sgPtr, yPtr] = this._stage(
        [x, signs, null], outBytes, allocs, effOutStride !== effHead,
      );
      const rc = this.exports.kiri_cpu_fwht_block(
        xPtr, sgPtr, yPtr,
        M | 0, strideIn | 0, effOutStride, effHead,
        blockSize | 0, inverse ? 1 : 0, xDtype | 0,
      );
      if (rc !== 0) {
        throw new Error(`kiri_cpu_fwht_block failed with error code ${rc}`);
      }
      return this._readOut(yPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }

  /**
   * Cached block-FWHT transform using `this.fwhtCache` (safe against input mutation).
   */
  fwhtCached({
    x,
    signs,
    M,
    strideIn,
    strideOut = strideIn,
    nHead = strideIn,
    blockSize = 128,
    seed = 0,
    inverse = false,
    xDtype = KIRI_DT.F32,
    cacheKey = "",
    rawOutput = false,
  }) {
    validateFwht({ x, signs, M, strideIn, strideOut, nHead, blockSize, xDtype });
    // Cache insertion follows the kernel, which may have grown memory.
    const snapshot = bytes => bytes.buffer === this.memory.buffer ? new Uint8Array(bytes) : bytes;
    const xBytes = snapshot(toBytes(x));
    const meta = {
      M: M | 0,
      K: strideIn | 0,
      strideOut,
      signs: snapshot(toBytes(signs)),
      nHead: nHead | 0,
      seed: seed | 0,
      blockSize: blockSize | 0,
      inverse: Boolean(inverse),
      xDtype: xDtype | 0,
      cacheKey: cacheKey == null ? "" : String(cacheKey),
    };
    const out = this.fwhtCache.getOrCompute(meta, xBytes, () =>
      /** @type {Uint8Array} */ (
        this.fwhtBlock({
          x: xBytes,
          signs,
          M,
          strideIn,
          strideOut,
          nHead,
          blockSize,
          inverse,
          xDtype,
          rawOutput: true,
        })
      ),
    );
    return wrapOutput(out, xDtype, rawOutput);
  }

  /**
   * Fused single-kernel FWHT -> E8 Voronoi ladder linear.
   */
  fwhtE8Linear({
    x,
    signs,
    codes,
    scales,
    bias = null,
    M,
    N,
    K,
    kLevel = 4,
    groupBlocks = 0,
    blockSize = 128,
    xDtype = KIRI_DT.F32,
    sDtype = xDtype,
    bDtype = KIRI_DT.NONE,
    rawOutput = false,
  }) {
    const outBytes = M * N * dtypeBytes(xDtype);
    if (M === 0 || N === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    const effBDtype = bias == null ? KIRI_DT.NONE : (bDtype === KIRI_DT.NONE ? xDtype : bDtype);
    /** @type {number[]} */
    const allocs = [];
    try {
      const [xPtr, sgPtr, cPtr, sPtr, bPtr, yPtr] = this._stage(
        [x, signs, codes, scales, bias, null], outBytes, allocs,
      );
      const rc = this.exports.kiri_cpu_fwht_e8_linear(
        M | 0, N | 0, K | 0,
        xPtr, xDtype | 0,
        sgPtr, blockSize | 0,
        cPtr,
        sPtr, sDtype | 0,
        bPtr, effBDtype | 0,
        yPtr,
        kLevel | 0, groupBlocks | 0,
      );
      if (rc !== 0) {
        throw new Error(`kiri_cpu_fwht_e8_linear failed with error code ${rc}`);
      }
      return this._readOut(yPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }

  /**
   * Accumulate LRQ-U branch into `y`: `y += lrq_u(h) + bias`.
   * If `y` is omitted/null, allocates a zero-initialized output buffer.
   */
  lrqUAdd({
    h,
    uWeight,
    uScales = null,
    uZeros = null,
    bias = null,
    y = null,
    M,
    N,
    R,
    uMode = KIRI_U_MODE.LINEAR,
    uGroupSize = R,
    uSymmetric = true,
    xDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.NONE,
    uZDtype = KIRI_DT.NONE,
    bDtype = KIRI_DT.NONE,
    rawOutput = false,
  }) {
    const outBytes = M * N * dtypeBytes(xDtype);
    if (M === 0 || N === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    const useSym = Boolean(uSymmetric) || uZeros == null;
    const effSDtype = uScales == null ? KIRI_DT.NONE : (uSDtype === KIRI_DT.NONE ? xDtype : uSDtype);
    const effZDtype = useSym ? KIRI_DT.NONE : (uZDtype === KIRI_DT.NONE ? effSDtype : uZDtype);
    const effBDtype = bias == null ? KIRI_DT.NONE : (bDtype === KIRI_DT.NONE ? xDtype : bDtype);
    /** @type {number[]} */
    const allocs = [];
    try {
      const [hPtr, uwPtr, usPtr, uzPtr, bPtr, yPtr] = this._stage(
        [h, uWeight, uScales, useSym ? null : uZeros, bias, null], outBytes, allocs, y == null ? true : toBytes(y),
      );
      const lrqFn = this.exports.kiri_cpu_lrq_u_add_ex || this.exports.kiri_cpu_lrq_u_add;
      const rc = lrqFn(
        hPtr, uwPtr, usPtr, uzPtr, bPtr, yPtr,
        M | 0, N | 0, R | 0,
        uMode | 0, uGroupSize | 0, useSym ? 1 : 0,
        xDtype | 0, effSDtype | 0, effZDtype | 0, effBDtype | 0,
      );
      if (rc !== 0) {
        throw new Error(`kiri_cpu_lrq_u_add failed with error code ${rc}`);
      }
      return this._readOut(yPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }

  /**
   * Combined E8 base linear + LRQ-U residual accumulation in a single WASM buffer.
   * Computes `y = e8_linear(x, codes, scales, bias) + lrq_u(h)` without an extra
   * JS copy between the two kernel invocations.
   */
  e8LrqLinear({
    M,
    N,
    K,
    R,
    x,
    h,
    codes,
    scales,
    bias = null,
    uWeight,
    uScales = null,
    uZeros = null,
    k = 4,
    groupBlocks = 0,
    uMode = KIRI_U_MODE.LINEAR,
    uGroupSize = R,
    uSymmetric = true,
    xDtype = KIRI_DT.F32,
    sDtype = xDtype,
    bDtype = KIRI_DT.NONE,
    uSDtype = KIRI_DT.NONE,
    uZDtype = KIRI_DT.NONE,
    rawOutput = false,
  }) {
    const outBytes = M * N * dtypeBytes(xDtype);
    if (M === 0 || N === 0) {
      return wrapOutput(new Uint8Array(0), xDtype, rawOutput);
    }
    const useSym = Boolean(uSymmetric) || uZeros == null;
    const effBDtype = bias == null ? KIRI_DT.NONE : (bDtype === KIRI_DT.NONE ? xDtype : bDtype);
    const effUSDtype = uScales == null ? KIRI_DT.NONE : (uSDtype === KIRI_DT.NONE ? xDtype : uSDtype);
    const effUZDtype = useSym ? KIRI_DT.NONE : (uZDtype === KIRI_DT.NONE ? effUSDtype : uZDtype);
    /** @type {number[]} */
    const allocs = [];
    try {
      const [xPtr, cPtr, sPtr, bPtr, hPtr, uwPtr, usPtr, uzPtr, yPtr] = this._stage(
        [x, codes, scales, bias, h, uWeight, uScales, useSym ? null : uZeros, null], outBytes, allocs,
      );
      const rc1 = this.exports.kiri_cpu_e8_linear(
        M | 0, N | 0, K | 0,
        xPtr, xDtype | 0,
        cPtr,
        sPtr, sDtype | 0,
        bPtr, effBDtype | 0,
        yPtr,
        k | 0, groupBlocks | 0,
      );
      if (rc1 !== 0) {
        throw new Error(`kiri_cpu_e8_linear failed with error code ${rc1}`);
      }

      const lrqFn = this.exports.kiri_cpu_lrq_u_add_ex || this.exports.kiri_cpu_lrq_u_add;
      const rc2 = lrqFn(
        hPtr, uwPtr, usPtr, uzPtr, 0, yPtr,
        M | 0, N | 0, R | 0,
        uMode | 0, uGroupSize | 0, useSym ? 1 : 0,
        xDtype | 0, effUSDtype | 0, effUZDtype | 0, KIRI_DT.NONE,
      );
      if (rc2 !== 0) {
        throw new Error(`kiri_cpu_lrq_u_add failed with error code ${rc2}`);
      }

      return this._readOut(yPtr, outBytes, xDtype, rawOutput);
    } finally {
      this._freeAll(allocs);
    }
  }
}

/**
 * Instantiate a WASM module from a `Response` using streaming when appropriate,
 * with a clean `arrayBuffer()` fallback for servers lacking `application/wasm`.
 * @param {Response} response
 * @returns {Promise<{instance: WebAssembly.Instance, module: WebAssembly.Module}>}
 */
async function instantiateFromResponse(response) {
  if (!response.ok) {
    throw new Error(`Failed to fetch KIRI WASM: HTTP ${response.status} ${response.statusText}`);
  }
  // A cloned Response would buffer the full module alongside the compiler.
  const type = response.headers?.get("content-type")?.toLowerCase();
  if (type === "application/wasm" && typeof WebAssembly.instantiateStreaming === "function") {
    try {
      return await WebAssembly.instantiateStreaming(response, {});
    } catch (err) {
      if (response.bodyUsed) throw err;
    }
  }
  return WebAssembly.instantiate(await response.arrayBuffer(), {});
}

/**
 * Load and initialize a KIRI WASM32 module with zero host imports (`{}`).
 *
 * Supports:
 * - `ArrayBuffer` / `ArrayBufferView` (`Uint8Array`, etc.)
 * - `WebAssembly.Module`
 * - `Response` (uses `WebAssembly.instantiateStreaming` with `arrayBuffer()` fallback)
 * - URL string or `URL` (fetched via standard Browser `fetch()`)
 * - Omitted/undefined (defaults to `../dist/kiri_runtime.wasm`)
 *
 * @param {ArrayBuffer | ArrayBufferView | WebAssembly.Module | Response | string | URL} [source]
 * @param {{fwhtCacheCapacity?: number}} [options={}]
 * @returns {Promise<KiriWasmRuntime>}
 */
export async function loadKiriWasm(
  source = new URL("../dist/kiri_runtime.wasm", import.meta.url),
  options = {},
) {
  if (source instanceof WebAssembly.Module) {
    return new KiriWasmRuntime(await WebAssembly.instantiate(source, {}), source, options);
  }

  let result;
  if (source instanceof ArrayBuffer || ArrayBuffer.isView(source)) {
    result = await WebAssembly.instantiate(source, {});
  } else if (typeof Response !== "undefined" && source instanceof Response) {
    result = await instantiateFromResponse(source);
  } else if (typeof source === "string" || (typeof URL !== "undefined" && source instanceof URL)) {
    result = await instantiateFromResponse(await fetch(source));
  } else {
    throw new TypeError("Unsupported WASM source type");
  }
  return new KiriWasmRuntime(result.instance, result.module, options);
}
