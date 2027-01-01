// KIRI Zero-Dependency WebGPU Compute Runtime (Browser-First ES Module)
// Compatible with Core WGSL (requiredFeatures: []) across Chrome, Safari, Firefox, and Edge.

export const KIRI_DT = Object.freeze({
  NONE: -1,
  F32: 0,
  F16: 1,
  BF16: 2,
  I8: 3,
});

export const KIRI_U_MODE = Object.freeze({
  W4: 0,
  W8: 1,
  LINEAR: 2,
});

// Keep at most one readback page and one set of TypedArray buffers.
// The two independent budgets avoid retaining a large one-off transfer.
const MAX_IDLE_BUFFER_BYTES = 4 * 1024 * 1024;
const TEMPORARY_BUFFERS = Symbol("kiri_temporary_buffers");

// The quantized kernels reconstruct X/Y from @builtin(num_workgroups)
// and the Z tile. Keep the common one-tile dispatch unchanged.
export function kernelGrid(gx, gy, limit) {
  const nx = Math.ceil(gx / limit), ny = Math.ceil(gy / limit);
  if (![gx, gy, limit].every(n => Number.isSafeInteger(n) && n > 0) || nx * ny > limit) {
    throw new RangeError(`WebGPU dispatch exceeds device limits (${gx} x ${gy})`);
  }
  return [Math.ceil(gx / nx), Math.ceil(gy / ny), nx * ny];
}

// Error scopes belong to a device and are stack ordered. Pop them before
// awaiting anything so concurrent sessions cannot consume each other's errors.
export async function checkedGPU(device, submit) {
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let result;
  try {
    result = submit();
  } catch (error) {
    result = Promise.reject(error);
  }
  const checks = [device.popErrorScope(), device.popErrorScope(), result];
  const settled = await Promise.allSettled(checks);
  for (const r of settled) if (r.status === "rejected") throw r.reason;
  const error = settled[0].value || settled[1].value;
  if (error) throw new Error(`WebGPU: ${error.message}`);
  return settled[2].value;
}

const PIPELINE_NAMES = Object.freeze([
  "w4_linear",
  "w8_linear",
  "w4_gemv",
  "w4_gemv_wide",
  "w8_gemv",
  "w8_gemv_wide",
  "w4_rms",
  "w8_rms",
  "w4_row",
  "w8_row",
  "w4_short_k",
  "w8_short_k",
  "w4_short_vector",
  "w8_short_vector",
  "w4_gemm",
  "w8_gemm",
  "e8_gemm",
  "e8_gemv",
  "e8_row",
  "e8_linear",
  "e8_build_lut",
  "e8_linear_lut",
  "e8_linear_lut_tiled",
  "fwht_block",
  "fwht_e8_linear",
  "lrq_u_add",
  "dense_single",
  "gemv_tail",
  "gemm_tail",
  "dense_row",
  "dense_rows",
  "dense_gemm",
  "dense_shared",
]);

// Descriptions are shared by graph and standalone launchers. Only create
// pipeline keys for the data types and output modes selected at runtime.
function packedPlan(kernel, nr, mr) {
  return { kernel, nr, mr, keys: Object.create(null) };
}

// Compile the bounds checks only for partially populated vector tiles.
// Create both descriptors once, outside dynamic shape updates.
function gemvPlan(kernel, nr) {
  const full = packedPlan(kernel, nr, 1);
  const partial = { ...full, partial: true };
  return n => n % nr ? partial : full;
}

// Each group computes four rows, with the 128 lanes split into teams of
// 8, 16, 32 or 64 along K. Short reductions can cover more columns and
// skip a barrier. Long reductions on small grids need more groups in flight.
function matrixPlan(kernel) {
  const tile = lanes => ({ ...packedPlan(kernel, 4 * (128 / lanes), 4), lanes });
  const small = tile(8), medium = tile(16), normal = tile(32), large = tile(64);
  return (M, N, K) => {
    const outputs = M * N;
    if (N >= 32 && outputs >= 8192) {
      if (N >= 64 && (K <= 64 || (K <= 192 && outputs >= 131072))) return small;
      if (K <= 128 || (K <= 512 && outputs >= 131072)) return medium;
    }
    if (kernel === "e8_gemm" && (K >= 1024 || (K > 256 && outputs < 16384))) return large;
    if (kernel === "dense_gemm" && K >= 512 && outputs < 16384) return large;
    return normal;
  };
}

// Bound specialization to short, single-group ranks. Reuse the plan and
// its pipeline keys across dynamic row-count changes and graph sessions.
function shortPlan(kernel) {
  const common = packedPlan(kernel, 64, 1);
  const plans = [];
  return (k, group) => {
    if (k > 32 || group < k) return common;
    return plans[k] ??= { ...packedPlan(kernel, 64, 1), rank: k };
  };
}

// Unaligned K and quantization groups still benefit from vectorized
// inner loops when the work covers enough rows or columns.
function unalignedPlans(tailMode) {
  const vector = { ...packedPlan("gemv_tail", 16, 1), tailMode };
  const matrix = { ...packedPlan("gemm_tail", 16, 4), tailMode };
  return rows => rows > 1 ? matrix : vector;
}

const E8_TAIL = unalignedPlans(0);
const DENSE_TAIL = unalignedPlans(1);
const W4_TAIL = unalignedPlans(4);
const W8_TAIL = unalignedPlans(8);
const W4_GENERIC = packedPlan("w4_linear", 1, 4);
const W8_GENERIC = packedPlan("w8_linear", 1, 4);
const W4_GEMV = gemvPlan("w4_gemv", 4);
const W8_GEMV = gemvPlan("w8_gemv", 4);
const W4_GEMV_WIDE = gemvPlan("w4_gemv_wide", 16);
const W8_GEMV_WIDE = gemvPlan("w8_gemv_wide", 16);
const W4_ROW = packedPlan("w4_row", 1, 1);
const W8_ROW = packedPlan("w8_row", 1, 1);
const W4_ROW_PACKED = { ...W4_ROW, nr: 4 };
const W8_ROW_PACKED = { ...W8_ROW, nr: 4 };
const W4_SHORT_K = shortPlan("w4_short_k");
const W8_SHORT_K = shortPlan("w8_short_k");
const W4_GEMM = matrixPlan("w4_gemm");
const W8_GEMM = matrixPlan("w8_gemm");
const LRQ_GENERIC = packedPlan("lrq_u_add", 64, 1);
const DENSE_SINGLE = packedPlan("dense_single", 64, 1);
const DENSE_ROW = packedPlan("dense_row", 1, 1);
const DENSE_ROWS = packedPlan("dense_rows", 4, 1);
const DENSE_GEMM = matrixPlan("dense_gemm");
const DENSE_SHARED = packedPlan("dense_shared", 64, 32);
const E8_ROW = packedPlan("e8_row", 1, 1);
const E8_GEMV = gemvPlan("e8_gemv", 4);
const E8_GEMM = matrixPlan("e8_gemm");
const E8_GEMM_PAIR = { ...packedPlan("e8_gemm", 8, 4), lanes: 64, e8Pair: true };
const E8_GENERIC = packedPlan("e8_linear", 1, 4);
const E8_LUT = packedPlan("e8_linear_lut", 1, 4);
const E8_TILED = packedPlan("e8_linear_lut_tiled", 64, 32);
const E8_FWHT = packedPlan("fwht_e8_linear", 1, 1);

// External uniforms may change dtype, group boundaries or packed row
// stride without supplying these values again to the JS launcher.
function dynamicQuantPlan(bits, M, N, K) {
  if (K < 256 && M * N < 8192) return bits === 4 ? W4_GENERIC : W8_GENERIC;
  return bits === 4 ? W4_TAIL(M) : W8_TAIL(M);
}

// Packed activation rows use 16-byte storage vectors. I8 shares one
// vector between two eight-value units, so it needs an even unit count.
function packedRows(K, dtype) {
  return dtype >= KIRI_DT.F32 && dtype <= KIRI_DT.I8 && K % (dtype === KIRI_DT.I8 ? 16 : 8) === 0;
}

function align4(n, limit = Number.MAX_SAFE_INTEGER) {
  const size = Math.max(4, Math.ceil(n / 4) * 4);
  if (!Number.isSafeInteger(n) || n < 0 || size > limit) {
    throw new RangeError(`Invalid WebGPU buffer size: ${n}`);
  }
  return size;
}

function toUint8View(src) {
  if (src == null) return null;
  if (src instanceof Uint8Array) return src;
  if (ArrayBuffer.isView(src)) {
    return new Uint8Array(src.buffer, src.byteOffset, src.byteLength);
  }
  if (src instanceof ArrayBuffer) {
    return new Uint8Array(src);
  }
  throw new TypeError(`Expected TypedArray or ArrayBuffer, got ${typeof src}`);
}

function bytesEqual(a, b) {
  if (a.byteLength !== b.byteLength) return false;
  const len = a.byteLength;
  const words = Math.floor(len / 4);
  if ((a.byteOffset & 3) === 0 && (b.byteOffset & 3) === 0) {
    const u32a = new Uint32Array(a.buffer, a.byteOffset, words);
    const u32b = new Uint32Array(b.buffer, b.byteOffset, words);
    for (let i = 0; i < u32a.length; i++) {
      if (u32a[i] !== u32b[i]) return false;
    }
    for (let i = words * 4; i < len; i++) {
      if (a[i] !== b[i]) return false;
    }
    return true;
  }
  for (let i = 0; i < len; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

function copyBytes(src) {
  const view = toUint8View(src);
  const out = new Uint8Array(view.byteLength);
  out.set(view);
  return out;
}

function ceilDiv(a, b) {
  return Math.floor((a + b - 1) / b);
}

/**
 * Bounded GPU-resident ring cache for shared block-FWHT activations.
 * Stores byte-snapshot copies of JS inputs to remain safe against caller mutation.
 */
export class SharedGpuFwhtCache {
  constructor(capacity = 4) {
    this.capacity = Math.max(1, capacity | 0);
    this._entries = [];
    this._scopeDepth = 0;
    this._hits = 0;
    this._misses = 0;
  }

  pushScope() {
    this._scopeDepth += 1;
  }

  popScope() {
    if (this._scopeDepth <= 0) return;
    const closingDepth = this._scopeDepth;
    this._scopeDepth -= 1;
    const kept = [];
    for (const e of this._entries) {
      if (e.scopeDepth >= closingDepth) {
        try {
          e.gpuBuf.destroy();
        } catch {
          // ignore already-destroyed buffer
        }
      } else {
        kept.push(e);
      }
    }
    this._entries = kept;
  }

  lookup(key, xView, signsView) {
    const e = this._find(key, xView, signsView);
    if (!e) return null;
    // A public caller may overwrite the returned storage. From now on,
    // only the GPU buffer is authoritative for this entry.
    e.result = null;
    e.private = false;
    return e.gpuBuf;
  }

  _find(key, xView, signsView) {
    for (let i = this._entries.length - 1; i >= 0; i--) {
      const e = this._entries[i];
      if (
        e.key === key &&
        bytesEqual(e.xBytesCopy, xView) &&
        bytesEqual(e.signsBytesCopy, signsView)
      ) {
        this._hits += 1;
        // Most lookups reuse the immediately preceding transform.
        if (i + 1 !== this._entries.length) {
          this._entries.copyWithin(i, i + 1);
          this._entries[this._entries.length - 1] = e;
        }
        return e;
      }
    }
    this._misses += 1;
    return null;
  }

  store(key, xView, signsView, gpuBuf, byteLength) {
    this._storeSnapshot(key, copyBytes(xView), copyBytes(signsView), gpuBuf, byteLength);
  }

  // A miss would evict the oldest entry. Recycle its storage only if it
  // was created here and never exposed to GPU callers. Earlier reads
  // have already been submitted to the same queue.
  _takePrivate(byteLength) {
    const oldest = this._entries[0];
    if (this._entries.length < this.capacity || !oldest.private ||
        oldest.byteLength !== byteLength || oldest.scopeDepth !== this._scopeDepth) return null;
    this._entries.shift();
    return oldest.gpuBuf;
  }

  _storeSnapshot(key, xBytesCopy, signsBytesCopy, gpuBuf, byteLength, result = null) {
    while (this._entries.length >= this.capacity) {
      const evicted = this._entries.shift();
      try {
        evicted.gpuBuf.destroy();
      } catch {
        // ignore
      }
    }
    this._entries.push({
      key,
      xBytesCopy,
      signsBytesCopy,
      gpuBuf,
      scopeDepth: this._scopeDepth,
      byteLength,
      private: result !== null,
      // Small host results are cheaper to copy than to read back again.
      // Cap snapshots at 64 KiB per entry and 256 KiB per cache.
      result: byteLength <= 64 * 1024 && byteLength * this.capacity <= 256 * 1024 ? result?.slice() : null,
    });
  }

  clear() {
    for (const e of this._entries) {
      try {
        e.gpuBuf.destroy();
      } catch {
        // ignore
      }
    }
    this._entries = [];
  }

  stats() {
    return {
      hits: this._hits,
      misses: this._misses,
      size: this._entries.length,
      capacity: this.capacity,
      scopeDepth: this._scopeDepth,
    };
  }

  resetStats() {
    this._hits = 0;
    this._misses = 0;
  }
}

export class KiriWebGPURuntime {
  constructor(device, adapter, wgslSource, options = {}) {
    this.backend = "webgpu";
    this.device = device;
    this._dispatchLimit = device.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    this._ownsDevice = Boolean(options.ownsDevice);
    this.adapter = adapter || null;
    this._adapterInfo = {};
    this._destroyed = false;
    this.fwhtCache = new SharedGpuFwhtCache(options.fwhtCacheCapacity ?? 4);

    if (this.adapter) {
      try {
        const info = this.adapter.info || {};
        this._adapterInfo = {
          vendor: info.vendor || "",
          architecture: info.architecture || "",
          device: info.device || "",
          description: info.description || "",
          maxStorageBufferBindingSize: this.device.limits?.maxStorageBufferBindingSize ?? 0,
          maxBufferSize: this.device.limits?.maxBufferSize ?? 0,
          maxComputeWorkgroupStorageSize: this.device.limits?.maxComputeWorkgroupStorageSize ?? 0,
          maxComputeWorkgroupsPerDimension: this._dispatchLimit,
        };
      } catch {
        this._adapterInfo = {};
      }
    }

    this._module = this.device.createShaderModule({
      label: "kiri_webgpu_kernels",
      code: wgslSource,
    });

    // Some WGSL compilers lower the full E8 decoder for every pipeline
    // before discarding unreachable branches. Keep validation on the
    // complete module and build the smaller one on first use. Custom
    // source without these markers always uses its original module.
    this._quantSource = wgslSource.includes("// #region full-only")
      ? wgslSource.replace(/\/\/ #region full-only[\s\S]*?\/\/ #endregion full-only/g, "")
      : null;
    this._quantModule = null;

    this._bindGroupLayout = this.device.createBindGroupLayout({
      label: "kiri_bgl_shared",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });

    this._pipelineLayout = this.device.createPipelineLayout({
      label: "kiri_pl_shared",
      bindGroupLayouts: [this._bindGroupLayout],
    });

    this._lutBuildBindGroupLayout = this.device.createBindGroupLayout({
      label: "kiri_bgl_lut_build",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
      ],
    });

    this._lutBuildPipelineLayout = this.device.createPipelineLayout({
      label: "kiri_pl_lut_build",
      bindGroupLayouts: [this._lutBuildBindGroupLayout],
    });

    // Shader validation still runs at load. Compile only the entry points
    // selected by the graph or a standalone launch, then share per runtime.
    this._pipelines = Object.create(null);

    // Each E8 codebook is generated once per requested representation.
    this._e8Luts = new Map();
    this._fwhtTemps = [];
    this._bindings = new WeakMap();
    this._fwhtBindings = new WeakMap();
    this._readback = null;
    this._typedBuffers = new Map();
    this._idleTypedBytes = 0;

    // 4-byte dummy buffer for unused optional bindings (zeros / bias / etc.)
    this._dummyBuf = this.device.createBuffer({
      label: "kiri_dummy_4b",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this._dummyBuf, 0, new Uint32Array(1));
  }

  _pipeline(name) {
    return this._pipelines[name] ??= this.device.createComputePipeline({
      label: `kiri_${name}`,
      layout: name === "e8_build_lut" ? this._lutBuildPipelineLayout : this._pipelineLayout,
      compute: { module: this._projectionModule(name), entryPoint: name },
    });
  }

  // PACKED_FORMAT in kernels.wgsl. Two 4-bit dtypes follow the uniform
  // layout. Bits 8..11 specify the projection, bits 12..15 the E8 decoder,
  // bits 16..19 the activation, and bits 20..24 the FWHT, LRQ, in-place
  // multiply, partial tile and mixed projection paths. Bits 25..29 hold
  // log2(groupSize) for aligned W4/W8 and paired E8 K3. Uniform flags use bits 8..15 for
  // optional tensors, so only copy the two input dtypes.
  _linearFormat(flags, {
    horizontal, accumulate, decoder = 0, activation, fromFwht, multiply,
    groupSize = 0, groupBlocks = 0,
  } = {}) {
    const mode = horizontal?.swiGLU ? 0x400 : horizontal?.accumParts ? 0x300
      : horizontal ? 0x100 : accumulate ? 0x200 : 0;
    const asym = (flags & (1 << 17)) ? 0x800 : 0;
    // The group exponent lets WGSL fold both scale-index divisions into
    // shifts. Leave arbitrary sizes and caller-provided uniforms dynamic.
    if (decoder === 3) groupSize = 8 * groupBlocks;
    const group = groupSize >= 8 && groupSize < 2 ** 31 && !(groupSize & (groupSize - 1))
      ? (31 - Math.clz32(groupSize)) << 25 : 0;
    const act = activation == null ? 0 : activation + 1;
    return (flags & 0xff) | mode | group | asym | (decoder << 12) | (act << 16) |
      (fromFwht ? 0x100000 : 0) | (multiply ? 0x400000 : 0) | (horizontal?.mixed ? 0x1000000 : 0);
  }

  _projectionModule(kernel, format = 255) {
    // The upper decoder bit selects procedural E8, which needs the full
    // module. Packed E8 lookup paths share the W4/W8 matrix primitives.
    const lookup = !(format & 0x8000) &&
      (kernel === "e8_gemm" || kernel === "e8_gemv" || kernel === "e8_row");
    if (!this._quantSource || !(lookup || kernel.startsWith("w4_") || kernel.startsWith("w8_"))) return this._module;
    return this._quantModule ??= this.device.createShaderModule({
      label: "kiri_webgpu_projections", code: this._quantSource,
    });
  }

  _linearPipeline(plan, format, preRmsEps = null, batch = null) {
    if (format == null) {
      if (plan.tailMode == null && !plan.lanes) return this._pipeline(plan.kernel);
      format = 255;
    }
    // The paired K3 loop indexes two scale groups in each iteration.
    // Keep the other K3 pipelines shared across group sizes.
    if (!plan.e8Pair && ((format >> 12) & 15) === 3) format &= 0x1ffffff;
    if (plan.partial) format |= 0x800000;
    let key = plan.keys[format];
    if (!key) {
      const decoder = (format >> 12) & 15;
      const act = (format >> 16) & 15;
      key = plan.keys[format] =
        `${plan.kernel}_x${format & 15}_s${(format >> 4) & 15}` +
        (format & 0x400 ? "_swiglu" : format & 0x100 ? "_horizontal" : "") +
        (format & 0x200 ? "_accum" : "") +
        (format & 0x800 ? "_asym" : "") + (decoder ? `_k${decoder & 7}` : "") +
        (decoder & 8 ? "_procedural" : "") + (act ? `_act${act}` : "") +
        (format & 0x100000 ? "_fwht" : "") + (format & 0x200000 ? "_lrq" : "") +
        (format & 0x400000 ? "_multiply" : "") + (plan.partial ? "_partial" : "") +
        (format & 0x1000000 ? "_mixed" : "") + (format >>> 25 ? "_g" + (1 << (format >>> 25)) : "") +
        (plan.lanes ? "_lanes" + plan.lanes : "") +
        (plan.e8Pair ? "_pair" : "") + (plan.rank ? "_rank" + plan.rank : "") +
        (plan.tailMode == null ? "" : "_mode" + plan.tailMode);
    }
    if (preRmsEps != null) key += `_rms${preRmsEps}`;
    if (this._pipelines[key]) return this._pipelines[key];
    const constants = { PACKED_FORMAT: format };
    if (plan.lanes) constants.MATRIX_LANES = plan.lanes;
    if (plan.e8Pair) constants.E8_PAIRED = 1;
    if (plan.rank) constants.SHORT_K = plan.rank;
    if (plan.tailMode != null) constants.TAIL_MODE = plan.tailMode;
    if (preRmsEps != null) constants.PRE_RMS_EPS = preRmsEps;
    // RMS consumes exactly the ordinary four-column GEMV grid.
    let entryPoint = plan.kernel;
    if (preRmsEps != null) entryPoint = plan.kernel === "w4_gemv" ? "w4_rms" : "w8_rms";
    // Keep packed rows of 32 bytes or more on the lower-register path.
    if (plan.rank && plan.rank % 4 === 0 && (format & 15) === KIRI_DT.F32) {
      if (plan.kernel === "w4_short_k") entryPoint = "w4_short_vector";
      else if (plan.rank < 32) entryPoint = "w8_short_vector";
    }
    const descriptor = {
      label: `kiri_${key}`,
      layout: this._pipelineLayout,
      compute: { module: this._projectionModule(plan.kernel, format), entryPoint, constants },
    };
    if (batch) return batch(this._pipelines, key, descriptor);
    return this._pipelines[key] = this.device.createComputePipeline(descriptor);
  }

  async _checkCompilation() {
    if (typeof this._module.getCompilationInfo === "function") {
      const info = await this._module.getCompilationInfo();
      const errors = (info.messages || []).filter((m) => m.type === "error");
      if (errors.length > 0) {
        const msg = errors.map((e) => `L${e.lineNum}:${e.linePos} ${e.message}`).join("\n");
        throw new Error(`WGSL compilation errors:\n${msg}`);
      }
    }
  }

  getPipelineNames() {
    return [...PIPELINE_NAMES];
  }

  adapterInfo() {
    return { ...this._adapterInfo };
  }

  uploadBuffer(src, usage) {
    return this._upload(src, usage);
  }

  _upload(src, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, allocate = null) {
    const view = toUint8View(src);
    const paddedSize = align4(view.byteLength, this.device.limits?.maxBufferSize);
    const buf = allocate ? allocate(paddedSize, usage) : this.device.createBuffer({ size: paddedSize, usage });
    // Only destination offsets and copy lengths must be four-byte
    // aligned. For a large odd-length tensor, pad just the final word.
    // Queue very large copies in smaller pages so the driver can reuse
    // staging storage while the host fills the next page.
    const prefix = view.byteLength === paddedSize ? paddedSize : paddedSize >= 16384 ? paddedSize - 4 : 0;
    const page = prefix > 4 * 1024 * 1024 ? 2 * 1024 * 1024 : prefix;
    for (let offset = 0; offset < prefix; offset += page) {
      const n = Math.min(page, prefix - offset);
      this.device.queue.writeBuffer(buf, offset, view.buffer, view.byteOffset + offset, n);
      if (offset + n < prefix) this.device.queue.submit([]);
    }
    if (prefix < paddedSize) {
      const tmp = new Uint8Array(paddedSize - prefix);
      tmp.set(prefix ? view.subarray(prefix) : view);
      this.device.queue.writeBuffer(buf, prefix, tmp);
    }
    return buf;
  }

  createStorageBuffer(byteSize, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST) {
    return this.device.createBuffer({
      size: align4(byteSize, this.device.limits?.maxBufferSize),
      usage,
    });
  }

  createUniformBuffer(words8) {
    return this._uniform(words8);
  }

  _uniform(words8, allocate = null) {
    const usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;
    const buf = allocate ? allocate(32, usage) : this.device.createBuffer({ size: 32, usage });
    const arr = words8 instanceof Uint32Array ? words8 : new Uint32Array(words8);
    if (arr.length !== 8) {
      const padded = new Uint32Array(8);
      padded.set(arr.subarray(0, 8));
      this.device.queue.writeBuffer(buf, 0, padded);
    } else {
      this.device.queue.writeBuffer(buf, 0, arr);
    }
    return buf;
  }

  readFloat32(gpuBuf, count) {
    // Reject failed copies before exposing a reusable staging page.
    return checkedGPU(this.device, () => this._readFloat32(gpuBuf, count));
  }

  async _readFloat32(gpuBuf, count, encoder = null) {
    const byteSize = align4(count * 4, this.device.limits?.maxBufferSize);
    if (!Number.isSafeInteger(count) || byteSize > gpuBuf.size) {
      throw new RangeError("WebGPU read exceeds source buffer");
    }
    // Only an idle, unmapped page is reusable. Concurrent reads check
    // out distinct buffers and keep at most one on completion.
    const reusable = byteSize <= MAX_IDLE_BUFFER_BYTES;
    let staging = reusable ? this._readback : null;
    if (reusable) this._readback = null;
    if (staging && staging.size < byteSize) {
      staging.destroy();
      staging = null;
    }
    staging ??= this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const enc = encoder || this.device.createCommandEncoder();
      enc.copyBufferToBuffer(gpuBuf, 0, staging, 0, byteSize);
      this.device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ, 0, byteSize);
      return new Float32Array(staging.getMappedRange(0, count * 4)).slice();
    } finally {
      const mapped = staging.mapState === "mapped";
      if (mapped) staging.unmap();
      if (mapped && reusable && !this._destroyed && !this._readback) {
        this._readback = staging;
      } else {
        staging.destroy();
      }
    }
  }

  // Reuse layout bindings for caller-owned buffers or a checked-out batch.
  // The key is weak, and writes to any bound buffer remain visible.
  _makeBindGroup(uniformBuf, b1, b2, b3, b4, b5, b6, cache, key = uniformBuf) {
    const hit = cache?.get(key);
    if (hit && hit.uniformBuf === uniformBuf && hit.b1 === b1 && hit.b2 === b2 && hit.b3 === b3 &&
        hit.b4 === b4 && hit.b5 === b5 && hit.b6 === b6) return hit.group;
    const group = this.device.createBindGroup({
      layout: this._bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uniformBuf } },
        { binding: 1, resource: { buffer: b1 || this._dummyBuf } },
        { binding: 2, resource: { buffer: b2 || this._dummyBuf } },
        { binding: 3, resource: { buffer: b3 || this._dummyBuf } },
        { binding: 4, resource: { buffer: b4 || this._dummyBuf } },
        { binding: 5, resource: { buffer: b5 || this._dummyBuf } },
        { binding: 6, resource: { buffer: b6 } },
      ],
    });
    if (cache) cache.set(key, { uniformBuf, b1, b2, b3, b4, b5, b6, group });
    return group;
  }

  _dispatch(encoder, pipeline, bindGroup, gx, gy = 1, gz = 1) {
    if (gz !== 1) throw new RangeError("WebGPU Z is reserved for dispatch tiles");
    [gx, gy, gz] = kernelGrid(gx, gy, this._dispatchLimit);
    if (typeof pipeline === "string") pipeline = this._pipeline(pipeline);
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(gx, gy, gz);
    pass.end();
  }

  _withEncoder(externalEncoder, fn) {
    if (externalEncoder) return fn(externalEncoder);
    const enc = this.device.createCommandEncoder();
    const res = fn(enc);
    this.device.queue.submit([enc.finish()]);
    return res;
  }

  ensureE8Lut(kLevel) {
    // Preserve the public byte layout (eight signed bytes per code).
    return this._e8Lut(kLevel, 0);
  }

  // Zero uses the full byte LUT or the generic procedural fallback.
  // Other values select an exact compact table or a procedural decoder
  // specialized to the level. K5/K6 do not allocate a codebook.
  _e8Decoder(kLevel, K, xDt, useLut) {
    if ((!useLut && !packedRows(K, xDt)) || kLevel < 2 || kLevel > 6) return 0;
    if (!useLut) return kLevel | 8;
    return kLevel === 3 || kLevel === 4 ? kLevel : 0;
  }

  _e8Lut(kLevel, compact) {
    if (kLevel !== 2 && kLevel !== 3 && kLevel !== 4) {
      throw new Error(`ensureE8Lut: procedural GPU LUT supports kLevel 2, 3, or 4, got ${kLevel}`);
    }
    const key = compact ? -kLevel : kLevel;
    const existing = this._e8Luts.get(key);
    if (existing) return existing;
    const nCodes = kLevel === 2 ? 256 : (kLevel === 3 ? 4096 : 65536);
    const byteSize = compact === 4 ? nCodes / 2 : compact === 3 ? nCodes * 4 : nCodes * 8;
    const lutBuf = this.device.createBuffer({
      label: `kiri_e8_lut_k${kLevel}${compact ? "_compact" : ""}`,
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const uBuf = this.createUniformBuffer([nCodes, 0, kLevel, compact, 0, 0, 0, 0]);
    const bg = this.device.createBindGroup({
      layout: this._lutBuildBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: uBuf } },
        { binding: 7, resource: { buffer: lutBuf } },
      ],
    });
    // Submit immediately so queue FIFO ordering guarantees the LUT is populated
    // before any subsequent caller encoder reads it, and uBuf can be destroyed safely.
    const enc = this.device.createCommandEncoder();
    this._dispatch(enc, "e8_build_lut", bg, ceilDiv(nCodes, 64), 1, 1);
    this.device.queue.submit([enc.finish()]);
    uBuf.destroy();
    this._e8Luts.set(key, lutBuf);
    return lutBuf;
  }

  // -------------------------------------------------------------------------
  // GPU-resident kernel launchers (zero CPU readback, encoder-batchable)
  // -------------------------------------------------------------------------

  _quantPlan(bits, M, N, K, groupSize, xDt, swiGLU = false) {
    const g = groupSize || K;
    const outputs = M * N;
    const packed = packedRows(K, xDt) && (g >= K || !(g % 8));
    if (!swiGLU && (K <= 32 || (!packed && K <= 64 && outputs >= 8192))) {
      return bits === 4 ? W4_SHORT_K(K, g) : W8_SHORT_K(K, g);
    }
    // A packed word must not straddle a scale boundary. The final group
    // can be partial as long as the row contains whole eight-value units.
    if (!packed) {
      if (g < 4) return bits === 4 ? W4_GENERIC : W8_GENERIC;
      return dynamicQuantPlan(bits, M, N, K);
    }
    if (M >= 4 && N >= 16 && outputs >= 8192) return (bits === 4 ? W4_GEMM : W8_GEMM)(M, N, K);
    // For narrow projections share a single pipeline across row counts.
    // w4_row and w8_row use four columns once the grid reaches 2048 outputs.
    if (!swiGLU && N < 2048) {
      if (outputs < 2048) return bits === 4 ? W4_ROW : W8_ROW;
      if (N % 4 === 0) return bits === 4 ? W4_ROW_PACKED : W8_ROW_PACKED;
    }
    if (N >= 16384) return bits === 4 ? W4_GEMV_WIDE(N) : W8_GEMV_WIDE(N);
    return bits === 4 ? W4_GEMV(N) : W8_GEMV(N);
  }

  _fusePreRms(plan, M, N, K) {
    // Each GEMV tile repeats the row moment. Once enough tiles are live
    // a standalone normalization is cheaper, particularly during prefill.
    return M * N <= 8192 && M * N * K <= 16 * 1024 * 1024 &&
      (plan.kernel === "w4_gemv" || plan.kernel === "w8_gemv");
  }

  // decoder identifies a specialized codebook, true selects the full
  // byte LUT, and false / 0 selects the generic procedural kernel.
  _e8Plan(M, N, K, decoder, xDt, fused = false) {
    if (fused) return E8_FWHT;
    if (!decoder) return E8_GENERIC;
    const packed = packedRows(K, xDt);
    // The shared 32x64 kernel trades K parallelism for decoding each
    // weight only once per 32 rows. Use it when there are enough tiles.
    const threshold = packed ? 512 * 1024 : 128 * 1024;
    if (M >= 32 && N >= 64 && M * N >= threshold * (K >= 2048 ? 2 : 1)) return E8_TILED;
    if (packed) {
      if (M * N <= 256) return E8_ROW;
      if (M >= 4 && N >= 8) {
        // Pair only compact codebooks. Full byte lookups and procedural
        // decoders use more registers and favor the single-step loop.
        const pair = (decoder === 3 || decoder === 4) && K % (2 * 64 * 8) === 0;
        return pair && (K >= 2048 || M <= 8 || M * N >= 32768)
          ? E8_GEMM_PAIR : E8_GEMM(M, N, K);
      }
      return M * N < 2048 ? E8_ROW : E8_GEMV(N);
    }
    return M * N >= 8192 ? E8_TAIL(M) : E8_LUT;
  }

  w4LinearGpu({
    M, N, K,
    xBuf, qwBuf, scalesBuf, zerosBuf = null, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    const hasZeros = zerosBuf != null && !symmetric;
    const hasBias = biasBuf != null;
    const sym = symmetric || !hasZeros;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((zDtype & 0xf) << 8) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0) |
      (hasZeros ? 1 << 17 : 0);
    const kPacked = (K + 1) >> 1;
    const uBuf = uniformBuf || this._uniform([M, N, K, groupSize, sym ? 1 : 0, flags, kPacked, 0], allocate);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const bg = this._makeBindGroup(
      uBuf, xBuf, qwBuf, scalesBuf, zerosBuf, biasBuf, yBuf,
      (uniformBuf || allocate) && outBuf && this._bindings,
    );
    const plan = uniformBuf ? dynamicQuantPlan(4, M, N, K) : this._quantPlan(4, M, N, K, groupSize, xDtype);
    const pipeline = this._linearPipeline(plan, uniformBuf ? null : this._linearFormat(flags, { groupSize }));
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, ceilDiv(N, plan.nr), ceilDiv(M, plan.mr)));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  w8LinearGpu({
    M, N, K,
    xBuf, qwBuf, scalesBuf, zerosBuf = null, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    const hasZeros = zerosBuf != null && !symmetric;
    const hasBias = biasBuf != null;
    const sym = symmetric || !hasZeros;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((zDtype & 0xf) << 8) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0) |
      (hasZeros ? 1 << 17 : 0);
    const uBuf = uniformBuf || this._uniform([M, N, K, groupSize, sym ? 1 : 0, flags, 0, 0], allocate);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const bg = this._makeBindGroup(
      uBuf, xBuf, qwBuf, scalesBuf, zerosBuf, biasBuf, yBuf,
      (uniformBuf || allocate) && outBuf && this._bindings,
    );
    const plan = uniformBuf ? dynamicQuantPlan(8, M, N, K) : this._quantPlan(8, M, N, K, groupSize, xDtype);
    const pipeline = this._linearPipeline(plan, uniformBuf ? null : this._linearFormat(flags, { groupSize }));
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, ceilDiv(N, plan.nr), ceilDiv(M, plan.mr)));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  e8LinearGpu({
    M, N, K,
    xBuf, codesBuf, scalesBuf, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    kLevel = 4, groupBlocks = 0, useLut = undefined,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    const B = (K + 7) >> 3;
    const rowBytes = (B * 4 * kLevel + 7) >> 3;
    const hasBias = biasBuf != null;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0);
    const uBuf = uniformBuf || this._uniform([M, N, K, kLevel, groupBlocks, flags, rowBytes, 0], allocate);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    // A caller-provided uniform can change the E8 level between dispatches.
    const useGpuLut = !uniformBuf && (kLevel === 2 || kLevel === 3 || kLevel === 4) && (useLut !== false);
    const decoder = uniformBuf ? 0 : this._e8Decoder(kLevel, K, xDtype, useGpuLut);
    const lutBuf = useGpuLut ? this._e8Lut(kLevel, decoder) : null;
    const plan = this._e8Plan(M, N, K, decoder || useGpuLut, xDtype);
    const bg = this._makeBindGroup(
      uBuf, xBuf, codesBuf, scalesBuf, lutBuf, biasBuf, yBuf,
      (uniformBuf || allocate) && outBuf && this._bindings,
    );
    const pipeline = this._linearPipeline(plan, uniformBuf ? null : this._linearFormat(flags, { decoder, groupBlocks }));
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, ceilDiv(N, plan.nr), ceilDiv(M, plan.mr)));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  _fwhtGroups(nHead, blockSize) {
    if (!Number.isInteger(blockSize) || blockSize <= 0 || blockSize > 4096 ||
        (blockSize & (blockSize - 1)) || nHead % blockSize) {
      throw new RangeError(`Invalid FWHT head/block sizes (${nHead}, ${blockSize})`);
    }
    return ceilDiv(nHead, Math.max(blockSize, 256));
  }

  _fwhtPipeline(blockSize, xDtype, projection = false) {
    const key = `fwht_block_b${blockSize}_x${xDtype}${projection ? "_projection" : ""}`;
    return this._pipelines[key] ??= this.device.createComputePipeline({
      label: `kiri_${key}`,
      layout: this._pipelineLayout,
      compute: {
        module: this._module,
        entryPoint: "fwht_block",
        constants: {
          FWHT_SIZE: blockSize,
          FWHT_CAPACITY: blockSize ? Math.max(256, blockSize) : 4096,
          FWHT_PROJECTION: Number(projection),
          PACKED_FORMAT: xDtype,
        },
      },
    });
  }

  fwhtBlockGpu({
    M, nHead, blockSize,
    xBuf, signsBuf,
    strideIn = nHead, strideOut = nHead,
    inverse = false, xDtype = KIRI_DT.F32,
    outBuf = null, uniformBuf = null, encoder = null,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    const gx = this._fwhtGroups(nHead, blockSize);
    const pipeline = uniformBuf ? this._pipeline("fwht_block") : this._fwhtPipeline(blockSize, xDtype);
    const uBuf = uniformBuf || this._uniform([M, nHead, blockSize, strideIn, strideOut, inverse ? 1 : 0, xDtype, 0], allocate);
    const yBuf = outBuf || this.createStorageBuffer(M * strideOut * 4);
    const bg = this._makeBindGroup(
      uBuf, xBuf, signsBuf, null, null, null, yBuf,
      (uniformBuf || allocate) && outBuf && this._bindings,
      allocate ? yBuf : uBuf,
    );
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, gx, M, 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  fwhtE8LinearGpu({
    M, N, K,
    xBuf, signsBuf, codesBuf, scalesBuf, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    kLevel = 4, groupBlocks = 0, blockSize = 128,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    // Raw uniforms also supply the block size. Cover the smallest tile
    // and let the shader discard unused groups for larger blocks.
    const groups = uniformBuf ? ceilDiv(K, 256) : this._fwhtGroups(K, blockSize);
    const bytes = M * K * 4;
    const limit = Math.min(this.device.limits.maxStorageBufferBindingSize, this.device.limits.maxBufferSize);
    const split = bytes <= limit && (N >= 16 || K > 4096);
    if (!split && K > 4096) throw new RangeError("FWHT workspace exceeds WebGPU device limits");
    const B = (K + 7) >> 3;
    const rowBytes = (B * 4 * kLevel + 7) >> 3;
    const hasBias = biasBuf != null;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0);
    const uBuf = uniformBuf || this._uniform([M, N, K, kLevel, groupBlocks, blockSize, flags, rowBytes], allocate);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    if (split) {
      // Rotate each row once. Both commands are consecutive on one
      // encoder, so queue order permits reusing a single workspace.
      // Keep smaller allocations alive for unsubmitted external encoders.
      let tmp = this._fwhtTemps.at(-1);
      if (!tmp || tmp.size < bytes) {
        tmp = this.createStorageBuffer(Math.min(limit, 2 ** Math.ceil(Math.log2(bytes))), GPUBufferUsage.STORAGE);
        this._fwhtTemps.push(tmp);
      }
      const rotate = this._fwhtPipeline(uniformBuf ? 0 : blockSize, uniformBuf ? 255 : xDtype, true);
      const pre = this._makeBindGroup(
        uBuf, xBuf, signsBuf, null, null, null, tmp,
        (uniformBuf || allocate) && this._fwhtBindings,
      );
      const useLut = !uniformBuf && kLevel >= 2 && kLevel <= 4;
      const decoder = uniformBuf ? 0 : this._e8Decoder(kLevel, K, KIRI_DT.F32, useLut);
      const lut = useLut ? this._e8Lut(kLevel, decoder) : null;
      const plan = this._e8Plan(M, N, K, decoder || useLut, KIRI_DT.F32);
      const format = this._linearFormat(uniformBuf ? 255 : flags & ~15, { decoder, fromFwht: true, groupBlocks });
      const linear = this._linearPipeline(plan, format);
      const post = this._makeBindGroup(
        uBuf, tmp, codesBuf, scalesBuf, lut, biasBuf, yBuf,
        (uniformBuf || allocate) && outBuf && this._bindings,
      );
      this._withEncoder(encoder, (enc) => {
        this._dispatch(enc, rotate, pre, groups, M);
        this._dispatch(enc, linear, post, ceilDiv(N, plan.nr), ceilDiv(M, plan.mr));
      });
    } else {
      const bg = this._makeBindGroup(
        uBuf, xBuf, signsBuf, codesBuf, scalesBuf, biasBuf, yBuf,
        (uniformBuf || allocate) && outBuf && this._bindings,
      );
      this._withEncoder(encoder, (enc) => this._dispatch(enc, "fwht_e8_linear", bg, N, M, 1));
    }
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  _densePlan(M, N, K, xDt, wDt) {
    const outputs = M * N;
    if (K <= 16 || (K <= 32 && (wDt !== KIRI_DT.F32 || M < 4))) return DENSE_SINGLE;
    if (!packedRows(K, xDt) || !packedRows(K, wDt)) {
      return K <= 48 ? DENSE_SINGLE : DENSE_TAIL(outputs < 4096 ? 1 : M);
    }
    // Stage shared tiles only with enough output blocks to keep the GPU
    // busy. Narrower weights and long reductions favor the register tile.
    const threshold = K <= 256 ? 256 * 1024 : wDt === KIRI_DT.F32 ? 512 * 1024 : 1024 * 1024;
    if (M >= 32 && N >= 64 && outputs >= threshold) return DENSE_SHARED;
    if (M >= 4 && N >= 8 && outputs >= 2048) {
      return DENSE_GEMM(M, N, K);
    }
    // Shorter rows need fewer lanes per dot product.
    if (K <= 512 || (wDt !== KIRI_DT.F32 && outputs >= 2048)) return DENSE_ROWS;
    return DENSE_ROW;
  }

  _lrqPlan(mode, M, N, R, group, hDt, wDt) {
    if (mode === KIRI_U_MODE.LINEAR) return this._densePlan(M, N, R, hDt, wDt);
    return this._quantPlan(mode === KIRI_U_MODE.W4 ? 4 : 8, M, N, R, group, hDt);
  }

  // LRQ inserts a weight dtype after h. Dense products need that dtype
  // while quantized products need the scale dtype and optional zero flag.
  // Bit 21 selects the LRQ uniform layout and implicit y += U(h).
  _lrqFormat(mode, flags, groupSize = 0) {
    const format = mode === KIRI_U_MODE.LINEAR ? flags & 255 : (flags & 15) | ((flags >> 4) & ~15);
    return this._linearFormat(format, { groupSize }) | 0x200000;
  }

  lrqUAddGpu({
    M, N, R,
    hBuf, uWeightBuf, uScalesBuf = null, uZerosBuf = null, biasBuf = null, yBuf,
    uniformBuf = null, encoder = null,
    uMode = KIRI_U_MODE.W8, uGroupSize = 0, uSymmetric = true,
    hDtype = KIRI_DT.F32, uWDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.F32, uZDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
    [TEMPORARY_BUFFERS]: allocate = null,
  }) {
    const hasZeros = uZerosBuf != null && !uSymmetric;
    const hasBias = biasBuf != null;
    const sym = uSymmetric || !hasZeros;
    const uRowBytes = uMode === KIRI_U_MODE.W4 ? (R + 1) >> 1 : R;
    const flags =
      (hDtype & 0xf) |
      ((uWDtype & 0xf) << 4) |
      ((uSDtype & 0xf) << 8) |
      ((uZDtype & 0xf) << 12) |
      ((bDtype & 0xf) << 16) |
      (hasBias ? 1 << 20 : 0) |
      (hasZeros ? 1 << 21 : 0);
    const uBuf = uniformBuf || this._uniform([M, N, R, uMode, uGroupSize, sym ? 1 : 0, flags, uRowBytes], allocate);
    const bg = this._makeBindGroup(
      uBuf, hBuf, uWeightBuf, uScalesBuf, uZerosBuf, biasBuf, yBuf,
      (uniformBuf || allocate) && this._bindings,
    );
    const plan = uniformBuf ? LRQ_GENERIC : this._lrqPlan(uMode, M, N, R, uGroupSize, hDtype, uWDtype);
    const pipeline = this._linearPipeline(plan, uniformBuf ? null : this._lrqFormat(uMode, flags, uGroupSize));
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, ceilDiv(N, plan.nr), ceilDiv(M, plan.mr)));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  // -------------------------------------------------------------------------
  // High-level TypedArray async API (matching KiriWasmRuntime)
  // -------------------------------------------------------------------------

  async _withBuffers(name, submit) {
    // Reuse completed batches of the same operation. Checked-out storage
    // stays private until its readback completes. Retain larger buffers
    // for dynamic shapes, as all accesses use the active dimensions.
    const idle = this._typedBuffers;
    const batch = idle.get(name);
    if (batch) {
      idle.delete(name);
      this._idleTypedBytes -= batch.bytes;
    }
    const buffers = batch?.buffers ?? [];
    let count = 0;
    const allocate = (size, usage) => {
      let buf = buffers[count];
      if (!buf || buf.size < size || buf.usage !== usage) {
        buf?.destroy();
        buf = buffers[count] = this.device.createBuffer({ size, usage });
      }
      count++;
      return buf;
    };
    const upload = (data, usage) => this._upload(data, usage, allocate);
    const output = bytes => allocate(align4(bytes, this.device.limits?.maxBufferSize),
      GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
    let ok = false;
    try {
      const result = await checkedGPU(this.device, () => {
        // Encode the compute passes and the readback copy in one submission.
        const encoder = this.device.createCommandEncoder();
        return submit(upload, output, encoder, allocate);
      });
      ok = true;
      return result;
    } finally {
      if (!ok || this._destroyed || idle.has(name)) count = 0;
      let used = 0;
      for (let i = 0; i < buffers.length; i++) {
        const buf = buffers[i];
        if (!buf) continue;
        if (i >= count || used + buf.size > MAX_IDLE_BUFFER_BYTES) {
          buf.destroy();
          buffers[i] = null;
        } else {
          used += buf.size;
        }
      }
      if (used) {
        while (this._idleTypedBytes + used > MAX_IDLE_BUFFER_BYTES) {
          const oldest = idle.keys().next().value;
          const prev = idle.get(oldest);
          idle.delete(oldest);
          this._idleTypedBytes -= prev.bytes;
          for (const buf of prev.buffers) buf?.destroy();
        }
        buffers.length = count;
        idle.set(name, { buffers, bytes: used });
        this._idleTypedBytes += used;
      }
    }
  }

  async w4Linear({
    M, N, K, x, qweightPacked, scales, zeros = null, bias = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("w4Linear", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const qwBuf = upload(qweightPacked);
      const sBuf = upload(scales);
      const zBuf = zeros != null ? upload(zeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = output(M * N * 4);
      this.w4LinearGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        outBuf, M, N, K, xBuf, qwBuf, scalesBuf: sBuf, zerosBuf: zBuf, biasBuf: bBuf,
        groupSize, symmetric, xDtype, sDtype, zDtype, bDtype,
      });
      return this._readFloat32(outBuf, M * N, encoder);
    });
  }

  async w8Linear({
    M, N, K, x, qweight, scales, zeros = null, bias = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("w8Linear", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const qwBuf = upload(qweight);
      const sBuf = upload(scales);
      const zBuf = zeros != null ? upload(zeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = output(M * N * 4);
      this.w8LinearGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        outBuf, M, N, K, xBuf, qwBuf, scalesBuf: sBuf, zerosBuf: zBuf, biasBuf: bBuf,
        groupSize, symmetric, xDtype, sDtype, zDtype, bDtype,
      });
      return this._readFloat32(outBuf, M * N, encoder);
    });
  }

  async e8Linear({
    M, N, K, x, codes, scales, bias = null,
    kLevel = 4, groupBlocks = 0, useLut = undefined,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("e8Linear", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = output(M * N * 4);
      this.e8LinearGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        outBuf, M, N, K, xBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: bBuf,
        kLevel, groupBlocks, useLut, xDtype, sDtype, bDtype,
      });
      return this._readFloat32(outBuf, M * N, encoder);
    });
  }

  async fwhtBlock({
    M, nHead, blockSize, x, signs,
    strideIn = nHead, strideOut = nHead,
    inverse = false, xDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("fwhtBlock", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const sBuf = upload(signs);
      const outBuf = output(M * strideOut * 4);
      if (strideOut !== nHead) encoder.clearBuffer(outBuf, 0, M * strideOut * 4);
      this.fwhtBlockGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        outBuf, M, nHead, blockSize, xBuf, signsBuf: sBuf,
        strideIn, strideOut, inverse, xDtype,
      });
      return this._readFloat32(outBuf, M * strideOut, encoder);
    });
  }

  async fwhtCached({
    M, nHead, blockSize, x, signs,
    strideIn = nHead, strideOut = nHead,
    inverse = false, xDtype = KIRI_DT.F32,
  }) {
    const xView = toUint8View(x);
    const signsView = toUint8View(signs);
    const key = [M, nHead, strideIn, strideOut, blockSize, Boolean(inverse), xDtype].join(":");
    const cached = this.fwhtCache._find(key, xView, signsView);
    if (cached) return cached.result?.slice() ?? this.readFloat32(cached.gpuBuf, M * strideOut);
    // Snapshot keys before the first await: callers may reuse their inputs.
    const xCopy = new Uint8Array(xView), signsCopy = new Uint8Array(signsView);
    let outBuf;
    try {
      const result = await this._withBuffers("fwhtCached", (upload, output, encoder, allocate) => {
        const bytes = M * strideOut * 4;
        outBuf = this.fwhtCache._takePrivate(bytes) ?? this.createStorageBuffer(bytes);
        if (strideOut !== nHead) encoder.clearBuffer(outBuf);
        this.fwhtBlockGpu({
          encoder, [TEMPORARY_BUFFERS]: allocate,
          M, nHead, blockSize, xBuf: upload(xCopy), signsBuf: upload(signsCopy),
          strideIn, strideOut, inverse, xDtype, outBuf,
        });
        return this._readFloat32(outBuf, M * strideOut, encoder);
      });
      if (!this._destroyed) {
        this.fwhtCache._storeSnapshot(key, xCopy, signsCopy, outBuf, M * strideOut * 4, result);
        outBuf = null;
      }
      return result;
    } finally {
      outBuf?.destroy();
    }
  }

  async fwhtE8Linear({
    M, N, K, x, signs, codes, scales, bias = null,
    kLevel = 4, groupBlocks = 0, blockSize = 128,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("fwhtE8Linear", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const sgBuf = upload(signs);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = output(M * N * 4);
      this.fwhtE8LinearGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        outBuf, M, N, K, xBuf, signsBuf: sgBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: bBuf,
        kLevel, groupBlocks, blockSize, xDtype, sDtype, bDtype,
      });
      return this._readFloat32(outBuf, M * N, encoder);
    });
  }

  async lrqUAdd({
    M, N, R, h, uWeight, uScales = null, uZeros = null, bias = null, y,
    uMode = KIRI_U_MODE.W8, uGroupSize = 0, uSymmetric = true,
    hDtype = KIRI_DT.F32, uWDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.F32, uZDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("lrqUAdd", (upload, output, encoder, allocate) => {
      const hBuf = upload(h);
      const uwBuf = upload(uWeight);
      const usBuf = uScales != null ? upload(uScales) : null;
      const uzBuf = uZeros != null ? upload(uZeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const yBuf = upload(y, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      this.lrqUAddGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        M, N, R, hBuf, uWeightBuf: uwBuf, uScalesBuf: usBuf, uZerosBuf: uzBuf, biasBuf: bBuf, yBuf,
        uMode, uGroupSize, uSymmetric, hDtype, uWDtype, uSDtype, uZDtype, bDtype,
      });
      return this._readFloat32(yBuf, M * N, encoder);
    });
  }

  async e8LrqLinear({
    M, N, K, R, x, h, codes, scales, bias = null,
    uWeight, uScales = null, uZeros = null,
    kLevel = 4, groupBlocks = 0,
    uMode = KIRI_U_MODE.W8, uGroupSize = 0, uSymmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    hDtype = KIRI_DT.F32, uWDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.F32, uZDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers("e8LrqLinear", (upload, output, encoder, allocate) => {
      const xBuf = upload(x);
      const hBuf = upload(h);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const uwBuf = upload(uWeight);
      const usBuf = uScales != null ? upload(uScales) : null;
      const uzBuf = uZeros != null ? upload(uZeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const yBuf = output(M * N * 4);

      // Encode E8 + LRQ-U(+bias) into a single command submission
      this.e8LinearGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        M, N, K, xBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: null,
        outBuf: yBuf,
        kLevel, groupBlocks, xDtype, sDtype, bDtype,
      });
      this.lrqUAddGpu({
        encoder, [TEMPORARY_BUFFERS]: allocate,
        M, N, R, hBuf, uWeightBuf: uwBuf, uScalesBuf: usBuf, uZerosBuf: uzBuf, biasBuf: bBuf,
        yBuf,
        uMode, uGroupSize, uSymmetric, hDtype, uWDtype, uSDtype, uZDtype, bDtype,
      });

      return this._readFloat32(yBuf, M * N, encoder);
    });
  }

  destroy() {
    if (this._destroyed) return;
    this._destroyed = true;
    this.fwhtCache.clear();
    for (const buf of this._e8Luts.values()) {
      try {
        buf.destroy();
      } catch {
        // ignore
      }
    }
    this._e8Luts.clear();
    for (const buf of this._fwhtTemps) buf.destroy();
    this._fwhtTemps.length = 0;
    this._bindings = null;
    this._fwhtBindings = null;
    for (const batch of this._typedBuffers.values()) {
      for (const buf of batch.buffers) buf?.destroy();
    }
    this._typedBuffers.clear();
    this._idleTypedBytes = 0;
    this._readback?.destroy();
    this._readback = null;
    try {
      this._dummyBuf.destroy();
    } catch {
      // ignore
    }
    try {
      if (this._ownsDevice) this.device.destroy();
    } catch {
      // ignore
    }
  }
}

async function resolveWgslSource(options = {}) {
  if (typeof options === "string" || (typeof URL !== "undefined" && options instanceof URL)) {
    const url = new URL(options, import.meta.url);
    const resp = await fetch(url);
    if (!resp.ok) {
      throw new Error(`Failed to fetch WGSL shader from ${url}: HTTP ${resp.status}`);
    }
    return await resp.text();
  }
  if (typeof options.wgslSource === "string") {
    return options.wgslSource;
  }
  const url = options.wgslUrl
    ? new URL(options.wgslUrl, import.meta.url)
    : new URL("./kernels.wgsl", import.meta.url);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch WGSL shader from ${url}: HTTP ${resp.status}`);
  }
  return await resp.text();
}

export async function loadKiriWebGPU(options = {}) {
  const opts =
    typeof options === "string" || (typeof URL !== "undefined" && options instanceof URL)
      ? { wgslUrl: options }
      : options || {};
  const adapter = opts.adapter || (!opts.device && await globalThis.navigator?.gpu?.requestAdapter({
    powerPreference: opts.powerPreference,
  }));
  if (!adapter && !opts.device) throw new Error("WebGPU adapter unavailable");
  const wgslSource = await resolveWgslSource(opts);
  // Larger workgroups reduce the number of attention passes. Request
  // the wider limit only when supported, leaving supplied devices alone.
  const limits = opts.device ? null : adapter.limits;
  const requiredLimits = limits?.maxComputeInvocationsPerWorkgroup >= 512 && limits.maxComputeWorkgroupSizeX >= 512
    ? { maxComputeInvocationsPerWorkgroup: 512, maxComputeWorkgroupSizeX: 512 }
    : {};
  if (limits?.maxBufferSize > 268435456) {
    requiredLimits.maxBufferSize = Math.min(limits.maxBufferSize, 2147483648);
  }
  if (limits?.maxStorageBufferBindingSize > 134217728) {
    requiredLimits.maxStorageBufferBindingSize = Math.min(limits.maxStorageBufferBindingSize, 1073741824);
  }
  const device = opts.device || (await adapter.requestDevice({ requiredFeatures: [], requiredLimits }));
  let runtime;
  try {
    await checkedGPU(device, () => {
      runtime = new KiriWebGPURuntime(device, adapter, wgslSource, { ...opts, ownsDevice: !opts.device });
      return runtime._checkCompilation();
    });
    return runtime;
  } catch (error) {
    if (runtime) runtime.destroy();
    else if (!opts.device) device.destroy();
    throw error;
  }
}

export async function loadKiriWebRuntime({
  prefer = "webgpu",
  wgslSource,
  wgslUrl,
  wasmSource,
  fwhtCacheCapacity,
} = {}) {
  if (prefer === "webgpu") {
    try {
      return await loadKiriWebGPU({ wgslSource, wgslUrl, fwhtCacheCapacity });
    } catch (err) {
      // Clean fallback to WASM runtime
      const wasmMod = await import("./wasm_runtime.mjs");
      const rt = await wasmMod.loadKiriWasm(wasmSource);
      rt.fallbackReason = String(err?.message || err);
      return rt;
    }
  }
  const wasmMod = await import("./wasm_runtime.mjs");
  return await wasmMod.loadKiriWasm(wasmSource);
}
