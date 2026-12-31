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
  "e8_linear",
  "e8_build_lut",
  "e8_linear_lut",
  "e8_linear_lut_tiled",
  "fwht_block",
  "fwht_e8_linear",
  "lrq_u_add",
]);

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
    this._entries = []; // { key, xBytesCopy, signsBytesCopy, gpuBuf, scopeDepth, byteLength }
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
    for (let i = this._entries.length - 1; i >= 0; i--) {
      const e = this._entries[i];
      if (
        e.key === key &&
        bytesEqual(e.xBytesCopy, xView) &&
        bytesEqual(e.signsBytesCopy, signsView)
      ) {
        this._hits += 1;
        // Move to MRU position
        this._entries.splice(i, 1);
        this._entries.push(e);
        return e.gpuBuf;
      }
    }
    this._misses += 1;
    return null;
  }

  store(key, xView, signsView, gpuBuf, byteLength) {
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
      xBytesCopy: copyBytes(xView),
      signsBytesCopy: copyBytes(signsView),
      gpuBuf,
      scopeDepth: this._scopeDepth,
      byteLength,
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
          maxComputeWorkgroupsPerDimension: this.device.limits?.maxComputeWorkgroupsPerDimension ?? 65535,
        };
      } catch {
        this._adapterInfo = {};
      }
    }

    this._module = this.device.createShaderModule({
      label: "kiri_webgpu_kernels",
      code: wgslSource,
    });

    this._bindGroupLayout = this.device.createBindGroupLayout({
      label: "kiri_bgl_shared",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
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

    this._pipelines = {};
    for (const name of PIPELINE_NAMES) {
      this._pipelines[name] = this.device.createComputePipeline({
        label: `kiri_${name}`,
        layout: name === "e8_build_lut" ? this._lutBuildPipelineLayout : this._pipelineLayout,
        compute: {
          module: this._module,
          entryPoint: name,
        },
      });
    }

    // Lazily built GPU-resident procedural E8 LUTs (k in {3, 4}): k -> GPUBuffer
    this._e8Luts = new Map();

    // 4-byte dummy buffer for unused optional bindings (zeros / bias / etc.)
    this._dummyBuf = this.device.createBuffer({
      label: "kiri_dummy_4b",
      size: 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(this._dummyBuf, 0, new Uint32Array(1));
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

  uploadBuffer(src, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) {
    const view = toUint8View(src);
    const paddedSize = align4(view.byteLength, this.device.limits?.maxBufferSize);
    const buf = this.device.createBuffer({
      size: paddedSize,
      usage,
    });
    if (view.byteLength === paddedSize && (view.byteOffset & 3) === 0) {
      this.device.queue.writeBuffer(buf, 0, view.buffer, view.byteOffset, view.byteLength);
    } else {
      const tmp = new Uint8Array(paddedSize);
      tmp.set(view);
      this.device.queue.writeBuffer(buf, 0, tmp, 0, paddedSize);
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
    const buf = this.device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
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

  async readFloat32(gpuBuf, count) {
    const byteSize = align4(count * 4, this.device.limits?.maxBufferSize);
    const staging = this.device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    try {
      const enc = this.device.createCommandEncoder();
      enc.copyBufferToBuffer(gpuBuf, 0, staging, 0, byteSize);
      this.device.queue.submit([enc.finish()]);
      await staging.mapAsync(GPUMapMode.READ);
      return new Float32Array(staging.getMappedRange(0, count * 4)).slice();
    } finally {
      if (staging.mapState === "mapped") staging.unmap();
      staging.destroy();
    }
  }

  _makeBindGroup(uniformBuf, b1, b2, b3, b4, b5, b6) {
    return this.device.createBindGroup({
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
  }

  _dispatch(encoder, pipelineName, bindGroup, gx, gy = 1, gz = 1) {
    const limit = this.device.limits.maxComputeWorkgroupsPerDimension;
    if (gz !== 1) throw new RangeError("WebGPU Z is reserved for dispatch tiles");
    [gx, gy, gz] = kernelGrid(gx, gy, limit);
    const pass = encoder.beginComputePass();
    pass.setPipeline(this._pipelines[pipelineName]);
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
    if (kLevel !== 2 && kLevel !== 3 && kLevel !== 4) {
      throw new Error(`ensureE8Lut: procedural GPU LUT supports kLevel 2, 3, or 4, got ${kLevel}`);
    }
    const existing = this._e8Luts.get(kLevel);
    if (existing) return existing;
    const nCodes = kLevel === 2 ? 256 : (kLevel === 3 ? 4096 : 65536);
    const byteSize = nCodes * 8; // 2 packed u32 words per code (8 exact i8: 10*raw for k=2, 4*u for k=3,4)
    const lutBuf = this.device.createBuffer({
      label: `kiri_e8_lut_k${kLevel}`,
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const uBuf = this.createUniformBuffer([nCodes, 0, kLevel, 0, 0, 0, 0, 0]);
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
    this._e8Luts.set(kLevel, lutBuf);
    return lutBuf;
  }

  // -------------------------------------------------------------------------
  // GPU-resident kernel launchers (zero CPU readback, encoder-batchable)
  // -------------------------------------------------------------------------

  w4LinearGpu({
    M, N, K,
    xBuf, qwBuf, scalesBuf, zerosBuf = null, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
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
    const uBuf = uniformBuf || this.createUniformBuffer([M, N, K, groupSize, sym ? 1 : 0, flags, kPacked, 0]);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const bg = this._makeBindGroup(uBuf, xBuf, qwBuf, scalesBuf, zerosBuf, biasBuf, yBuf);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, "w4_linear", bg, N, ceilDiv(M, 4), 1));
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
    const uBuf = uniformBuf || this.createUniformBuffer([M, N, K, groupSize, sym ? 1 : 0, flags, 0, 0]);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const bg = this._makeBindGroup(uBuf, xBuf, qwBuf, scalesBuf, zerosBuf, biasBuf, yBuf);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, "w8_linear", bg, N, ceilDiv(M, 4), 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  e8LinearGpu({
    M, N, K,
    xBuf, codesBuf, scalesBuf, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    kLevel = 4, groupBlocks = 0, useLut = undefined,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    const B = (K + 7) >> 3;
    const rowBytes = (B * 4 * kLevel + 7) >> 3;
    const hasBias = biasBuf != null;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0);
    const uBuf = uniformBuf || this.createUniformBuffer([M, N, K, kLevel, groupBlocks, flags, rowBytes, 0]);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const useGpuLut = (kLevel === 2 || kLevel === 3 || kLevel === 4) && (useLut !== false);
    const lutBuf = useGpuLut ? this.ensureE8Lut(kLevel) : null;
    const useTiled = useGpuLut && M >= 4 && N >= 32;
    const pipeline = useTiled ? "e8_linear_lut_tiled" : (useGpuLut ? "e8_linear_lut" : "e8_linear");
    const bg = this._makeBindGroup(uBuf, xBuf, codesBuf, scalesBuf, lutBuf, biasBuf, yBuf);
    const gx = useTiled ? ceilDiv(N, 32) : N;
    const gy = useTiled ? ceilDiv(M, 32) : ceilDiv(M, 4);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, pipeline, bg, gx, gy, 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  fwhtBlockGpu({
    M, nHead, blockSize,
    xBuf, signsBuf,
    strideIn = nHead, strideOut = nHead,
    inverse = false, xDtype = KIRI_DT.F32,
    outBuf = null, uniformBuf = null, encoder = null,
  }) {
    if (nHead % blockSize !== 0) {
      throw new Error(`fwhtBlockGpu: nHead (${nHead}) must be divisible by blockSize (${blockSize})`);
    }
    const nFull = nHead / blockSize;
    const uBuf = uniformBuf || this.createUniformBuffer([M, nHead, blockSize, strideIn, strideOut, inverse ? 1 : 0, xDtype, 0]);
    const yBuf = outBuf || this.createStorageBuffer(M * strideOut * 4);
    const bg = this._makeBindGroup(uBuf, xBuf, signsBuf, null, null, null, yBuf);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, "fwht_block", bg, nFull, M, 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  fwhtE8LinearGpu({
    M, N, K,
    xBuf, signsBuf, codesBuf, scalesBuf, biasBuf = null,
    outBuf = null, uniformBuf = null, encoder = null,
    kLevel = 4, groupBlocks = 0, blockSize = 128,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    if (K > 4096) {
      throw new Error(`fwhtE8LinearGpu: K (${K}) exceeds max fused workgroup buffer size (4096)`);
    }
    if (K % blockSize !== 0) {
      throw new Error(`fwhtE8LinearGpu: K (${K}) must be divisible by blockSize (${blockSize})`);
    }
    const B = (K + 7) >> 3;
    const rowBytes = (B * 4 * kLevel + 7) >> 3;
    const hasBias = biasBuf != null;
    const flags =
      (xDtype & 0xf) |
      ((sDtype & 0xf) << 4) |
      ((bDtype & 0xf) << 12) |
      (hasBias ? 1 << 16 : 0);
    const uBuf = uniformBuf || this.createUniformBuffer([M, N, K, kLevel, groupBlocks, blockSize, flags, rowBytes]);
    const yBuf = outBuf || this.createStorageBuffer(M * N * 4);
    const bg = this._makeBindGroup(uBuf, xBuf, signsBuf, codesBuf, scalesBuf, biasBuf, yBuf);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, "fwht_e8_linear", bg, N, M, 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  lrqUAddGpu({
    M, N, R,
    hBuf, uWeightBuf, uScalesBuf = null, uZerosBuf = null, biasBuf = null, yBuf,
    uniformBuf = null, encoder = null,
    uMode = KIRI_U_MODE.W8, uGroupSize = 0, uSymmetric = true,
    hDtype = KIRI_DT.F32, uWDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.F32, uZDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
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
    const uBuf = uniformBuf || this.createUniformBuffer([M, N, R, uMode, uGroupSize, sym ? 1 : 0, flags, uRowBytes]);
    const bg = this._makeBindGroup(uBuf, hBuf, uWeightBuf, uScalesBuf, uZerosBuf, biasBuf, yBuf);
    const gx = ceilDiv(N, 64);
    this._withEncoder(encoder, (enc) => this._dispatch(enc, "lrq_u_add", bg, gx, M, 1));
    if (!uniformBuf && !encoder) uBuf.destroy();
    return { outBuf: yBuf, uniformBuf: uBuf };
  }

  // -------------------------------------------------------------------------
  // High-level TypedArray async API (matching KiriWasmRuntime)
  // -------------------------------------------------------------------------

  async _withBuffers(submit) {
    const owned = [];
    const own = buffer => { owned.push(buffer); return buffer; };
    const upload = (data, usage) => own(this.uploadBuffer(data, usage));
    try {
      return await checkedGPU(this.device, () => submit(upload, own));
    } finally {
      for (const buf of owned) buf.destroy();
    }
  }

  async w4Linear({
    M, N, K, x, qweightPacked, scales, zeros = null, bias = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const qwBuf = upload(qweightPacked);
      const sBuf = upload(scales);
      const zBuf = zeros != null ? upload(zeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = own(this.createStorageBuffer(M * N * 4));
      this.w4LinearGpu({
        outBuf, M, N, K, xBuf, qwBuf, scalesBuf: sBuf, zerosBuf: zBuf, biasBuf: bBuf,
        groupSize, symmetric, xDtype, sDtype, zDtype, bDtype,
      });
      return this.readFloat32(outBuf, M * N);
    });
  }

  async w8Linear({
    M, N, K, x, qweight, scales, zeros = null, bias = null,
    groupSize = 0, symmetric = true,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32,
    zDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const qwBuf = upload(qweight);
      const sBuf = upload(scales);
      const zBuf = zeros != null ? upload(zeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = own(this.createStorageBuffer(M * N * 4));
      this.w8LinearGpu({
        outBuf, M, N, K, xBuf, qwBuf, scalesBuf: sBuf, zerosBuf: zBuf, biasBuf: bBuf,
        groupSize, symmetric, xDtype, sDtype, zDtype, bDtype,
      });
      return this.readFloat32(outBuf, M * N);
    });
  }

  async e8Linear({
    M, N, K, x, codes, scales, bias = null,
    kLevel = 4, groupBlocks = 0, useLut = undefined,
    xDtype = KIRI_DT.F32, sDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = own(this.createStorageBuffer(M * N * 4));
      this.e8LinearGpu({
        outBuf, M, N, K, xBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: bBuf,
        kLevel, groupBlocks, useLut, xDtype, sDtype, bDtype,
      });
      return this.readFloat32(outBuf, M * N);
    });
  }

  async fwhtBlock({
    M, nHead, blockSize, x, signs,
    strideIn = nHead, strideOut = nHead,
    inverse = false, xDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const sBuf = upload(signs);
      const outBuf = own(this.createStorageBuffer(M * strideOut * 4));
      this.fwhtBlockGpu({
        outBuf, M, nHead, blockSize, xBuf, signsBuf: sBuf,
        strideIn, strideOut, inverse, xDtype,
      });
      return this.readFloat32(outBuf, M * strideOut);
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
    const cached = this.fwhtCache.lookup(key, xView, signsView);
    if (cached) return checkedGPU(this.device, () => this.readFloat32(cached, M * strideOut));
    // Snapshot keys before the first await: callers may reuse their inputs.
    const xCopy = new Uint8Array(xView), signsCopy = new Uint8Array(signsView);
    let outBuf;
    try {
      const result = await this._withBuffers(upload => {
        outBuf = this.createStorageBuffer(M * strideOut * 4);
        this.fwhtBlockGpu({
          M, nHead, blockSize, xBuf: upload(xCopy), signsBuf: upload(signsCopy),
          strideIn, strideOut, inverse, xDtype, outBuf,
        });
        return this.readFloat32(outBuf, M * strideOut);
      });
      if (!this._destroyed) {
        this.fwhtCache.store(key, xCopy, signsCopy, outBuf, M * strideOut * 4);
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
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const sgBuf = upload(signs);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const bBuf = bias != null ? upload(bias) : null;
      const outBuf = own(this.createStorageBuffer(M * N * 4));
      this.fwhtE8LinearGpu({
        outBuf, M, N, K, xBuf, signsBuf: sgBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: bBuf,
        kLevel, groupBlocks, blockSize, xDtype, sDtype, bDtype,
      });
      return this.readFloat32(outBuf, M * N);
    });
  }

  async lrqUAdd({
    M, N, R, h, uWeight, uScales = null, uZeros = null, bias = null, y,
    uMode = KIRI_U_MODE.W8, uGroupSize = 0, uSymmetric = true,
    hDtype = KIRI_DT.F32, uWDtype = KIRI_DT.F32,
    uSDtype = KIRI_DT.F32, uZDtype = KIRI_DT.F32, bDtype = KIRI_DT.F32,
  }) {
    return this._withBuffers((upload) => {
      const hBuf = upload(h);
      const uwBuf = upload(uWeight);
      const usBuf = uScales != null ? upload(uScales) : null;
      const uzBuf = uZeros != null ? upload(uZeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const yBuf = upload(y, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST);
      this.lrqUAddGpu({
        M, N, R, hBuf, uWeightBuf: uwBuf, uScalesBuf: usBuf, uZerosBuf: uzBuf, biasBuf: bBuf, yBuf,
        uMode, uGroupSize, uSymmetric, hDtype, uWDtype, uSDtype, uZDtype, bDtype,
      });
      return this.readFloat32(yBuf, M * N);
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
    return this._withBuffers((upload, own) => {
      const xBuf = upload(x);
      const hBuf = upload(h);
      const cBuf = upload(codes);
      const sBuf = upload(scales);
      const uwBuf = upload(uWeight);
      const usBuf = uScales != null ? upload(uScales) : null;
      const uzBuf = uZeros != null ? upload(uZeros) : null;
      const bBuf = bias != null ? upload(bias) : null;
      const yBuf = own(this.createStorageBuffer(M * N * 4));

      // Encode E8 + LRQ-U(+bias) into a single command submission
      const enc = this.device.createCommandEncoder();
      const e8Res = this.e8LinearGpu({
        M, N, K, xBuf, codesBuf: cBuf, scalesBuf: sBuf, biasBuf: null,
        outBuf: yBuf, encoder: enc,
        kLevel, groupBlocks, xDtype, sDtype, bDtype,
      });
      own(e8Res.uniformBuf);
      const uRes = this.lrqUAddGpu({
        M, N, R, hBuf, uWeightBuf: uwBuf, uScalesBuf: usBuf, uZerosBuf: uzBuf, biasBuf: bBuf,
        yBuf, encoder: enc,
        uMode, uGroupSize, uSymmetric, hDtype, uWDtype, uSDtype, uZDtype, bDtype,
      });
      own(uRes.uniformBuf);
      this.device.queue.submit([enc.finish()]);

      return this.readFloat32(yBuf, M * N);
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
  const device = opts.device || (await adapter.requestDevice({ requiredFeatures: [] }));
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
