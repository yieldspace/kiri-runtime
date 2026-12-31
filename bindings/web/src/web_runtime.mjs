/**
 * KIRI Unified Browser Web Runtime (WebGPU + WASM32+SIMD128 Hybrid)
 *
 * Zero-dependency Browser ES Module using standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).
 * Automatically initializes WebGPU (Core WGSL compute kernels) when available and
 * falls back to the freestanding C++20 WASM32+SIMD128 runtime binary.
 */

import { KIRI_DT, KIRI_U_MODE, loadKiriWasm } from "./wasm_runtime.mjs";
import { loadKiriWebGPU } from "./webgpu_runtime.mjs";

import { f32ToF16Bits, f32ToBF16Bits } from "./graph_session.mjs";

export { KIRI_DT, KIRI_U_MODE };

function option(opts, primary, alias, fallback) {
  if (opts[primary] != null && opts[alias] != null && opts[primary] !== opts[alias]) {
    throw new TypeError(`Conflicting ${primary} and ${alias} arguments`);
  }
  return opts[primary] ?? opts[alias] ?? fallback;
}

function normalizeOptions(name, opts) {
  const xDtype = opts.xDtype ?? KIRI_DT.F32;
  const args = { ...opts, xDtype };
  for (const key of ["sDtype", "bDtype", "zDtype"]) {
    if (args[key] == null || args[key] === KIRI_DT.NONE) args[key] = xDtype;
  }
  if (name === "w4Linear" || name === "w8Linear") {
    const alias = name === "w4Linear" ? "qweightPacked" : "qweight";
    args.qw = args[alias] = option(opts, "qw", alias);
    if (!args.qw) throw new TypeError("Missing quantized weights (qw)");
    args.groupSize = opts.groupSize || opts.K;
  } else if (name === "fwhtBlock") {
    args.nHead = opts.nHead ?? opts.strideIn;
    args.strideIn = opts.strideIn ?? args.nHead;
    args.strideOut = opts.strideOut ?? args.strideIn;
    args.blockSize = opts.blockSize ?? 128;
  } else {
    args.k = args.kLevel = option(opts, "k", "kLevel", 4);
  }
  return args;
}

export class KiriWebRuntime {
  /**
   * @param {import('./wasm_runtime.mjs').KiriWasmRuntime | null} wasm
   * @param {import('./webgpu_runtime.mjs').KiriWebGPURuntime | null} webgpu
   * @param {'webgpu' | 'wasm'} backend
   */
  constructor(wasm, webgpu, backend) {
    this.wasm = wasm;
    this.webgpu = webgpu;
    this.backend = backend;
  }

  get hasWebGPU() {
    return this.webgpu !== null;
  }

  get hasWasm() {
    return this.wasm !== null;
  }

  /** @param {'webgpu' | 'wasm'} name */
  setBackend(name) {
    if (name === "webgpu") {
      if (!this.webgpu) throw new Error("WebGPU backend is not available");
      this.backend = "webgpu";
      return;
    }
    if (name === "wasm") {
      if (!this.wasm) throw new Error("WASM backend is not available");
      this.backend = "wasm";
      return;
    }
    throw new Error(`Unknown KIRI web backend: ${name}`);
  }

  async _call(name, opts) {
    const args = normalizeOptions(name, opts);
    const runtime = this[this.backend];
    if (!runtime) throw new Error("No KIRI backend loaded");
    const result = await runtime[name](args);
    if (runtime === this.wasm) return result;

    // GPU kernels accumulate into F32. The public result follows xDtype on
    // both backends, including the byte-oriented rawOutput form.
    let out = result;
    if (args.xDtype === KIRI_DT.F16) out = Uint16Array.from(result, f32ToF16Bits);
    if (args.xDtype === KIRI_DT.BF16) out = Uint16Array.from(result, f32ToBF16Bits);
    return args.rawOutput ? new Uint8Array(out.buffer, out.byteOffset, out.byteLength) : out;
  }

  e8Linear(opts) { return this._call("e8Linear", opts); }
  fwhtE8Linear(opts) { return this._call("fwhtE8Linear", opts); }
  w4Linear(opts) { return this._call("w4Linear", opts); }
  w8Linear(opts) { return this._call("w8Linear", opts); }
  fwhtBlock(opts) { return this._call("fwhtBlock", opts); }

  destroy() {
    if (this.webgpu && typeof this.webgpu.destroy === "function") {
      this.webgpu.destroy();
    }
  }
}

/**
 * Load unified KIRI Web Runtime (WebGPU + WASM32+SIMD128).
 *
 * @param {{
 *   wasmUrl?: string | URL,
 *   wasmBytes?: ArrayBuffer | Uint8Array,
 *   wgslUrl?: string | URL,
 *   wgslSource?: string,
 *   preferWebGPU?: boolean,
 *   powerPreference?: 'high-performance' | 'low-power',
 * }} [options]
 * @returns {Promise<KiriWebRuntime>}
 */
export async function loadKiriWebRuntime(options = {}) {
  const {
    wasmUrl = undefined,
    wasmBytes = null,
    wgslUrl = undefined,
    wgslSource = null,
    preferWebGPU = true,
    powerPreference = "high-performance",
  } = options;

  let wasm = null;
  let webgpu = null;
  let webgpuError = null;
  let wasmError = null;

  const tryResolveRel = (rel) => {
    try {
      return new URL(rel, import.meta.url);
    } catch {
      return null;
    }
  };

  // 1. Always load C++20 WASM32+SIMD128 binary if provided
  try {
    if (wasmBytes) {
      wasm = await loadKiriWasm(wasmBytes);
    } else {
      const resolvedWasmUrl = wasmUrl !== undefined ? wasmUrl : tryResolveRel("../dist/kiri_runtime.wasm");
      if (resolvedWasmUrl) {
        const resp = await fetch(resolvedWasmUrl);
        if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${resolvedWasmUrl}`);
        wasm = await loadKiriWasm(await resp.arrayBuffer());
      }
    }
  } catch (err) {
    wasmError = err;
    if (!preferWebGPU) throw err;
  }

  // 2. Initialize WebGPU if available in the browser
  if (typeof navigator !== "undefined" && navigator.gpu) {
    try {
      let src = wgslSource;
      if (!src) {
        const resolvedWgslUrl = wgslUrl !== undefined ? wgslUrl : tryResolveRel("./kernels.wgsl");
        if (resolvedWgslUrl) {
          const resp = await fetch(resolvedWgslUrl);
          if (!resp.ok) throw new Error(`HTTP ${resp.status} loading ${resolvedWgslUrl}`);
          src = await resp.text();
        }
      }
      if (src) {
        webgpu = await loadKiriWebGPU({ wgslSource: src, powerPreference });
      }
    } catch (err) {
      webgpuError = err;
      webgpu = null;
    }
  }

  if (!wasm && !webgpu) {
    throw new Error(`Failed to initialize KIRI Web Runtime (WebGPU: ${webgpuError}, WASM: ${wasmError})`);
  }

  const active = preferWebGPU && webgpu ? "webgpu" : (wasm ? "wasm" : "webgpu");
  const rt = new KiriWebRuntime(wasm, webgpu, active);
  rt.webgpuError = webgpuError;
  rt.wasmError = wasmError;
  return rt;
}
