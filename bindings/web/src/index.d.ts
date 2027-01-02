/**
 * TypeScript definitions for @yieldspace/kiri-runtime (Browser WASM32+SIMD128 + Core WGSL WebGPU).
 */

export {
  KIRI_DT,
  KIRI_U_MODE,
  KiriWasmRuntime,
  SharedFwhtCache,
  loadKiriWasm,
  loadKiriWasm as loadKiriWasmRuntime,
} from "./wasm_runtime.js";

export type {
  KiriDtype,
  KiriUMode,
  KiriBuffer,
  KiriOutput,
  KiriWasmSource,
  KiriWasmOptions,
  FwhtCacheMeta,
  FwhtCacheStats,
  W4LinearParams,
  W8LinearParams,
  E8LinearParams,
  FwhtBlockParams,
  FwhtCachedParams,
  FwhtE8LinearParams,
  LrqUAddParams,
  E8LrqLinearParams,
} from "./wasm_runtime.js";

export {
  KiriWebGPURuntime,
  SharedGpuFwhtCache,
  loadKiriWebGPU,
  loadKiriWebGPU as loadKiriWebGpuRuntime,
} from "./webgpu_runtime.js";

export type {
  KiriGpuCacheStats,
  KiriAdapterInfo,
  KiriGpuKernelResult,
  LoadKiriWebGPUOptions,
} from "./webgpu_runtime.js";

import type {
  KiriWasmRuntime, KiriOutput, KiriBuffer, E8LinearParams, FwhtE8LinearParams,
  W4LinearParams, W8LinearParams, FwhtBlockParams,
} from "./wasm_runtime.js";
import type { KiriWebGPURuntime } from "./webgpu_runtime.js";
import type { KiriWebBackend } from "./graph_session.js";

export interface LoadKiriUnifiedWebOptions {
  wasmUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array | null;
  wgslUrl?: string | URL;
  wgslSource?: string | null;
  preferWebGPU?: boolean;
  powerPreference?: "high-performance" | "low-power";
}

// The unified runtime normalizes both the WASM and WebGPU parameter names.
type WebW4 = W4LinearParams | (Omit<W4LinearParams, "qw"> & { qweightPacked: KiriBuffer });
type WebW8 = W8LinearParams | (Omit<W8LinearParams, "qw"> & { qweight: KiriBuffer });
type WebE8 = E8LinearParams & { kLevel?: number; useLut?: boolean };
type WebFwhtE8 = FwhtE8LinearParams & { k?: number };
type WebFwht = FwhtBlockParams | (Omit<FwhtBlockParams, "strideIn"> & { nHead: number });

export declare class KiriWebRuntime {
  readonly wasm: KiriWasmRuntime | null;
  readonly webgpu: KiriWebGPURuntime | null;
  backend: KiriWebBackend;
  readonly hasWebGPU: boolean;
  readonly hasWasm: boolean;
  webgpuError?: unknown;
  wasmError?: unknown;

  constructor(
    wasm: KiriWasmRuntime | null,
    webgpu: KiriWebGPURuntime | null,
    backend: KiriWebBackend,
  );

  setBackend(name: KiriWebBackend): void;
  e8Linear(opts: WebE8 & { rawOutput: true }): Promise<Uint8Array>;
  e8Linear(opts: WebE8): Promise<KiriOutput>;
  fwhtE8Linear(opts: WebFwhtE8 & { rawOutput: true }): Promise<Uint8Array>;
  fwhtE8Linear(opts: WebFwhtE8): Promise<KiriOutput>;
  w4Linear(opts: WebW4 & { rawOutput: true }): Promise<Uint8Array>;
  w4Linear(opts: WebW4): Promise<KiriOutput>;
  w8Linear(opts: WebW8 & { rawOutput: true }): Promise<Uint8Array>;
  w8Linear(opts: WebW8): Promise<KiriOutput>;
  fwhtBlock(opts: WebFwht & { rawOutput: true }): Promise<Uint8Array>;
  fwhtBlock(opts: WebFwht): Promise<KiriOutput>;
  destroy(): void;
}

export declare function loadKiriWebRuntime(
  options?: LoadKiriUnifiedWebOptions,
): Promise<KiriWebRuntime>;

export {
  KiriWebSession,
  parseSafetensors,
  planStaticArena,
  f16BitsToF32,
  f32ToF16Bits,
} from "./graph_session.js";

export type {
  KiriWebBackend,
  KiriSafetensorsEntry,
  ParsedSafetensors,
  KiriWebArenaStats,
  KiriWebStats,
  KiriKvCacheStats,
  KiriWebGenerateOptions,
  KiriWebSpeculativeOptions,
  KiriSpeculativeStats,
  KiriSpeculativeResult,
  KiriWebSessionOptions,
  KiriWebRunOptions,
} from "./graph_session.js";

export { KiriBundleSession } from "./bundle_session.js";

export type {
  KiriTypedArray,
  KiriShapedArray,
  KiriBundleTensorInput,
  KiriBundleInputs,
  KiriBundleOutputs,
  KiriBundleLoadOptions,
  KiriBundleArenaStats,
  KiriTdtState,
  KiriTdtDecodeResult,
  KiriTokenStreamInfo,
  KiriAutoregressiveOptions,
  KiriAutoregressiveResult,
  KiriStepChunkOptions,
  KiriStepChunkResult,
} from "./bundle_session.js";
