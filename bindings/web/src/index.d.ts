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

import type { KiriWasmRuntime, KiriWasmSource } from "./wasm_runtime.js";
import type { KiriWebGPURuntime } from "./webgpu_runtime.js";

export type KiriWebBackend = "webgpu" | "wasm";

export interface LoadKiriUnifiedWebOptions {
  wasmUrl?: string | URL;
  wasmBytes?: ArrayBuffer | Uint8Array | null;
  wgslUrl?: string | URL;
  wgslSource?: string | null;
  preferWebGPU?: boolean;
  powerPreference?: "high-performance" | "low-power";
}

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
  e8Linear(opts: Record<string, unknown>): Promise<Float32Array | Uint16Array | Int8Array | Uint8Array>;
  fwhtE8Linear(opts: Record<string, unknown>): Promise<Float32Array | Uint16Array | Int8Array | Uint8Array>;
  w4Linear(opts: Record<string, unknown>): Promise<Float32Array | Uint16Array | Int8Array | Uint8Array>;
  w8Linear(opts: Record<string, unknown>): Promise<Float32Array | Uint16Array | Int8Array | Uint8Array>;
  fwhtBlock(opts: Record<string, unknown>): Promise<Float32Array | Uint16Array | Int8Array | Uint8Array>;
  destroy(): void;
}

export declare function loadKiriWebRuntime(
  options?: LoadKiriUnifiedWebOptions,
): Promise<KiriWebRuntime>;

export interface KiriSafetensorsEntry {
  readonly name: string;
  readonly dtype: string;
  readonly kiriDtype: number;
  readonly shape: number[];
  readonly buffer: ArrayBuffer;
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly bytes: Uint8Array;
  readonly dataView: DataView;
  asFloat32(): Float32Array;
}

export interface ParsedSafetensors {
  metadata: Record<string, string>;
  tensors: Map<string, KiriSafetensorsEntry>;
  totalBytes: number;
}

export declare function parseSafetensors(
  safetensorsBuffer: ArrayBuffer | ArrayBufferView,
): ParsedSafetensors;

export declare function planStaticArena(
  graph: Record<string, unknown>,
  alignBytes?: number,
): Record<string, unknown>;

export declare function f16BitsToF32(h: number): number;
export declare function f32ToF16Bits(val: number): number;

export interface KiriWebArenaStats {
  backend: KiriWebBackend;
  arena_bytes: number;
  naive_bytes: number;
  weight_bytes: number;
  num_ops: number;
  num_tensors: number;
  num_slots: number;
  run_alloc_count: number;
  savings_ratio: number;
}

export interface KiriWebSessionOptions {
  backend?: "auto" | "webgpu" | "wasm";
  wasmRuntime?: KiriWasmRuntime;
  webgpuRuntime?: KiriWebGPURuntime;
  wasmSource?: KiriWasmSource;
  wasmUrl?: string | URL;
  wgslSource?: string;
  wgslUrl?: string | URL;
}

export declare class KiriWebSession {
  readonly backend: KiriWebBackend;

  static load(
    graphJson: string | Record<string, unknown>,
    safetensorsBuffer: ArrayBuffer | ArrayBufferView,
    options?: KiriWebSessionOptions,
  ): Promise<KiriWebSession>;

  arenaStats(): KiriWebArenaStats;
  getShape(name: string): number[];
  setInput(
    name: string,
    data: Float32Array | Uint16Array | BigInt64Array | Int32Array | ArrayLike<number | bigint>,
    actualShape?: number[] | null,
  ): void;
  run(): void | Promise<void>;
  resetState(): void;
  getOutput(name: string): Float32Array;
  getOutputI64(name: string): BigInt64Array;
  getOutputRaw(name: string): Float32Array | Uint16Array | BigInt64Array;
  destroy(): void;
}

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
  KiriStepChunkOptions,
  KiriStepChunkResult,
} from "./bundle_session.js";
