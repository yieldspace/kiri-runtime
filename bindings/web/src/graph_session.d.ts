import type { KiriWasmRuntime, KiriWasmSource } from "./wasm_runtime.js";
import type { KiriWebGPURuntime } from "./webgpu_runtime.js";

export { KIRI_DT, KIRI_U_MODE } from "./wasm_runtime.js";

export type KiriWebBackend = "webgpu" | "wasm";

export type KiriTypedArray =
  | Float32Array
  | Uint16Array
  | BigInt64Array
  | Int32Array
  | Int8Array
  | Uint8Array;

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
export declare function bf16BitsToF32(h: number): number;
export declare function f32ToBF16Bits(val: number): number;

export interface KiriTensorMeta {
  id?: number;
  name: string;
  dtype: string;
  shape?: number[];
  symShape: (string | number)[] | null;
}

export declare function extractGraphIoMeta(rawGraph: Record<string, unknown>): {
  byId: Map<number, KiriTensorMeta>;
  byName: Map<string, KiriTensorMeta>;
  inputs: (KiriTensorMeta & { shape: number[] })[];
  outputs: (KiriTensorMeta & { shape: number[] })[];
};

export interface KiriWebArenaStats {
  backend: KiriWebBackend;
  arena_bytes: number;
  naive_bytes: number;
  weight_bytes: number;
  num_ops: number;
  num_tensors: number;
  num_slots: number;
  /** Temporary kernel buffers outside the arena. Older WASM builds omit this field. */
  scratch_bytes?: number;
  /** WASM allocator calls or WebGPU buffers allocated during the last run. Excludes JS objects. */
  run_alloc_count: number;
  readback_bytes: number;
  savings_ratio: number;
}

export interface KiriWebSessionOptions {
  backend?: "auto" | "webgpu" | "wasm";
  /** Reject unsupported graphs instead of falling back when WebGPU is requested. */
  strictBackend?: boolean;
  wasmRuntime?: KiriWasmRuntime;
  webgpuRuntime?: KiriWebGPURuntime;
  wasmSource?: KiriWasmSource;
  wasmUrl?: string | URL;
  wgslSource?: string;
  wgslUrl?: string | URL;
}

export interface KiriWebRunOptions {
  /** Read back only these named outputs. Defaults to all outputs. */
  outputs?: readonly string[] | null;
  /** Read back just the final row of each selected tensor. */
  lastStepOutputs?: readonly string[] | null;
}

export declare class KiriWebSession {
  private constructor();
  readonly backend: KiriWebBackend;
  readonly fallbackReason?: string;

  static load(
    graphJson: string | Record<string, unknown>,
    safetensorsBuffer: ArrayBuffer | ArrayBufferView,
    options?: KiriWebSessionOptions,
  ): Promise<KiriWebSession>;

  arenaStats(): KiriWebArenaStats;
  getShape(name: string): number[];
  setInput(
    name: string,
    data: ArrayLike<number | bigint>,
    actualShape?: number[] | null,
  ): void;
  run(options?: KiriWebRunOptions): void | Promise<void>;
  resetState(): void;
  getOutput(name: string): Float32Array;
  getOutputI64(name: string): BigInt64Array;
  getOutputRaw(name: string): KiriTypedArray;
  destroy(): void;
}
