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

export interface KiriWebStats extends KiriWebArenaStats {
  repacked_bytes: number;
  ops_before: number;
  ops_after: number;
  zero_copy_reshapes: number;
  fused_residual_rms: number;
  fused_swiglu: number;
  fused_horiz_linears: number;
  gpu_ops_dispatched: number;
  cpu_fallback_ops: number;
  device_name: string;
}

export interface KiriKvCacheStats {
  capacity_bytes: number;
  live_bytes: number;
  table_bytes: number;
  page_tokens: number;
  capacity_pages: number;
  live_pages: number;
  /** Tokens consumed since reset, including evictions from the first ring. */
  position: number;
  dtype: "auto" | "int8" | "int4";
}

export interface KiriWebSessionOptions {
  /** Unified device selector: `"auto" | "webgpu" | "wasm" | "cpu"` (`"cpu"` maps to `"wasm"`). */
  device?: "auto" | "webgpu" | "wasm" | "cpu";
  backend?: "auto" | "webgpu" | "wasm" | "cpu";
  /** Reject unsupported graphs instead of falling back when WebGPU is requested. */
  strictBackend?: boolean;
  wasmRuntime?: KiriWasmRuntime;
  webgpuRuntime?: KiriWebGPURuntime;
  wasmSource?: KiriWasmSource;
  wasmUrl?: string | URL;
  wgslSource?: string;
  wgslUrl?: string | URL;
  /** On-demand KV pages for direct attention. INT8/INT4 imply paging. */
  kvCache?: { paged?: boolean; dtype?: "auto" | "int8" | "int4"; pageTokens?: number };
  /** Override exported KV capacity independently of the query working set. */
  maxContextLength?: number;
  /** Cap the dynamic token axis and prefill prompts in bounded chunks. */
  prefillChunkSize?: number;
  /** Scaling for generated rotary frequencies, using the model's training length. */
  ropeScaling?: {
    rope_type: "linear" | "yarn";
    factor: number;
    original_max_position_embeddings?: number;
    beta_fast?: number;
    beta_slow?: number;
    attention_factor?: number;
    truncate?: boolean;
  };
}

export interface KiriWebGenerateOptions {
  tokenInput?: string;
  posInput?: string | null;
  logitsOutput?: string;
  stopIds?: readonly number[];
  maxNewTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  seed?: number;
  reset?: boolean;
}

export interface KiriWebSpeculativeOptions {
  draftSession?: KiriWebSession | null;
  maxNewTokens?: number;
  draftTokens?: number;
  ngramMax?: number;
  stopIds?: readonly number[];
  tokenInput?: string;
  posInput?: string | null;
  logitsOutput?: string;
  shortlistIds?: Int32Array | readonly number[] | null;
  reset?: boolean;
}

export interface KiriSpeculativeStats {
  generated_tokens: number;
  verify_calls: number;
  draft_calls: number;
  ngram_hits: number;
  total_proposed: number;
  total_accepted: number;
  acceptance_rate: number;
  tokens_per_verify: number;
}

export interface KiriSpeculativeResult {
  tokens: number[];
  stats: KiriSpeculativeStats;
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
  readonly deviceName: string;
  readonly fallbackReason?: string;

  static load(
    graphJson: string | Record<string, unknown>,
    safetensorsBuffer: ArrayBuffer | ArrayBufferView,
    options?: KiriWebSessionOptions,
  ): Promise<KiriWebSession>;

  stats(): KiriWebStats;
  kvCacheStats(): KiriKvCacheStats;
  arenaStats(): KiriWebArenaStats;
  getShape(name: string): number[];
  setInput(
    name: string,
    data: ArrayLike<number | bigint>,
    actualShape?: number[] | null,
  ): void;
  run(options?: KiriWebRunOptions): void | Promise<void>;
  resetState(): void;
  kvTruncate(newLen: number): void;
  generate(promptIds: readonly number[], options?: KiriWebGenerateOptions): Promise<number[]>;
  generateSpeculative(promptIds: readonly number[], options?: KiriWebSpeculativeOptions): Promise<KiriSpeculativeResult>;
  getOutput(name: string): Float32Array;
  getOutputI64(name: string): BigInt64Array;
  getOutputRaw(name: string): KiriTypedArray;
  destroy(): void;
}
