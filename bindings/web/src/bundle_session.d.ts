/**
 * TypeScript definitions for `KiriBundleSession` (Multi-Function Graph IR v2).
 */

import type { KiriWebArenaStats, KiriWebSession, KiriWebSessionOptions } from "./index.js";

export type KiriTypedArray =
  | Float32Array
  | Uint16Array
  | BigInt64Array
  | Int32Array
  | Int8Array
  | Uint8Array;

export type KiriShapedArray<T extends KiriTypedArray = Float32Array> = T & {
  shape: number[];
  dtype: string;
};

export type KiriBundleTensorInput =
  | KiriTypedArray
  | KiriShapedArray<KiriTypedArray>
  | { data: KiriTypedArray | ArrayLike<number | bigint>; shape?: number[] | null }
  | number[];

export type KiriBundleInputs = Record<string, KiriBundleTensorInput>;

export type KiriBundleOutputs = Record<string, KiriShapedArray<KiriTypedArray>>;

export interface KiriBundleLoadOptions extends KiriWebSessionOptions {
  /** Override per-function `preferred_backend` when `backend` is explicitly set. */
  overridePreferredBackend?: boolean;
  /** Throw instead of falling back to WASM when WebGPU is preferred but unavailable. */
  strictBackend?: boolean;
}

export interface KiriBundleArenaStats {
  total_arena_bytes: number;
  total_naive_bytes: number;
  weight_bytes: number;
  total_num_ops: number;
  total_run_alloc_count: number;
  functions: Record<string, KiriWebArenaStats>;
}

export interface KiriTdtState {
  pred_proj: KiriShapedArray<KiriTypedArray>;
  states: Record<string, KiriShapedArray<KiriTypedArray>>;
  last_token: number;
  time_offset: number;
  skip_frames: number;
  symbols_on_frame: number;
  tokens: number[];
  timestamps: number[];
}

export interface KiriTdtDecodeResult {
  tokens: number[];
  timestamps: number[];
  state: KiriTdtState;
}

export interface KiriTokenStreamInfo {
  step: number;
  elapsedMs: number;
  tokPerSec: number;
  isPrefill: boolean;
}

export interface KiriAutoregressiveOptions {
  prefill_function?: string | null;
  step_function?: string;
  token_input?: string;
  tokenInput?: string;
  pos_input?: string | null;
  posInput?: string | null;
  logits_output?: string;
  logitsOutput?: string;
  bos_id?: number | null;
  bosId?: number | null;
  eos_id?: number | null;
  eosId?: number | null;
  stop_ids?: number[];
  stopIds?: number[];
  max_tokens?: number;
  maxTokens?: number;
  temperature?: number;
  top_p?: number;
  topP?: number;
  top_k?: number;
  topK?: number;
  repetition_penalty?: number;
  repetitionPenalty?: number;
  reset?: boolean;
  onToken?: (tokenId: number, info: KiriTokenStreamInfo) => void | Promise<void>;
  on_token?: (tokenId: number, info: KiriTokenStreamInfo) => void | Promise<void>;
  signal?: AbortSignal;
  [key: string]: unknown;
}

export interface KiriStepChunkOptions {
  reset?: boolean;
  config?: Record<string, unknown>;
}

export interface KiriStepChunkResult {
  outputs: KiriBundleOutputs;
  tokens?: number[];
  timestamps?: number[];
  all_tokens?: number[];
}

export declare class KiriBundleSession {
  readonly functionNames: string[];
  readonly defaultFunction: string;
  readonly pipeline: Record<string, unknown>;
  readonly metadata: Record<string, unknown>;

  static load(
    graphUrlOrJson: string | URL | ArrayBuffer | ArrayBufferView | Record<string, unknown>,
    weightsUrlOrBuf: string | URL | ArrayBuffer | ArrayBufferView,
    options?: KiriBundleLoadOptions,
  ): Promise<KiriBundleSession>;

  getSession(fnName: string): KiriWebSession;
  arenaStats(): KiriBundleArenaStats;
  call(fnName: string, inputs: KiriBundleInputs): Promise<KiriBundleOutputs>;
  resetState(): void;
  destroy(): void;

  initTdtState(config?: Record<string, unknown> | null): Promise<KiriTdtState>;
  tdtDecodeFrames(
    encFrames: KiriBundleTensorInput,
    state?: KiriTdtState | null,
    config?: Record<string, unknown> | null,
  ): Promise<KiriTdtDecodeResult>;

  stepChunk(
    inputs: KiriBundleInputs,
    options?: KiriStepChunkOptions,
  ): Promise<KiriStepChunkResult>;

  runPipeline(
    inputs: KiriBundleInputs | KiriBundleInputs[],
    options?: KiriAutoregressiveOptions | Record<string, unknown>,
  ): Promise<Record<string, unknown>>;
}
