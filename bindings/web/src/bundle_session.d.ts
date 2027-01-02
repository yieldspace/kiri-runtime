/**
 * TypeScript definitions for `KiriBundleSession` (Multi-Function Graph IR v2).
 */

import type {
  KiriTypedArray, KiriWebArenaStats, KiriWebBackend, KiriWebGenerateOptions,
  KiriWebSpeculativeOptions, KiriSpeculativeStats, KiriSpeculativeResult,
  KiriWebRunOptions, KiriWebSession, KiriWebSessionOptions, KiriWebStats,
} from "./graph_session.js";

export type {
  KiriTypedArray, KiriWebGenerateOptions, KiriWebSpeculativeOptions,
  KiriSpeculativeStats, KiriSpeculativeResult, KiriWebRunOptions,
} from "./graph_session.js";

export type KiriShapedArray<T extends KiriTypedArray = Float32Array> = T & {
  shape: number[];
  dtype: string;
};

type TensorValues = readonly (number | bigint | TensorValues)[];
type TensorData = (ArrayBufferView & ArrayLike<number | bigint>) | TensorValues;

export type KiriBundleTensorInput =
  | TensorData
  | { data: TensorData; shape?: readonly number[] | null; dtype?: string };

export type KiriBundleInputs = Record<string, KiriBundleTensorInput>;

export type KiriBundleOutputs = Record<string, KiriShapedArray<KiriTypedArray>>;

export interface KiriBundleLoadOptions extends KiriWebSessionOptions {
  /** Override per-function `preferred_backend` when `backend` is explicitly set. */
  overridePreferredBackend?: boolean;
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
  state_pairs?: readonly (readonly [string, string])[];
  token_input?: string;
  tokenInput?: string;
  pos_input?: string | null;
  posInput?: string | null;
  logits_output?: string;
  logitsOutput?: string;
  lastLogitsOnly?: boolean;
  /** Keep compatible state_pairs on the GPU across decode steps. Defaults to true. */
  gpuState?: boolean;
  bos_id?: number | null;
  bosId?: number | null;
  eos_id?: number | null;
  eosId?: number | null;
  stop_ids?: Iterable<number>;
  stopIds?: Iterable<number>;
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

export interface KiriAutoregressiveResult {
  tokens: number[];
  logits: KiriShapedArray<KiriTypedArray> | null;
  aborted?: true;
}

export interface KiriStepChunkOptions {
  /** Return only these named chunk outputs. State and decoder inputs still advance. */
  outputs?: readonly string[] | null;
  /** Keep unrequested, dtype-compatible streaming state on the GPU. Defaults to true. */
  gpuState?: boolean;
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
  constructor(
    bundleDoc: Record<string, unknown>,
    sessions: Map<string, KiriWebSession>,
    ioSpecs: Map<string, object>,
  );
  readonly functionNames: string[];
  readonly defaultFunction: string;
  readonly backend: KiriWebBackend;
  readonly deviceName: string;
  readonly pipeline: Record<string, unknown>;
  readonly metadata: Record<string, unknown>;

  static load(
    graphUrlOrJson: string | URL | ArrayBuffer | ArrayBufferView | Record<string, unknown>,
    weightsUrlOrBuf: string | URL | ArrayBuffer | ArrayBufferView,
    options?: KiriBundleLoadOptions,
  ): Promise<KiriBundleSession>;

  getSession(fnName: string): KiriWebSession;
  stats(): Record<string, unknown> & { functions: Record<string, KiriWebStats> };
  arenaStats(): KiriBundleArenaStats;
  call(fnName: string, inputs: KiriBundleInputs, options?: KiriWebRunOptions): Promise<KiriBundleOutputs>;
  resetState(): void;
  kvTruncate(newLen: number, fnName?: string | null): void;
  destroy(): void;
  generate(promptIds: readonly number[], options?: KiriWebGenerateOptions & { repetitionPenalty?: number }): Promise<number[]>;
  generateSpeculative(
    promptIds: readonly number[],
    options?: Omit<KiriWebSpeculativeOptions, "draftSession"> & {
      verifyFn?: string;
      draftFn?: string | null;
      useDraft?: boolean;
    },
  ): Promise<KiriSpeculativeResult>;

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
    inputs: KiriBundleInputs,
    options: KiriAutoregressiveOptions & { type: "autoregressive" },
  ): Promise<KiriAutoregressiveResult>;
  runPipeline(
    inputs: KiriBundleInputs,
    options: { type: "single"; function?: string },
  ): Promise<KiriBundleOutputs>;
  runPipeline(
    inputs: KiriBundleInputs | KiriBundleInputs[] | { chunks: KiriBundleInputs[] },
    options?: KiriAutoregressiveOptions,
  ): Promise<Record<string, unknown>>;
}
