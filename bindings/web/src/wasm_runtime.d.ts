/**
 * TypeScript definitions for KIRI Zero-Dependency WebAssembly Runtime.
 */

export declare const KIRI_DT: Readonly<{
  readonly NONE: -1;
  readonly F32: 0;
  readonly F16: 1;
  readonly BF16: 2;
  readonly I8: 3;
  readonly U8: 4;
  readonly I32: 5;
  readonly I64: 6;
}>;

export type KiriDtype = (typeof KIRI_DT)[keyof typeof KIRI_DT];

export declare const KIRI_U_MODE: Readonly<{
  readonly W4: 0;
  readonly W8: 1;
  readonly LINEAR: 2;
}>;

export type KiriUMode = (typeof KIRI_U_MODE)[keyof typeof KIRI_U_MODE];

export type KiriBuffer = ArrayBuffer | ArrayBufferView;
export type KiriOutput = Float32Array | Uint16Array | Int8Array | Uint8Array;
export type KiriWasmSource =
  | ArrayBuffer
  | ArrayBufferView
  | WebAssembly.Module
  | Response
  | string
  | URL;

export interface KiriWasmOptions {
  fwhtCacheCapacity?: number;
}

export interface FwhtCacheMeta {
  M: number;
  K: number;
  strideOut?: number;
  signs?: Uint8Array;
  nHead: number;
  seed: number;
  blockSize: number;
  inverse: boolean;
  xDtype: KiriDtype | number;
  cacheKey: string;
}

export interface FwhtCacheStats {
  hits: number;
  misses: number;
  evictions: number;
  size: number;
  capacity: number;
  scopeDepth: number;
}

export interface W4LinearParams {
  M: number;
  N: number;
  K: number;
  x: KiriBuffer;
  xDtype?: KiriDtype | number;
  qw: KiriBuffer;
  scales: KiriBuffer;
  sDtype?: KiriDtype | number;
  zeros?: KiriBuffer | null;
  zDtype?: KiriDtype | number;
  bias?: KiriBuffer | null;
  bDtype?: KiriDtype | number;
  groupSize?: number;
  symmetric?: boolean;
  rawOutput?: boolean;
}

export interface W8LinearParams {
  M: number;
  N: number;
  K: number;
  x: KiriBuffer;
  xDtype?: KiriDtype | number;
  qw: KiriBuffer;
  scales: KiriBuffer;
  sDtype?: KiriDtype | number;
  zeros?: KiriBuffer | null;
  zDtype?: KiriDtype | number;
  bias?: KiriBuffer | null;
  bDtype?: KiriDtype | number;
  groupSize?: number;
  symmetric?: boolean;
  rawOutput?: boolean;
}

export interface E8LinearParams {
  M: number;
  N: number;
  K: number;
  x: KiriBuffer;
  xDtype?: KiriDtype | number;
  codes: KiriBuffer;
  scales: KiriBuffer;
  sDtype?: KiriDtype | number;
  bias?: KiriBuffer | null;
  bDtype?: KiriDtype | number;
  k?: number;
  groupBlocks?: number;
  rawOutput?: boolean;
}

export interface FwhtBlockParams {
  x: KiriBuffer;
  signs: KiriBuffer;
  M: number;
  strideIn: number;
  strideOut?: number;
  nHead?: number;
  blockSize?: number;
  inverse?: boolean;
  xDtype?: KiriDtype | number;
  rawOutput?: boolean;
}

export interface FwhtCachedParams extends FwhtBlockParams {
  seed?: number;
  cacheKey?: string;
}

export interface FwhtE8LinearParams {
  x: KiriBuffer;
  signs: KiriBuffer;
  codes: KiriBuffer;
  scales: KiriBuffer;
  bias?: KiriBuffer | null;
  M: number;
  N: number;
  K: number;
  kLevel?: number;
  groupBlocks?: number;
  blockSize?: number;
  xDtype?: KiriDtype | number;
  sDtype?: KiriDtype | number;
  bDtype?: KiriDtype | number;
  rawOutput?: boolean;
}

export interface LrqUAddParams {
  h: KiriBuffer;
  uWeight: KiriBuffer;
  uScales?: KiriBuffer | null;
  uZeros?: KiriBuffer | null;
  bias?: KiriBuffer | null;
  y?: KiriBuffer | null;
  M: number;
  N: number;
  R: number;
  uMode?: KiriUMode | number;
  uGroupSize?: number;
  uSymmetric?: boolean;
  xDtype?: KiriDtype | number;
  uSDtype?: KiriDtype | number;
  uZDtype?: KiriDtype | number;
  bDtype?: KiriDtype | number;
  rawOutput?: boolean;
}

export interface E8LrqLinearParams {
  M: number;
  N: number;
  K: number;
  R: number;
  x: KiriBuffer;
  h: KiriBuffer;
  codes: KiriBuffer;
  scales: KiriBuffer;
  bias?: KiriBuffer | null;
  uWeight: KiriBuffer;
  uScales?: KiriBuffer | null;
  uZeros?: KiriBuffer | null;
  k?: number;
  groupBlocks?: number;
  uMode?: KiriUMode | number;
  uGroupSize?: number;
  uSymmetric?: boolean;
  xDtype?: KiriDtype | number;
  sDtype?: KiriDtype | number;
  bDtype?: KiriDtype | number;
  uSDtype?: KiriDtype | number;
  uZDtype?: KiriDtype | number;
  rawOutput?: boolean;
}

export declare class SharedFwhtCache {
  readonly capacity: number;
  constructor(capacity?: number);
  pushScope(): void;
  popScope(): void;
  clear(): void;
  resetStats(): void;
  stats(): FwhtCacheStats;
  get(meta: FwhtCacheMeta, xBytes: Uint8Array): Uint8Array | null;
  set(meta: FwhtCacheMeta, xBytes: Uint8Array, yBytes: Uint8Array): void;
  getOrCompute(
    meta: FwhtCacheMeta,
    xBytes: Uint8Array,
    computeFn: () => Uint8Array,
  ): Uint8Array;
}

export declare class KiriWasmRuntime {
  readonly fallbackReason?: string;
  readonly instance: WebAssembly.Instance;
  readonly module: WebAssembly.Module | null;
  readonly exports: Record<string, unknown>;
  readonly memory: WebAssembly.Memory;
  readonly fwhtCache: SharedFwhtCache;

  constructor(
    instance: WebAssembly.Instance,
    module?: WebAssembly.Module | null,
    options?: KiriWasmOptions,
  );

  heapBytes(): number;
  hasSimd128(): boolean;
  abiVersion(): number;
  numThreads(): number;
  setNumThreads(n: number): void;
  sessionResetState(sessPtr: number): number;
  sessionKvTruncate(sessPtr: number, newLen: number | bigint): number;
  sessionGetOutputI64(
    sessPtr: number,
    namePtr: number,
    outPtrAddr: number,
    shapePtr: number,
    ndimPtr: number,
  ): number;
  exportNames(): string[];
  imports(): WebAssembly.ModuleImportDescriptor[];
  cacheStats(): FwhtCacheStats;
  resetCache(): void;
  clearCache(): void;
  pushCacheScope(): void;
  popCacheScope(): void;

  w4Linear(params: W4LinearParams & { rawOutput: true }): Uint8Array;
  w4Linear(params: W4LinearParams): KiriOutput;

  w8Linear(params: W8LinearParams & { rawOutput: true }): Uint8Array;
  w8Linear(params: W8LinearParams): KiriOutput;

  e8Linear(params: E8LinearParams & { rawOutput: true }): Uint8Array;
  e8Linear(params: E8LinearParams): KiriOutput;

  fwhtBlock(params: FwhtBlockParams & { rawOutput: true }): Uint8Array;
  fwhtBlock(params: FwhtBlockParams): KiriOutput;

  fwhtCached(params: FwhtCachedParams & { rawOutput: true }): Uint8Array;
  fwhtCached(params: FwhtCachedParams): KiriOutput;

  fwhtE8Linear(params: FwhtE8LinearParams & { rawOutput: true }): Uint8Array;
  fwhtE8Linear(params: FwhtE8LinearParams): KiriOutput;

  lrqUAdd(params: LrqUAddParams & { rawOutput: true }): Uint8Array;
  lrqUAdd(params: LrqUAddParams): KiriOutput;

  e8LrqLinear(params: E8LrqLinearParams & { rawOutput: true }): Uint8Array;
  e8LrqLinear(params: E8LrqLinearParams): KiriOutput;
}

export declare function loadKiriWasm(
  source?: KiriWasmSource,
  options?: KiriWasmOptions,
): Promise<KiriWasmRuntime>;
