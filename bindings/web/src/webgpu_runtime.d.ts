import type { KiriWasmRuntime, KiriWasmSource } from "./wasm_runtime.js";

export type KiriDType = -1 | 0 | 1 | 2 | 3;
export type KiriUMode = 0 | 1 | 2;
export type KiriBufferSource = ArrayBuffer | ArrayBufferView;

export declare const KIRI_DT: Readonly<{
  NONE: -1;
  F32: 0;
  F16: 1;
  BF16: 2;
  I8: 3;
}>;

export declare const KIRI_U_MODE: Readonly<{
  W4: 0;
  W8: 1;
  LINEAR: 2;
}>;

export declare function kernelGrid(gx: number, gy: number, limit: number): [number, number, number];
export declare function checkedGPU<T>(device: GPUDevice, submit: () => T): Promise<Awaited<T>>;

export interface KiriGpuCacheStats {
  hits: number;
  misses: number;
  size: number;
  capacity: number;
  scopeDepth: number;
}

export interface KiriAdapterInfo {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
  maxStorageBufferBindingSize?: number;
  maxBufferSize?: number;
  maxComputeWorkgroupStorageSize?: number;
  maxComputeWorkgroupsPerDimension?: number;
}

export interface KiriGpuKernelResult {
  outBuf: GPUBuffer;
  uniformBuf: GPUBuffer;
}

export declare class SharedGpuFwhtCache {
  readonly capacity: number;
  constructor(capacity?: number);
  pushScope(): void;
  popScope(): void;
  lookup(key: string, xView: Uint8Array, signsView: Uint8Array): GPUBuffer | null;
  store(key: string, xView: Uint8Array, signsView: Uint8Array, gpuBuf: GPUBuffer, byteLength: number): void;
  clear(): void;
  stats(): KiriGpuCacheStats;
  resetStats(): void;
}

export interface KiriW4LinearGpuOptions {
  M: number;
  N: number;
  K: number;
  xBuf: GPUBuffer;
  qwBuf: GPUBuffer;
  scalesBuf: GPUBuffer;
  zerosBuf?: GPUBuffer | null;
  biasBuf?: GPUBuffer | null;
  outBuf?: GPUBuffer | null;
  uniformBuf?: GPUBuffer | null;
  encoder?: GPUCommandEncoder | null;
  groupSize?: number;
  symmetric?: boolean;
  xDtype?: KiriDType;
  sDtype?: KiriDType;
  zDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriW8LinearGpuOptions extends KiriW4LinearGpuOptions {}

export interface KiriE8LinearGpuOptions {
  M: number;
  N: number;
  K: number;
  xBuf: GPUBuffer;
  codesBuf: GPUBuffer;
  scalesBuf: GPUBuffer;
  biasBuf?: GPUBuffer | null;
  outBuf?: GPUBuffer | null;
  uniformBuf?: GPUBuffer | null;
  encoder?: GPUCommandEncoder | null;
  kLevel?: 2 | 3 | 4 | 5 | 6;
  groupBlocks?: number;
  useLut?: boolean;
  xDtype?: KiriDType;
  sDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriFwhtBlockGpuOptions {
  M: number;
  nHead: number;
  blockSize: 16 | 32 | 64 | 128 | 256 | 512 | 1024;
  xBuf: GPUBuffer;
  signsBuf: GPUBuffer;
  strideIn?: number;
  strideOut?: number;
  inverse?: boolean;
  xDtype?: KiriDType;
  outBuf?: GPUBuffer | null;
  uniformBuf?: GPUBuffer | null;
  encoder?: GPUCommandEncoder | null;
}

export interface KiriFwhtE8LinearGpuOptions extends KiriE8LinearGpuOptions {
  signsBuf: GPUBuffer;
  blockSize?: 16 | 32 | 64 | 128 | 256 | 512 | 1024;
}

export interface KiriLrqUAddGpuOptions {
  M: number;
  N: number;
  R: number;
  hBuf: GPUBuffer;
  uWeightBuf: GPUBuffer;
  uScalesBuf?: GPUBuffer | null;
  uZerosBuf?: GPUBuffer | null;
  biasBuf?: GPUBuffer | null;
  yBuf: GPUBuffer;
  uniformBuf?: GPUBuffer | null;
  encoder?: GPUCommandEncoder | null;
  uMode?: KiriUMode;
  uGroupSize?: number;
  uSymmetric?: boolean;
  hDtype?: KiriDType;
  uWDtype?: KiriDType;
  uSDtype?: KiriDType;
  uZDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriW4LinearOptions {
  M: number;
  N: number;
  K: number;
  x: KiriBufferSource;
  qweightPacked: KiriBufferSource;
  scales: KiriBufferSource;
  zeros?: KiriBufferSource | null;
  bias?: KiriBufferSource | null;
  groupSize?: number;
  symmetric?: boolean;
  xDtype?: KiriDType;
  sDtype?: KiriDType;
  zDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriW8LinearOptions {
  M: number;
  N: number;
  K: number;
  x: KiriBufferSource;
  qweight: KiriBufferSource;
  scales: KiriBufferSource;
  zeros?: KiriBufferSource | null;
  bias?: KiriBufferSource | null;
  groupSize?: number;
  symmetric?: boolean;
  xDtype?: KiriDType;
  sDtype?: KiriDType;
  zDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriE8LinearOptions {
  M: number;
  N: number;
  K: number;
  x: KiriBufferSource;
  codes: KiriBufferSource;
  scales: KiriBufferSource;
  bias?: KiriBufferSource | null;
  kLevel?: 2 | 3 | 4 | 5 | 6;
  groupBlocks?: number;
  useLut?: boolean;
  xDtype?: KiriDType;
  sDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriFwhtBlockOptions {
  M: number;
  nHead: number;
  blockSize: 16 | 32 | 64 | 128 | 256 | 512 | 1024;
  x: KiriBufferSource;
  signs: KiriBufferSource;
  strideIn?: number;
  strideOut?: number;
  inverse?: boolean;
  xDtype?: KiriDType;
}

export interface KiriFwhtE8LinearOptions extends KiriE8LinearOptions {
  signs: KiriBufferSource;
  blockSize?: 16 | 32 | 64 | 128 | 256 | 512 | 1024;
}

export interface KiriLrqUAddOptions {
  M: number;
  N: number;
  R: number;
  h: KiriBufferSource;
  uWeight: KiriBufferSource;
  uScales?: KiriBufferSource | null;
  uZeros?: KiriBufferSource | null;
  bias?: KiriBufferSource | null;
  y: KiriBufferSource;
  uMode?: KiriUMode;
  uGroupSize?: number;
  uSymmetric?: boolean;
  hDtype?: KiriDType;
  uWDtype?: KiriDType;
  uSDtype?: KiriDType;
  uZDtype?: KiriDType;
  bDtype?: KiriDType;
}

export interface KiriE8LrqLinearOptions extends KiriE8LinearOptions {
  R: number;
  h: KiriBufferSource;
  uWeight: KiriBufferSource;
  uScales?: KiriBufferSource | null;
  uZeros?: KiriBufferSource | null;
  uMode?: KiriUMode;
  uGroupSize?: number;
  uSymmetric?: boolean;
  hDtype?: KiriDType;
  uWDtype?: KiriDType;
  uSDtype?: KiriDType;
  uZDtype?: KiriDType;
}

export interface LoadKiriWebGPUOptions {
  wgslSource?: string;
  wgslUrl?: string | URL;
  powerPreference?: "high-performance" | "low-power";
  adapter?: GPUAdapter;
  device?: GPUDevice;
  fwhtCacheCapacity?: number;
}

export interface LoadKiriWebRuntimeOptions extends Pick<LoadKiriWebGPUOptions, "wgslSource" | "wgslUrl" | "fwhtCacheCapacity"> {
  prefer?: "webgpu" | "wasm";
  wasmSource?: KiriWasmSource;
}

export declare class KiriWebGPURuntime {
  readonly backend: "webgpu";
  readonly device: GPUDevice;
  readonly adapter: GPUAdapter | null;
  readonly fwhtCache: SharedGpuFwhtCache;
  constructor(
    device: GPUDevice,
    adapter: GPUAdapter | null,
    wgslSource: string,
    options?: { fwhtCacheCapacity?: number; ownsDevice?: boolean },
  );
  getPipelineNames(): string[];
  adapterInfo(): KiriAdapterInfo;
  uploadBuffer(src: KiriBufferSource, usage?: number): GPUBuffer;
  createStorageBuffer(byteSize: number, usage?: number): GPUBuffer;
  createUniformBuffer(words8: Uint32Array | number[]): GPUBuffer;
  readFloat32(gpuBuf: GPUBuffer, count: number): Promise<Float32Array>;
  ensureE8Lut(kLevel: 2 | 3 | 4): GPUBuffer;
  w4LinearGpu(options: KiriW4LinearGpuOptions): KiriGpuKernelResult;
  w8LinearGpu(options: KiriW8LinearGpuOptions): KiriGpuKernelResult;
  e8LinearGpu(options: KiriE8LinearGpuOptions): KiriGpuKernelResult;
  fwhtBlockGpu(options: KiriFwhtBlockGpuOptions): KiriGpuKernelResult;
  fwhtE8LinearGpu(options: KiriFwhtE8LinearGpuOptions): KiriGpuKernelResult;
  lrqUAddGpu(options: KiriLrqUAddGpuOptions): KiriGpuKernelResult;
  w4Linear(options: KiriW4LinearOptions): Promise<Float32Array>;
  w8Linear(options: KiriW8LinearOptions): Promise<Float32Array>;
  e8Linear(options: KiriE8LinearOptions): Promise<Float32Array>;
  fwhtBlock(options: KiriFwhtBlockOptions): Promise<Float32Array>;
  fwhtCached(options: KiriFwhtBlockOptions): Promise<Float32Array>;
  fwhtE8Linear(options: KiriFwhtE8LinearOptions): Promise<Float32Array>;
  lrqUAdd(options: KiriLrqUAddOptions): Promise<Float32Array>;
  e8LrqLinear(options: KiriE8LrqLinearOptions): Promise<Float32Array>;
  destroy(): void;
}

export declare function loadKiriWebGPU(
  options?: LoadKiriWebGPUOptions | string | URL,
): Promise<KiriWebGPURuntime>;

export declare function loadKiriWebRuntime(
  options: LoadKiriWebRuntimeOptions & { prefer: "wasm" },
): Promise<KiriWasmRuntime>;
export declare function loadKiriWebRuntime(
  options?: LoadKiriWebRuntimeOptions,
): Promise<KiriWebGPURuntime | KiriWasmRuntime>;
