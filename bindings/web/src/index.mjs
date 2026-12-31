/**
 * @yieldspace/kiri-runtime — Public Browser Web Entry Point (WASM32+SIMD128 + Core WGSL WebGPU)
 */

export {
  KIRI_DT,
  KIRI_U_MODE,
  KiriWasmRuntime,
  SharedFwhtCache,
  loadKiriWasm,
  loadKiriWasm as loadKiriWasmRuntime,
} from "./wasm_runtime.mjs";

export {
  KiriWebGPURuntime,
  SharedGpuFwhtCache,
  loadKiriWebGPU,
  loadKiriWebGPU as loadKiriWebGpuRuntime,
} from "./webgpu_runtime.mjs";

export { KiriWebRuntime, loadKiriWebRuntime } from "./web_runtime.mjs";

export {
  KiriWebSession,
  parseSafetensors,
  planStaticArena,
  f16BitsToF32,
  f32ToF16Bits,
} from "./graph_session.mjs";

export { KiriBundleSession } from "./bundle_session.mjs";
