# @yieldspace/kiri-runtime

Browser-native ES module inference runtime for **KIRI-family quantized models**, powered by **Core WGSL WebGPU** with automatic fallback to a freestanding zero-import **WASM32+SIMD128** engine.

## Features

- **Pure Browser ES Modules**: Zero Node.js or Deno dependencies — uses standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).
- **Automatic Backend Selection**: Runs on WebGPU when available (using Core WGSL with no optional GPU extensions required), falling back transparently to the freestanding C++20 `WASM32+SIMD128` binary (`dist/kiri_runtime.wasm`).
- **Single-Graph & Multi-Function Bundles**: Supports single-function graphs via `KiriWebSession` and multi-function v2 bundles via `KiriBundleSession`.
- **Static-Arena Execution**: Pre-plans activation memory once on load with zero per-step heap allocations during `run()`.
- **TypeScript Definitions Included**: Full `.d.ts` declarations for root, `./bundle`, `./wasm`, and `./webgpu` entry points.

## Quick Start

### Single-Graph Session (`KiriWebSession`)

```js
import { KiriWebSession } from "@yieldspace/kiri-runtime";

const graphJson = await (await fetch("model/kiri_graph.json")).json();
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();

const session = await KiriWebSession.load(graphJson, weightsBuf, { backend: "auto" });
session.setInput("x", new Float32Array([0.5, -0.25, 1.0, -0.75]), [1, 4]);
await session.run();
const output = session.getOutput("y");
console.log(output);
session.destroy();
```

### Multi-Function Bundle Session (`KiriBundleSession`)

```js
import { KiriBundleSession } from "@yieldspace/kiri-runtime/bundle";

const bundleJson = await (await fetch("model/kiri_graph.json")).json();
const weightsBuf = await (await fetch("model/model.safetensors")).arrayBuffer();

const bundle = await KiriBundleSession.load(bundleJson, weightsBuf, { backend: "auto" });
const outputs = await bundle.runPipeline({ x: { data: inputFloat32, shape: [1, 4] } });
bundle.destroy();
```

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
