# @yieldspace/kiri-runtime

Browser-native ES module inference runtime for **KIRI-family quantized models**, powered by **Core WGSL WebGPU** with automatic fallback to a freestanding zero-import **WASM32+SIMD128** engine.

## Features

- **Pure Browser ES Modules**: Zero Node.js or Deno dependencies — uses standard Web APIs (`fetch`, `WebAssembly`, `navigator.gpu`).
- **Automatic Backend Selection**: Runs on WebGPU when available (using Core WGSL with no optional GPU extensions required), falling back transparently to the freestanding C++20 `WASM32+SIMD128` binary (`dist/kiri_runtime.wasm`).
- **Single-Graph & Multi-Function Bundles**: Supports single-function graphs via `KiriWebSession` and multi-function v2 bundles via `KiriBundleSession`.
- **Static arena**. Sessions reserve activation memory at load time. Functions on the same backend share immutable weights.
- **TypeScript Definitions Included**: Full `.d.ts` declarations for root, `./graph`, `./bundle`, `./wasm`, and `./webgpu` entry points.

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

const bundle = await KiriBundleSession.load(
  "model/kiri_graph.json",
  "model/model.safetensors",
  { backend: "auto" },
);
const outputs = await bundle.runPipeline({ x: { data: inputFloat32, shape: [1, 4] } });
bundle.destroy();
```

## Long contexts

Set these options at load time on `KiriWebSession` or `KiriBundleSession`. This example assumes a causal decoder trained for 2,048 positions with a dynamic token axis and generated RoPE frequencies.

```js
import { KiriBundleSession } from "@yieldspace/kiri-runtime/bundle";

const bundle = await KiriBundleSession.load("kiri_graph.json", "model.safetensors", {
  backend: "auto",
  maxContextLength: 8192,
  prefillChunkSize: 128,
  kvCache: { paged: true, dtype: "int8" },
  ropeScaling: {
    rope_type: "yarn", factor: 4, original_max_position_embeddings: 2048,
  },
});
try {
  const generated = await bundle.generate(promptIds, { maxNewTokens: 64 });
  const step = bundle.pipeline.step_function ?? bundle.defaultFunction;
  console.log(generated, bundle.getSession(step).kvCacheStats());
  bundle.resetState();
} finally {
  bundle.destroy();
}
```

- `maxContextLength` sets KV capacity. `prefillChunkSize` caps the dynamic query length used to plan activations. Compatible generators batch causal prefixes, keep absolute positions and use single-token steps across ring eviction. Static input axes and explicitly supplied masks or position tables retain their exported bounds.
- Use `kvCache: { paged: true }` for original precision. `dtype: "int8"` or `"int4"` enables paging and quantization. INT8 uses one FP32 scale per token and KV head. Each 16-value INT4 group stores its signed largest component and a scale in BF16, using 6 bits per value including metadata for full groups. Quantization is lossy and can change generated tokens. Pages grow on demand and are released on reset. WASM reuses its linear memory at the high-water mark.
- Paging requires private paired KV updates feeding attention directly. WebGPU supports HTD and BHTD with F32 or F16, key widths up to 256 and value widths up to 128. Pages default to 64 tokens. WebGPU can use a smaller page to fit the device or accept a custom `pageTokens`. WASM uses 64. `kvCacheStats()` reports capacity, live storage including page padding and scales, separate table bytes and the first slot's absolute position. WebGPU page metadata stays in JavaScript.
- `ropeScaling` accepts `"linear"` or `"yarn"`. Set the original training length explicitly for YaRN, especially when the exported cache is smaller. Omit scaling when the model already handles the target length. Extending the cache alone cannot guarantee quality beyond the training range.
- The runtime selects tiled online attention and Split-K from the live shapes and device limits. WebGPU splits large matrices by row and binds activation storage in pages. Individual rows, unsplittable temporary buffers and the number of simultaneous bindings must fit. Reduce the chunk size for large intermediates. Use `backend: "webgpu", strictBackend: true` to surface device limits during debugging.

## Transfers and state

Passing URLs to `KiriBundleSession.load` lets the runtime stream weights into a single host buffer or directly into WASM memory. In mixed bundles, the runtime can omit weights used exclusively by previously loaded GPU functions from the WASM copy.

The bundled WASM runtime starts with 2 MiB of linear memory and grows on demand up to 2 GiB. To change the limit, run `python3 scripts/build_wasm.py --max-memory-mb N` from `bindings/web`, replacing `N` with the desired limit in MiB.

Use `await session.run({ outputs: ["logits"], lastStepOutputs: ["logits"] })` to read only the final row. The same options work as the third argument to `bundle.call`. The default reads all outputs. `arenaStats().readback_bytes` counts GPU-to-CPU transfer bytes including alignment. `run_alloc_count` counts WASM allocator calls or WebGPU buffer allocations and excludes JavaScript objects.

For autoregressive pipelines, `lastLogitsOnly: true` returns the final logits vector. Compatible `state_pairs` stay on the same GPU by default. Use `gpuState: false` for host transfer. `reset: false` continues from the consumed token position. Call `resetState()` to discard a sequence or recover after a failed state update.

Streaming callers can select outputs with `await bundle.stepChunk(inputs, { outputs: ["features"] })`. Use the output name from your graph. The session advances all configured state pairs and runs the decoder even with `outputs: []`. Unrequested compatible state stays on the GPU, with one transfer buffer reserved on first use. Omit `outputs` to return every state tensor or set `gpuState: false` for host transfer.

Await each run before changing inputs or starting another run on the same session. Set `strictBackend: true` with an explicit backend to reject unsupported graphs. A supplied runtime remains owned by the caller.

## Building the browser package

From `bindings/web` in a source checkout with Node.js 22, run

```sh
npm ci --ignore-scripts
npm run build:package
npm pack ./dist/package
```

The build minifies JavaScript and WGSL in `dist/package` and copies the bundled WASM, type declarations, and license. For self-hosting, copy both `src/` and `dist/` from the staged package so the browser can load the WebGPU graph module on demand. Local examples continue to use the readable files in `src`.

## License

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
