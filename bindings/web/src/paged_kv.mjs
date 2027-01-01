// Page tables live on the host. Each dispatch binds a contiguous span of
// keys and values. The attention kernel combines partial softmax statistics
// on the GPU, including the two ends of a wrapping ring.
import { useCachedTile } from "./webgpu_runtime.mjs";
import { ceilDiv, numelOf } from "./graph_common.mjs";

function rowWords(d, half, bits) {
  if (!bits) return half ? ceilDiv(d, 2) : d;
  const headers = bits === 4 ? ceilDiv(d, 16) : 1;
  return headers + ceilDiv(d * bits, 32);
}

export function configurePages(graph, options, limits) {
  const bits = options._cacheMode === 3 ? 8 : options._cacheMode === 7 ? 4 : 0;
  const limit = Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize);
  let size = Math.min(options.kvCache?.pageTokens ?? 64, limits.maxComputeWorkgroupsPerDimension);
  const slots = new Map();
  let rowLimit = limits.maxComputeWorkgroupsPerDimension;
  for (const op of graph.ops) {
    if (op.op !== "kv_cache_update") continue;
    const name = op.outputs[0];
    const { shape, dtype } = graph.tensorMeta.get(name);
    const d = shape.at(-1), heads = numelOf(shape.slice(0, -2));
    if (![3, 4].includes(shape.length) || !["F16", "F32"].includes(dtype) ||
        d > 256 || heads > limits.maxComputeWorkgroupsPerDimension)
      throw new Error("Paged KV requires BHTD/HTD float data with head width <= 256");
    const words = rowWords(d, dtype === "F16", bits);
    const bytes = heads * words * 4;
    rowLimit = Math.min(rowLimit, Math.floor(limit / bytes));
    size = Math.min(size, rowLimit);
    op.gpuPage = { bits, bytes, d };
    slots.set(name, op);
  }
  if (size < 1) throw new RangeError("A single KV token exceeds WebGPU buffer limits");
  for (const op of graph.ops) {
    if (op.op !== "sdpa") continue;
    const k = slots.get(op.inputs[1]), v = slots.get(op.inputs[2]);
    if (!k && !v) continue;
    const kv = n => graph.tensorMeta.get(n.outputs[0]).shape;
    if (!k || !v || k === v || (k.attrs.max_len ?? kv(k).at(-2)) !== (v.attrs.max_len ?? kv(v).at(-2)) ||
        Boolean(k.attrs.ring) !== Boolean(v.attrs.ring) || v.gpuPage.d > 128 ||
        String(op.attrs.layout).toLowerCase() === "bthd")
      throw new Error("Paged attention requires matching BHTD KV slots and value width <= 128");
    op.gpuPage = k.gpuPage;
  }
  return { size, bits, blockPages: Math.floor(rowLimit / size), compileCommit, attention, grow, reset };
}

function grow(session, slot) {
  // Coalesce pages needed by the same prompt into one binding. Never
  // reserve future decode tokens or copy pages as the context grows.
  const { size, blockPages } = session._pages;
  const count = ceilDiv(Math.max(slot.curLen, slot.reserveTo || 0), size);
  slot.reserveTo = 0;
  while (slot.pages.length < count) {
    const base = slot.pages.length * size;
    const n = Math.min(blockPages, count - slot.pages.length);
    const rows = Math.min(size * n, slot.maxLen - base);
    const buffer = session._webgpu.device.createBuffer({
      label: "kiri_kv_page", size: rows * slot.pageBytes, usage: GPUBufferUsage.STORAGE,
    });
    const block = { base, rows, buffer, index: slot.blocks.length };
    slot.blocks.push(block);
    for (let i = 0; i < n; i++) slot.pages.push(block);
    session._runAllocCount++;
  }
}

function reset(session) {
  for (const slot of session._gpuKvSlots) {
    if (!slot.pages) continue;
    for (const block of slot.blocks) block.buffer.destroy();
    slot.blocks.length = slot.reserveTo = 0;
    slot.pages.length = 0;
  }
  for (const step of session._gpuCompiledOps) if (step.dispatches) step.dispatches.length = 0;
}

// Each physical page normally appears once. A wrapped ring may bind the
// first page a second time with a different start and length.
function spans(session, slot, step, pos, length, bind, write) {
  const size = session._pages.size;
  const first = slot.pages[Math.floor(pos / size)];
  let n = 0;
  for (let i = 0; i < length; n++) {
    const id = Math.floor(pos / size), page = slot.pages[id];
    const offset = pos - page.base;
    const count = Math.min(length - i, page.rows - offset);
    const duplicate = page === first && n > 0;
    const idx = page.index * 2 + Number(duplicate);
    const key = step.store ? (duplicate ? "store2" : "store") : (duplicate ? "read2" : "read");
    let record = page[key];
    if (!record) {
      const uniform = step.uniforms[idx] ??= session._allocGraphUniform(true);
      record = page[key] = { uniform, bindGroup: bind(uniform.uBuf, id), gx: 1 };
    }
    step.dispatches[n] = record;
    write(record, page.rows, offset, count, i, n);
    pos = (pos + count) % slot.maxLen;
    i += count;
  }
  step.dispatches.length = n;
}

function compileCommit(session, op, slot, input, commit) {
  const { bits, bytes } = op.gpuPage;
  slot.pages = [];
  slot.blocks = [];
  slot.pageBytes = bytes;
  const bind = (u, id) => session._makeGraphBindGroup(u, session._gpuArenaBuf, null, null, null, slot.pages[id].buffer);
  const step = {
    kind: "graph", store: true, dispatches: [], uniforms: [commit],
    pipeline: session._graphPipeline("kv_page_commit", "_" + bits, { KV_BITS: bits }),
    gx: 1, gy: 1, gz: 1,
    update() {
      const shape = session._activeShapes.get(op.inputs[0]);
      const d = shape.at(-1);
      const words = rowWords(d, slot.dtype === "F16", bits);
      const len = Math.min(slot.maxLen, slot.tNew);
      step.gy = numelOf(shape.slice(0, -2));
      if (!slot.curLen) return;
      spans(session, slot, step, slot.writePos, len, bind, (rec, rows, at, count, i) => {
        rec.gx = count;
        session._writeGraphUniform(rec.uniform, [
          slot.tNew - len + i, rows, count, d, input.offset >>> 2, Number(slot.dtype === "F16"),
          at, slot.tNew, words, op.gpuTransposeInput ? shape[1] : 0,
        ]);
      });
    },
  };
  session._gpuCompiledOps.push(step);
  slot.commitPage = step.update;
}

function attention(session, op, step, merge, key, value, mask, info, dims, flags, maskOffset, scale) {
  const [B, Hq, Hkv, Tq, Tkv, Dh, Dv, q, dst] = dims;
  const { size, bits } = session._pages;
  const rows = B * Hq * Tq;
  const partials = Math.floor(session._gpuAttentionBuf.size / (4 * rows * (Dv + 2)));
  if (partials < 1) throw new RangeError("Paged attention needs a smaller prefillChunkSize");
  if (key.curLen !== value.curLen || key.start !== value.start)
    throw new Error("Paged KV positions do not match");
  const outHalf = session._plan.allocations.get(op.outputs[0]).dtype === "F16";
  if (!step.dispatches) {
    step.dispatches = [];
    step.uniforms = [];
    merge.bindGroup = session._makeGraphBindGroup(info.uBuf,
      outHalf ? session._gpuScratchOutBuf : session._gpuArenaBuf, null, null, null, session._gpuAttentionBuf);
    merge.skip = () => step.direct;
  }
  const first = Math.min(Tkv, key.maxLen - key.start);
  const at = x => key.pages[Math.floor(x / size)].index;
  const pages = !key.curLen ? 1 : 1 + at(key.start + first - 1) - at(key.start) +
    (Tkv > first ? 1 + at(Tkv - first - 1) : 0);
  const limits = session._webgpu.device.limits;
  const block = !(flags & 56) && useCachedTile(limits, Tq, Tkv, Dh, Dv);
  const budget = Math.min(128, partials, Math.max(1, ceilDiv(2048, rows)));
  // A large prompt often has one long prefix followed by short appends.
  // Split the prefix over the full budget and fold later pages into it.
  const groups = block && !key.start && pages > 1 && key.blocks[0].rows > Tkv / 2
    ? 1 : Math.min(pages, budget);
  const splits = Math.min(Math.floor(budget / groups), ceilDiv(Tkv, 32 * groups));
  let shards = groups * splits;
  // A whole set of stripe reductions can run independently for decode.
  // Use the tiled online pass when stripes would exceed the scratch cap.
  const stripe = Math.min(limits.maxComputeInvocationsPerWorkgroup, limits.maxComputeWorkgroupSizeX) >= 512 &&
    ((Tkv > 32 && Tkv <= 64) || Tkv > 256) ? 64 : 32;
  let decode = key.curLen && Tq === 1 && !outHalf && !(flags & 60) && (flags & 129) !== 129 &&
    !key.start && pages <= budget;
  if (decode) {
    shards = 0;
    for (let i = 0; i < pages; i++) {
      const page = key.blocks[i];
      shards += ceilDiv(Math.min(page.rows, Tkv - page.base), stripe);
    }
    if (shards > budget) { decode = false; shards = groups * splits; }
  }
  const variant = [bits, Dh, Dv, flags & 48].join("_");
  const constants = { KV_PAGED: 1, KV_BITS: bits, KV_K_STRIDE: Dh + ((flags >> 4) & Dh & 1),
    KV_V_STRIDE: Dv + ((flags >> 5) & Dv & 1), SDPA_TAIL: Number(Dh % 64 !== 0) };
  if (block) {
    step.pipeline = session._graphPipeline("sdpa_block", "_page_" + variant,
      { ATTN_COLS: Dh / 4, KV_PAGED: 1, KV_BITS: bits, KV_K_STRIDE: Dh, KV_V_STRIDE: Dv });
  } else if (decode) {
    step.pipeline = session._graphPipeline("sdpa_decode_op", "_page_" + variant + "_" + stripe,
      { ...constants, DECODE_THREADS: stripe * 8 });
  } else {
    step.pipeline = session._graphPipeline("sdpa_tiled_op", "_page_" + variant, constants);
  }
  step.direct = decode && shards === 1;
  const transpose = Number(!!op.gpuTransposeOutput);
  step.gx = merge.gx = Tq;
  step.gy = merge.gy = B * Hq;
  step.gz = splits;
  if (step.grid) step.grid[2] = splits;
  session._writeGraphUniform(info, [B, Hq, Hkv, Tq, Tkv, Dh, Dv, q, 0, 0, dst, flags, shards, 0, 0, transpose], scale);
  if (!key.curLen) return;
  const bind = (u, id) => session._makeGraphBindGroup(u, session._gpuArenaBuf, mask,
    key.pages[id].buffer, value.pages[id].buffer, session._gpuAttentionBuf);
  let base = 0;
  spans(session, key, step, key.start, Tkv, bind, (rec, capacity, at, count, i, n) => {
    rec.gx = block ? ceilDiv(Tq, 16) : Tq;
    rec.gz = decode ? ceilDiv(count, stripe) : n < groups ? splits : Math.min(splits, ceilDiv(count, 16));
    if (decode) {
      session._writeGraphUniform(rec.uniform, [
        B, Hq, Hkv, Tq, count, Dh, Dv, q, at, at, dst, flags, shards, capacity, capacity, transpose,
      ], scale, 0, 0, base);
      base += rec.gz;
      return;
    }
    // Bound temporary space independently of context length. Later pages
    // fold into an earlier stripe using its running maximum, sum and value.
    session._writeGraphUniform(rec.uniform, [
      B, Hq, Hkv, Tq, Tkv, Dh, Dv, q, at, i, dst, flags | (n >= groups ? 524288 : 0),
      maskOffset, capacity, count, transpose,
    ], scale, shards, (n % groups) * splits, splits);
  });
}
