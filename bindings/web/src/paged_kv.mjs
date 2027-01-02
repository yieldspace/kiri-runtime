// Growing single-slab Paged KV pool for WebGPU (FP32 / FP16 / INT8 / INT4).
// Each slot grows in-place by power-of-two slabs up to the WebGPU storage
// binding limit (keeping 1 GPUBuffer and 1 SDPA dispatch per layer at all
// practical context lengths) and pairs K+V into a single buffer when inline
// QK-Norm + RoPE + KV-commit + SDPA fusion (`DECODE_INLINE`) is eligible.
import { useCachedTile } from "./webgpu_runtime.mjs";
import { alignUp, ceilDiv, numelOf } from "./graph_common.mjs";

const WEBGPU_ALIGN = 256;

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
    op.gpuPage = { bits, bytes, d, heads, words };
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
  return { size, bits, limit, blockPages: Math.floor(rowLimit / size), compileCommit, attention, grow, reset };
}

function maxBlockRowsFor(session, slot, base) {
  const { size, limit, blockPages } = session._pages;
  const remaining = slot.maxLen - base;
  let cap;
  if (slot.pairedChild) {
    const halfLimit = Math.floor(limit / 2);
    const maxAlignedRows = Math.floor(Math.floor(halfLimit / WEBGPU_ALIGN) * WEBGPU_ALIGN / slot.pageBytes);
    cap = Math.min(remaining, Math.max(size, Math.floor(maxAlignedRows / size) * size));
  } else {
    cap = Math.min(remaining, blockPages * size);
  }
  return Math.max(1, cap);
}

function syncChild(slot) {
  const child = slot.pairedChild;
  if (!child) return;
  child.blocks = slot.blocks;
  child.pages = slot.pages;
}

function makeBlockBindings(buffer, rows, pageBytes, paired) {
  if (paired) {
    const halfBytes = alignUp(rows * pageBytes, WEBGPU_ALIGN);
    return {
      halfBytes,
      kBinding: { buffer, offset: 0, size: halfBytes },
      vBinding: { buffer, offset: halfBytes, size: halfBytes },
    };
  }
  return { halfBytes: 0, kBinding: buffer, vBinding: null };
}

function grow(session, slot, minRows = 0) {
  if (slot.parentSlot) {
    const target = Math.max(slot.curLen, slot.reserveTo || 0, minRows);
    slot.reserveTo = 0;
    grow(session, slot.parentSlot, target);
    syncChild(slot.parentSlot);
    return;
  }
  const { size } = session._pages;
  const paired = Boolean(slot.pairedChild);
  const targetRows = Math.min(slot.maxLen, Math.max(slot.curLen, slot.reserveTo || 0, minRows));
  slot.reserveTo = 0;
  const count = ceilDiv(targetRows, size);
  if (slot.pages.length >= count) return;

  const device = session._webgpu.device;
  // Grow the last slab in-place via power-of-two doubling up to the WebGPU
  // binding limit so practical contexts stay in 1 contiguous buffer (1 SDPA
  // dispatch per layer) without linear dispatch growth.
  if (slot.blocks.length > 0) {
    const blk = slot.blocks[slot.blocks.length - 1];
    const cap = maxBlockRowsFor(session, slot, blk.base);
    if (blk.rows < cap) {
      const needRows = Math.min(cap, Math.max(targetRows - blk.base, blk.rows + 1));
      const doubled = Math.max(needRows, blk.rows * 2);
      const aligned = Math.min(cap, ceilDiv(doubled, size) * size);
      const newRows = Math.min(cap, aligned);
      const oldRows = blk.rows;
      const oldBuf = blk.buffer;
      const oldHalf = blk.halfBytes;
      const newHalf = paired ? alignUp(newRows * slot.pageBytes, WEBGPU_ALIGN) : 0;
      const newSize = paired ? 2 * newHalf : newRows * slot.pageBytes;
      const newBuf = device.createBuffer({
        label: paired ? "kiri_kv_slab_pair" : "kiri_kv_slab",
        size: newSize,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      const enc = session._kvCopyEncoder();
      const heads = slot.pageHeads;
      const rowBytes = slot.pageWords * 4;
      const oldHeadStride = oldRows * rowBytes;
      const newHeadStride = newRows * rowBytes;
      for (let h = 0; h < heads; h++) {
        enc.copyBufferToBuffer(oldBuf, h * oldHeadStride, newBuf, h * newHeadStride, oldHeadStride);
        if (paired) {
          enc.copyBufferToBuffer(oldBuf, oldHalf + h * oldHeadStride, newBuf, newHalf + h * newHeadStride, oldHeadStride);
        }
      }
      session._kvRetiredBufs.push(oldBuf);

      const { halfBytes, kBinding, vBinding } = makeBlockBindings(newBuf, newRows, slot.pageBytes, paired);
      blk.buffer = newBuf;
      blk.rows = newRows;
      blk.halfBytes = halfBytes;
      blk.kBinding = kBinding;
      blk.vBinding = vBinding;
      blk.store = blk.store2 = blk.vStore = blk.vStore2 = blk.read = blk.read2 = blk.inlineRec = null;

      const totalPages = ceilDiv(blk.base + newRows, size);
      while (slot.pages.length < totalPages) slot.pages.push(blk);
      syncChild(slot);
      session._gpuPrepared = null;
      session._runAllocCount++;
    }
  }

  while (slot.pages.length < count) {
    const base = slot.pages.length * size;
    const cap = maxBlockRowsFor(session, slot, base);
    const needPages = count - slot.pages.length;
    const rows = Math.min(cap, Math.max(size, needPages * size));
    const newHalf = paired ? alignUp(rows * slot.pageBytes, WEBGPU_ALIGN) : 0;
    const bufSize = paired ? 2 * newHalf : rows * slot.pageBytes;
    const buffer = device.createBuffer({
      label: paired ? "kiri_kv_slab_pair" : "kiri_kv_slab",
      size: bufSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    const { halfBytes, kBinding, vBinding } = makeBlockBindings(buffer, rows, slot.pageBytes, paired);
    const block = { base, rows, buffer, halfBytes, kBinding, vBinding, index: slot.blocks.length };
    slot.blocks.push(block);
    const added = ceilDiv(rows, size);
    for (let i = 0; i < added; i++) slot.pages.push(block);
    syncChild(slot);
    session._gpuPrepared = null;
    session._runAllocCount++;
  }
}

function reset(session) {
  for (const slot of session._gpuKvSlots) {
    if (!slot.pages) continue;
    if (!slot.parentSlot) {
      for (const block of slot.blocks) block.buffer.destroy();
      slot.blocks.length = 0;
      slot.pages.length = 0;
    } else {
      slot.blocks = [];
      slot.pages = [];
    }
    slot.reserveTo = 0;
    slot.inline = false;
  }
  for (const step of session._gpuCompiledOps) if (step.dispatches) step.dispatches.length = 0;
}

// Each physical slab normally appears once. A wrapped ring may bind the
// first slab a second time with a different start and length.
function spans(session, slot, step, pos, length, bind, write) {
  const size = session._pages.size;
  const first = slot.pages[Math.floor(pos / size)];
  const isChildStore = Boolean(step.store && slot.parentSlot);
  let n = 0;
  for (let i = 0; i < length; n++) {
    const id = Math.floor(pos / size), page = slot.pages[id];
    const offset = pos - page.base;
    const count = Math.min(length - i, page.rows - offset);
    const duplicate = page === first && n > 0;
    const idx = page.index * 2 + Number(duplicate);
    const key = step.store
      ? (isChildStore ? (duplicate ? "vStore2" : "vStore") : (duplicate ? "store2" : "store"))
      : (duplicate ? "read2" : "read");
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
  const { bits, bytes, heads, words } = op.gpuPage;
  const parent = op.gpuValueFor != null ? session._gpuKvSlotByOp.get(op.gpuValueFor) : null;
  if (parent && parent.pages) {
    slot.parentSlot = parent;
    parent.pairedChild = slot;
    slot.pages = parent.pages;
    slot.blocks = parent.blocks;
  } else {
    slot.pages = [];
    slot.blocks = [];
  }
  slot.pageBytes = bytes;
  slot.pageHeads = heads;
  slot.pageWords = words;
  const bind = (u, id) => {
    const blk = slot.pages[id];
    return session._makeGraphBindGroup(u, session._gpuArenaBuf, null, null, null,
      slot.parentSlot ? blk.vBinding : blk.kBinding);
  };
  const step = {
    kind: "graph", store: true, dispatches: [], uniforms: [commit],
    skip: () => Boolean(slot.inline || slot.parentSlot?.inline),
    pipeline: session._graphPipeline("kv_page_commit", "_" + bits, { KV_BITS: bits }),
    gx: 1, gy: 1, gz: 1,
    update() {
      const shape = session._activeShapes.get(op.inputs[0]);
      const d = shape.at(-1);
      const wCount = rowWords(d, slot.dtype === "F16", bits);
      const len = Math.min(slot.maxLen, slot.tNew);
      step.gy = numelOf(shape.slice(0, -2));
      if (!slot.curLen) return;
      spans(session, slot, step, slot.writePos, len, bind, (rec, rows, at, count, i) => {
        rec.gx = count;
        session._writeGraphUniform(rec.uniform, [
          slot.tNew - len + i, rows, count, d, input.offset >>> 2, Number(slot.dtype === "F16"),
          at, slot.tNew, wCount, op.gpuTransposeInput ? shape[1] : 0,
        ]);
      });
    },
  };
  session._gpuCompiledOps.push(step);
  slot.commitPage = step.update;
}

function attention(session, op, step, merge, key, value, mask, info, dims, flags, maskOffset, scale, inline, in0) {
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
    merge._pageBg = session._makeGraphBindGroup(info.uBuf,
      outHalf ? session._gpuScratchOutBuf : session._gpuArenaBuf, null, null, null, session._gpuAttentionBuf);
    merge.bindGroup = merge._pageBg;
    merge.skip = () => step.direct;
  }
  const first = Math.min(Tkv, key.maxLen - key.start);
  const at = x => key.pages[Math.floor(x / size)].index;
  const pages = !key.curLen ? 1 : 1 + at(key.start + first - 1) - at(key.start) +
    (Tkv > first ? 1 + at(Tkv - first - 1) : 0);
  const limits = session._webgpu.device.limits;
  const block = !(flags & 56) && useCachedTile(limits, Tq, Tkv, Dh, Dv);
  const budget = Math.min(128, partials, Math.max(1, ceilDiv(2048, rows)));
  const groups = block && !key.start && pages > 1 && key.blocks[0].rows > Tkv / 2
    ? 1 : Math.min(pages, budget);
  const splits = Math.min(Math.floor(budget / groups), ceilDiv(Tkv, 32 * groups));
  let shards = groups * splits;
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

  // Fused single-kernel decode: Q/K RMSNorm + RoPE + Quantized KV Commit + SDPA.
  // Uses the private query arena slot for partial rows (independent of _gpuAttentionBuf).
  const singleSlab = key.blocks.length === 1 && !key.start && key.pairedChild === value;
  const inlineEligible = Boolean(inline && singleSlab && key.curLen && Tq === 1 && !outHalf &&
    !(flags & 60) && (flags & 129) !== 129 && key.tNew === 1 && value.tNew === 1 &&
    key.writePos + 1 === Tkv && Dh === Dv && Dh <= 128 && !(Dh % 64));
  const inlineShards = inlineEligible ? ceilDiv(Tkv, stripe) : 0;
  const inlineCap = !inlineEligible || rows > 32 ? 0
    : Math.min(128, Math.floor(in0.size / (4 * (Dv + 2) * rows)));
  const useInline = inlineEligible && inlineShards <= inlineCap;
  if (inline) key.inline = useInline;

  if (useInline) {
    const blk = key.blocks[0];
    if (!blk.inlineRec) {
      blk.inlineRec = {
        uniform: info,
        bindGroup: session._makeGraphBindGroup(info.uBuf, session._gpuArenaBuf,
          inline.wq, inline.wk, inline.rope.freqBuf, blk.buffer),
        gx: 1,
        gz: inlineShards,
      };
    }
    blk.inlineRec.gx = 1;
    blk.inlineRec.gz = inlineShards;
    step.dispatches.length = 1;
    step.dispatches[0] = blk.inlineRec;
    step.pipeline = session._graphPipeline("sdpa_decode_op",
      "_inline_kv_" + bits + "_" + Dh + "_" + stripe, {
        DECODE_CACHED: 1, DECODE_INLINE: 1, KV_PAGED: 0, KV_BITS: bits,
        KV_K_STRIDE: Dh, KV_V_STRIDE: Dv, DECODE_THREADS: stripe * 8, SDPA_TAIL: 0,
      });
    step.direct = inlineShards === 1;
    merge.bindGroup = inline.merge;
    step.gx = merge.gx = 1;
    step.gy = merge.gy = B * Hq;
    step.gz = inlineShards;
    if (step.grid) step.grid[2] = inlineShards;
    const { q: qOff, k: kOff, v: vOff, rope, eps, rot } = inline;
    session._writeGraphUniform(info, [
      B, Hq, Hkv, 0, Tkv, Dh, Dv, qOff, kOff, vOff, dst, rope.flags | (rope.posDt << 5), inlineShards,
      blk.rows, rope.posOffset, rope.posWOff,
    ], scale, rope.theta, (in0.offset >>> 2) + 1, rot ?? Dh);
    info.dv.setFloat32(12, eps, true);
    return { inline: true, stripe, cap: Math.min(blk.rows, stripe * inlineCap) };
  }

  merge.bindGroup = merge._pageBg;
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
  if (!key.curLen) return null;
  const bind = (u, id) => {
    const kb = key.pages[id];
    const vb = value.pages[id];
    return session._makeGraphBindGroup(u, session._gpuArenaBuf, mask,
      kb.kBinding, value.parentSlot ? vb.vBinding : vb.kBinding, session._gpuAttentionBuf);
  };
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
    session._writeGraphUniform(rec.uniform, [
      B, Hq, Hkv, Tq, Tkv, Dh, Dv, q, at, i, dst, flags | (n >= groups ? 524288 : 0),
      maskOffset, capacity, count, transpose,
    ], scale, shards, (n % groups) * splits, splits);
  });
  return null;
}
