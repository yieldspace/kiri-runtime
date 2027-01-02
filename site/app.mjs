import { ByteLevelBPETokenizer, formatQwen3ChatML } from "./tokenizer.mjs";
import { clearModelCache, fetchModel } from "./model-cache.mjs";
import {
  LAYA_DEFAULT_URL,
  LAYA_PRESETS,
  parseQuestionForm,
  parseStateInput,
  runLayaDecision,
} from "./laya.mjs";

const DEFAULT_MODEL_URL = "https://huggingface.co/yieldspace/qwen3-0.6b-kiri/resolve/main";
const QWEN_MAX_CONTEXT_LENGTH = 4096;
const QWEN_PREFILL_CHUNK_SIZE = 64;

// The browser shares ES modules by URL. Load only the requested session
// and let it import the WebGPU backend when needed.
async function loadRuntimeModule(entry) {
  try {
    const mod = entry === "bundle"
      ? await import("./runtime/bundle_session.mjs")
      : await import("./runtime/graph_session.mjs");
    return { mod, wasmUrl: new URL("./runtime/kiri_runtime.wasm", import.meta.url).href };
  } catch {
    // The local development server serves the source checkout directly.
    const mod = entry === "bundle"
      ? await import("../bindings/web/src/bundle_session.mjs")
      : await import("../bindings/web/src/graph_session.mjs");
    return { mod, wasmUrl: new URL("../bindings/web/dist/kiri_runtime.wasm", import.meta.url).href };
  }
}

// DOM References
const $ = (id) => document.getElementById(id);
const badgeGpu = $("badge-gpu");
const badgeOffline = $("badge-offline");
const hudBackend = $("hud-backend");
const hudBackendSub = $("hud-backend-sub");
const hudTps = $("hud-tps");
const hudTtft = $("hud-ttft");
const hudArena = $("hud-arena");
const hudOps = $("hud-ops");
const hudAllocs = $("hud-allocs");
const hudWeights = $("hud-weights");
const hudVocab = $("hud-vocab");

const urlInput = $("model-url-input");
const backendSelect = $("backend-select");
const kvCacheSelect = $("kv-cache-select");
const btnLoad = $("btn-load-model");
const localFolderInput = $("local-folder-input");
const btnClearCache = $("btn-clear-cache");
const progressWrap = $("progress-wrap");
const progressLabel = $("progress-label");
const progressDetail = $("progress-detail");
const progressFill = $("progress-fill");

const toggleThinking = $("toggle-thinking");
const tempSelect = $("temp-select");
const maxTokensSlider = $("max-tokens-slider");
const maxTokensVal = $("max-tokens-val");
const btnResetChat = $("btn-reset-chat");
const btnStopGen = $("btn-stop-gen");

const chatThread = $("chat-thread");
const chatEmpty = $("chat-empty");
const chatForm = $("chat-form");
const chatInput = $("chat-input");
const btnSend = $("btn-send");

const btnSelfTest = $("btn-selftest");
const selfTestLog = $("selftest-log");

// Demo Switcher & Laya DOM References
const demoTabs = document.querySelectorAll(".seg-btn");
const demoQwenPanel = $("demo-qwen");
const demoLayaPanel = $("demo-laya");

const layaBadgeOffline = $("laya-badge-offline");
const layaHudBackend = $("laya-hud-backend");
const layaHudBackendSub = $("laya-hud-backend-sub");
const layaHudLatency = $("laya-hud-latency");
const layaHudLatencySub = $("laya-hud-latency-sub");
const layaHudSeq = $("laya-hud-seq");
const layaHudSeqSub = $("laya-hud-seq-sub");
const layaHudArena = $("laya-hud-arena");
const layaHudOps = $("laya-hud-ops");
const layaHudAllocs = $("laya-hud-allocs");
const layaHudWeights = $("laya-hud-weights");
const layaHudVocab = $("laya-hud-vocab");

const layaUrlInput = $("laya-url-input");
const layaBackendSelect = $("laya-backend-select");
const layaBtnLoad = $("laya-btn-load");
const layaLocalFolderInput = $("laya-local-folder-input");
const layaBtnClearCache = $("laya-btn-clear-cache");
const layaProgressWrap = $("laya-progress-wrap");
const layaProgressLabel = $("laya-progress-label");
const layaProgressDetail = $("laya-progress-detail");
const layaProgressFill = $("laya-progress-fill");
const layaPresetsBar = $("laya-presets");
const layaForm = $("laya-form");
const layaQtype = $("laya-qtype");
const layaIns = $("laya-ins");
const layaCriteriaHint = $("laya-criteria-hint");
const layaCriteria = $("laya-criteria");
const layaStateInput = $("laya-state");
const layaBtnRun = $("laya-btn-run");
const layaRunStatus = $("laya-run-status");
const layaOutput = $("laya-output");

// App State
const state = {
  bundle: null,
  tokenizer: null,
  source: null, // URL + cache version or local Files, never a second weights buffer
  requestedBackend: null,
  requestedKvCache: "int8",
  maxContextLength: QWEN_MAX_CONTEXT_LENGTH,
  busy: null,
  abortController: null,
  messages: [], // { role: "user" | "assistant", content: string }
};

const layaState = {
  bundle: null,
  tokenizer: null,
  source: null,
  requestedBackend: null,
  busy: null,
  activePresetId: null,
};

let hasWebGpuAdapter = false;

function setBusy(operation) {
  state.busy = operation;
  for (const el of [btnLoad, urlInput, backendSelect, kvCacheSelect, localFolderInput, btnClearCache, btnResetChat]) {
    if (el) el.disabled = Boolean(operation);
  }
  btnSend.disabled = Boolean(operation) || !state.bundle;
  btnStopGen.disabled = operation !== "generating";
}

function fmtMB(bytes) {
  return `${(Number(bytes) / (1024 * 1024)).toFixed(1)} MB`;
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderLightweightMarkdown(text) {
  const escaped = escapeHtml(text);
  // Fenced code blocks
  const parts = escaped.split(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g);
  let html = "";
  for (let i = 0; i < parts.length; i += 3) {
    let seg = parts[i] || "";
    seg = seg.replace(/`([^`\n]+)`/g, "<code>$1</code>");
    seg = seg.replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>");
    html += seg;
    if (i + 2 < parts.length) {
      html += `<pre><code>${parts[i + 2]}</code></pre>`;
    }
  }
  return html;
}

let progressTimer;
function setProgress(label, pct, detail = "") {
  clearTimeout(progressTimer);
  progressWrap.classList.add("visible");
  progressLabel.textContent = label;
  progressDetail.textContent = detail || `${Math.round(pct)}%`;
  progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function hideProgress() {
  progressWrap.classList.remove("visible");
}

function setOfflineBadgeFor(el, cached) {
  if (!el) return;
  if (cached) {
    el.className = "t-value ok";
    el.textContent = "Cached";
  } else {
    el.className = "t-value muted";
    el.textContent = "Not cached";
  }
}

function setOfflineBadge(cached) {
  setOfflineBadgeFor(badgeOffline, cached);
}

function destroyOtherBundle(activeDemo) {
  if (activeDemo === "laya" && state.bundle) {
    try { state.bundle.destroy(); } catch (err) { console.warn(err); }
    state.bundle = null;
    state.tokenizer = null;
    btnSend.disabled = true;
    hudBackend.textContent = "—";
    hudBackendSub.textContent = "Freed for Laya";
  } else if (activeDemo === "qwen" && layaState.bundle) {
    try { layaState.bundle.destroy(); } catch (err) { console.warn(err); }
    layaState.bundle = null;
    layaState.tokenizer = null;
    layaBtnRun.disabled = true;
    layaRunStatus.textContent = "Load the model to run decisions locally.";
    layaHudBackend.textContent = "—";
    layaHudBackendSub.textContent = "Freed for Qwen3";
  }
}

function switchDemo(key) {
  const target = key === "laya" ? "laya" : "qwen";
  demoTabs.forEach((tab) => {
    const active = tab.dataset.demo === target;
    tab.classList.toggle("active", active);
    tab.setAttribute("aria-selected", String(active));
  });
  demoQwenPanel.hidden = target !== "qwen";
  demoLayaPanel.hidden = target !== "laya";
}

async function detectEnvironment() {
  const hasWebGPU = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  if (hasWebGPU) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        hasWebGpuAdapter = true;
        badgeGpu.className = "status-pill ok";
        badgeGpu.innerHTML = `<span class="status-dot"></span>WebGPU Ready`;
        return;
      }
    } catch (_) {
      // fall through
    }
  }
  hasWebGpuAdapter = false;
  badgeGpu.className = "status-pill warn";
  badgeGpu.innerHTML = `<span class="status-dot"></span>WASM SIMD128`;
}

async function readModel(source) {
  if (source.files) {
    const [graph, tokenizer, weights] = source.files;
    setProgress("Reading local bundle files…", 35, fmtMB(weights.size));
    return {
      graph: JSON.parse(await graph.text()),
      tokenizer: JSON.parse(await tokenizer.text()),
      weights: await weights.arrayBuffer(),
    };
  }
  setProgress("Checking model files…", 0);
  return fetchModel(source.base, (received, size, elapsed) => {
    const speed = (received / (1024 * 1024)) / Math.max(elapsed / 1000, 0.05);
    setProgress("Loading model.safetensors…", received * 100 / size,
      `${fmtMB(received)} / ${fmtMB(size)} (${speed.toFixed(1)} MB/s)`);
  }, source.cacheVersion, version => {
    if (state.source?.cacheVersion === version) {
      state.source.cacheVersion = null;
      setOfflineBadge(false);
    }
  });
}

async function loadModel(source) {
  if (state.busy) return;
  setBusy("loading");
  const requested = backendSelect.value || "auto";
  const kvDtype = kvCacheSelect?.value || "int8";
  let pending;
  try {
    const data = await readModel(source);
    const tokenizer = ByteLevelBPETokenizer.fromJSON(data.tokenizer);
    const { mod, wasmUrl } = await loadRuntimeModule("bundle");
    setProgress(`Initializing ${requested.toUpperCase()} (${kvDtype.toUpperCase()} 4K KV)…`, 96, "Compiling pipelines");
    destroyOtherBundle("qwen");
    const t0 = performance.now();
    const effectiveCtx = Math.max(QWEN_MAX_CONTEXT_LENGTH, Number(data.graph?.metadata?.max_seq_len || 0));
    pending = await mod.KiriBundleSession.load(data.graph, data.weights, {
      backend: requested,
      overridePreferredBackend: requested !== "auto",
      strictBackend: requested === "webgpu",
      maxContextLength: effectiveCtx,
      prefillChunkSize: QWEN_PREFILL_CHUNK_SIZE,
      kvCache: { paged: true, dtype: kvDtype, pageTokens: 64 },
      wasmUrl,
    });
    const initMs = performance.now() - t0;
    const step = pending.defaultFunction || pending.functionNames[0];
    const stepSess = pending.getSession(step);
    const backend = stepSess?.backend || requested;
    const stats = pending.arenaStats();
    const kvStats = typeof stepSess?.kvCacheStats === "function" ? stepSess.kvCacheStats() : null;

    // Keep the current session usable through a failed load or backend switch.
    const cacheVersion = await data.cache?.().catch(() => null);
    const previous = state.bundle;
    state.bundle = pending;
    pending = null;
    state.tokenizer = tokenizer;
    state.source = { ...source, cacheVersion };
    state.requestedBackend = requested;
    state.requestedKvCache = kvDtype;
    state.maxContextLength = effectiveCtx;
    try {
      previous?.destroy();
    } catch (err) {
      console.warn(err);
    }

    const kvLabel = kvStats?.dtype ? kvStats.dtype.toUpperCase() : kvDtype.toUpperCase();
    setOfflineBadge(Boolean(cacheVersion));
    hudBackend.textContent = backend === "webgpu" ? "WebGPU" : "WASM SIMD128";
    hudBackendSub.textContent = `${kvLabel} KV · ${effectiveCtx} ctx · ${initMs.toFixed(0)} ms`;
    hudArena.textContent = fmtMB(stats.total_arena_bytes);
    hudOps.textContent = `${stats.total_num_ops} ops compiled`;
    hudAllocs.textContent = String(stats.total_run_alloc_count ?? 0);
    hudWeights.textContent = fmtMB(data.weights.byteLength);
    hudVocab.textContent = `${tokenizer.vocabSize.toLocaleString()} vocab`;
    setProgress(`Model ready on ${hudBackend.textContent} (${kvLabel} KV, ${effectiveCtx} ctx, ${initMs.toFixed(0)} ms)`, 100, "Ready");
    progressTimer = setTimeout(hideProgress, 1800);
  } catch (err) {
    console.error(err);
    if (state.requestedBackend) backendSelect.value = state.requestedBackend;
    if (kvCacheSelect && state.requestedKvCache) kvCacheSelect.value = state.requestedKvCache;
    setProgress(`Load failed: ${err?.message || err}`, 0, "Error");
  } finally {
    setBusy(null);
    pending?.destroy();
  }
}

async function loadFromUrl(baseUrlRaw) {
  if (state.busy) return;
  const base = String(baseUrlRaw || "").trim().replace(/\/+$/, "");
  if (!base) {
    setProgress("Enter a valid bundle base URL or select a local folder.", 0, "Error");
    return;
  }
  await loadModel({ base });
}

async function loadFromLocalFiles(fileList) {
  if (state.busy) return;
  const all = Array.from(fileList || []);
  const files = ["kiri_graph.json", "tokenizer.json", "model.safetensors"].map(name => {
    const matches = all.filter(f => f.name === name);
    return matches.length === 1 ? matches[0] : null;
  });
  localFolderInput.value = "";
  if (files.some(f => !f) || new Set(files.map(f => f.webkitRelativePath?.slice(0, -f.name.length))).size !== 1) {
    setProgress("Choose one folder containing kiri_graph.json, model.safetensors, and tokenizer.json.", 0, "Missing files");
    return;
  }
  await loadModel({ files });
}

function appendMessageElement(role, text = "") {
  if (chatEmpty) chatEmpty.style.display = "none";

  const wrapper = document.createElement("div");
  wrapper.className = `msg ${role}`;

  const roleEl = document.createElement("div");
  roleEl.className = "msg-role";
  roleEl.textContent = role === "user" ? "You" : "Qwen3-0.6B · Local";
  wrapper.appendChild(roleEl);

  const bubble = document.createElement("div");
  bubble.className = "msg-bubble";

  if (role === "user") {
    bubble.textContent = text;
  } else {
    const thinkDetails = document.createElement("details");
    thinkDetails.className = "think-block";
    thinkDetails.open = true;
    thinkDetails.style.display = "none";
    const thinkSummary = document.createElement("summary");
    thinkSummary.textContent = "Thinking…";
    const thinkBody = document.createElement("div");
    thinkBody.className = "think-body";
    thinkDetails.appendChild(thinkSummary);
    thinkDetails.appendChild(thinkBody);

    const answerBody = document.createElement("div");
    answerBody.className = "answer-body";
    answerBody.innerHTML = `<span class="streaming-cursor"></span>`;

    bubble.appendChild(thinkDetails);
    bubble.appendChild(answerBody);
    wrapper._parts = { roleEl, thinkDetails, thinkSummary, thinkBody, answerBody };
  }

  wrapper.appendChild(bubble);
  chatThread.appendChild(wrapper);
  chatThread.scrollTop = chatThread.scrollHeight;
  return wrapper;
}

function splitThinkingText(rawText, thinkingEnabled) {
  if (!thinkingEnabled && !rawText.includes("<think>")) {
    return { think: "", answer: rawText.replace(/<\/think>/g, "").trimStart(), thinkDone: true };
  }
  const startTag = "<think>";
  const endTag = "</think>";
  const sIdx = rawText.indexOf(startTag);
  const eIdx = rawText.indexOf(endTag);

  if (sIdx !== -1 && eIdx !== -1 && eIdx > sIdx) {
    return {
      think: rawText.slice(sIdx + startTag.length, eIdx).trim(),
      answer: rawText.slice(eIdx + endTag.length).trimStart(),
      thinkDone: true,
    };
  }
  if (sIdx !== -1 && eIdx === -1) {
    return {
      think: rawText.slice(sIdx + startTag.length).trimStart(),
      answer: "",
      thinkDone: false,
    };
  }
  if (eIdx !== -1) {
    return {
      think: rawText.slice(0, eIdx).trim(),
      answer: rawText.slice(eIdx + endTag.length).trimStart(),
      thinkDone: true,
    };
  }
  return { think: "", answer: rawText, thinkDone: true };
}

function fitPrompt(user, enableThinking) {
  const limit = Number(state.maxContextLength || state.bundle.metadata?.max_seq_len || QWEN_MAX_CONTEXT_LENGTH);
  const requested = Number(maxTokensSlider.value || 512);
  if (!Number.isSafeInteger(limit) || limit <= 0 || !Number.isSafeInteger(requested) || requested <= 0) {
    throw new Error("Invalid context size or generation length");
  }
  let recent = [...state.messages.slice(-4), user];
  while (true) {
    const promptIds = state.tokenizer.encode(formatQwen3ChatML(recent, { enableThinking }));
    const room = limit - promptIds.length;
    if (room >= requested || recent.length === 1) {
      if (room <= 0) {
        throw new Error(`Prompt needs ${promptIds.length} tokens including chat markers. Shorten it to leave room for a reply in the ${limit}-token context.`);
      }
      return { promptIds, maxTokens: Math.min(requested, room) };
    }
    recent = recent.slice(2); // Drop the oldest question and its reply together.
  }
}

async function sendMessage(promptText) {
  const clean = String(promptText || "").trim();
  if (!clean || state.busy) return;
  if (!state.bundle || !state.tokenizer) {
    setProgress("Load the model first before chatting.", 0, "Not loaded");
    return;
  }

  const user = { role: "user", content: clean };
  const enableThinking = Boolean(toggleThinking.checked);
  const temperature = Number(tempSelect.value || 0);
  let promptIds, maxTokens;
  try {
    ({ promptIds, maxTokens } = fitPrompt(user, enableThinking));
  } catch (err) {
    setProgress(err.message, 0, "Prompt error");
    return;
  }
  const streamDec = state.tokenizer.createStreamDecoder({ skipSpecialTokens: false });
  const stopIds = ["<|im_end|>", "<|endoftext|>"]
    .map(token => state.tokenizer.tokenToId(token)).filter(id => id !== null);
  hideProgress();
  if (chatInput.value === promptText) chatInput.value = "";
  setBusy("generating");
  state.abortController = new AbortController();

  appendMessageElement("user", clean);
  const asstEl = appendMessageElement("assistant", "");
  const { roleEl, thinkDetails, thinkSummary, thinkBody, answerBody } = asstEl._parts;
  const preview = document.createTextNode("");
  answerBody.prepend(preview);
  let lastRender = -Infinity;
  let rawGenerated = "";
  let firstTokenMs = null;
  let lastTps = 0;
  let genCount = 0;
  const t0 = performance.now();

  try {
    const res = await state.bundle.runPipeline(
      {
        input_ids: {
          data: BigInt64Array.from(promptIds, (v) => BigInt(v)),
          shape: [1, promptIds.length],
        },
      },
      {
        maxTokens,
        lastLogitsOnly: true,
        temperature,
        topP: temperature > 0 ? 0.95 : 1.0,
        topK: temperature > 0 ? 40 : 0,
        repetitionPenalty: temperature > 0 ? 1.05 : 1.0,
        stopIds,
        signal: state.abortController.signal,
        onToken: (tokId, info) => {
          if (stopIds.includes(Number(tokId))) return;
          genCount += 1;
          const now = performance.now();
          if (firstTokenMs === null) {
            firstTokenMs = now - t0;
            hudTtft.textContent = `TTFT: ${firstTokenMs.toFixed(0)} ms`;
          } else if (Number.isFinite(info?.tokPerSec) && info.tokPerSec > 0) {
            lastTps = info.tokPerSec;
          }
          rawGenerated += streamDec.push(tokId);

          // Stream plain text at most 10 times/s and render Markdown once at the end.
          if (now - lastRender < 100) return;
          lastRender = now;
          if (lastTps > 0) hudTps.textContent = `${lastTps.toFixed(1)} tok/s`;
          const { think, answer, thinkDone } = splitThinkingText(rawGenerated, enableThinking);
          if (think) {
            thinkDetails.style.display = "block";
            thinkBody.textContent = think;
            thinkSummary.textContent = thinkDone ? "Thought process" : "Thinking…";
          }
          preview.data = answer;
          chatThread.scrollTop = chatThread.scrollHeight;
        },
      }
    );

    rawGenerated += streamDec.flush();
    const { think, answer, thinkDone } = splitThinkingText(rawGenerated, enableThinking);
    if (think) {
      thinkDetails.style.display = "block";
      thinkBody.textContent = think;
      thinkSummary.textContent = thinkDone ? "Thought process" : "Thought process (max tokens reached)";
      thinkDetails.open = !thinkDone || !answer;
    }
    const finalAnswer = answer
      ? answer
      : think
        ? "(Reached max tokens during thinking — increase Max tokens or toggle Thinking OFF for instant answers.)"
        : rawGenerated.replace(/<\/?think>/g, "").trim() || "(empty response)";
    answerBody.innerHTML = renderLightweightMarkdown(finalAnswer);

    const stats = state.bundle.arenaStats();
    hudAllocs.textContent = String(stats.total_run_alloc_count ?? 0);

    const totalSec = Math.max((performance.now() - t0) / 1000, 1e-4);
    const avgTps = lastTps > 0 ? lastTps : genCount / totalSec;
    hudTps.textContent = `${avgTps.toFixed(1)} tok/s`;
    roleEl.textContent = `Qwen3-0.6B · ${hudBackend.textContent} · ${genCount} tok · ${avgTps.toFixed(1)} tok/s${res?.aborted ? " (stopped)" : ""}`;

    if (answer && !res?.aborted) {
      state.messages = [...state.messages.slice(-2), user, { role: "assistant", content: answer }];
    }
  } catch (err) {
    console.error(err);
    answerBody.innerHTML = `<span style="color: var(--danger)">Error: ${escapeHtml(err?.message || err)}</span>`;
  } finally {
    state.abortController = null;
    setBusy(null);
    chatThread.scrollTop = chatThread.scrollHeight;
  }
}

// Built-in Zero-Download Live WebGPU & WASM Self-Test
function buildMinimalSafetensors(tensors) {
  const header = {};
  let offset = 0;
  const chunks = [];
  for (const [name, arr] of Object.entries(tensors)) {
    const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
    header[name] = {
      dtype: "F32",
      shape: arr.shape,
      data_offsets: [offset, offset + bytes.byteLength],
    };
    offset += bytes.byteLength;
    chunks.push(bytes);
  }
  const headerBytes = new TextEncoder().encode(JSON.stringify(header));
  const totalLen = 8 + headerBytes.byteLength + offset;
  const out = new ArrayBuffer(totalLen);
  const dv = new DataView(out);
  dv.setBigUint64(0, BigInt(headerBytes.byteLength), true);
  const u8 = new Uint8Array(out);
  u8.set(headerBytes, 8);
  let pos = 8 + headerBytes.byteLength;
  for (const c of chunks) {
    u8.set(c, pos);
    pos += c.byteLength;
  }
  return out;
}

async function runBrowserSelfTest() {
  btnSelfTest.disabled = true;
  selfTestLog.hidden = false;
  selfTestLog.textContent = "Loading KIRI Runtime ES module…\n";
  try {
    const { mod, wasmUrl } = await loadRuntimeModule("graph");
    const { KiriWebSession } = mod;

    const M = 4, K = 64, N = 64;
    const x = new Float32Array(M * K);
    const w = new Float32Array(N * K);
    for (let i = 0; i < x.length; i += 1) x[i] = Math.sin(i * 0.13) * 0.5;
    for (let i = 0; i < w.length; i += 1) w[i] = Math.cos(i * 0.07) * 0.25;
    w.shape = [N, K];

    // Reference CPU result: SiLU(X @ W^T)
    const ref = new Float32Array(M * N);
    for (let m = 0; m < M; m += 1) {
      for (let n = 0; n < N; n += 1) {
        let acc = 0;
        for (let k = 0; k < K; k += 1) acc += x[m * K + k] * w[n * K + k];
        ref[m * N + n] = acc / (1 + Math.exp(-acc));
      }
    }

    const graph = {
      format: "kiri_graph_ir",
      version: 2,
      name: "selftest_linear_silu",
      arena_bytes: 65536,
      inputs: [0],
      outputs: [2],
      tensors: [
        { id: 0, name: "x", dtype: "f32", shape: [M, K], arena_offset: 0, bytes: M * K * 4 },
        { id: 1, name: "h", dtype: "f32", shape: [M, N], arena_offset: 4096, bytes: M * N * 4 },
        { id: 2, name: "y", dtype: "f32", shape: [M, N], arena_offset: 8192, bytes: M * N * 4 },
      ],
      ops: [
        { op: "linear", inputs: [0], outputs: [1], weights: { weight: "w" }, attrs: {} },
        { op: "silu", inputs: [1], outputs: [2], weights: {}, attrs: {} },
      ],
    };
    const weightsBuf = buildMinimalSafetensors({ w });

    const lines = [];
    for (const backend of ["wasm", "webgpu"]) {
      if (backend === "webgpu" && (!navigator.gpu || !(await navigator.gpu.requestAdapter()))) {
        lines.push(`[webgpu] Skipped (no WebGPU adapter in this browser)`);
        continue;
      }
      const sess = await KiriWebSession.load(graph, weightsBuf, { backend, wasmUrl, strictBackend: true });
      try {
        sess.setInput("x", x, [M, K]);
        const t0 = performance.now();
        await sess.run();
        const dt = performance.now() - t0;
        const got = sess.getOutput("y");
        let maxErr = 0;
        for (let i = 0; i < ref.length; i += 1) {
          maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i]));
        }
        if (got.length !== ref.length || !(maxErr <= 1e-4)) throw new Error(`${backend} output mismatch (max error ${maxErr})`);
        const st = sess.arenaStats();
        lines.push(
          `[${backend.toUpperCase()}] PASS · max_err=${maxErr.toExponential(2)} · arena=${st.arena_bytes} B · run_allocs=${st.run_alloc_count} · ${dt.toFixed(2)} ms`
        );
      } finally {
        sess.destroy();
      }
    }
    selfTestLog.textContent = lines.join("\n");
  } catch (err) {
    selfTestLog.textContent = `Self-test failed: ${err?.message || err}`;
  } finally {
    btnSelfTest.disabled = false;
  }
}

// Quick Start language tabs + copy button
const codeTabs = document.querySelectorAll(".code-tab");
const codePanes = document.querySelectorAll(".code-pane");
const btnCopyCode = $("btn-copy-code");

codeTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    const lang = tab.dataset.lang;
    codeTabs.forEach((t) => {
      t.classList.toggle("active", t === tab);
      t.setAttribute("aria-selected", String(t === tab));
    });
    codePanes.forEach((p) => {
      p.classList.toggle("active", p.dataset.langPane === lang);
    });
  });
});

if (btnCopyCode) {
  btnCopyCode.addEventListener("click", async () => {
    const activePane = document.querySelector(".code-pane.active");
    if (!activePane) return;
    try {
      await navigator.clipboard.writeText(activePane.textContent || "");
      btnCopyCode.textContent = "Copied!";
      setTimeout(() => {
        btnCopyCode.textContent = "Copy";
      }, 1500);
    } catch (_) {
      btnCopyCode.textContent = "Copy failed";
      setTimeout(() => {
        btnCopyCode.textContent = "Copy";
      }, 1500);
    }
  });
}

maxTokensSlider.addEventListener("input", () => {
  maxTokensVal.textContent = maxTokensSlider.value;
});

btnLoad.addEventListener("click", () => loadFromUrl(urlInput.value));

backendSelect.addEventListener("change", async () => {
  if (state.source && !state.busy) await loadModel(state.source);
});

kvCacheSelect?.addEventListener("change", async () => {
  if (state.source && !state.busy) await loadModel(state.source);
});

localFolderInput.addEventListener("change", (ev) => {
  if (ev.target.files?.length) {
    loadFromLocalFiles(ev.target.files);
  }
});

// ---------------------------------------------------------------------------
// Laya Typed-Decisions Demo Logic
// ---------------------------------------------------------------------------

let layaProgressTimer;
function setLayaProgress(label, pct, detail = "") {
  clearTimeout(layaProgressTimer);
  layaProgressWrap.classList.add("visible");
  layaProgressLabel.textContent = label;
  layaProgressDetail.textContent = detail || `${Math.round(pct)}%`;
  layaProgressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function hideLayaProgress() {
  layaProgressWrap.classList.remove("visible");
}

function setLayaBusy(operation) {
  layaState.busy = operation;
  for (const el of [
    layaBtnLoad,
    layaUrlInput,
    layaBackendSelect,
    layaLocalFolderInput,
    layaBtnClearCache,
    layaQtype,
    layaIns,
    layaCriteria,
    layaStateInput,
  ]) {
    el.disabled = Boolean(operation);
  }
  layaBtnRun.disabled = Boolean(operation) || !layaState.bundle;
}

function updateLayaCriteriaHint() {
  const t = layaQtype.value;
  if (t === "choice") {
    layaCriteriaHint.innerHTML = "One per line: <code>key: description</code>";
    layaCriteria.placeholder =
      "billing: Payments, refunds, invoices\ntechnical: Bugs, outages, API issues";
  } else if (t === "score") {
    layaCriteriaHint.innerHTML = "One level per line (low → high)";
    layaCriteria.placeholder = "very low\nlow\nmoderate\nhigh\nsevere";
  } else {
    layaCriteriaHint.innerHTML = "Optional: <code>false: ...</code> / <code>true: ...</code>";
    layaCriteria.placeholder =
      "(Optional — leave empty for default false/true descriptions)";
  }
}

function applyLayaPreset(preset) {
  layaState.activePresetId = preset.id;
  layaQtype.value = preset.t;
  layaIns.value = preset.ins;
  layaCriteria.value = preset.criteriaText;
  layaStateInput.value = preset.stateText;
  updateLayaCriteriaHint();
  layaPresetsBar.querySelectorAll(".chip").forEach((chip) => {
    chip.classList.toggle("active", chip.dataset.presetId === preset.id);
  });
}

function initLayaPresets() {
  layaPresetsBar.innerHTML = "";
  for (const preset of LAYA_PRESETS) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.dataset.presetId = preset.id;
    btn.textContent = `${preset.label} · ${preset.badge}`;
    btn.title = `${preset.workflow} (${preset.t})`;
    btn.addEventListener("click", () => {
      if (layaState.busy) return;
      applyLayaPreset(preset);
      if (layaState.bundle) {
        executeLayaDecision();
      } else {
        setLayaProgress("Click 'Load Model' first, then run a decision.", 0, "Model not loaded");
      }
    });
    layaPresetsBar.appendChild(btn);
  }
  if (LAYA_PRESETS.length > 0) applyLayaPreset(LAYA_PRESETS[0]);
}

async function readLayaModel(source) {
  if (source.files) {
    const [graph, tokenizer, weights] = source.files;
    setLayaProgress("Reading local bundle files…", 35, fmtMB(weights.size));
    return {
      graph: JSON.parse(await graph.text()),
      tokenizer: JSON.parse(await tokenizer.text()),
      weights: await weights.arrayBuffer(),
    };
  }
  setLayaProgress("Checking model files…", 0);
  return fetchModel(
    source.base,
    (received, size, elapsed) => {
      const speed = received / (1024 * 1024) / Math.max(elapsed / 1000, 0.05);
      setLayaProgress(
        "Loading model.safetensors…",
        (received * 100) / size,
        `${fmtMB(received)} / ${fmtMB(size)} (${speed.toFixed(1)} MB/s)`
      );
    },
    source.cacheVersion,
    (version) => {
      if (layaState.source?.cacheVersion === version) {
        layaState.source.cacheVersion = null;
        setOfflineBadgeFor(layaBadgeOffline, false);
      }
    }
  );
}

function normalizeLayaGraphForWeb(graph, requested) {
  // Raw CLI-exported Laya bundles default to preferred_backend="cpu".
  // When Auto is chosen in a WebGPU-capable browser, clone and allow WebGPU.
  if (requested !== "auto" || !hasWebGpuAdapter || !graph?.functions) {
    return graph;
  }
  const cloned = { ...graph, functions: { ...graph.functions } };
  for (const [name, fn] of Object.entries(cloned.functions)) {
    if (fn && String(fn.preferred_backend || "").toLowerCase() === "cpu") {
      cloned.functions[name] = { ...fn, preferred_backend: "auto" };
    }
  }
  return cloned;
}

async function loadLayaModel(source) {
  if (layaState.busy || state.busy) return;
  setLayaBusy("loading");
  layaRunStatus.textContent = "Loading bundle…";
  const requested = layaBackendSelect.value || "auto";
  let pending;
  try {
    const data = await readLayaModel(source);
    const tokenizer = ByteLevelBPETokenizer.fromJSON(data.tokenizer);
    const { mod, wasmUrl } = await loadRuntimeModule("bundle");
    setLayaProgress(`Initializing ${requested.toUpperCase()} Static Arena…`, 96, "Compiling pipelines");
    destroyOtherBundle("laya");
    const graphForWeb = normalizeLayaGraphForWeb(data.graph, requested);
    const t0 = performance.now();
    try {
      pending = await mod.KiriBundleSession.load(graphForWeb, data.weights, {
        backend: requested,
        overridePreferredBackend: requested !== "auto",
        strictBackend: requested === "webgpu",
        wasmUrl,
      });
    } catch (err) {
      if (requested === "auto" && hasWebGpuAdapter) {
        console.warn("WebGPU load failed for Laya, falling back to WASM:", err);
        setLayaProgress("WebGPU unavailable for this bundle — falling back to WASM SIMD128…", 97, "Fallback");
        pending = await mod.KiriBundleSession.load(graphForWeb, data.weights, {
          backend: "wasm",
          overridePreferredBackend: true,
          wasmUrl,
        });
      } else {
        throw err;
      }
    }
    const initMs = performance.now() - t0;
    const step = pending.defaultFunction || pending.functionNames[0];
    const backend = pending.getSession(step)?.backend || requested;
    const stats = pending.arenaStats();

    const cacheVersion = await data.cache?.().catch(() => null);
    const previous = layaState.bundle;
    layaState.bundle = pending;
    pending = null;
    layaState.tokenizer = tokenizer;
    layaState.source = { ...source, cacheVersion };
    layaState.requestedBackend = requested;
    try { previous?.destroy(); } catch (err) { console.warn(err); }

    setOfflineBadgeFor(layaBadgeOffline, Boolean(cacheVersion));
    layaHudBackend.textContent = backend === "webgpu" ? "WebGPU" : "WASM SIMD128";
    layaHudBackendSub.textContent = `Init: ${initMs.toFixed(0)} ms`;
    layaHudArena.textContent = fmtMB(stats.total_arena_bytes);
    layaHudOps.textContent = `${stats.total_num_ops} ops compiled`;
    layaHudAllocs.textContent = String(stats.total_run_alloc_count ?? 0);
    layaHudWeights.textContent = fmtMB(data.weights.byteLength);
    layaHudVocab.textContent = `${tokenizer.vocabSize.toLocaleString()} vocab`;
    layaRunStatus.textContent = `Ready on ${layaHudBackend.textContent}.`;
    const emptyHint = layaOutput.querySelector(".empty-state .muted");
    if (emptyHint) {
      emptyHint.innerHTML = `Model ready on <strong>${escapeHtml(layaHudBackend.textContent)}</strong> — click <strong>Run Decision</strong> or choose a preset above.`;
    }
    setLayaProgress(`Model ready on ${layaHudBackend.textContent} (${initMs.toFixed(0)} ms)`, 100, "Ready");
    layaProgressTimer = setTimeout(hideLayaProgress, 1800);
  } catch (err) {
    console.error(err);
    if (layaState.requestedBackend) layaBackendSelect.value = layaState.requestedBackend;
    layaRunStatus.textContent = `Load failed: ${err?.message || err}`;
    setLayaProgress(`Load failed: ${err?.message || err}`, 0, "Error");
  } finally {
    setLayaBusy(null);
    pending?.destroy();
  }
}

async function loadLayaFromUrl(baseUrlRaw) {
  if (layaState.busy || state.busy) return;
  const base = String(baseUrlRaw || "").trim().replace(/\/+$/, "");
  if (!base) {
    setLayaProgress("Enter a valid bundle base URL or select a local folder.", 0, "Error");
    return;
  }
  await loadLayaModel({ base });
}

async function loadLayaFromLocalFiles(fileList) {
  if (layaState.busy || state.busy) return;
  const all = Array.from(fileList || []);
  const files = ["kiri_graph.json", "tokenizer.json", "model.safetensors"].map((name) => {
    const matches = all.filter((f) => f.name === name);
    return matches.length === 1 ? matches[0] : null;
  });
  layaLocalFolderInput.value = "";
  if (
    files.some((f) => !f) ||
    new Set(files.map((f) => f.webkitRelativePath?.slice(0, -f.name.length))).size !== 1
  ) {
    setLayaProgress(
      "Choose one folder containing kiri_graph.json, model.safetensors, and tokenizer.json.",
      0,
      "Missing files"
    );
    return;
  }
  await loadLayaModel({ files });
}

function renderLayaResult(res) {
  const bestLabel = res.options.labels[res.bestIndex] ?? res.options.keys[res.bestIndex];
  const bestPct = (res.probs[res.bestIndex] * 100).toFixed(1);
  const actPct = (res.actProbs.act * 100).toFixed(1);
  const escPct = (res.actProbs.escalate * 100).toFixed(1);
  const actWinner = res.actProbs.act >= res.actProbs.escalate ? "ACT" : "ESCALATE";

  const optionRows = res.options.labels
    .map((label, i) => {
      const pct = (res.probs[i] * 100).toFixed(1);
      const logit = res.logits[i].toFixed(4);
      const isWin = i === res.bestIndex;
      return `
        <div class="laya-bar-row">
          <div class="laya-bar-head">
            <span class="laya-bar-name">${escapeHtml(label)}</span>
            <span class="laya-bar-vals">${pct}% · logit ${logit}</span>
          </div>
          <div class="laya-bar-track">
            <div class="laya-bar-fill${isWin ? " winner" : ""}" style="width: ${Math.max(0, Math.min(100, res.probs[i] * 100)).toFixed(2)}%"></div>
          </div>
        </div>`;
    })
    .join("");

  const debugText = [
    `qtype: ${res.qtype}  bucket: ${res.bucket}  T: ${res.temperature.toFixed(4)}`,
    `seq_len (S): ${res.seqLen}  num_markers (M): ${res.numMarkers}`,
    `marker_positions: [${res.markers.join(", ")}]`,
    `decide_ms: ${res.decideMs.toFixed(1)}  act_score_ms: ${res.actMs.toFixed(1)}  total_ms: ${res.totalMs.toFixed(1)}`,
    `act_features: [${res.actFeats.map((v) => v.toFixed(4)).join(", ")}]`,
    `act_logits: [${res.actLogits.map((v) => v.toFixed(4)).join(", ")}]`,
    `rendered_options:\n${res.options.rendered.map((r, i) => `  [${i}] ${r}`).join("\n")}`,
  ].join("\n");

  layaOutput.innerHTML = `
    <div class="laya-winner-card">
      <div>
        <div class="laya-winner-meta">Decision · ${escapeHtml(res.qtype)} · ${escapeHtml(res.bucket)}</div>
        <div class="laya-winner-label">${escapeHtml(bestLabel)}</div>
      </div>
      <div>
        <div class="laya-winner-prob">${bestPct}%</div>
        <div class="laya-winner-temp">T = ${res.temperature.toFixed(3)}</div>
      </div>
    </div>

    <div class="laya-bars">
      <div class="laya-section-title">
        <span>Calibrated Probabilities</span>
        <span>${res.numMarkers} options</span>
      </div>
      ${optionRows}
    </div>

    <div class="laya-act-card">
      <div class="laya-section-title">
        <span>Act vs. Escalate (act_score)</span>
        <span>${actWinner}</span>
      </div>
      <div class="laya-bar-row">
        <div class="laya-bar-head">
          <span class="laya-bar-name">Act (autonomous)</span>
          <span class="laya-bar-vals">${actPct}%</span>
        </div>
        <div class="laya-bar-track">
          <div class="laya-bar-fill act" style="width: ${actPct}%"></div>
        </div>
      </div>
      <div class="laya-bar-row">
        <div class="laya-bar-head">
          <span class="laya-bar-name">Escalate (human review)</span>
          <span class="laya-bar-vals">${escPct}%</span>
        </div>
        <div class="laya-bar-track">
          <div class="laya-bar-fill escalate" style="width: ${escPct}%"></div>
        </div>
      </div>
    </div>

    <details class="laya-debug">
      <summary>Inspect tokens, markers &amp; calibration metadata</summary>
      <pre>${escapeHtml(debugText)}</pre>
    </details>`;
}

async function executeLayaDecision() {
  if (layaState.busy) return;
  if (!layaState.bundle || !layaState.tokenizer) {
    setLayaProgress("Load the model first before running a decision.", 0, "Not loaded");
    return;
  }

  let q, stateObj;
  try {
    q = parseQuestionForm(layaQtype.value, layaIns.value, layaCriteria.value);
    stateObj = parseStateInput(layaStateInput.value);
  } catch (err) {
    layaRunStatus.textContent = err.message;
    setLayaProgress(err.message, 0, "Input error");
    return;
  }

  hideLayaProgress();
  setLayaBusy("running");
  layaRunStatus.textContent = "Running decide + act_score…";
  try {
    const res = await runLayaDecision(layaState.bundle, layaState.tokenizer, stateObj, q);
    renderLayaResult(res);
    const stats = layaState.bundle.arenaStats();
    layaHudLatency.textContent = `${res.totalMs.toFixed(0)} ms`;
    layaHudLatencySub.textContent = `${res.decideMs.toFixed(0)} ms / ${res.actMs.toFixed(1)} ms`;
    layaHudSeq.textContent = `${res.seqLen} tok`;
    layaHudSeqSub.textContent = `${res.numMarkers} markers · max 1024`;
    layaHudAllocs.textContent = String(stats.total_run_alloc_count ?? 0);
    layaRunStatus.textContent = `Done in ${res.totalMs.toFixed(0)} ms on ${layaHudBackend.textContent}.`;
  } catch (err) {
    console.error(err);
    layaRunStatus.textContent = `Error: ${err?.message || err}`;
    layaOutput.innerHTML = `<div class="empty-state"><h3 style="color: var(--danger)">Execution Error</h3><p>${escapeHtml(err?.message || err)}</p></div>`;
  } finally {
    setLayaBusy(null);
  }
}

demoTabs.forEach((tab) => {
  tab.addEventListener("click", () => switchDemo(tab.dataset.demo));
});

document.querySelectorAll("[data-jump-demo]").forEach((btn) => {
  btn.addEventListener("click", () => {
    switchDemo(btn.dataset.jumpDemo);
    const demoEl = $("demo");
    if (demoEl) demoEl.scrollIntoView({ behavior: "smooth", block: "start" });
  });
});

layaQtype.addEventListener("change", updateLayaCriteriaHint);
layaBtnLoad.addEventListener("click", () => loadLayaFromUrl(layaUrlInput.value));
layaBackendSelect.addEventListener("change", async () => {
  if (layaState.source && !layaState.busy) await loadLayaModel(layaState.source);
});
layaLocalFolderInput.addEventListener("change", (ev) => {
  if (ev.target.files?.length) loadLayaFromLocalFiles(ev.target.files);
});
layaBtnClearCache.addEventListener("click", async () => {
  if (layaState.busy || state.busy) return;
  setLayaBusy("clearing");
  try {
    await clearModelCache();
    if (layaState.source) layaState.source.cacheVersion = null;
    if (state.source) state.source.cacheVersion = null;
    setOfflineBadgeFor(layaBadgeOffline, false);
    setOfflineBadge(false);
    setLayaProgress("Local browser model cache cleared.", 100, "Cleared");
    layaProgressTimer = setTimeout(hideLayaProgress, 1500);
  } catch (err) {
    setLayaProgress(`Cache clear failed: ${err?.message || err}`, 0, "Error");
  } finally {
    setLayaBusy(null);
  }
});
layaForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  executeLayaDecision();
});

btnClearCache.addEventListener("click", async () => {
  if (state.busy || layaState.busy) return;
  setBusy("clearing");
  try {
    await clearModelCache();
    if (state.source) state.source.cacheVersion = null;
    if (layaState.source) layaState.source.cacheVersion = null;
    setOfflineBadge(false);
    setOfflineBadgeFor(layaBadgeOffline, false);
    setProgress("Local browser model cache cleared.", 100, "Cleared");
    progressTimer = setTimeout(hideProgress, 1500);
  } catch (err) {
    setProgress(`Cache clear failed: ${err?.message || err}`, 0, "Error");
  } finally {
    setBusy(null);
  }
});

btnResetChat.addEventListener("click", () => {
  if (state.busy) return;
  state.messages = [];
  if (state.bundle) state.bundle.resetState();
  chatThread.innerHTML = "";
  if (chatEmpty) {
    chatEmpty.style.display = "block";
    chatThread.appendChild(chatEmpty);
  }
});

btnStopGen.addEventListener("click", () => {
  state.abortController?.abort();
});

chatForm.addEventListener("submit", (ev) => {
  ev.preventDefault();
  sendMessage(chatInput.value);
});

chatInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    chatForm.requestSubmit();
  }
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (state.busy) return;
    const prompt = chip.dataset.prompt || "";
    if (!state.bundle) {
      chatInput.value = prompt;
      setProgress("Click 'Load Model' first, then press Send.", 0, "Model not loaded");
      return;
    }
    sendMessage(prompt);
  });
});

btnSelfTest.addEventListener("click", runBrowserSelfTest);

// Initialize URL inputs & active demo tab from query parameters
async function init() {
  initLayaPresets();
  await detectEnvironment();
  const params = new URLSearchParams(window.location.search);
  const queryDemo = params.get("demo");
  const queryModel = params.get("model");
  const queryBackend = params.get("backend");

  urlInput.value = DEFAULT_MODEL_URL;
  layaUrlInput.value = LAYA_DEFAULT_URL;

  const isLaya = queryDemo === "laya";
  switchDemo(isLaya ? "laya" : "qwen");

  if (queryBackend && ["auto", "webgpu", "wasm"].includes(queryBackend)) {
    if (isLaya) {
      layaBackendSelect.value = queryBackend;
    } else {
      backendSelect.value = queryBackend;
    }
  }

  if (queryModel) {
    if (isLaya) {
      layaUrlInput.value = queryModel;
    } else {
      urlInput.value = queryModel;
    }
  }

  if (params.get("autoload") === "1") {
    if (isLaya) {
      await loadLayaFromUrl(layaUrlInput.value);
    } else if (queryModel) {
      await loadFromUrl(queryModel);
    }
  }
}

init();
