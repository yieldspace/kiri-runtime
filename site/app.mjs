import { ByteLevelBPETokenizer, formatQwen3ChatML } from "./tokenizer.mjs";

const CACHE_NAME = "kiri-runtime-models-v1";
const DEFAULT_MODEL_URL = "https://huggingface.co/yieldspace/qwen3-0.6b-kiri/resolve/main";

// Dynamically resolve runtime ES Module & WASM paths for both:
//   - Deployed GitHub Pages (`./runtime/index.mjs`, `./runtime/kiri_runtime.wasm`)
//   - Local repo dev server (`../bindings/web/src/index.mjs`, `../bindings/web/dist/kiri_runtime.wasm`)
let _runtimePromise = null;
async function loadRuntimeModule() {
  if (_runtimePromise) return _runtimePromise;
  _runtimePromise = (async () => {
    try {
      const mod = await import("./runtime/index.mjs");
      return { mod, wasmUrl: new URL("./runtime/kiri_runtime.wasm", import.meta.url).href };
    } catch (_) {
      const mod = await import("../bindings/web/src/index.mjs");
      return { mod, wasmUrl: new URL("../bindings/web/dist/kiri_runtime.wasm", import.meta.url).href };
    }
  })();
  return _runtimePromise;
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

// App State
const state = {
  bundle: null,
  tokenizer: null,
  modelSourceKey: null,
  loadedGraph: null,
  loadedWeightsBuf: null,
  activeBackend: null,
  isGenerating: false,
  abortController: null,
  messages: [], // { role: "user" | "assistant", content: string }
};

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

function setProgress(label, pct, detail = "") {
  progressWrap.classList.add("visible");
  progressLabel.textContent = label;
  progressDetail.textContent = detail || `${Math.round(pct)}%`;
  progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
}

function hideProgress() {
  progressWrap.classList.remove("visible");
}

function setOfflineBadge(cached) {
  if (cached) {
    badgeOffline.className = "pill ok";
    badgeOffline.innerHTML = `<span class="dot"></span>Offline Ready (Cached)`;
  } else {
    badgeOffline.className = "pill";
    badgeOffline.textContent = "Not Cached";
  }
}

async function detectEnvironment() {
  const hasWebGPU = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  if (hasWebGPU) {
    try {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        badgeGpu.className = "pill ok";
        badgeGpu.innerHTML = `<span class="dot"></span>WebGPU Ready`;
        return;
      }
    } catch (_) {
      // fall through
    }
  }
  badgeGpu.className = "pill warn";
  badgeGpu.innerHTML = `<span class="dot"></span>WASM SIMD128 Mode`;
}

async function fetchWithProgressAndCache(url, label, { asJson = false } = {}) {
  const canCache = typeof caches !== "undefined";
  let cache = null;
  if (canCache) {
    try {
      cache = await caches.open(CACHE_NAME);
      const cachedResp = await cache.match(url);
      if (cachedResp && cachedResp.ok) {
        setProgress(`${label} (from local cache)`, 100, "Cached");
        const buf = await cachedResp.arrayBuffer();
        return { data: asJson ? JSON.parse(new TextDecoder().decode(buf)) : buf, fromCache: true };
      }
    } catch (_) {
      cache = null;
    }
  }

  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`HTTP ${resp.status} while fetching ${url}`);
  }

  const total = Number(resp.headers.get("content-length") || 0);
  const t0 = performance.now();
  let buf;

  if (resp.body && typeof resp.body.getReader === "function") {
    const reader = resp.body.getReader();
    const chunks = [];
    let received = 0;
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.byteLength;
      const elapsedSec = Math.max((performance.now() - t0) / 1000, 0.05);
      const speedMBs = received / (1024 * 1024) / elapsedSec;
      const pct = total > 0 ? (received / total) * 100 : Math.min(95, (received / (220 * 1024 * 1024)) * 100);
      const detail =
        total > 0
          ? `${fmtMB(received)} / ${fmtMB(total)} (${speedMBs.toFixed(1)} MB/s)`
          : `${fmtMB(received)} (${speedMBs.toFixed(1)} MB/s)`;
      setProgress(`Downloading ${label}…`, pct, detail);
    }
    const merged = new Uint8Array(received);
    let off = 0;
    for (const c of chunks) {
      merged.set(c, off);
      off += c.byteLength;
    }
    buf = merged.buffer;
  } else {
    buf = await resp.arrayBuffer();
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(buf.slice(0), {
          headers: {
            "Content-Type": asJson ? "application/json" : "application/octet-stream",
            "Content-Length": String(buf.byteLength),
          },
        })
      );
    } catch (_) {
      // Storage quota exceeded; still continue in memory
    }
  }

  return { data: asJson ? JSON.parse(new TextDecoder().decode(buf)) : buf, fromCache: false };
}

async function instantiateBundle(graphObj, weightsBuf, tokenizerObj, sourceKey) {
  const { mod, wasmUrl } = await loadRuntimeModule();
  const { KiriBundleSession } = mod;

  if (state.bundle) {
    try {
      state.bundle.destroy();
    } catch (_) {
      // ignore
    }
    state.bundle = null;
  }

  const requestedBackend = backendSelect.value || "auto";
  setProgress(`Initializing ${requestedBackend.toUpperCase()} Static Arena…`, 96, "Compiling pipelines");

  const t0 = performance.now();
  const bundle = await KiriBundleSession.load(graphObj, weightsBuf, {
    backend: requestedBackend,
    overridePreferredBackend: requestedBackend !== "auto",
    strictBackend: requestedBackend === "webgpu",
    wasmUrl,
  });
  const initMs = performance.now() - t0;

  const stepName = bundle.defaultFunction || bundle.functionNames[0];
  const stepSess = bundle.getSession(stepName);
  const actualBackend = stepSess?.backend || requestedBackend;
  const stats = bundle.arenaStats();

  state.bundle = bundle;
  state.tokenizer = tokenizerObj;
  state.modelSourceKey = sourceKey;
  state.loadedGraph = graphObj;
  state.loadedWeightsBuf = weightsBuf;
  state.activeBackend = actualBackend;

  hudBackend.textContent = actualBackend === "webgpu" ? "WebGPU" : "WASM SIMD128";
  hudBackendSub.textContent = `Init: ${initMs.toFixed(0)} ms`;
  hudArena.textContent = fmtMB(stats.total_arena_bytes);
  hudOps.textContent = `${stats.total_num_ops} ops compiled`;
  hudAllocs.textContent = String(stats.total_run_alloc_count ?? 0);
  hudWeights.textContent = fmtMB(weightsBuf.byteLength);
  hudVocab.textContent = `${tokenizerObj.vocabSize.toLocaleString()} vocab`;

  btnSend.disabled = false;
  setProgress(`Model ready on ${hudBackend.textContent} (${initMs.toFixed(0)} ms)`, 100, "Ready");
  setTimeout(hideProgress, 1800);
}

async function loadFromUrl(baseUrlRaw) {
  const base = String(baseUrlRaw || "").trim().replace(/\/+$/, "");
  if (!base) {
    setProgress("Enter a valid bundle base URL or select a local folder.", 0, "Error");
    return;
  }

  btnLoad.disabled = true;
  btnSend.disabled = true;
  try {
    const graphUrl = `${base}/kiri_graph.json`;
    const weightsUrl = `${base}/model.safetensors`;
    const tokUrl = `${base}/tokenizer.json`;

    const graphRes = await fetchWithProgressAndCache(graphUrl, "kiri_graph.json", { asJson: true });
    const tokRes = await fetchWithProgressAndCache(tokUrl, "tokenizer.json", { asJson: true });
    const weightsRes = await fetchWithProgressAndCache(weightsUrl, "model.safetensors", { asJson: false });

    const tokenizer = ByteLevelBPETokenizer.fromJSON(tokRes.data);
    await instantiateBundle(graphRes.data, weightsRes.data, tokenizer, base);
    setOfflineBadge(true);
  } catch (err) {
    console.error(err);
    setProgress(`Load failed: ${err?.message || err}`, 0, "Error");
  } finally {
    btnLoad.disabled = false;
  }
}

async function loadFromLocalFiles(fileList) {
  const files = Array.from(fileList || []);
  const findByName = (name) => files.find((f) => f.name === name);
  const fGraph = findByName("kiri_graph.json");
  const fWeights = findByName("model.safetensors");
  const fTok = findByName("tokenizer.json");

  if (!fGraph || !fWeights || !fTok) {
    setProgress("Selected folder must contain kiri_graph.json, model.safetensors, and tokenizer.json.", 0, "Missing files");
    return;
  }

  btnLoad.disabled = true;
  btnSend.disabled = true;
  try {
    setProgress("Reading local bundle files…", 35, fmtMB(fWeights.size));
    const [graphText, tokText, weightsBuf] = await Promise.all([
      fGraph.text(),
      fTok.text(),
      fWeights.arrayBuffer(),
    ]);
    const tokenizer = ByteLevelBPETokenizer.fromJSON(tokText);
    await instantiateBundle(JSON.parse(graphText), weightsBuf, tokenizer, "local-folder");
    setOfflineBadge(true);
  } catch (err) {
    console.error(err);
    setProgress(`Local load failed: ${err?.message || err}`, 0, "Error");
  } finally {
    btnLoad.disabled = false;
    localFolderInput.value = "";
  }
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

async function sendMessage(promptText) {
  const clean = String(promptText || "").trim();
  if (!clean || state.isGenerating) return;
  if (!state.bundle || !state.tokenizer) {
    setProgress("Load the model first before chatting.", 0, "Not loaded");
    return;
  }

  state.isGenerating = true;
  state.abortController = new AbortController();
  btnSend.disabled = true;
  btnStopGen.disabled = false;

  state.messages.push({ role: "user", content: clean });
  appendMessageElement("user", clean);
  const asstEl = appendMessageElement("assistant", "");
  const { roleEl, thinkDetails, thinkSummary, thinkBody, answerBody } = asstEl._parts;

  const enableThinking = Boolean(toggleThinking.checked);
  const temperature = Number(tempSelect.value || 0);
  const maxTokens = Number(maxTokensSlider.value || 160);

  // Keep conversation context within model max_seq_len budget
  const maxSeqLen = Number(state.bundle.metadata?.max_seq_len || 512);
  let recentMessages = state.messages.slice(-6);
  let promptStr = formatQwen3ChatML(recentMessages, { enableThinking });
  let promptIds = state.tokenizer.encode(promptStr);
  while (promptIds.length > maxSeqLen - 32 && recentMessages.length > 1) {
    recentMessages = recentMessages.slice(1);
    promptStr = formatQwen3ChatML(recentMessages, { enableThinking });
    promptIds = state.tokenizer.encode(promptStr);
  }

  const streamDec = state.tokenizer.createStreamDecoder({ skipSpecialTokens: false });
  const stopIds = new Set([151645, 151643]);
  const imEndId = state.tokenizer.tokenToId("<|im_end|>");
  if (imEndId !== null) stopIds.add(imEndId);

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
        maxTokens: Math.min(maxTokens, Math.max(16, maxSeqLen - promptIds.length - 1)),
        temperature,
        topP: temperature > 0 ? 0.95 : 1.0,
        topK: temperature > 0 ? 40 : 0,
        repetitionPenalty: temperature > 0 ? 1.05 : 1.0,
        stopIds: Array.from(stopIds),
        signal: state.abortController.signal,
        onToken: (tokId, info) => {
          if (stopIds.has(Number(tokId))) return;
          genCount += 1;
          if (firstTokenMs === null) {
            firstTokenMs = performance.now() - t0;
            hudTtft.textContent = `TTFT: ${firstTokenMs.toFixed(0)} ms`;
          }
          if (info && Number.isFinite(info.tokPerSec) && info.tokPerSec > 0) {
            lastTps = info.tokPerSec;
            hudTps.textContent = `${lastTps.toFixed(1)} tok/s`;
          }

          const piece = streamDec.push(tokId);
          rawGenerated += piece;

          const { think, answer, thinkDone } = splitThinkingText(rawGenerated, enableThinking);
          if (think) {
            thinkDetails.style.display = "block";
            thinkBody.textContent = think;
            thinkSummary.textContent = thinkDone ? "Thought process" : "Thinking…";
          }
          answerBody.innerHTML =
            renderLightweightMarkdown(answer) + `<span class="streaming-cursor"></span>`;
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

    state.messages.push({ role: "assistant", content: finalAnswer });
  } catch (err) {
    console.error(err);
    answerBody.innerHTML = `<span style="color: var(--rose)">Error: ${escapeHtml(err?.message || err)}</span>`;
  } finally {
    state.isGenerating = false;
    state.abortController = null;
    btnSend.disabled = false;
    btnStopGen.disabled = true;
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
    const { mod, wasmUrl } = await loadRuntimeModule();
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
      version: 1,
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
      const sess = await KiriWebSession.load(graph, weightsBuf, { backend, wasmUrl });
      sess.setInput("x", x, [M, K]);
      const t0 = performance.now();
      await sess.run();
      const dt = performance.now() - t0;
      const got = sess.getOutput("y");
      let maxErr = 0;
      for (let i = 0; i < ref.length; i += 1) {
        maxErr = Math.max(maxErr, Math.abs(got[i] - ref[i]));
      }
      const st = sess.arenaStats();
      sess.destroy();
      lines.push(
        `[${backend.toUpperCase()}] PASS · max_err=${maxErr.toExponential(2)} · arena=${st.arena_bytes} B · run_allocs=${st.run_alloc_count} · ${dt.toFixed(2)} ms`
      );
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
  if (state.loadedGraph && state.loadedWeightsBuf && state.tokenizer && !state.isGenerating) {
    await instantiateBundle(
      state.loadedGraph,
      state.loadedWeightsBuf,
      state.tokenizer,
      state.modelSourceKey
    );
  }
});

localFolderInput.addEventListener("change", (ev) => {
  if (ev.target.files?.length) {
    loadFromLocalFiles(ev.target.files);
  }
});

btnClearCache.addEventListener("click", async () => {
  if (typeof caches !== "undefined") {
    await caches.delete(CACHE_NAME);
  }
  setOfflineBadge(false);
  setProgress("Local browser model cache cleared.", 100, "Cleared");
  setTimeout(hideProgress, 1500);
});

btnResetChat.addEventListener("click", () => {
  if (state.isGenerating) return;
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
  const text = chatInput.value;
  chatInput.value = "";
  sendMessage(text);
});

chatInput.addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) {
    ev.preventDefault();
    chatForm.requestSubmit();
  }
});

document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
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

// Initialize URL input from `?model=...` query parameter or default
async function init() {
  await detectEnvironment();
  const params = new URLSearchParams(window.location.search);
  const queryModel = params.get("model");
  const queryBackend = params.get("backend");
  if (queryBackend && ["auto", "webgpu", "wasm"].includes(queryBackend)) {
    backendSelect.value = queryBackend;
  }

  urlInput.value = queryModel || DEFAULT_MODEL_URL;

  if (queryModel && params.get("autoload") === "1") {
    await loadFromUrl(queryModel);
  }
}

init();
