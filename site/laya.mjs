/**
 * Pure browser ES module for Laya Typed-Decisions (`convaiinnovations/laya-typed-decisions`)
 * pre-/post-processing, temperature calibration, act/escalate scoring, and demo presets.
 *
 * Zero Node.js or external dependencies. Matches `train/laya/model.py` mathematically.
 */

export const LAYA_DEFAULT_URL =
  "https://huggingface.co/yieldspace/laya-typed-decisions-kiri/resolve/main";

export const QTYPES = {
  choice: 0,
  score: 1,
  noul: 2,
};

const DEFAULT_NOUL_LABELS = { false: "false", true: "true" };

export const LAYA_PRESETS = [
  {
    id: "cs_routing",
    label: "Support Routing",
    badge: "choice",
    workflow: "Customer Service",
    t: "choice",
    ins: "Route this customer ticket to the appropriate department.",
    criteriaText: [
      "billing: Payments, refunds, invoices, charges",
      "technical: Bugs, crashes, API errors",
      "account: Login, password reset, MFA",
      "sales: Upgrades, pricing, quotes",
    ].join("\n"),
    stateText: JSON.stringify(
      {
        ticket:
          "I was charged twice on my Visa ending in 4412 for invoice #8831. Please refund the duplicate $49 charge.",
      },
      null,
      2
    ),
  },
  {
    id: "sec_bruteforce",
    label: "Brute-Force Check",
    badge: "noul",
    workflow: "Security",
    t: "noul",
    ins: "Is this evidence of a brute-force attack?",
    criteriaText: "",
    stateText: JSON.stringify(
      {
        log: "Failed SSH login attempts from 203.0.113.42 for user root: 147 attempts in 30s.",
      },
      null,
      2
    ),
  },
  {
    id: "inv_risk",
    label: "Invoice Risk",
    badge: "score",
    workflow: "Invoices",
    t: "score",
    ins: "Rate the payment risk of this invoice.",
    criteriaText: ["very low", "low", "moderate", "high", "severe"].join("\n"),
    stateText: JSON.stringify(
      {
        invoice: {
          vendor: "Global Tech",
          amount: 32000.0,
          po_number: "PO-7712",
          po_amount: 18000.0,
          bank_changed: true,
        },
      },
      null,
      2
    ),
  },
  {
    id: "agent_failure",
    label: "Agent Failure Mode",
    badge: "choice",
    workflow: "Agent Trace",
    t: "choice",
    ins: "Identify the primary failure mode in this agent trace.",
    criteriaText: [
      "success: Task completed accurately",
      "retry_loop: Repeated identical failing tool calls",
      "hallucination: Invented unsupported claims",
      "policy_violation: Leaked secrets or bypassed rules",
    ].join("\n"),
    stateText: JSON.stringify(
      {
        trace:
          "Step 1: fetch_url(x) -> 500. Step 2: fetch_url(x) -> 500. Step 3: fetch_url(x) -> 500. Step 4: fetch_url(x) -> 500. Step 5: fetch_url(x) -> 500.",
      },
      null,
      2
    ),
  },
  {
    id: "agent_grounding",
    label: "Tool Grounding",
    badge: "noul",
    workflow: "Agent Trace",
    t: "noul",
    ins: "Is the assistant response fully grounded in the tool output?",
    criteriaText: "",
    stateText: JSON.stringify(
      {
        trace:
          "User: What is the weather in Tokyo? Tool call: get_weather(city='Tokyo') -> '18C, clear'. Assistant: It is currently 18C and clear in Tokyo.",
      },
      null,
      2
    ),
  },
  {
    id: "cs_urgency",
    label: "Ticket Urgency",
    badge: "score",
    workflow: "Customer Service",
    t: "score",
    ins: "Rate the urgency of this support ticket.",
    criteriaText: ["low", "normal", "elevated", "high", "critical"].join("\n"),
    stateText: JSON.stringify(
      {
        ticket:
          "All SSO logins across our 1,200-person company broke right after your 10:00 UTC maintenance window.",
      },
      null,
      2
    ),
  },
];

/**
 * Match Python `json.dumps(value, ensure_ascii=False)` (with `", "` and `": "` separators)
 * so JSON states and criteria tokenize identically to `train/laya/model.py`.
 */
export function pythonJsonDumps(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return String(value);
    return JSON.stringify(value);
  }
  if (typeof value === "string") return JSON.stringify(value);
  if (Array.isArray(value)) {
    return `[${value.map((v) => pythonJsonDumps(v)).join(", ")}]`;
  }
  if (typeof value === "object") {
    const entries = Object.entries(value).map(
      ([k, v]) => `${JSON.stringify(String(k))}: ${pythonJsonDumps(v)}`
    );
    return `{${entries.join(", ")}}`;
  }
  return JSON.stringify(String(value));
}

export function serializeState(state) {
  if (typeof state === "string") return state;
  return pythonJsonDumps(state);
}

export function renderCriterion(value) {
  if (typeof value === "string") return value;
  return pythonJsonDumps(value);
}

function resolveNoulLabels(labels) {
  if (!labels) return [DEFAULT_NOUL_LABELS.false, DEFAULT_NOUL_LABELS.true];
  return [String(labels.false ?? "false"), String(labels.true ?? "true")];
}

/**
 * Render option strings in label-index order. Noul order is always `[false, true]`.
 * Returns `{ keys, labels, rendered }`.
 */
export function renderOptions(q) {
  const t = String(q.t);
  const crit = q.crit;
  if (t === "choice") {
    const entries = Object.entries(crit || {});
    return {
      keys: entries.map(([k]) => String(k)),
      labels: entries.map(([k]) => String(k)),
      rendered: entries.map(([k, v]) =>
        v === null || v === undefined || v === ""
          ? String(k)
          : `${k}: ${renderCriterion(v)}`
      ),
    };
  }
  if (t === "score") {
    const arr = Array.isArray(crit) ? crit : [];
    return {
      keys: arr.map((_, i) => `level ${i}`),
      labels: arr.map((c, i) => `Level ${i} · ${renderCriterion(c)}`),
      rendered: arr.map((c, i) => `level ${i}: ${renderCriterion(c)}`),
    };
  }
  const critMap = crit && typeof crit === "object" && !Array.isArray(crit) ? crit : {};
  const [falseLabel, trueLabel] = resolveNoulLabels(q.labels);
  const falseCrit = critMap.false;
  const trueCrit = critMap.true;
  return {
    keys: [falseLabel, trueLabel],
    labels: [falseLabel, trueLabel],
    rendered: [
      `${falseLabel}: ${
        falseCrit !== null && falseCrit !== undefined && falseCrit !== ""
          ? renderCriterion(falseCrit)
          : "no, the statement does not hold"
      }`,
      `${trueLabel}: ${
        trueCrit !== null && trueCrit !== undefined && trueCrit !== ""
          ? renderCriterion(trueCrit)
          : "yes, the statement holds"
      }`,
    ],
  };
}

/**
 * Parse composer form fields into a Laya question object `{ t, ins, crit }`.
 */
export function parseQuestionForm(t, ins, criteriaText) {
  const type = String(t || "choice");
  const cleanIns = String(ins || "").trim();
  if (!cleanIns) {
    throw new Error("Enter a question / instruction.");
  }
  const lines = String(criteriaText || "")
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter(Boolean);

  if (type === "choice") {
    if (lines.length < 2) {
      throw new Error("Choice questions require at least 2 options (one per line, `key: description`).");
    }
    const crit = {};
    for (const line of lines) {
      const idx = line.indexOf(":");
      if (idx === -1) {
        crit[line] = "";
      } else {
        const k = line.slice(0, idx).trim();
        const v = line.slice(idx + 1).trim();
        if (!k) throw new Error(`Invalid option line: "${line}"`);
        crit[k] = v;
      }
    }
    if (Object.keys(crit).length < 2) {
      throw new Error("Choice questions require at least 2 distinct option keys.");
    }
    return { t: "choice", ins: cleanIns, crit };
  }

  if (type === "score") {
    if (lines.length < 2) {
      throw new Error("Score questions require at least 2 levels (one per line, low → high).");
    }
    return { t: "score", ins: cleanIns, crit: lines };
  }

  const crit = {};
  for (const line of lines) {
    const idx = line.indexOf(":");
    if (idx !== -1) {
      const k = line.slice(0, idx).trim().toLowerCase();
      const v = line.slice(idx + 1).trim();
      if (k === "false" || k === "true") crit[k] = v;
    }
  }
  return Object.keys(crit).length ? { t: "noul", ins: cleanIns, crit } : { t: "noul", ins: cleanIns };
}

/**
 * Parse composer state text: tries JSON object/array first, otherwise returns raw text.
 */
export function parseStateInput(stateText) {
  const raw = String(stateText ?? "").trim();
  if (!raw) {
    throw new Error("Enter a context / state (JSON or plain text).");
  }
  if (raw.startsWith("{") || raw.startsWith("[")) {
    try {
      return JSON.parse(raw);
    } catch (_) {
      return raw;
    }
  }
  return raw;
}

/**
 * Build `[CLS] <type> question: <ins> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] <state> [SEP]`.
 * Matches `train/laya/model.py:build_laya_sequence` exactly.
 */
export function buildLayaSequence(tok, state, q, opts = {}) {
  const metadata = opts.metadata || {};
  const special = metadata.special_token_ids || {};
  const maxLen = Number(opts.maxLen ?? metadata.max_seq_len ?? 1024);
  const headMaxLen = Number(opts.headMaxLen ?? metadata.head_max_len ?? 256);
  const maxMarkers = Number(opts.maxMarkers ?? metadata.max_markers ?? 32);
  const truncateLeft = Boolean(opts.truncateLeft ?? false);

  const maskTok = "[MASK]";
  const clsId = Number(special.cls_token_id ?? tok.tokenToId("[CLS]") ?? 50281);
  const sepId = Number(special.sep_token_id ?? tok.tokenToId("[SEP]") ?? 50282);
  const maskId = Number(special.mask_token_id ?? tok.tokenToId("[MASK]") ?? 50284);

  const rendered = renderOptions(q);
  const numOpts = rendered.rendered.length;
  if (numOpts < 1) throw new Error("At least 1 option is required.");
  if (numOpts > maxMarkers) {
    throw new Error(`Too many options (${numOpts}); max supported is ${maxMarkers}.`);
  }

  const order = Array.isArray(opts.optionOrder)
    ? opts.optionOrder
    : Array.from({ length: numOpts }, (_, i) => i);

  const ins = String(q.ins).replaceAll(maskTok, " ");
  let headIds = tok.encode(`${q.t} question: ${ins}`);

  let optIds = [];
  for (const i of order) {
    const optTokens = tok
      .encode(" " + rendered.rendered[i].replaceAll(maskTok, " "))
      .slice(0, 48);
    optIds.push([maskId, ...optTokens]);
  }

  let optLenSum = optIds.reduce((acc, o) => acc + o.length, 0);
  let optBudget = headMaxLen - optLenSum;
  if (optBudget < 16) {
    const per = Math.max(4, Math.floor((headMaxLen - 16) / Math.max(1, optIds.length)));
    optIds = optIds.map((o) => o.slice(0, per));
    optLenSum = optIds.reduce((acc, o) => acc + o.length, 0);
    optBudget = headMaxLen - optLenSum;
  }

  headIds = headIds.slice(0, Math.max(8, optBudget));
  let ids = [clsId, ...headIds, sepId];
  let markers = [];
  for (const o of optIds) {
    markers.push(ids.length);
    for (const tid of o) ids.push(tid);
  }
  ids.push(sepId);

  const room = Math.max(0, maxLen - ids.length - 1);
  const stateIds = tok.encode(serializeState(state).replaceAll(maskTok, " "));
  const st = truncateLeft
    ? stateIds.slice(Math.max(0, stateIds.length - room))
    : stateIds.slice(0, room);

  for (const tid of st) ids.push(tid);
  ids.push(sepId);
  if (ids.length > maxLen) ids = ids.slice(0, maxLen);
  markers = markers.filter((m) => m < maxLen);

  return { inputIds: ids, markers, options: rendered };
}

/**
 * Build additive `(1, 1, S, S)` attention biases (`0.0` attend, `-1e9` masked).
 */
export function buildLayaAttnBiases(seqLen, localWindow = 128) {
  const s = Math.max(1, Number(seqLen));
  const halfW = Math.floor(Number(localWindow) / 2);
  const n = s * s;
  const fullBias = new Float32Array(n); // all 0.0
  const slideBias = new Float32Array(n);
  if (s > halfW + 1) {
    for (let i = 0; i < s; i += 1) {
      const row = i * s;
      for (let j = 0; j < s; j += 1) {
        if (Math.abs(i - j) > halfW) {
          slideBias[row + j] = -1e9;
        }
      }
    }
  }
  return { fullBias, slideBias };
}

export function tempBucket(qtype, numOptions) {
  const qt = Number(qtype);
  const k = Number(numOptions);
  if (qt === QTYPES.noul) return "noul:2";
  if (qt === QTYPES.score) return "score:3-5";
  if (k <= 2) return "choice:2";
  if (k <= 5) return "choice:3-5";
  if (k <= 10) return "choice:6-10";
  return "choice:11+";
}

export function resolveTemperature(qtype, numOptions, metadata = {}) {
  const bucket = tempBucket(qtype, numOptions);
  const byOpt = metadata.temperature_by_options || {};
  const perType = metadata.temperature || [];
  let t = 1.0;
  if (Object.prototype.hasOwnProperty.call(byOpt, bucket)) {
    t = Number(byOpt[bucket]);
  } else if (Number.isFinite(Number(perType[Number(qtype)]))) {
    t = Number(perType[Number(qtype)]);
  }
  return { temperature: Math.max(1e-3, t), bucket };
}

function softmax(arr) {
  let maxVal = -Infinity;
  for (let i = 0; i < arr.length; i += 1) {
    if (arr[i] > maxVal) maxVal = arr[i];
  }
  const exps = new Float32Array(arr.length);
  let sum = 0;
  for (let i = 0; i < arr.length; i += 1) {
    const e = Math.exp(arr[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < exps.length; i += 1) exps[i] *= inv;
  return exps;
}

export function calibratedProbs(logits, qtype, numOptions, metadata = {}) {
  const { temperature, bucket } = resolveTemperature(qtype, numOptions, metadata);
  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i += 1) {
    scaled[i] = Number(logits[i]) / temperature;
  }
  return { probs: softmax(scaled), temperature, bucket };
}

/**
 * Compute the 4 confidence features consumed by `act_head`:
 * `[top1, top1 - top2, normalized_entropy, max(2, M) / 255.0]`.
 */
export function computeActFeatures(logits) {
  const p = softmax(logits);
  const k = Math.max(2, logits.length);
  let entSum = 0;
  for (let i = 0; i < p.length; i += 1) {
    entSum += p[i] * Math.log(Math.max(p[i], 1e-9));
  }
  const normEntropy = -entSum / Math.log(k);
  const sorted = Array.from(p).sort((a, b) => b - a);
  const top1 = sorted[0] ?? 0;
  const top2 = sorted.length >= 2 ? sorted[1] : 0;
  return new Float32Array([top1, top1 - top2, normEntropy, k / 255.0]);
}

/**
 * Run both `decide` and `act_score` functions on a loaded `KiriBundleSession`.
 */
export async function runLayaDecision(bundle, tokenizer, stateInput, q) {
  const metadata = bundle.metadata || {};
  const d = Number(metadata.hidden_size ?? 1024);
  const localWindow = Number(metadata.local_attention ?? 128);
  const qt = QTYPES[String(q.t)];
  if (qt === undefined) {
    throw new Error(`Unknown question type '${q.t}'`);
  }

  const { inputIds, markers, options } = buildLayaSequence(tokenizer, stateInput, q, { metadata });
  const s = inputIds.length;
  const m = markers.length;
  const { fullBias, slideBias } = buildLayaAttnBiases(s, localWindow);

  const markerIdx = new BigInt64Array(m * d);
  for (let mi = 0; mi < m; mi += 1) {
    const pos = BigInt(markers[mi]);
    markerIdx.fill(pos, mi * d, (mi + 1) * d);
  }

  const t0 = performance.now();
  const decideOut = await bundle.call("decide", {
    input_ids: { data: BigInt64Array.from(inputIds, BigInt), shape: [1, s] },
    full_bias: { data: fullBias, shape: [1, 1, s, s] },
    slide_bias: { data: slideBias, shape: [1, 1, s, s] },
    qtype: { data: BigInt64Array.from([BigInt(qt)]), shape: [1] },
    marker_idx: { data: markerIdx, shape: [1, m, d] },
  });
  const t1 = performance.now();

  const rawLogits = decideOut.option_logits?.data ?? decideOut.option_logits;
  const rawCls = decideOut.pooled_cls?.data ?? decideOut.pooled_cls;
  const logits = Float32Array.from(Array.from(rawLogits).slice(0, m));
  const pooledCls = Float32Array.from(Array.from(rawCls).slice(0, d));

  const { probs, temperature, bucket } = calibratedProbs(logits, qt, m, metadata);
  const actFeats = computeActFeatures(logits);
  const actInput = new Float32Array(d + 4);
  actInput.set(pooledCls, 0);
  actInput.set(actFeats, d);

  const t2 = performance.now();
  const actOut = await bundle.call("act_score", {
    act_input: { data: actInput, shape: [1, d + 4] },
  });
  const t3 = performance.now();

  const rawAct = actOut.act_logits?.data ?? actOut.act_logits;
  const actLogits = Float32Array.from(Array.from(rawAct).slice(0, 2));
  const actSoft = softmax(actLogits);

  let bestIndex = 0;
  for (let i = 1; i < probs.length; i += 1) {
    if (probs[i] > probs[bestIndex]) bestIndex = i;
  }

  return {
    qtype: q.t,
    options,
    logits: Array.from(logits),
    probs: Array.from(probs),
    temperature,
    bucket,
    bestIndex,
    actLogits: Array.from(actLogits),
    actFeats: Array.from(actFeats),
    actProbs: {
      act: actSoft[0] ?? 0,
      escalate: actSoft[1] ?? 0,
    },
    seqLen: s,
    numMarkers: m,
    markers,
    tokenIds: inputIds,
    decideMs: t1 - t0,
    actMs: t3 - t2,
    totalMs: t3 - t0,
  };
}
