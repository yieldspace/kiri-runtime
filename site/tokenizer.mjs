/**
 * Zero-dependency Hugging Face `tokenizer.json` Byte-Level BPE tokenizer for browser ES Modules.
 * Supports Qwen2/Qwen3 vocabularies, added special tokens, ChatML formatting,
 * and incremental streaming UTF-8 decoding (handling multi-byte CJK/emoji tokens cleanly).
 */

function buildByteUnicodeMaps() {
  const bs = [];
  for (let i = 33; i <= 126; i += 1) bs.push(i);
  for (let i = 161; i <= 172; i += 1) bs.push(i);
  for (let i = 174; i <= 255; i += 1) bs.push(i);

  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b += 1) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n += 1;
    }
  }

  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i += 1) {
    const ch = String.fromCodePoint(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR, charToByte: CHAR_TO_BYTE } = buildByteUnicodeMaps();

// Qwen2/Qwen3 Split + ByteLevel. Use Unicode White_Space (including
// U+0085, excluding BOM) instead of ECMAScript's built-in \s.
const QWEN_SPLIT = String.raw`(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`;
const QWEN_PRETOKEN_RE = new RegExp(
  QWEN_SPLIT.replace("(?i:", "(?:").replaceAll("\\s", "\\p{White_Space}").replace("\\S", "\\P{White_Space}"),
  "giu"
);

// GPT-2 / ModernBERT ByteLevel regex (HF `ByteLevel(use_regex=true)`).
const GPT2_BYTELEVEL_RE = new RegExp(
  String.raw`'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\p{White_Space}\p{L}\p{N}]+|\p{White_Space}+(?!\P{White_Space})|\p{White_Space}+`,
  "gu"
);

function validateTokenizer({ model, normalizer, decoder, pre_tokenizer: pre }) {
  if ((model.type ?? "BPE") !== "BPE" || model.dropout || model.byte_fallback ||
      model.continuing_subword_prefix || model.end_of_word_suffix || model.ignore_merges ||
      (decoder && decoder.type !== "ByteLevel")) {
    throw new Error("Expected a ByteLevel BPE tokenizer");
  }
  if (normalizer && normalizer.type !== "NFC") {
    throw new Error("Only NFC or no normalization is supported");
  }
  if (pre === undefined) {
    // Vocab-only fixtures default to the Qwen split.
    return { preTokenRe: QWEN_PRETOKEN_RE, addPrefixSpace: false };
  }
  if (pre?.type === "ByteLevel" && pre.use_regex === true) {
    return {
      preTokenRe: GPT2_BYTELEVEL_RE,
      addPrefixSpace: Boolean(pre.add_prefix_space),
    };
  }
  const [split, byte] = pre?.pretokenizers ?? [];
  const pattern = (split?.pattern?.Regex ?? "").replaceAll("?+", "?").replaceAll("++", "+")
    .replace("\\s*[\\r\\n]|", "\\s*[\\r\\n]+|");
  if (pre?.type !== "Sequence" || pre.pretokenizers?.length !== 2 ||
      split?.type !== "Split" || split.behavior !== "Isolated" || split.invert || pattern !== QWEN_SPLIT ||
      byte?.type !== "ByteLevel" || byte.add_prefix_space !== false || byte.use_regex !== false) {
    throw new Error("Unsupported ByteLevel BPE pre_tokenizer settings");
  }
  return { preTokenRe: QWEN_PRETOKEN_RE, addPrefixSpace: false };
}

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class ByteLevelBPETokenizer {
  constructor(json) {
    if (!json || typeof json !== "object" || !json.model || !json.model.vocab) {
      throw new Error("Invalid Hugging Face tokenizer.json format");
    }

    const { preTokenRe, addPrefixSpace } = validateTokenizer(json);
    this._preTokenRe = preTokenRe;
    this._addPrefixSpace = addPrefixSpace;
    this._nfc = Boolean(json.normalizer);
    this._encoder = new Map();
    this._decoder = new Map();
    for (const [tok, id] of Object.entries(json.model.vocab)) {
      const numId = Number(id);
      this._encoder.set(tok, numId);
      this._decoder.set(numId, tok);
    }

    this._specialTokenSet = new Set();
    this._addedTokenEntries = [];
    if (Array.isArray(json.added_tokens)) {
      for (const entry of json.added_tokens) {
        if (typeof entry?.content !== "string" || !entry.content || entry.single_word) {
          throw new Error("Unsupported added token");
        }
        const numId = Number(entry.id);
        this._encoder.set(entry.content, numId);
        this._decoder.set(numId, entry.content);
        this._addedTokenEntries.push({
          content: entry.content,
          id: numId,
          lstrip: Boolean(entry.lstrip),
          rstrip: Boolean(entry.rstrip),
        });
        if (entry.special) {
          this._specialTokenSet.add(numId);
        }
      }
    }

    // Match longest added tokens first (honoring lstrip/rstrip whitespace consumption).
    this._addedTokenEntries.sort((a, b) => b.content.length - a.content.length);
    this._addedTokenByContent = new Map(this._addedTokenEntries.map((e) => [e.content, e.id]));
    this._specialRe =
      this._addedTokenEntries.length > 0
        ? new RegExp(
            this._addedTokenEntries
              .map((e) => `${e.lstrip ? "\\s*" : ""}(${escapeRegex(e.content)})${e.rstrip ? "\\s*" : ""}`)
              .join("|"),
            "g"
          )
        : null;

    this._bpeRanks = new Map();
    const merges = Array.isArray(json.model.merges) ? json.model.merges : [];
    for (let i = 0; i < merges.length; i += 1) {
      const m = merges[i];
      const key = Array.isArray(m) ? `${m[0]}\u0000${m[1]}` : String(m).replace(" ", "\u0000");
      this._bpeRanks.set(key, i);
    }

    this._cache = new Map();
    this._utf8Encoder = new TextEncoder();
    this.vocabSize = this._decoder.size;
  }

  static fromJSON(jsonOrText) {
    const obj = typeof jsonOrText === "string" ? JSON.parse(jsonOrText) : jsonOrText;
    return new ByteLevelBPETokenizer(obj);
  }

  tokenToId(token) {
    return this._encoder.has(token) ? this._encoder.get(token) : null;
  }

  isSpecial(id) {
    return this._specialTokenSet.has(Number(id));
  }

  _bpe(token) {
    const cached = this._cache.get(token);
    if (cached !== undefined) return cached;

    let word = Array.from(token);
    if (word.length <= 1) {
      this._cache.set(token, word);
      return word;
    }

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestPairA = null;
      let bestPairB = null;

      for (let i = 0; i < word.length - 1; i += 1) {
        const rank = this._bpeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestPairA = word[i];
          bestPairB = word[i + 1];
        }
      }

      if (bestPairA === null) break;

      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestPairA && word[i + 1] === bestPairB) {
          next.push(bestPairA + bestPairB);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this._cache.size < 65536) {
      this._cache.set(token, word);
    }
    return word;
  }

  _encodePlainChunk(chunk, outIds) {
    if (!chunk) return;
    let text = this._nfc ? chunk.normalize("NFC") : chunk;
    if (this._addPrefixSpace && !text.startsWith(" ")) {
      text = ` ${text}`;
    }
    const matches = text.match(this._preTokenRe);
    if (!matches) return;

    for (const piece of matches) {
      const bytes = this._utf8Encoder.encode(piece);
      let byteStr = "";
      for (let i = 0; i < bytes.length; i += 1) {
        byteStr += BYTE_TO_CHAR[bytes[i]];
      }
      const bpeTokens = this._bpe(byteStr);
      for (const bt of bpeTokens) {
        const id = this._encoder.get(bt);
        if (id === undefined) throw new Error(`BPE token missing from vocabulary: ${bt}`);
        outIds.push(id);
      }
    }
  }

  encode(text) {
    const str = this._nfc ? String(text ?? "").normalize("NFC") : String(text ?? "");
    const ids = [];
    if (!str) return ids;

    if (!this._specialRe) {
      this._encodePlainChunk(str, ids);
      return ids;
    }

    this._specialRe.lastIndex = 0;
    let lastIdx = 0;
    let match;
    while ((match = this._specialRe.exec(str)) !== null) {
      if (match.index > lastIdx) {
        this._encodePlainChunk(str.slice(lastIdx, match.index), ids);
      }
      let matchedContent = match[0];
      for (let g = 1; g < match.length; g += 1) {
        if (match[g] !== undefined) {
          matchedContent = match[g];
          break;
        }
      }
      const spId = this._addedTokenByContent.get(matchedContent);
      if (spId !== undefined) {
        ids.push(spId);
      }
      lastIdx = match.index + match[0].length;
    }
    if (lastIdx < str.length) {
      this._encodePlainChunk(str.slice(lastIdx), ids);
    }
    return ids;
  }

  decode(ids, { skipSpecialTokens = true } = {}) {
    const stream = this.createStreamDecoder({ skipSpecialTokens });
    return Array.from(ids, stream.push).join("") + stream.flush();
  }

  createStreamDecoder({ skipSpecialTokens = false } = {}) {
    const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
    return {
      push: (rawId) => {
        const id = Number(rawId);
        const tok = this._decoder.get(id);
        if (tok === undefined) throw new Error(`Unknown token ID ${id}`);
        if (skipSpecialTokens && this.isSpecial(id)) return "";
        const bytes = new Uint8Array(tok.length);
        for (let i = 0; i < tok.length; i++) {
          const b = CHAR_TO_BYTE.get(tok[i]);
          if (b === undefined) return decoder.decode(this._utf8Encoder.encode(tok), { stream: true });
          bytes[i] = b;
        }
        return decoder.decode(bytes, { stream: true });
      },
      flush: () => decoder.decode(),
    };
  }
}

/**
 * Format chat history into Qwen3 ChatML with Thinking Mode toggle.
 */
export function formatQwen3ChatML(messages, { systemPrompt = "", enableThinking = true } = {}) {
  let prompt = "";
  if (systemPrompt && systemPrompt.trim()) {
    prompt += `<|im_start|>system\n${systemPrompt.trim()}<|im_end|>\n`;
  }
  for (const msg of messages) {
    const role = msg.role === "assistant" ? "assistant" : "user";
    prompt += `<|im_start|>${role}\n${msg.content}<|im_end|>\n`;
  }
  if (enableThinking) {
    prompt += "<|im_start|>assistant\n";
  } else {
    prompt += "<|im_start|>assistant\n<think>\n\n</think>\n\n";
  }
  return prompt;
}
