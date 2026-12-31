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

// GPT-4 / Qwen2 / Qwen3 ByteLevel pre-tokenization pattern (JS-compatible Unicode regex)
const QWEN_PRETOKEN_RE =
  /'(?:[sS]|[tT]|[rR][eE]|[vV][eE]|[mM]|[lL][lL]|[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

function escapeRegex(str) {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class ByteLevelBPETokenizer {
  constructor(json) {
    if (!json || typeof json !== "object" || !json.model || !json.model.vocab) {
      throw new Error("Invalid Hugging Face tokenizer.json format");
    }

    this._encoder = new Map();
    this._decoder = new Map();
    for (const [tok, id] of Object.entries(json.model.vocab)) {
      const numId = Number(id);
      this._encoder.set(tok, numId);
      this._decoder.set(numId, tok);
    }

    this._specialTokenSet = new Set();
    this._specialStrings = [];
    if (Array.isArray(json.added_tokens)) {
      for (const entry of json.added_tokens) {
        if (!entry || typeof entry.content !== "string") continue;
        const numId = Number(entry.id);
        this._encoder.set(entry.content, numId);
        this._decoder.set(numId, entry.content);
        this._specialStrings.push(entry.content);
        if (entry.special) {
          this._specialTokenSet.add(numId);
        }
      }
    }

    // Match longest special tokens first
    this._specialStrings.sort((a, b) => b.length - a.length);
    this._specialRe =
      this._specialStrings.length > 0
        ? new RegExp(`(${this._specialStrings.map(escapeRegex).join("|")})`, "g")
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
    this._utf8Decoder = new TextDecoder("utf-8", { fatal: false });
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
    const matches = chunk.match(QWEN_PRETOKEN_RE);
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
        if (id !== undefined) {
          outIds.push(id);
        }
      }
    }
  }

  encode(text) {
    const str = String(text ?? "");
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
      const spId = this._encoder.get(match[0]);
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
    const byteChunks = [];
    let totalBytes = 0;
    const textParts = [];

    const flushBytes = () => {
      if (totalBytes === 0) return;
      const merged = new Uint8Array(totalBytes);
      let off = 0;
      for (const b of byteChunks) {
        merged.set(b, off);
        off += b.length;
      }
      textParts.push(this._utf8Decoder.decode(merged));
      byteChunks.length = 0;
      totalBytes = 0;
    };

    for (const rawId of ids) {
      const id = Number(rawId);
      const tok = this._decoder.get(id);
      if (tok === undefined) continue;
      if (this._specialTokenSet.has(id)) {
        if (!skipSpecialTokens) {
          flushBytes();
          textParts.push(tok);
        }
        continue;
      }
      const arr = [];
      for (const ch of tok) {
        const b = CHAR_TO_BYTE.get(ch);
        if (b !== undefined) {
          arr.push(b);
        }
      }
      if (arr.length > 0) {
        const u8 = Uint8Array.from(arr);
        byteChunks.push(u8);
        totalBytes += u8.length;
      } else {
        flushBytes();
        textParts.push(tok);
      }
    }
    flushBytes();
    return textParts.join("");
  }

  createStreamDecoder({ skipSpecialTokens = false } = {}) {
    const decoder = new TextDecoder("utf-8", { fatal: false });
    return {
      push: (rawId) => {
        const id = Number(rawId);
        const tok = this._decoder.get(id);
        if (tok === undefined) return "";
        if (this._specialTokenSet.has(id)) {
          const flushed = decoder.decode(new Uint8Array(0), { stream: false });
          return skipSpecialTokens ? flushed : flushed + tok;
        }
        const bytes = [];
        for (const ch of tok) {
          const b = CHAR_TO_BYTE.get(ch);
          if (b !== undefined) bytes.push(b);
        }
        if (bytes.length === 0) {
          return decoder.decode(new Uint8Array(0), { stream: false }) + tok;
        }
        return decoder.decode(Uint8Array.from(bytes), { stream: true });
      },
      flush: () => decoder.decode(new Uint8Array(0), { stream: false }),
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
