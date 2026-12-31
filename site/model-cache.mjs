// Only publish a version once all three files of a working model are readable.
const CACHE_NAME = "kiri-runtime-models-v2";
const FILES = ["kiri_graph.json", "tokenizer.json", "model.safetensors"];

export async function clearModelCache() {
  if (typeof caches !== "undefined") {
    await Promise.all([caches.delete(CACHE_NAME), caches.delete("kiri-runtime-models-v1")]);
  }
}

async function readWeights(response, progress) {
  const size = Number(response.headers.get("content-length"));
  if (!response.body || !size || response.headers.get("content-encoding")) {
    return response.arrayBuffer();
  }
  const bytes = new Uint8Array(size);
  const reader = response.body.getReader();
  let received = 0;
  let lastUpdate = 0;
  const start = performance.now();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes.set(value, received);
      received += value.byteLength;
      const now = performance.now();
      if (now - lastUpdate > 100 || received === size) {
        progress(received, size, now - start);
        lastUpdate = now;
      }
    }
    if (received !== size) throw new Error("Incomplete model.safetensors");
    return bytes.buffer;
  } finally {
    reader.releaseLock();
  }
}

function snapshotKeys(base, version) {
  return FILES.map(name => `${base}/${name}?kiri-version=${encodeURIComponent(version)}`);
}

function bundle(buffers, cache) {
  const json = buf => JSON.parse(new TextDecoder().decode(buf));
  return { graph: json(buffers[0]), tokenizer: json(buffers[1]), weights: buffers[2], cache };
}

async function readSnapshot(cache, base, snapshot) {
  try {
    const keys = snapshotKeys(base, snapshot.version);
    const buffers = [];
    for (const [i, key] of keys.entries()) {
      const response = await cache.match(key);
      if (!response?.ok) return null;
      const buf = await response.arrayBuffer();
      if (buf.byteLength !== snapshot.sizes[i]) return null;
      buffers.push(buf);
    }
    return bundle(buffers, async () => snapshot.version);
  } catch {
    return null;
  }
}

// Feed Cache.put bounded views. Response(ArrayBuffer) would copy the whole model.
function cacheResponse(buffer) {
  let offset = 0;
  const stream = new ReadableStream({
    pull(controller) {
      const length = Math.min(1 << 20, buffer.byteLength - offset);
      controller.enqueue(new Uint8Array(buffer, offset, length));
      offset += length;
      if (offset === buffer.byteLength) controller.close();
    },
  });
  return new Response(stream, { headers: { "Content-Length": String(buffer.byteLength) } });
}

async function saveSnapshot(cache, base, index, previous, buffers, revision, validators) {
  if (!cache) return null;
  const version = `${revision || "snapshot"}-${crypto.randomUUID()}`;
  const keys = snapshotKeys(base, version);
  const sizes = buffers.map(buf => buf.byteLength);
  try {
    for (const [i, key] of keys.entries()) {
      await cache.put(key, cacheResponse(buffers[i]));
      const response = await cache.match(key);
      if (!response?.ok || !response.body) throw new Error("Missing cached model file");
      // Blob readback checks the full body without another JS ArrayBuffer.
      if ((await response.blob()).size !== sizes[i]) throw new Error("Incomplete cached model file");
    }
    const snapshot = { version, revision, validators, sizes };
    await cache.put(index, new Response(JSON.stringify(snapshot)));
    const saved = await cache.match(index);
    if ((await saved?.json())?.version !== version) return null;
  } catch {
    await Promise.allSettled(keys.map(key => cache.delete(key)));
    return null;
  }
  if (previous) {
    await Promise.allSettled(snapshotKeys(base, previous.version).map(key => cache.delete(key)));
  }
  return version;
}

async function fetchFile(url, method = "GET") {
  const response = await fetch(url, { cache: "no-cache", method });
  if (!response.ok) throw new Error(`HTTP ${response.status} while fetching ${url}`);
  return response;
}

export async function fetchModel(base, progress, reuseVersion, onInvalidCache) {
  const index = `${base}/kiri-cache.json`;
  let cache, previous;
  try {
    cache = await caches.open(CACHE_NAME);
    previous = await (await cache.match(index))?.json();
  } catch {
    // Private browsing, no Cache API, or unreadable index.
  }
  const restore = async () => {
    const model = await readSnapshot(cache, base, previous);
    if (!model) onInvalidCache?.(previous.version);
    return model;
  };
  if (reuseVersion && previous?.version === reuseVersion) {
    const cached = await restore();
    if (cached) return cached;
  }

  let graph;
  try {
    graph = await fetchFile(`${base}/${FILES[0]}`);
  } catch (err) {
    const cached = previous && reuseVersion === undefined && await restore();
    if (cached) return cached;
    throw err;
  }
  // Hugging Face exposes a commit for the graph. Pin the other files to it.
  const revision = graph.headers.get("x-repo-commit");
  const pinned = revision && /^[0-9a-f]{40}$/i.test(revision)
    ? base.replace(/\/resolve\/[^/]+$/, `/resolve/${revision}`) : base;
  const tag = response => response.headers.get("etag");
  let unchanged = revision && revision === previous?.revision;
  if (!revision && previous?.validators?.every(Boolean) && tag(graph) === previous.validators[0]) {
    try {
      const heads = await Promise.all(FILES.slice(1).map(name => fetchFile(`${base}/${name}`, "HEAD")));
      unchanged = heads.every((head, i) => tag(head) === previous.validators[i + 1]);
    } catch {
      // The server does not support validators. Refresh the entire snapshot.
    }
  }
  if (unchanged) {
    const cached = await restore();
    if (cached) {
      await graph.body?.cancel();
      return cached;
    }
  }
  const validators = [tag(graph)];
  const buffers = [await graph.arrayBuffer()];
  for (const name of FILES.slice(1)) {
    const response = await fetchFile(`${pinned}/${name}`);
    const commit = response.headers.get("x-repo-commit");
    if (revision && commit && revision !== commit) throw new Error("Inconsistent bundle revisions");
    validators.push(tag(response));
    buffers.push(name === FILES[2] ? await readWeights(response, progress) : await response.arrayBuffer());
  }
  return bundle(buffers, () => saveSnapshot(cache, base, index, previous, buffers, revision, validators));
}
