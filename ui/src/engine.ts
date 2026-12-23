// The static build calculates sizes and cache keys from the actual release bytes.
type Asset = { name: string; size: number; hash: string };
declare const __ENGINE_ASSETS__: [Asset, Asset];
export type Stage = {
  title: string;
  detail: string;
  done?: number;
  total?: number;
  eta?: number;
};
export type Report = (stage: Stage) => void;
const cacheName = "visionflow-engine-v1";
const idleMs = 5 * 60 * 1000;
let active: Worker | undefined;
let idleTimer: number | undefined;

export function releaseEngine(keep: boolean) {
  window.clearTimeout(idleTimer);
  if (keep) {
    idleTimer = window.setTimeout(() => releaseEngine(false), idleMs);
  } else {
    active?.terminate();
    active = undefined;
  }
}
window.addEventListener("pagehide", () => releaseEngine(false));

async function valid(data: Uint8Array, asset: Asset) {
  if (data.byteLength !== asset.size) return false;
  const digest = await crypto.subtle.digest(
    "SHA-256",
    data as Uint8Array<ArrayBuffer>,
  );
  return (
    Array.from(new Uint8Array(digest), (v) =>
      v.toString(16).padStart(2, "0"),
    ).join("") === asset.hash
  );
}
const mib = (n: number) => (n / 1048576).toFixed(1);
async function loadAssets(parent: AbortSignal, report: Report) {
  const controller = new AbortController();
  const stop = () => controller.abort();
  parent.addEventListener("abort", stop, { once: true });
  const assets = __ENGINE_ASSETS__;
  const total = assets[0].size + assets[1].size;
  const loaded = [0, 0];
  let hits = 0,
    received = 0,
    prior = -1;
  const start = performance.now();
  function update() {
    const done = loaded[0] + loaded[1];
    const pct = Math.floor((100 * done) / total);
    if (prior === pct) return;
    prior = pct;
    const elapsed = (performance.now() - start) / 1000;
    report({
      title:
        done === total
          ? "Checking model and runtime"
          : "Loading model and runtime",
      detail: mib(done) + " / " + mib(total) + " MiB · " + pct + "%",
      done: pct,
      total: 100,
      eta:
        elapsed > 1 && received > 0
          ? (elapsed * (total - done)) / received
          : undefined,
    });
  }
  async function read(asset: Asset, index: number, cache?: Cache) {
    const path = new URL(asset.name, document.baseURI);
    const key = path.href + "?sha256=" + asset.hash;
    const local = await cache?.match(key).catch(() => undefined);
    if (local) {
      const bytes = await local
        .arrayBuffer()
        .then((b) => new Uint8Array(b))
        .catch(() => undefined);
      if (bytes && (await valid(bytes, asset))) {
        hits++;
        loaded[index] = asset.size;
        update();
        return bytes;
      }
    }
    let timer = window.setTimeout(stop, 60000);
    try {
      const res = await fetch(path, { signal: controller.signal });
      if (!res.ok || !res.body) throw Error();
      const reader = res.body.getReader();
      const bytes = new Uint8Array(asset.size);
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        window.clearTimeout(timer);
        timer = window.setTimeout(stop, 60000);
        bytes.set(value, loaded[index]);
        loaded[index] += value.length;
        received += value.length;
        update();
      }
      if (!(await valid(bytes, asset))) throw Error();
      // A private window or full cache must not block inference.
      if (cache) await cache.put(key, new Response(bytes)).catch(() => {});
      return bytes;
    } finally {
      window.clearTimeout(timer);
    }
  }
  try {
    report({
      title: "Checking device cache",
      detail: "YOLOv8n and WebAssembly",
    });
    let cache: Cache | undefined;
    try {
      cache = await window.caches.open(cacheName);
    } catch {
      /* Storage disabled */
    }
    parent.throwIfAborted();
    const [model, wasm] = await Promise.all(
      assets.map((asset, i) => read(asset, i, cache)),
    );
    return { model, wasm, hits };
  } catch {
    stop();
    throw Error(
      "Model download failed or was incomplete. Check your connection and try again.",
    );
  } finally {
    parent.removeEventListener("abort", stop);
  }
}

export async function prepare(signal: AbortSignal, report: Report) {
  window.clearTimeout(idleTimer);
  if (active) {
    report({
      title: "Reusing live detector",
      detail: "Resetting tracks for this run",
    });
    return { worker: active, mode: "session", payload: {}, transfer: [] };
  }
  const { model, wasm, hits } = await loadAssets(signal, report);
  signal.throwIfAborted();
  report({
    title: "Starting WebAssembly",
    detail: "Initializing YOLOv8n on this device",
  });
  active = new Worker("./infer.mjs?v=3", { type: "module" });
  return {
    worker: active,
    mode: hits === 2 ? "cache" : hits === 1 ? "partial" : "fetch",
    payload: { model, wasm },
    transfer: [model.buffer, wasm.buffer],
  };
}
