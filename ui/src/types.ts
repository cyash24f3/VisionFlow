export const classes = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "bus",
  "truck",
];
export const defaults = {
  track_iou: 0.2,
  max_missing: 5,
  line: 0.5,
  confidence: 0.3,
  size: 416,
  band: 6,
  classes,
  two_stage: false,
};
export type Config = typeof defaults;
export type Crossing = {
  frame: number;
  time_s: number;
  track_id: number;
  class: string;
  direction: string;
  confidence: number;
};
export type Metrics = {
  source: { fps: number; height: number; width: number };
  processing_fps: number;
  frames_processed: number;
  processing_s: number;
  warmup_ms: number;
  detector_p50_ms: number;
  detector_p95_ms: number;
  output: string;
  left_to_right: number;
  right_to_left: number;
  crossings: number;
  crossing_tracks: number;
  track_ids: number;
  backend: string;
  accuracy: string;
};
export type Item = {
  id: string;
  status: string;
  name: string;
  settings: Config;
  created: string;
  done: number;
  total: number;
  error?: string;
};
export type Run = Item & { metrics?: Metrics };
export async function api(path: string, options?: RequestInit) {
  // A sleeping server may respond at the proxy before Uvicorn starts.
  // Never replay a submission or mutation.
  const safe = !options?.method || options.method === "GET";
  let res = await fetch(path, options);
  for (const delay of [1000, 2000, 4000, 8000, 12000, 15000, 15000]) {
    if (!safe || ![502, 503, 504].includes(res.status)) break;
    await new Promise((resolve) => setTimeout(resolve, delay));
    options?.signal?.throwIfAborted();
    res = await fetch(path, options);
  }
  if (!res.ok) {
    if ([502, 503, 504].includes(res.status))
      throw Error(
        safe
          ? "Server unavailable. Reconnect or use the browser demo."
          : "Server interrupted. Check run history before trying again.",
      );
    const detail = (await res.json().catch(() => null))?.detail;
    throw Error(
      typeof detail === "string"
        ? detail
        : res.status === 422
          ? "Check the input format and settings."
          : "Request failed. Check the server.",
    );
  }
  if (res.status === 204) return;
  return res.json();
}
export function stamp(t: number, fine = false) {
  const s = Math.round(t * 100);
  return (
    String(Math.floor(s / 6000)).padStart(2, "0") +
    ":" +
    String(Math.floor(s / 100) % 60).padStart(2, "0") +
    (fine ? "." + String(s % 100).padStart(2, "0") : "")
  );
}

export async function createRun(file: File | undefined, config: Config) {
  const body = new FormData();
  const clip = file ?? (await (await fetch("/sample.mp4")).blob());
  body.append("file", clip, file?.name || "ljubljana.mp4");
  body.append("settings", JSON.stringify(config));
  return (await api("/api/runs", { method: "POST", body })).id as string;
}

export async function resumeUpload(
  file: File,
  settings: Config,
  report: (offset: number) => void,
) {
  const digest = await crypto.subtle.digest(
    "SHA-256",
    await file.arrayBuffer(),
  );
  const sha256 = Array.from(new Uint8Array(digest), (n) =>
    n.toString(16).padStart(2, "0"),
  ).join("");
  const { id, chunk, offset } = await api("/api/uploads", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      name: file.name.slice(0, 100),
      size: file.size,
      sha256,
      settings,
    }),
  });
  const base = "/api/uploads/" + id;
  for (let cursor = offset; cursor < file.size;) {
    report(cursor);
    const part = await api(base + "/parts?offset=" + cursor, {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: file.slice(cursor, cursor + chunk),
    });
    cursor = part.offset;
  }
  report(file.size);
  return (await api(base + "/finish", { method: "POST" })).id as string;
}
