export const classes = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "bus",
  "truck",
];
export const defaults = {
  line: 0.5,
  confidence: 0.3,
  size: 416,
  band: 6,
  classes,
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
  const res = await fetch(path, options);
  if (!res.ok) {
    const detail = (await res.json().catch(() => null))?.detail;
    throw Error(
      typeof detail === "string"
        ? detail
        : res.status === 422
          ? "Check the input format and settings."
          : "Request failed. Check the local server.",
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
