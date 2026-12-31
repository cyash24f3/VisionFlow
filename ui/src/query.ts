import type { Crossing } from "./types";
import { stamp } from "./types";
import type { ReportMetrics } from "./analysis";

export type Evidence = {
  frame: number;
  time_s: number;
  timestamp: string;
  label: string;
  direction: string | null;
  track_id: number | null;
  confidence: number | null;
  reason: string;
};

export type QueryAnswer = {
  question: string;
  mode: "structured" | "vlm";
  model: string | null;
  intent?: string;
  answer: string;
  matched_events: number;
  evidence: Evidence[];
  vlm_available?: boolean;
  vlm_fallback?: boolean;
};

const CLASS_ALIASES: Record<string, string[]> = {
  person: ["person", "people", "pedestrian", "pedestrians", "walker", "walkers", "human", "humans"],
  bicycle: ["bicycle", "bicycles", "bike", "bikes", "cyclist", "cyclists"],
  car: ["car", "cars", "auto", "autos", "sedan", "sedans"],
  motorcycle: ["motorcycle", "motorcycles", "motorbike", "motorbikes", "scooter", "scooters"],
  bus: ["bus", "buses", "coach"],
  truck: ["truck", "trucks", "lorry", "lorries", "van", "vans"],
};
const VEHICLES = ["car", "bus", "truck", "motorcycle", "bicycle"];
const VISUAL_HINTS = [
  "color",
  "colour",
  "wearing",
  "clothes",
  "jacket",
  "weather",
  "street",
  "scene",
  "describe",
  "look like",
  "looks like",
  "background",
  "lighting",
  "what is in",
  "what's in",
];

function parseTimeToken(raw: string): number {
  const clean = raw.trim().toLowerCase().replace(/s$/, "");
  if (clean.includes(":")) {
    const [m, s] = clean.split(":");
    return Number(m) * 60 + Number(s);
  }
  return Number(clean);
}

function extractWindow(text: string, duration: number): [number | null, number | null] {
  const t = "(?:\\d+:\\d{1,2}(?:\\.\\d+)?|\\d+(?:\\.\\d+)?\\s*(?:s|sec|secs|second|seconds)?)";
  let m = text.match(new RegExp(`\\b(?:between|from)\\s+(${t})\\s+(?:and|to|-)\\s+(${t})\\b`));
  if (m) {
    const a = parseTimeToken(m[1]),
      b = parseTimeToken(m[2]);
    return [Math.min(a, b), Math.max(a, b)];
  }
  m = text.match(/\bfirst\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b/);
  if (m) return [0, Number(m[1])];
  m = text.match(/\blast\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)\b/);
  if (m && duration > 0) return [Math.max(0, duration - Number(m[1])), duration];
  m = text.match(new RegExp(`\\b(?:after|since)\\s+(${t})\\b`));
  if (m) return [parseTimeToken(m[1]), null];
  m = text.match(new RegExp(`\\b(?:before|until)\\s+(${t})\\b`));
  if (m) return [null, parseTimeToken(m[1])];
  m = text.match(new RegExp(`\\b(?:around|near|at)\\s+(${t})\\b`));
  if (m) {
    const c = parseTimeToken(m[1]);
    return [Math.max(0, c - 1.5), c + 1.5];
  }
  return [null, null];
}

function citeEvent(e: Crossing): Evidence {
  const dir = e.direction === "left_to_right" ? "left to right" : "right to left";
  return {
    frame: e.frame,
    time_s: e.time_s,
    timestamp: stamp(e.time_s, true),
    label: e.class,
    direction: e.direction,
    track_id: e.track_id,
    confidence: e.confidence,
    reason: `${e.class} #${e.track_id} crossed ${dir} (${Math.round(e.confidence * 100)}%)`,
  };
}

export function answerLocally(
  question: string,
  events: Crossing[],
  metrics: ReportMetrics,
): QueryAnswer {
  const lower = question.toLowerCase().trim();
  const words = new Set(lower.match(/[a-z0-9_]+/g) ?? []);
  const fps = metrics.source.fps ?? metrics.source.sampling_fps ?? 15;
  const frames = metrics.frames_processed ?? 0;
  const duration = frames && fps ? frames / fps : 0;

  const selected = new Set<string>();
  for (const [label, aliases] of Object.entries(CLASS_ALIASES)) {
    if (aliases.some((w) => words.has(w))) selected.add(label);
  }
  if (["vehicle", "vehicles", "traffic"].some((w) => words.has(w))) {
    VEHICLES.forEach((v) => selected.add(v));
  }

  let direction: string | null = null;
  if (/\bleft[\s-]+to[\s-]+right\b|\brightbound\b|\bmoving right\b|\bgoing right\b|\bltr\b/.test(lower)) {
    direction = "left_to_right";
  } else if (
    /\bright[\s-]+to[\s-]+left\b|\bleftbound\b|\bmoving left\b|\bgoing left\b|\brtl\b/.test(lower)
  ) {
    direction = "right_to_left";
  }

  const mTrack = lower.match(/(?:track\s*#?|id\s*#?|#)(\d+)\b/);
  const trackId = mTrack ? Number(mTrack[1]) : null;
  const [tStart, tEnd] = extractWindow(lower, duration);

  let minConf: number | null = null;
  let maxConf: number | null = null;
  const mAbove = lower.match(/\b(?:above|over|>=?)\s*(\d+(?:\.\d+)?)\s*(%)?/);
  if (mAbove) {
    const v = Number(mAbove[1]);
    minConf = mAbove[2] || v > 1 ? v / 100 : v;
  } else if (lower.includes("high confidence")) minConf = 0.75;
  const mBelow = lower.match(/\b(?:below|under|<=?)\s*(\d+(?:\.\d+)?)\s*(%)?/);
  if (mBelow) {
    const v = Number(mBelow[1]);
    maxConf = mBelow[2] || v > 1 ? v / 100 : v;
  } else if (lower.includes("low confidence")) maxConf = 0.5;

  const filtered = events.filter(
    (e) =>
      (!selected.size || selected.has(e.class)) &&
      (!direction || e.direction === direction) &&
      (trackId === null || e.track_id === trackId) &&
      (tStart === null || e.time_s >= tStart) &&
      (tEnd === null || e.time_s <= tEnd) &&
      (minConf === null || e.confidence >= minConf) &&
      (maxConf === null || e.confidence <= maxConf),
  );

  const intent = VISUAL_HINTS.some((k) => lower.includes(k))
    ? "visual"
    : ["busiest", "peak", "most active"].some((k) => lower.includes(k))
      ? "peak"
      : ["first", "earliest"].some((k) => lower.includes(k))
        ? "first"
        : ["last", "latest", "final"].some((k) => lower.includes(k))
          ? "last"
          : ["summary", "summarize", "overview", "what happened"].some((k) => lower.includes(k))
            ? "summary"
            : "list";

  const scopeBits: string[] = [];
  if (selected.size) scopeBits.push([...selected].sort().join("/"));
  if (direction) scopeBits.push(direction.replace(/_/g, " "));
  if (trackId !== null) scopeBits.push(`track #${trackId}`);
  if (tStart !== null || tEnd !== null) {
    scopeBits.push(`${stamp(tStart ?? 0, true)}–${stamp(tEnd ?? duration, true)}`);
  }
  const scope = scopeBits.length ? ` (${scopeBits.join(", ")})` : "";

  let chosen = filtered.slice(0, 10);
  let answer = "";

  if (intent === "first") {
    chosen = filtered.slice(0, 1);
    answer = chosen.length
      ? `First matching crossing${scope}: ${chosen[0].class} #${chosen[0].track_id} ${chosen[0].direction.replace(/_/g, " ")} at ${stamp(chosen[0].time_s, true)} (frame ${chosen[0].frame}).`
      : `No crossings matched${scope} across ${frames} frames (${duration.toFixed(1)} s).`;
  } else if (intent === "last") {
    chosen = filtered.slice(-1);
    answer = chosen.length
      ? `Last matching crossing${scope}: ${chosen[0].class} #${chosen[0].track_id} ${chosen[0].direction.replace(/_/g, " ")} at ${stamp(chosen[0].time_s, true)} (frame ${chosen[0].frame}).`
      : `No crossings matched${scope} across ${frames} frames (${duration.toFixed(1)} s).`;
  } else if (intent === "peak") {
    if (!filtered.length) {
      chosen = [];
      answer = `No crossings matched${scope} to identify a busiest window.`;
    } else {
      const buckets = new Map<number, Crossing[]>();
      for (const e of filtered) {
        const b = Math.floor(e.time_s / 2);
        buckets.set(b, [...(buckets.get(b) ?? []), e]);
      }
      const [bestB, best] = [...buckets.entries()].sort(
        (a, b) => b[1].length - a[1].length || a[0] - b[0],
      )[0];
      chosen = best.slice(0, 8);
      answer = `Busiest 2-second window${scope}: ${stamp(bestB * 2, true)}–${stamp((bestB + 1) * 2, true)} with ${best.length} crossing${best.length === 1 ? "" : "s"}.`;
    }
  } else if (intent === "summary") {
    const counts = new Map<string, number>();
    filtered.forEach((e) => counts.set(e.class, (counts.get(e.class) ?? 0) + 1));
    const breakdown = [...counts.entries()]
      .sort((a, b) => b[1] - a[1])
      .map(([c, n]) => `${n} ${c}`)
      .join(", ");
    const l2r = filtered.filter((e) => e.direction === "left_to_right").length;
    answer = filtered.length
      ? `${filtered.length} crossing${filtered.length === 1 ? "" : "s"}${scope} across ${frames} frames (${duration.toFixed(1)} s): ${breakdown} (${l2r} left to right, ${filtered.length - l2r} right to left).`
      : `0 crossings${scope} across ${frames} frames (${duration.toFixed(1)} s).`;
  } else if (intent === "visual") {
    chosen = filtered.slice(0, 4);
    answer = chosen.length
      ? `Visual details require a configured server VLM (VISIONFLOW_VLM_URL). Structured log matched ${filtered.length} crossing${filtered.length === 1 ? "" : "s"}${scope}: ${chosen.map((e) => `${stamp(e.time_s, true)} (F${e.frame})`).join(", ")}.`
      : `Visual details require a configured server VLM (VISIONFLOW_VLM_URL). No crossings matched${scope}.`;
  } else {
    answer = filtered.length
      ? `Found ${filtered.length} crossing${filtered.length === 1 ? "" : "s"}${scope}: ${chosen
          .slice(0, 5)
          .map((e) => `${stamp(e.time_s, true)} (F${e.frame})`)
          .join(", ")}${filtered.length > 5 ? ` (+${filtered.length - 5} more)` : ""}.`
      : `No crossings matched${scope} across ${frames} frames (${duration.toFixed(1)} s).`;
  }

  return {
    question: question.trim(),
    mode: "structured",
    model: null,
    intent,
    answer,
    matched_events: filtered.length,
    evidence: chosen.map(citeEvent),
  };
}
