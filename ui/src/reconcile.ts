import type { Crossing } from "./types";

type Totals = {
  left_to_right: number;
  right_to_left: number;
  crossing_tracks: number;
  crossings?: number;
};

export function reconcile(events: Crossing[], metrics: Totals) {
  const counts = {
    crossings: events.length,
    crossing_tracks: new Set(events.map((e) => e.track_id)).size,
    left_to_right: events.filter((e) => e.direction === "left_to_right").length,
    right_to_left: events.filter((e) => e.direction === "right_to_left").length,
  };
  const expected = {
    ...metrics,
    crossings:
      metrics.crossings ?? metrics.left_to_right + metrics.right_to_left,
  };
  const checks = (Object.keys(counts) as (keyof typeof counts)[]).map(
    (key) => ({
      key,
      actual: counts[key],
      expected: expected[key],
    }),
  );
  return {
    checks,
    matches:
      checks.every((c) => c.actual === c.expected) &&
      counts.left_to_right + counts.right_to_left === counts.crossings,
  };
}

export function eventCsv(events: Crossing[]) {
  const rows = events.map((e) =>
    [e.frame, e.time_s, e.track_id, e.class, e.direction, e.confidence]
      .map((value) => {
        const text = String(value);
        if (typeof value === "number") return text;
        return (
          '"' +
          (/^\s*[=+@-]/.test(text) ? "'" : "") +
          text.replaceAll('"', '""') +
          '"'
        );
      })
      .join(","),
  );
  return ["frame,time_s,track_id,class,direction,confidence", ...rows, ""].join(
    "\r\n",
  );
}
