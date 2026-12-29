import { useRef, useState } from "react";
import { ChartNoAxesCombined, Download, X } from "lucide-react";
import { stamp, type Crossing } from "./types";
import type { Review } from "./analysis";
import { eventCsv, reconcile } from "./reconcile";
import "./report.css";

const labels = {
  crossings: "Events",
  crossing_tracks: "Unique tracks",
  left_to_right: "Left → right",
  right_to_left: "Right → left",
};

export function Report({
  result,
  choose,
}: {
  result: Review;
  choose: (event: Crossing) => void;
}) {
  const modal = useRef<HTMLDialogElement>(null);
  const [direction, setDirection] = useState("");
  const [kind, setKind] = useState("");
  const { events, metrics } = result;
  const { checks, matches } = reconcile(events, metrics);
  const filtered = events.filter(
    (e) =>
      (!kind || e.class === kind) && (!direction || e.direction === direction),
  );
  function download() {
    const url = URL.createObjectURL(
      new Blob([eventCsv(filtered)], { type: "text/csv;charset=utf-8" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download =
      (result.kind === "live" ? "run" : "precomputed") + "-crossings.csv";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 30000);
  }
  return (
    <>
      <button
        className="report-open"
        aria-label="Crossing report"
        onClick={() => modal.current?.showModal()}
      >
        Report
      </button>
      <dialog className="vf-report" ref={modal} aria-label="Crossing report">
        <div className="panel-title">
          <ChartNoAxesCombined />
          <h2>Crossing report</h2>
          <span className="grow" />
          <button
            onClick={() => modal.current?.close()}
            aria-label="Close report"
          >
            <X />
          </button>
        </div>
        <div className="vf-content">
          <small>
            {result.kind === "live" ? "Analysis" : "Precomputed sample"} ·{" "}
            {metrics.frames_processed} frames
          </small>
          <div className="vf-checks">
            {checks.map((c) => (
              <div key={c.key}>
                <small>{labels[c.key]}</small>
                <strong>{c.actual}</strong>
                {c.actual !== c.expected && (
                  <small className="vf-warn">Expected {c.expected}</small>
                )}
              </div>
            ))}
          </div>
          <div className={matches ? "vf-ok" : "vf-warn"}>
            {matches
              ? "Event log matches run totals"
              : "Discrepancy between events and run totals"}
          </div>
          <div className="vf-filters">
            <select
              aria-label="Object class"
              value={kind}
              onChange={(e) => setKind(e.target.value)}
            >
              <option value="">All classes</option>
              {[...new Set(events.map((e) => e.class))].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
            <select
              aria-label="Crossing direction"
              value={direction}
              onChange={(e) => setDirection(e.target.value)}
            >
              <option value="">Both directions</option>
              <option value="left_to_right">Left → right</option>
              <option value="right_to_left">Right → left</option>
            </select>
            <button disabled={!filtered.length} onClick={download}>
              <Download size={15} />
              Export CSV
            </button>
          </div>
          <small aria-live="polite">
            {filtered.length} of {events.length} events
            {filtered.length
              ? " · Select a row to inspect its frame."
              : " · Try a different filter."}
          </small>
          <div className="vf-log">
            {filtered.map((e, i) => (
              <button
                key={i}
                onClick={() => {
                  modal.current?.close();
                  choose(e);
                }}
              >
                <time>{stamp(e.time_s, true)}</time>
                <span>
                  {e.class} #{e.track_id}
                </span>
                <span aria-label={e.direction}>
                  {e.direction === "left_to_right" ? "→" : "←"}
                </span>
                <span title="Confidence">
                  {(100 * e.confidence).toFixed(1)}%
                </span>
              </button>
            ))}
          </div>
        </div>
      </dialog>
    </>
  );
}
