import { useEffect, useRef, useState } from "react";
import {
  ArrowLeft,
  ArrowRight,
  ArrowLeftRight,
  Download,
  Upload,
  Plus,
  Trash2,
  Tags,
  ClipboardCheck,
  ChartNoAxesColumn,
  Timer,
} from "lucide-react";
import { Player } from "./Player";
import {
  api,
  createRun,
  stamp,
  type Config,
  type Item,
  type Run,
} from "./types";
import "./annotation.css";

type Label = { time_s: number; direction: string; class: string };
type Score = {
  run_id: string;
  config: Config;
  true_positives: number;
  false_positives: number;
  false_negatives: number;
  absolute_counting_error: number;
  precision: number | null;
  recall: number | null;
  f1: number | null;
  missed_rows: number[];
  extra_rows: number[];
};
type Props = {
  src: string;
  file?: File;
  config: Config;
  pending: string;
  setPending: (v: string) => void;
};
const directions = ["left_to_right", "right_to_left"];
const sortRows = (rows: Label[]) =>
  [...rows].sort((a, b) => a.time_s - b.time_s);

function download(content: string, filename: string, type: string) {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function fingerprint(src: string) {
  const bytes = await (await fetch(src)).arrayBuffer();
  return Array.from(
    new Uint8Array(await crypto.subtle.digest("SHA-256", bytes)),
    (n) => n.toString(16).padStart(2, "0"),
  ).join("");
}

function Report({ report: r }: { report: Score }) {
  const panel = useRef<HTMLElement>(null);
  useEffect(() => {
    // Never return a browser scroll promise as the React effect cleanup.
    void panel.current?.scrollIntoView({ block: "nearest" });
  }, []);
  const percent = (x: number | null) =>
    x === null ? "Undefined" : (100 * x).toFixed(1) + "%";
  return (
    <section
      ref={panel}
      className="card performance evaluation"
      aria-live="polite"
    >
      <div className="bar">
        <ChartNoAxesColumn size={18} />
        <h2>Event accuracy</h2>
        <span className="tag">{r.config.size} px</span>
        <button
          className="link push"
          onClick={() =>
            download(
              JSON.stringify(r, null, 2),
              "score-" + r.run_id + ".json",
              "application/json",
            )
          }
        >
          <Download size={15} />
          Score JSON
        </button>
      </div>
      <div className="stats">
        {[
          ["True positives", r.true_positives],
          ["False positives", r.false_positives],
          ["False negatives", r.false_negatives],
          ["Precision", percent(r.precision)],
          ["Recall", percent(r.recall)],
          ["F1 score", percent(r.f1)],
          ["Absolute count error", r.absolute_counting_error],
        ].map(([key, value]) => (
          <div key={key}>
            {key}
            <strong>{value}</strong>
          </div>
        ))}
      </div>
      <div className="hint">
        One-to-one · Same class and direction · Nearest within ±1 s · Run{" "}
        {r.run_id.slice(0, 8)} · Confidence{" "}
        {Math.round(r.config.confidence * 100)}%
      </div>
      {Boolean(r.missed_rows.length + r.extra_rows.length) && (
        <div className="hint">
          Missed label rows {r.missed_rows.map((i) => i + 1).join(", ") || "—"}{" "}
          · Extra event rows {r.extra_rows.map((i) => i + 1).join(", ") || "—"}{" "}
          (numbered from 1)
        </div>
      )}
    </section>
  );
}

export function Annotation({ src, file, config, pending, setPending }: Props) {
  const video = useRef<HTMLVideoElement>(null),
    csv = useRef<HTMLInputElement>(null);
  const [duration, setDuration] = useState(0),
    [hash, setHash] = useState("");
  const [rows, setRows] = useState<Label[]>([]),
    [reviewed, setReviewed] = useState(false);
  const [direction, setDirection] = useState(directions[0]),
    [category, setCategory] = useState(config.classes[0]);
  const [error, setError] = useState(""),
    [report, setReport] = useState<Score>(),
    [runs, setRuns] = useState<Item[]>([]),
    [selected, setSelected] = useState("");
  const [size, setSize] = useState(config.size);
  const scope = [
    config.line,
    config.band,
    [...config.classes].sort().join("-"),
  ].join("_");
  const identity = "visionflow_" + hash.slice(0, 16) + "_" + scope;
  const storage = "visionflow:" + hash + ":" + scope;
  const canMark =
    !!hash &&
    Number.isFinite(duration) &&
    duration > 0 &&
    !!category &&
    !pending;
  useEffect(() => {
    let active = true;
    if ((file?.size ?? 0) > 50 * 1024 ** 2) return;
    fingerprint(src)
      .then((id) => {
        if (!active) return;
        const saved = sessionStorage.getItem("visionflow:" + id + ":" + scope);
        setRows(saved ? JSON.parse(saved) : []);
        setHash(id);
      })
      .catch(() => {
        if (active)
          setError(
            "Cannot prepare this clip. Use localhost and allow browser session storage.",
          );
      });
    api("/api/runs")
      .then((list: Item[]) =>
        setRuns(list.filter((r) => r.status === "complete")),
      )
      .catch(() => setRuns([]));
    return () => {
      active = false;
    };
  }, [src, scope, file]);
  useEffect(() => {
    if (error)
      document
        .querySelector(".annotation [role=alert]")
        ?.scrollIntoView({ block: "nearest" });
  }, [error]);
  function update(next: Label[]) {
    const sorted = sortRows(next);
    setRows(sorted);
    setReport(undefined);
    setReviewed(false);
    setError("");
    try {
      sessionStorage.setItem(storage, JSON.stringify(sorted));
    } catch {
      setError("Draft storage unavailable. Export CSV before leaving.");
    }
  }
  function jump(time: number) {
    const v = video.current;
    if (!v) return;
    v.pause();
    v.currentTime = Math.min(Math.max(0, time), Math.max(0, duration - 0.001));
  }
  function mark() {
    if (!canMark || !video.current) return;
    const v = video.current;
    v.pause();
    if (rows.length >= 500)
      return setError("Maximum of 500 crossings per clip.");
    if (v.currentTime >= duration)
      return setError("Move back from the end of the clip to mark a crossing.");
    update([
      ...rows,
      {
        time_s: Math.floor(v.currentTime * 1e6) / 1e6,
        class: category,
        direction,
      },
    ]);
  }
  useEffect(() => {
    function shortcut(e: KeyboardEvent) {
      if (
        e.key.toLowerCase() === "m" &&
        !e.repeat &&
        !e.metaKey &&
        !e.ctrlKey &&
        !e.altKey &&
        !(
          (e.target instanceof HTMLInputElement && e.target.type !== "range") ||
          e.target instanceof HTMLSelectElement
        )
      ) {
        e.preventDefault();
        mark();
      }
    }
    window.addEventListener("keydown", shortcut);
    return () => window.removeEventListener("keydown", shortcut);
  });
  async function load(f: File) {
    try {
      if (f.size > 65536) throw Error("CSV exceeds 64 KiB.");
      if (
        f.name.startsWith("visionflow_") &&
        !f.name.startsWith(identity + ".") &&
        !f.name.startsWith(identity + " (")
      )
        throw Error(
          "This export belongs to another clip, line, band or class selection.",
        );
      const labels: Label[] = await api("/api/labels/parse", {
        method: "POST",
        headers: { "Content-Type": "text/csv" },
        body: await f.text(),
      });
      if (
        labels.some(
          (l) => l.time_s >= duration || !config.classes.includes(l.class),
        )
      )
        throw Error(
          "Check the clip duration and enabled classes before importing.",
        );
      if (
        rows.length &&
        !confirm("Replace the current annotations with this CSV?")
      )
        return;
      update(labels);
    } catch (e) {
      setError((e as Error).message);
    }
  }
  function save() {
    const content =
      [
        "time_s,direction,class",
        ...rows.map((l) => [l.time_s, l.direction, l.class].join(",")),
      ].join("\r\n") + "\r\n";
    download(content, identity + ".csv", "text/csv");
  }
  async function compare() {
    if (!reviewed || !canMark) return;
    video.current?.pause();
    setReport(undefined);
    setError("");
    setPending("Checking review…");
    try {
      const key = selected || (await createRun(file, { ...config, size }));
      const url = "/api/runs/" + key;
      if (!selected) {
        let run: Run = await api(url);
        while (run.status === "processing") {
          setPending("Analyzing " + run.done + " / " + run.total + " frames…");
          await new Promise((resolve) => setTimeout(resolve, 450));
          run = await api(url);
        }
        if (run.status !== "complete")
          throw Error(run.error || "Analysis failed.");
        setRuns([run, ...runs].slice(0, 8));
      }
      const score = await api(url + "/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_sha256: hash,
          line: config.line,
          band: config.band,
          classes: config.classes,
          reviewed,
          labels: rows,
        }),
      });
      setReport(score);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setPending("");
    }
  }
  return (
    <div className="annotation">
      {error && <div role="alert">{error}</div>}
      <div className="grid">
        <div className="source">
          <Player
            video={video}
            src={src}
            name={file?.name || "ljubljana.mp4"}
            sample={!file}
            line={config.line}
            move={() => {}}
            band={config.band}
            ready={setDuration}
            frame={0}
            setFrame={() => {}}
          />
          <div className="row fine">
            <Timer size={16} />
            <span>Fine seek</span>
            <button
              disabled={!canMark}
              onClick={() => jump(video.current!.currentTime - 0.05)}
            >
              −0.05 s
            </button>
            <button
              disabled={!canMark}
              onClick={() => jump(video.current!.currentTime + 0.05)}
            >
              +0.05 s
            </button>
            <span className="push">
              Line {Math.round(config.line * 100)}% · ±{config.band} px
            </span>
          </div>
        </div>
        <div className="card editor">
          <div className="bar">
            <Tags size={19} />
            <h2>Mark a crossing</h2>
          </div>
          <div className="pad">
            <strong>Direction</strong>
            <div className="directions">
              {directions.map((d, i) => (
                <button
                  disabled={!!pending}
                  key={d}
                  aria-pressed={direction === d}
                  onClick={() => setDirection(d)}
                >
                  {i ? <ArrowLeft size={16} /> : <ArrowRight size={16} />}
                  {i ? "Right to left" : "Left to right"}
                </button>
              ))}
            </div>
            <label>
              Object class
              <select
                disabled={!!pending}
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              >
                {config.classes.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
            </label>
            <button className="primary" onClick={mark} disabled={!canMark}>
              <Plus size={17} />
              Mark current time <kbd>M</kbd>
            </button>
            {!category && <p>Enable at least one class in Analysis.</p>}
          </div>
          <div className="bar listHead">
            <h2>Labels</h2>
            <span className="tag">{rows.length}</span>
            <input
              ref={csv}
              type="file"
              hidden
              accept=".csv,text/csv"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) load(f);
                e.target.value = "";
              }}
            />
            <button
              disabled={!canMark}
              className="push link"
              onClick={() => csv.current?.click()}
            >
              <Upload size={14} />
              Import CSV
            </button>
            <button disabled={!hash} className="link" onClick={save}>
              <Download size={14} />
              Export CSV
            </button>
          </div>
          <div className="labels">
            {!rows.length ? (
              <div className="empty">
                No labels yet. Pause at a crossing, choose its direction and
                class, then press M.
              </div>
            ) : (
              rows.map((l, i) => (
                <div className="row" key={i}>
                  <button
                    className="link"
                    title="Seek to label"
                    onClick={() => jump(l.time_s)}
                  >
                    {stamp(l.time_s, true)}
                  </button>
                  <select
                    aria-label={"Class for label " + (i + 1)}
                    disabled={!!pending}
                    value={l.class}
                    onChange={(e) =>
                      update(
                        rows.map((r, j) =>
                          j === i ? { ...r, class: e.target.value } : r,
                        ),
                      )
                    }
                  >
                    {config.classes.map((c) => (
                      <option key={c}>{c}</option>
                    ))}
                  </select>
                  <button
                    title="Reverse direction"
                    disabled={!!pending}
                    onClick={() =>
                      update(
                        rows.map((r, j) =>
                          j === i
                            ? {
                                ...r,
                                direction:
                                  directions[
                                    1 - directions.indexOf(l.direction)
                                  ],
                              }
                            : r,
                        ),
                      )
                    }
                    aria-label={"Reverse direction for label " + (i + 1)}
                  >
                    {l.direction === directions[0] ? (
                      <ArrowRight />
                    ) : (
                      <ArrowLeft />
                    )}
                  </button>
                  <button
                    className="push"
                    disabled={!!pending}
                    title="Remove label"
                    aria-label={"Remove label " + (i + 1)}
                    onClick={() => update(rows.filter((_, j) => j !== i))}
                  >
                    <Trash2 size={16} />
                  </button>
                </div>
              ))
            )}
          </div>
          <div className="hint">
            Draft saved in this tab. Export CSV to keep it.
          </div>
        </div>
      </div>
      <section className="card compare">
        <div>
          <h2>
            <ClipboardCheck size={18} /> Compare with predictions
          </h2>
          <label>
            <input
              type="checkbox"
              disabled={!!pending || !canMark}
              checked={reviewed}
              onChange={(e) => {
                setReviewed(e.target.checked);
                setReport(undefined);
              }}
            />
            {rows.length
              ? "I independently reviewed the full clip and checked these labels."
              : "I independently reviewed the full clip and found zero crossings."}
          </label>
        </div>
        <div className="actions">
          <select
            aria-label="Comparison run"
            disabled={!!pending}
            value={selected}
            onChange={(e) => {
              setSelected(e.target.value);
              setReport(undefined);
            }}
          >
            <option value="">New analysis</option>
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.settings.size} px · {Math.round(r.settings.line * 100)}% ·{" "}
                {r.name} · {r.id.slice(0, 8)} ·{" "}
                {new Date(r.created).toLocaleTimeString()}
              </option>
            ))}
          </select>
          {!selected && (
            <select
              aria-label="Comparison size"
              disabled={!!pending}
              value={size}
              onChange={(e) => {
                setSize(+e.target.value);
                setReport(undefined);
              }}
            >
              {[320, 416, 640].map((n) => (
                <option key={n} value={n}>
                  {n} px
                </option>
              ))}
            </select>
          )}
          <button
            className="primary"
            disabled={!reviewed || !canMark}
            onClick={compare}
          >
            <ArrowLeftRight size={16} />
            {pending || "Compare"}
          </button>
        </div>
      </section>
      {report ? (
        <Report report={report} />
      ) : (
        <p className="small" role="status">
          {pending || "Accuracy not evaluated"} · Set the line, band and classes
          in Analysis before labeling. Use the same settings for every
          comparison.
        </p>
      )}
    </div>
  );
}
