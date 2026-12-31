import { useState, useEffect, useRef } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Box,
  ChevronDown,
  ChevronRight,
  Clock3,
  CodeXml,
  Crosshair,
  Cpu,
  Download,
  FileJson,
  Film,
  Gauge,
  Github,
  History,
  Info,
  Keyboard,
  Layers3,
  LockKeyhole,
  MonitorPlay,
  Play,
  RefreshCcw,
  RotateCcw,
  ScanLine,
  SlidersHorizontal,
  Tags,
  Upload,
  X,
  Zap,
} from "lucide-react";
import { defaults, classes, stamp, type Config, type Crossing } from "./types";
import { jsonLink, type Review, type Workspace } from "./analysis";
import firstCar from "./sample/22-car.webp";
import secondCar from "./sample/107-car.webp";
const crops: Record<number, string> = { 22: firstCar, 107: secondCar };
import { Monitor } from "./Monitor";
import "@fontsource/ibm-plex-sans/latin-400.css";
import "@fontsource/ibm-plex-sans/latin-500.css";
import "@fontsource/ibm-plex-sans/latin-600.css";
import "@fontsource/ibm-plex-mono/latin-400.css";
import "@fontsource/ibm-plex-mono/latin-500.css";
import "./studio.css";
import { Report } from "./Report";
import study from "./thresholds.json";
import { Benchmarks } from "./Benchmarks";
import { QueryPanel } from "./QueryPanel";
const repo = "https://github.com/cyash24f3/VisionFlow";
function SymbolMark() {
  return (
    <div className="wordmark">
      <svg viewBox="0 0 38 32" fill="none" aria-hidden="true">
        <path d="M1 3h7l10 19L28 3h8L21 30h-6z" fill="currentColor" />
        <path d="M12 3h12l-6 11z" fill="currentColor" />
      </svg>
      VisionFlow
    </div>
  );
}
function Inspector({
  config: c,
  change,
  run,
  mode,
  progress,
  cancel,
  background,
  edit,
  result,
}: Workspace) {
  const [more, setMore] = useState(false);
  const action =
    mode === "server"
      ? "Run server analysis"
      : mode === "browser"
        ? "Run Live Analysis"
        : "Analyze video";
  const saved = result && result.kind !== "live";
  const { title, detail, done, total, eta } = progress || {};
  function update(p: Partial<Config>) {
    change({ ...c, ...p });
  }
  return (
    <section className="inspector" aria-label="Detection settings">
      <div className="panel-title">
        <SlidersHorizontal />
        <h2>Inspector</h2>
        <span className="grow" />
        <button
          title="Reset settings"
          aria-label="Reset settings"
          disabled={!!progress}
          onClick={() => change(defaults)}
        >
          <RotateCcw />
        </button>
      </div>
      <fieldset disabled={!!progress}>
        <div className="setrow">
          <span>Detection model</span>
          <strong className="model">
            <Box />
            YOLOv8n
          </strong>
        </div>
        <div className="setrow preset">
          <button
            type="button"
            title="Person only, 640 px, 10% confidence. Higher recall with more false positives."
            onClick={() => update({ ...study.selected, classes: ["person"] })}
          >
            <ScanLine /> Pedestrian preset
          </button>
          <small>Higher recall</small>
        </div>
        {(["confidence", "line"] as const).map((key) => {
          const label =
            key === "confidence" ? "Confidence threshold" : "Line position";
          const pct = Math.round(c[key] * 100);
          return (
            <div className="setting" key={key}>
              <label htmlFor={key}>{label}</label>
              <input
                id={key}
                type="range"
                min={5}
                max={95}
                value={pct}
                aria-valuetext={pct + "%"}
                style={
                  {
                    "--pct": ((pct - 5) / 90) * 100 + "%",
                  } as React.CSSProperties
                }
                onChange={(e) =>
                  update({ [key]: Number(e.target.value) / 100 })
                }
              />
              <output htmlFor={key}>{pct}%</output>
            </div>
          );
        })}
        <div className="objects">
          <div className="setrow">
            Object classes
            <button
              onClick={() =>
                update({ classes: c.classes.length === 6 ? [] : classes })
              }
            >
              {c.classes.length === 6 ? "Clear all" : "Select all"}
            </button>
          </div>
          <div className="choices">
            {classes.map((cls) => (
              <label key={cls}>
                <input
                  type="checkbox"
                  checked={c.classes.includes(cls)}
                  onChange={(e) =>
                    update({
                      classes: e.target.checked
                        ? [...c.classes, cls]
                        : c.classes.filter((item) => item !== cls),
                    })
                  }
                />
                {cls}
              </label>
            ))}
          </div>
        </div>
        <div className="advanced">
          <button aria-expanded={more} onClick={() => setMore(!more)}>
            {more ? <ChevronDown /> : <ChevronRight />}Advanced settings{" "}
            <small>
              {c.size} px · ±{c.band} px
            </small>
          </button>
          {more && (
            <>
              <div>
                <label>
                  Input size
                  <select
                    value={c.size}
                    onChange={(e) => update({ size: +e.target.value })}
                  >
                    {[320, 416, 640].map((n) => (
                      <option value={n} key={n}>
                        {n} px
                      </option>
                    ))}
                  </select>
                </label>
                <label>
                  Dead band (± px)
                  <input
                    type="number"
                    min={0}
                    max={80}
                    value={c.band}
                    onChange={(e) =>
                      update({
                        band: Math.min(
                          80,
                          Math.max(0, Math.round(+e.target.value)),
                        ),
                      })
                    }
                  />
                </label>
              </div>
              <div>
                <label>
                  Track IoU
                  <input
                    type="number"
                    min={0.05}
                    max={0.95}
                    step={0.05}
                    value={c.track_iou}
                    onChange={(e) =>
                      update({
                        track_iou: Math.max(
                          0.05,
                          Math.min(0.95, +e.target.value),
                        ),
                      })
                    }
                  />
                </label>
                <label>
                  Missing frames
                  <input
                    type="number"
                    min={0}
                    max={30}
                    value={c.max_missing}
                    onChange={(e) =>
                      update({
                        max_missing: Math.max(
                          0,
                          Math.min(30, Math.round(+e.target.value)),
                        ),
                      })
                    }
                  />
                </label>
              </div>
              <label className="adv-toggle">
                <input
                  type="checkbox"
                  checked={!!c.two_stage}
                  onChange={(e) => update({ two_stage: e.target.checked })}
                />
                <span>Two-stage ByteTrack low-confidence recovery</span>
              </label>
            </>
          )}
        </div>
      </fieldset>
      {progress ? (
        <div className="progress" role="status">
          <b>{title}</b>
          {done !== undefined && total && (
            <strong>{Math.floor((done / total) * 100)}%</strong>
          )}
          <progress aria-label={title} value={done} max={total || 1} />
          <div>{detail}</div>
          {eta !== undefined && (
            <span>
              About {Math.max(1, Math.ceil(eta))} s left in this stage
            </span>
          )}
          <div className="job-actions">
            {background && (
              <button onClick={background}>Run in background</button>
            )}
            {cancel && <button onClick={cancel}>Cancel</button>}
          </div>
        </div>
      ) : (
        <div className="launch">
          <button
            className="primary"
            onClick={run}
            disabled={!c.classes.length}
          >
            <Play fill="currentColor" />
            {action}
          </button>
          {result && !saved && (
            <button className="edit" onClick={edit}>
              {mode === "browser" ? "Adjust line" : "Adjust"}
            </button>
          )}
        </div>
      )}
    </section>
  );
}
function TrackPlot({
  result,
  event,
  line,
}: {
  result: Review;
  event: Crossing;
  line: number;
}) {
  // Missing detections break the path. Never interpolate occlusions.
  const samples = result.frames!.map((row) => {
    const detection = row.find((box) => box.id === event.track_id);
    if (!detection) return null;
    const [x1, , x2] = detection.box;
    return ((x1 + x2) * 50) / result.metrics.source.width;
  });
  const last = Math.max(1, samples.length - 1);
  const x = (frame: number) => (frame / last) * 300;
  const y = (pct: number) => 4 + (100 - pct) * 0.59;
  const path = samples
    .map((pct, i) =>
      pct === null
        ? ""
        : (samples[i - 1] == null ? "M" : "L") + x(i) + " " + y(pct),
    )
    .join(" ");
  const point = samples[event.frame];
  if (point == null) return null;
  return (
    <div className="plot">
      <div>
        <span>Horizontal position</span>
        <b>Track #{event.track_id}</b>
      </div>
      <svg
        role="img"
        aria-label={
          "Track " +
          event.track_id +
          " horizontal center over time. At frame " +
          event.frame +
          " the center was " +
          point.toFixed(1) +
          "% across the image."
        }
        viewBox="0 0 300 68"
        preserveAspectRatio="none"
      >
        {[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map((i) => (
          <path key={i} d={"M" + i * 30 + " 0v68"} stroke="#2b3034" />
        ))}
        <path
          d={"M0 " + y(line * 100) + "h300"}
          stroke="#979f9c"
          strokeDasharray="3 4"
        />
        <path d={path} strokeWidth="1.8" fill="none" stroke="var(--green)" />
        <path
          d={"M" + x(event.frame) + " 0v68"}
          stroke="var(--amber)"
          opacity=".65"
        />
        <circle
          cx={x(event.frame)}
          cy={y(point)}
          r="3.3"
          fill="var(--amber)"
          stroke="#16191b"
        />
      </svg>
      <div>
        <small>0 s</small>
        <small>Line at {Math.round(line * 100)}%</small>
        <small>{(last / (result.metrics.source.fps || 15)).toFixed(2)} s</small>
      </div>
    </div>
  );
}
function EventLog({
  result,
  selected,
  choose,
  line,
}: {
  line: number;
  result?: Review;
  selected?: Crossing;
  choose: (e: Crossing) => void;
}) {
  const [raw, setRaw] = useState(false);
  const events = result?.events || [];
  const list = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!selected) return;
    const row = list.current?.querySelector<HTMLElement>("[aria-pressed=true]");
    if (
      row &&
      list.current &&
      list.current.scrollHeight > list.current.clientHeight
    )
      list.current.scrollTop = row.offsetTop;
  }, [selected]);
  return (
    <section className="results">
      <div className="panel-title">
        <ScanLine />
        <h2>{result ? "Crossing events" : "Event log"}</h2>
        <span className="count">{events.length}</span>
        <span className="grow" />
        {result && <Report key={result.key} result={result} choose={choose} />}
        {result && (
          <a
            className="json"
            aria-label="JSON"
            title="Download crossing events JSON"
            download={
              (result.kind === "live" ? "" : "precomputed-") + "events.json"
            }
            href={result.api ? result.api + "/events" : jsonLink(events)}
          >
            <Download />
            JSON
          </a>
        )}
      </div>
      {result && events.length > 0 ? (
        <>
          <div className="events" ref={list}>
            {events.map((e, i) => {
              const left = e.direction === "right_to_left";
              return (
                <button
                  key={i}
                  aria-pressed={e === selected}
                  onClick={() => choose(e)}
                  title={"Inspect frame " + e.frame}
                >
                  {result.kind !== "live" ? (
                    <img alt="" src={crops[e.frame]} />
                  ) : (
                    <span className="frameid">F{e.frame}</span>
                  )}
                  <span className="subject">
                    <strong>
                      {e.class} <b>#{e.track_id}</b>
                    </strong>
                    <span>
                      {left ? <ArrowLeft /> : <ArrowRight />}
                      {left ? "Right to left" : "Left to right"}
                    </span>
                  </span>
                  <span className="moment">
                    {stamp(e.time_s, true)}
                    <small title="Detection confidence">
                      <span className="sr">Confidence </span>
                      {(e.confidence * 100).toFixed(1)}%
                    </small>
                  </span>
                </button>
              );
            })}
          </div>
          {selected && (
            <div className="snippet">
              <button aria-expanded={raw} onClick={() => setRaw(!raw)}>
                <CodeXml />
                Frame {selected.frame} <span>Event JSON</span>
                {raw ? <ChevronDown /> : <ChevronRight />}
              </button>
              <pre hidden={!raw}>{JSON.stringify(selected, null, 2)}</pre>
            </div>
          )}
          {result.frames && selected && !raw && (
            <TrackPlot result={result} event={selected} line={line} />
          )}
        </>
      ) : (
        <p className="empty">
          {result
            ? "No crossings detected with these settings."
            : "Run analysis to populate the timeline."}
        </p>
      )}
    </section>
  );
}
function Metrics({ result: r }: { result?: Review }) {
  const m = r?.metrics;
  const measured =
    m?.inference_p50_ms ??
    (m?.inference_s !== undefined
      ? (m.inference_s * 1000) / m.frames_processed
      : m?.detector_p50_ms);
  const rows = [
    [
      Gauge,
      "Processing",
      m
        ? (m.processing_fps ?? m.frames_processed / m.processing_s).toFixed(2)
        : "—",
      "FPS",
    ],
    [
      Zap,
      m?.inference_s !== undefined
        ? "Mean inference"
        : m?.inference_p50_ms !== undefined
          ? "Inference p50"
          : "Detector p50",
      measured?.toFixed(1) ?? "—",
      "ms",
    ],
    [Layers3, "Frames", m?.frames_processed ?? "—", ""],
    [Clock3, "Process time", m?.processing_s.toFixed(2) ?? "—", "s"],
    [Crosshair, "Track IDs", m?.track_ids ?? "—", ""],
  ] as const;
  const ref = useRef<HTMLDialogElement>(null);
  return (
    <section className="readouts" aria-label="Run measurements">
      {rows.map(([Icon, label, value, unit]) => (
        <div key={label}>
          <span>
            <Icon />
            {label}
          </span>
          <b>
            {value} <small>{unit}</small>
          </b>
        </div>
      ))}
      <button
        title="Run details"
        aria-label="Run details"
        disabled={!m}
        onClick={() => ref.current?.showModal()}
      >
        <Info />
      </button>
      <dialog ref={ref} aria-label="Run details">
        <div className="panel-title">
          <Activity />
          Run details
          <span className="grow" />
          <button
            aria-label="Close details"
            onClick={() => ref.current?.close()}
          >
            <X />
          </button>
        </div>
        {m && (
          <dl>
            {Object.entries({
              Result:
                r?.kind === "live" ? "Live analysis" : "Precomputed sample",
              Detector: m.backend || "YOLOv8n · WebAssembly",
              "Processing time": m.processing_s + " s",
              "Detector p50": m.detector_p50_ms,
              "Detector p95": m.detector_p95_ms,
              "Inference p50": m.inference_p50_ms,
              "Inference p95": m.inference_p95_ms,
              "Warm-up": m.warmup_ms,
              Initialization:
                m.initialization_s !== undefined
                  ? m.initialization_s.toFixed(2) + " s"
                  : undefined,
              "Unique crossing tracks": String(m.crossing_tracks),
              "Left to right": String(m.left_to_right),
              "Right to left": String(m.right_to_left),
            }).map(
              ([k, v]) =>
                v !== undefined && (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd>{typeof v === "number" ? v + " ms" : v}</dd>
                  </div>
                ),
            )}
          </dl>
        )}
      </dialog>
    </section>
  );
}
export function Studio(props: Workspace) {
  const {
    mode,
    health,
    storage,
    result,
    progress,
    error,
    saved,
    history,
    upload,
    reset,
    annotate,
    annotation,
    exitAnnotation,
  } = props;
  const recorded = result && result.kind !== "live";
  const [selected, select] = useState<Crossing | undefined>(
    result?.kind === "sample" ? result.events[0] : undefined,
  );
  const help = useRef<HTMLDialogElement>(null);
  const jump = useRef<(t: number) => void>(() => {});
  useEffect(
    () => select(result?.kind === "sample" ? result.events[0] : undefined),
    [result?.key],
  );
  const busy = !!progress;
  function choose(e: Crossing) {
    select(e);
    jump.current((e.frame + 0.25) / (result?.metrics.source.fps || 15));
    if (window.innerWidth <= 850)
      document.querySelector(".deck")?.scrollIntoView({ block: "nearest" });
  }
  return (
    <div className={"studio " + mode}>
      <header className="toolbar">
        <SymbolMark />
        <nav aria-label="Workspace">
          {annotate ? (
            <button
              aria-label="Analysis"
              disabled={busy}
              className={!annotation ? "current" : ""}
              onClick={exitAnnotation}
            >
              <MonitorPlay />
              Analysis
            </button>
          ) : (
            <span className="current">
              <MonitorPlay />
              Analysis
            </span>
          )}
          {annotate && (
            <button
              aria-label="Annotate"
              disabled={busy}
              className={annotation ? "current" : ""}
              onClick={annotate}
            >
              <Tags />
              Annotate
            </button>
          )}
          {!busy &&
            !annotation &&
            ((mode !== "local" && !recorded) ||
              (mode === "browser" && result?.kind === "sample")) && (
              <button
                title={
                  recorded
                    ? "View the original annotated MP4"
                    : "Review the precomputed sample"
                }
                aria-label="View Sample Results"
                onClick={saved}
              >
                <Film />
                <span>Sample Results</span>
              </button>
            )}
          <Benchmarks pause={() => props.video.current?.pause()} />
          {history && (
            <button
              aria-label="Run history"
              title="Run history"
              disabled={busy}
              onClick={history}
            >
              <History />
              <span>Run history</span>
            </button>
          )}
          {upload && (
            <button
              disabled={busy}
              onClick={upload}
              title="Open video"
              aria-label={mode === "browser" ? "Open video" : "Upload video"}
            >
              <Upload />
              <span>{mode === "browser" ? "Open video" : "Upload video"}</span>
            </button>
          )}
        </nav>
        <div className="grow" />
        <span className="connection" role="status">
          <i
            className={
              health === "Offline" || health === "Queue offline"
                ? "off"
                : health === "Checking"
                  ? "checking"
                  : ""
            }
          />
          {health}
        </span>
        <button
          className="hotkeys"
          title="Keyboard shortcuts"
          aria-label="Keyboard shortcuts"
          onClick={() => help.current?.showModal()}
        >
          <Keyboard />
        </button>
        <a
          className="source-link"
          title={mode === "local" ? "API docs" : "GitHub repository"}
          aria-label={mode === "local" ? "API docs" : "GitHub repository"}
          href={mode === "local" ? "/docs" : repo}
          target="_blank"
          rel="noreferrer"
        >
          {mode === "local" ? <CodeXml /> : <Github />}
        </a>
        {!annotation && result && (
          <div className="exports notes">
            <a
              title="Download metrics JSON"
              aria-label="Metrics JSON"
              className="metric-export"
              href={
                result.api ? result.api + "/metrics" : jsonLink(result.metrics)
              }
              download={recorded ? "precomputed-metrics.json" : "metrics.json"}
            >
              <FileJson />
              <span>Metrics JSON</span>
            </a>
            {(result.video || result.api) && (
              <a
                title="Download annotated video"
                aria-label={
                  result.metrics.output?.endsWith(".avi")
                    ? "Export AVI"
                    : "Export MP4"
                }
                href={result.api ? result.api + "/video" : result.video}
                download={result.metrics.output || "annotated.mp4"}
              >
                <Download />
                <span>
                  Export{" "}
                  {result.metrics.output?.endsWith(".avi") ? "AVI" : "MP4"}
                </span>
              </a>
            )}
          </div>
        )}
      </header>
      {mode === "browser" && <ServerLink />}
      <dialog aria-label="Keyboard shortcuts" ref={help}>
        <div className="panel-title">
          <Keyboard />
          Keyboard shortcuts
          <span className="grow" />
          <button
            aria-label="Close shortcuts"
            onClick={() => help.current?.close()}
          >
            <X />
          </button>
        </div>
        <dl>
          <div>
            <dt>Play or pause</dt>
            <dd>Space</dd>
          </div>
          <div>
            <dt>Previous or next frame</dt>
            <dd>← / →</dd>
          </div>
          <div>
            <dt>Adjust a focused slider</dt>
            <dd>← / →</dd>
          </div>
          <div>
            <dt>Close a dialog</dt>
            <dd>Esc</dd>
          </div>
        </dl>
      </dialog>
      {error && (
        <div className="fault" role="alert">
          <span>{error}</span>
        </div>
      )}
      {annotation || (
        <main>
          <h1 className="sr">
            {recorded
              ? "Precomputed sample results"
              : result
                ? "Live analysis results"
                : "Crossing analysis"}
          </h1>
          <div className="console">
            <Monitor
              key={
                (props.sample ? "sample" : props.src) +
                "-" +
                (result?.api ||
                  (result?.kind === "reference" && "reference") ||
                  "input")
              }
              {...props}
              selected={selected}
              select={select}
              jump={jump}
            />
            <Metrics result={result} />
          </div>
          <aside className="side">
            <Inspector {...props} />
            <EventLog
              key={result?.key}
              line={props.config.line}
              result={result}
              selected={selected}
              choose={choose}
            />
            <QueryPanel
              key={"q-" + (result?.key || "none")}
              result={result}
              choose={choose}
              seek={(t) => jump.current(t)}
            />
            <div className="restore">
              {!busy && mode === "local" && !recorded && (
                <button onClick={saved}>
                  <Film />
                  View Sample Results
                </button>
              )}
              {!busy &&
                (!props.sample ||
                  result?.kind === "live" ||
                  result?.kind === "reference") && (
                  <button onClick={reset}>
                    <RefreshCcw />
                    Use sample
                  </button>
                )}
            </div>
          </aside>
        </main>
      )}
      <footer className="foot">
        {mode === "browser" && (
          <a href="#server" onClick={() => window.scrollTo(0, 0)}>
            Server demo
          </a>
        )}
        {mode === "server" && (
          <a
            href="https://cyash24f3.github.io/VisionFlow/"
            target="_blank"
            rel="noreferrer"
          >
            Browser demo
          </a>
        )}
        <span>
          <Cpu />
          {mode === "browser"
            ? "WebAssembly · On device"
            : mode === "server"
              ? "Server CPU"
              : health.startsWith("Queue")
                ? "Worker CPU"
                : "Local CPU"}
        </span>
        <span>
          <LockKeyhole />
          {storage}
        </span>
        <div className="grow" />
        <span>
          Sample ·{" "}
          <a href="https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm">
            Sounds of Changes
          </a>{" "}
          · <a href="https://creativecommons.org/licenses/by/3.0/">CC BY 3.0</a>{" "}
          · Trimmed, resized &amp; annotated
        </span>
        {mode !== "local" && (
          <a href={mode === "browser" ? "./NOTICE.txt" : "/NOTICE.txt"}>
            Notices
          </a>
        )}
      </footer>
    </div>
  );
}

const renderHost = "https://cyash24f3-visionflow.onrender.com/";
function ServerLink() {
  const [visible, setVisible] = useState(location.hash === "#server");
  const [attempt, retry] = useState(0);
  const [state, setState] = useState<"waiting" | "ready" | "offline">(
    "waiting",
  );
  useEffect(() => {
    const sync = () => setVisible(location.hash === "#server");
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  useEffect(() => {
    if (!visible) return;
    setState("waiting");
    let stopped = false,
      timer: number;
    const controller = new AbortController();
    const deadline = Date.now() + 90000;
    async function probe() {
      try {
        const res = await fetch(renderHost + "health", {
          cache: "no-store",
          credentials: "omit",
          signal: AbortSignal.any([
            controller.signal,
            AbortSignal.timeout(8000),
          ]),
        });
        const health = res.ok && (await res.json());
        if (stopped) return;
        if (health.service === "visionflow" && health.status === "ok") {
          setState("ready");
          return;
        }
      } catch {
        /* The proxy may start before the app is ready. */
      }
      if (stopped) return;
      if (Date.now() >= deadline) setState("offline");
      else timer = window.setTimeout(probe, 3000);
    }
    void probe();
    return () => {
      stopped = true;
      controller.abort();
      clearTimeout(timer);
    };
  }, [visible, attempt]);
  if (!visible) return null;
  return (
    <div className="server-start" role="status">
      <Cpu />
      {state === "ready" ? (
        <>
          <span>The server is ready. Your local video stays in this tab.</span>
          <a target="_blank" rel="noreferrer" href={renderHost}>
            Open server demo ↗
          </a>
        </>
      ) : state === "offline" ? (
        <>
          <span>
            Server unavailable. You can still analyze video in this browser.
          </span>
          <button onClick={() => retry(attempt + 1)}>Try again</button>
        </>
      ) : (
        <span>
          Starting the server. You can analyze video here while it wakes up.
        </span>
      )}
      <button
        aria-label="Dismiss server status"
        onClick={() => {
          location.hash = "";
        }}
      >
        <X />
      </button>
    </div>
  );
}
