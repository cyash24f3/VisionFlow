import { Settings, Results } from "./Panels";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Scan,
  ChevronRight,
  ScanLine,
  History,
  Tags,
  ArrowUpRight,
  Upload,
  Trash2,
  Video,
  AlertCircle,
  Activity,
  Download,
  RotateCcw,
  LoaderCircle,
  Clock3,
} from "lucide-react";
import "@fontsource-variable/inter/index.css";
import "./style.css";
import {
  api,
  createRun,
  defaults,
  type Run,
  type Item,
  type Config,
  type Crossing,
} from "./types";
import { Annotation } from "./Annotation";
import { Player } from "./Player";

const server = import.meta.env.MODE === "server";
const sample = "ljubljana.mp4";
function App() {
  const [durable, setDurable] = useState<boolean>();
  const [annotating, setAnnotating] = useState(
    !server && location.hash === "#annotate",
  );
  const [config, setConfig] = useState(defaults),
    [file, setFile] = useState<File>(),
    [preview, setPreview] = useState("/sample.mp4");
  const [error, setError] = useState(""),
    [health, setHealth] = useState("Checking"),
    [history, setHistory] = useState<Item[]>();
  const [run, setRun] = useState<Run>(),
    [events, setEvents] = useState<Crossing[]>([]),
    [pending, setPending] = useState(""),
    [frame, setFrame] = useState(0);
  const input = useRef<HTMLInputElement>(null),
    video = useRef<HTMLVideoElement>(null);
  const metrics = run?.metrics,
    base = "/api/runs/" + run?.id,
    busy = !!pending;
  useEffect(() => {
    const check = () =>
      api("/health")
        .then(() => setHealth("System online"))
        .catch(() => setHealth("Offline"));
    check();
    // An idle tab should allow the public host to sleep.
    if (server) {
      api("/api/storage")
        .then((info) => setDurable(info.storage === "postgres"))
        .catch(() => setError("History unavailable. Refresh to reconnect."));
      return;
    }
    const id = setInterval(check, 10000);
    return () => clearInterval(id);
  }, []);
  useEffect(() => {
    if (!file) {
      setPreview("/sample.mp4");
      return;
    }
    const url = URL.createObjectURL(file);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function reset(f?: File) {
    setFile(f);
    setRun(undefined);
    setError("");
    setEvents([]);
    setFrame(0);
    setHistory(undefined);
  }
  function fail(err: unknown) {
    setPending("");
    setError(err instanceof Error ? err.message : "Request failed.");
  }
  async function inspect(id: string) {
    setHistory(undefined);
    setError("");
    setPending("Opening run");
    setEvents([]);
    setRun(undefined);
    setFrame(0);
    try {
      let data: Run;
      do {
        data = await api("/api/runs/" + id);
        setRun(data);
        if (data.status !== "processing") break;
        setPending("Analyzing video");
        await new Promise((resolve) =>
          setTimeout(resolve, server ? 1000 : 450),
        );
      } while (true);
      setConfig(data.settings);
      if (data.error) setError(data.name + " · " + data.error);
      else setEvents(await api("/api/runs/" + id + "/events"));
      setPending("");
    } catch (e) {
      fail(e);
    }
  }
  async function submit() {
    video.current?.pause();
    setPending("Checking video");
    setError("");
    setRun(undefined);
    try {
      const id = server
        ? (
            await api("/api/runs", {
              method: "POST",
              headers: {
                "Content-Type": "application/json",
                "X-VisionFlow": "sample",
              },
              body: JSON.stringify(config),
            })
          ).id
        : await createRun(file, config);
      await inspect(id);
    } catch (e) {
      fail(e);
    }
  }
  async function list() {
    video.current?.pause();
    try {
      setError("");
      setHistory(await api("/api/runs"));
      setAnnotating(false);
      window.history.replaceState(null, "", location.pathname);
    } catch (e) {
      fail(e);
    }
  }
  function seek(e: Crossing) {
    setFrame(e.frame);
    if (video.current && metrics) {
      video.current.pause();
      video.current.currentTime = (e.frame + 0.25) / metrics.source.fps;
    }
  }
  return (
    <>
      <header>
        <div className="shell nav">
          <div className="brand">
            <span>
              <Scan size={27} />
              <i />
            </span>
            VisionFlow
          </div>
          <nav>
            <button
              disabled={busy}
              className={!history && !annotating ? "active" : ""}
              onClick={() => {
                setAnnotating(false);
                setHistory(undefined);
                setError("");
                window.history.replaceState(null, "", location.pathname);
              }}
            >
              <ScanLine size={17} />
              Analysis
            </button>
            {!server && (
              <>
                {" "}
                <button
                  className={annotating ? "active" : ""}
                  disabled={busy}
                  onClick={() => {
                    video.current?.pause();
                    setHistory(undefined);
                    setError("");
                    setAnnotating(true);
                    window.history.replaceState(null, "", "#annotate");
                  }}
                >
                  <Tags size={17} />
                  Annotate
                </button>{" "}
              </>
            )}
            <button
              disabled={busy}
              className={history ? "active" : ""}
              onClick={list}
            >
              <History size={17} />
              Run history
            </button>
          </nav>
          <div className="push status">
            <i className={health === "System online" ? "on" : ""} />
            {health}
          </div>
          {server ? (
            <a className="doc" href="https://github.com/cyash24f3/VisionFlow">
              Source <ArrowUpRight size={15} />
            </a>
          ) : (
            <a href="/docs" target="_blank" rel="noreferrer" className="doc">
              API docs <ArrowUpRight size={15} />
            </a>
          )}
        </div>
      </header>
      <main className="shell">
        <div className="title">
          <div>
            <h1>
              {annotating
                ? "Manual annotation"
                : history
                  ? "Run history"
                  : "Crossing analysis"}
            </h1>
            <p>
              {annotating
                ? "Review the original clip and mark each crossing before comparing predictions."
                : history
                  ? server
                    ? durable
                      ? "Private to this browser. Saved for 24 hours, including across server restarts."
                      : "Your runs expire after 30 minutes. On temporary storage, sleep, restart or redeployment can clear them sooner."
                    : "The eight most recent runs are stored locally."
                  : metrics
                    ? server
                      ? durable
                        ? "Review crossings or download results. Saved for 24 hours from submission."
                        : "Choose a crossing or download the results before the server sleeps."
                      : "Review the annotated video and inspect each crossing."
                    : server
                      ? "Move the line and run YOLOv8n on the server using the 10-second sample."
                      : "Count people and vehicles as they cross a vertical line."}
            </p>
          </div>
          <div className="actions">
            {(file || history || run) && !busy && (
              <button className="secondary" onClick={() => reset()}>
                <Video size={16} />
                Use sample
              </button>
            )}
            {metrics && file && !history && !busy && !annotating && (
              <button className="secondary" onClick={() => reset(file)}>
                <RotateCcw size={15} />
                Adjust
              </button>
            )}
            {!server && (
              <>
                {" "}
                <input
                  ref={input}
                  type="file"
                  aria-label="Upload a clip"
                  accept="video/*"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) {
                      reset(f);
                      if (f.size > 50 * 1024 ** 2)
                        setError(
                          "Video exceeds 50 MiB. Choose a shorter clip.",
                        );
                    }
                    e.target.value = "";
                  }}
                />
                <button
                  className="secondary"
                  disabled={busy}
                  onClick={() => input.current?.click()}
                >
                  <Upload size={16} />
                  Upload video
                </button>{" "}
              </>
            )}
          </div>
        </div>
        {error && (
          <div role="alert">
            <AlertCircle size={18} />
            {error}
          </div>
        )}
        {!server && annotating ? (
          <Annotation
            key={preview}
            src={preview}
            file={file}
            config={config}
            setPending={setPending}
            pending={pending}
          />
        ) : history ? (
          <section className="card history">
            {!history.length && (
              <div className="empty">
                Your completed and failed runs will appear here. Analyze the
                sample to get started.
              </div>
            )}
            {history.map((row) => (
              <div className="row" key={row.id}>
                <button
                  onClick={() => {
                    setFile(undefined);
                    inspect(row.id);
                  }}
                >
                  <Video size={18} />
                  <strong className="trim">{row.name}</strong>
                  <span>
                    {row.settings.size} px ·{" "}
                    {Math.round(row.settings.line * 100)}% line
                  </span>
                  <span>{new Date(row.created).toLocaleString()}</span>
                  <span className="tag push">{row.status}</span>
                  <ChevronRight size={16} />
                </button>
                {!server && (
                  <>
                    {" "}
                    <button
                      aria-label={"Delete " + row.name}
                      disabled={row.status === "processing"}
                      onClick={async () => {
                        if (confirm("Delete this run and its files?")) {
                          try {
                            await api("/api/runs/" + row.id, {
                              method: "DELETE",
                            });
                            if (run?.id === row.id) reset();
                            list();
                          } catch (e) {
                            fail(e);
                          }
                        }
                      }}
                    >
                      <Trash2 size={16} />
                    </button>{" "}
                  </>
                )}
              </div>
            ))}
          </section>
        ) : (
          <>
            <div className="grid">
              <Player
                {...{ video, run, frame, setFrame }}
                sample={!file}
                name={metrics ? run.name : file?.name || sample}
                src={metrics ? base + "/video" : preview}
                line={config.line}
                move={(x) => !busy && setConfig({ ...config, line: x })}
              />
              {busy ? (
                <section className="card progress" role="status">
                  <LoaderCircle size={32} />
                  <h2>{pending}</h2>
                  {run && (
                    <>
                      <progress value={run.done} max={run.total} />
                      <p>
                        {run.done} / {run.total} frames
                      </p>
                    </>
                  )}
                  <p>
                    {server
                      ? "Analyzing on the server CPU"
                      : "Running on your local CPU"}
                  </p>
                </section>
              ) : metrics ? (
                <Results key={run.id} run={run} events={events} seek={seek} />
              ) : (
                <Settings
                  action={server ? "Run server analysis" : undefined}
                  config={config}
                  change={setConfig}
                  submit={submit}
                />
              )}
            </div>
            {metrics ? (
              <section className="card performance">
                <div className="bar">
                  <Activity size={18} />
                  <h2>Performance</h2>
                  <a className="link push" href={base + "/metrics"} download>
                    <Download size={16} />
                    Metrics JSON
                  </a>
                  <a
                    className="link"
                    href={base + "/video"}
                    download={metrics.output}
                  >
                    <Download size={16} />
                    Video
                  </a>
                </div>
                <div className="stats">
                  {[
                    ["Throughput", metrics.processing_fps.toFixed(1) + " FPS"],
                    ["Processing time", metrics.processing_s.toFixed(2) + " s"],
                    ["Frames", metrics.frames_processed],
                    [
                      "Detector p50",
                      metrics.detector_p50_ms.toFixed(1) + " ms",
                    ],
                    [
                      "Detector p95",
                      metrics.detector_p95_ms.toFixed(1) + " ms",
                    ],
                    ["Warm-up", metrics.warmup_ms.toFixed(1) + " ms"],
                  ].map(([key, value]) => (
                    <div key={key}>
                      {key}
                      <strong>{value}</strong>
                    </div>
                  ))}
                </div>
                <div className="hint">
                  {metrics.backend}
                  {server ? "" : " · CPU"} · {config.size} px · Line{" "}
                  {Math.round(config.line * 100)}% · Confidence{" "}
                  {Math.round(config.confidence * 100)}% · Band ±{config.band}{" "}
                  px · {config.classes.join(", ")}
                </div>
              </section>
            ) : (
              <div className="notes">
                <span>
                  <Clock3 size={15} />
                  {server
                    ? durable === undefined
                      ? "Checking run storage…"
                      : durable
                        ? "Private runs · Saved for 24 hours"
                        : "Private runs · Up to 30 minutes · May reset on sleep"
                    : "Up to 30 seconds · 50 MiB · 1080p"}
                </span>
                <span>
                  <Activity size={15} />
                  YOLOv8n · {server ? "Server CPU" : "CPU"}
                </span>
              </div>
            )}
            {!file && (!metrics || server) && (
              <div className="credit">
                Sample video ·{" "}
                <a
                  href="https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm"
                  rel="noreferrer"
                  target="_blank"
                >
                  Sounds of Changes
                </a>{" "}
                ·{" "}
                <a href="https://creativecommons.org/licenses/by/3.0/">
                  CC BY 3.0
                </a>{" "}
                · Trimmed and resized
                {server && (
                  <>
                    {" "}
                    ·{" "}
                    <a href="https://github.com/cyash24f3/VisionFlow">
                      Source · AGPL-3.0
                    </a>{" "}
                    · <a href="/NOTICE.txt">Notices</a>
                  </>
                )}
              </div>
            )}
          </>
        )}
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
