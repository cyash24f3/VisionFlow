import { useEffect, useRef, useState, type RefObject } from "react";
import { createRoot } from "react-dom/client";
import {
  Scan,
  ArrowUpRight,
  LoaderCircle,
  RotateCcw,
  Activity,
  Film,
  Download,
  AlertCircle,
} from "lucide-react";
import "@fontsource-variable/inter/index.css";
import "./style.css";
import "./browser.css";
import { Player } from "./Player";
import { Results, Settings } from "./Panels";
import { defaults, type Config, type Crossing } from "./types";

const sample = "./ljubljana.mp4";
const repo = "https://github.com/cyash24f3/VisionFlow";
const fps = 15;
type Box = {
  box: number[];
  label: string;
  id: number;
  score: number;
  direction: string | null;
};
type Output = Awaited<ReturnType<typeof analyze>>;
const json = (obj: unknown) =>
  "data:application/json;charset=utf-8," +
  encodeURIComponent(JSON.stringify(obj, null, 2));

function next(
  target: EventTarget,
  event: string,
  signal: AbortSignal,
  timeout = 15000,
) {
  return new Promise<any>((resolve, reject) => {
    const dispose = () => {
      clearTimeout(timer);
      target.removeEventListener(event, ok);
      target.removeEventListener("error", fail);
      signal.removeEventListener("abort", fail);
    };
    function ok(e: Event) {
      dispose();
      resolve((e as MessageEvent).data);
    }
    function fail() {
      dispose();
      reject(
        Error(
          event === "message"
            ? "Model worker unavailable. Check your connection or try another browser."
            : "Cannot decode this video. Try the sample or a short H.264 MP4.",
        ),
      );
    }
    const timer = setTimeout(fail, timeout);
    signal.addEventListener("abort", fail, { once: true });
    target.addEventListener(event, ok);
    target.addEventListener("error", fail);
  });
}
// Read both assets in parallel and renew the timeout as bytes arrive.
// The expected sizes are the decoded lengths of the locked release files.
async function loadEngine(
  parent: AbortSignal,
  report: (percent: number) => void,
) {
  const controller = new AbortController();
  const stop = () => controller.abort();
  parent.addEventListener("abort", stop, { once: true });
  const sizes = [12677641, 12361745],
    loaded = [0, 0];
  async function read(path: string, index: number) {
    let timer = window.setTimeout(stop, 60000);
    try {
      const res = await fetch(path, { signal: controller.signal });
      if (!res.ok || !res.body) throw Error();
      const reader = res.body.getReader();
      const result = new Uint8Array(sizes[index]);
      let previous = -1;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        window.clearTimeout(timer);
        timer = window.setTimeout(stop, 60000);
        result.set(value, loaded[index]);
        loaded[index] += value.length;
        const percent = Math.floor(
          (100 * (loaded[0] + loaded[1])) / (sizes[0] + sizes[1]),
        );
        if (percent !== previous) {
          report(percent);
          previous = percent;
        }
      }
      if (loaded[index] !== result.length) throw Error();
      return result;
    } finally {
      window.clearTimeout(timer);
    }
  }
  try {
    const [model, wasm] = await Promise.all([
      read("./yolov8n.onnx", 0),
      read("./ort-wasm-simd-threaded.wasm", 1),
    ]);
    return { model, wasm };
  } catch {
    stop();
    throw Error(
      "Model download interrupted. Check your connection and try again.",
    );
  } finally {
    parent.removeEventListener("abort", stop);
  }
}
async function analyze(
  src: string,
  config: Config,
  signal: AbortSignal,
  progress: (done: number, total: number) => void,
  download: (percent: number) => void,
) {
  const v = document.createElement("video");
  v.muted = true;
  v.playsInline = true;
  v.preload = "auto";
  let worker: Worker | undefined;
  try {
    const load = next(v, "loadeddata", signal);
    v.src = src;
    v.load();
    await load;
    const width = v.videoWidth,
      height = v.videoHeight;
    if (
      !width ||
      !height ||
      !Number.isFinite(v.duration) ||
      v.duration <= 0 ||
      v.duration > 15.01 ||
      Math.max(width, height) > 1920 ||
      width * height > 2073600
    )
      throw Error("Choose a video up to 15 seconds and 1920 × 1080 pixels.");
    const total = Math.min(225, Math.ceil(v.duration * fps - 0.0001));
    const scale = config.size / Math.max(width, height);
    const dw = Math.round(width * scale),
      dh = Math.round(height * scale);
    const w = Math.ceil(dw / 32) * 32,
      h = Math.ceil(dh / 32) * 32,
      left = Math.floor((w - dw) / 2),
      top = Math.floor((h - dh) / 2);
    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
    ctx.fillStyle = "#727272";
    ctx.fillRect(0, 0, w, h);
    const frames: Box[][] = [],
      events: Crossing[] = [];
    const start = performance.now();
    const { model, wasm } = await loadEngine(signal, download);
    signal.throwIfAborted();
    worker = new Worker("./infer.mjs?v=2", { type: "module" });
    async function exchange(data: object, transfer: Transferable[] = []) {
      const response = next(worker!, "message", signal, 90000);
      worker!.postMessage(data, transfer);
      const msg = await response;
      if (msg.error) throw Error(msg.error);
      return msg;
    }
    await exchange(
      {
        model,
        wasm,
        config,
        geometry: { width, height, w, h, left, top, scale },
      },
      [model.buffer, wasm.buffer],
    );
    const loaded = performance.now();
    // Seek in parallel with inference, with only one frame in flight.
    async function seekFrame(frame: number) {
      if (frame >= total) return;
      const seek = next(v, "seeked", signal);
      v.currentTime = Math.min((frame + 0.25) / fps, v.duration - 0.001);
      await seek;
    }
    let created = 0;
    progress(0, total);
    for (let frame = 0; frame < total; frame++) {
      signal.throwIfAborted();
      ctx.drawImage(v, left, top, dw, dh);
      const pixels = ctx.getImageData(0, 0, w, h).data;
      const [result] = await Promise.all([
        exchange({ pixels, frame }, [pixels.buffer]),
        seekFrame(frame + 1),
      ]);
      const boxes: Box[] = result.boxes;
      created = result.created;
      frames.push(boxes);
      for (const b of boxes)
        if (b.direction)
          events.push({
            frame,
            time_s: +(frame / fps).toFixed(6),
            track_id: b.id,
            class: b.label,
            direction: b.direction,
            confidence: +b.score.toFixed(5),
          });
      progress(frame + 1, total);
    }
    const right = events.filter((e) => e.direction === "right_to_left").length;
    return {
      frames,
      events,
      metrics: {
        source: { width, height, sampling_fps: fps },
        settings: config,
        frames_processed: total,
        model_load_s: (loaded - start) / 1000,
        processing_s: (performance.now() - loaded) / 1000,
        crossings: events.length,
        right_to_left: right,
        left_to_right: events.length - right,
        crossing_tracks: new Set(events.map((e) => e.track_id)).size,
        track_ids: created,
        accuracy: "Event accuracy has not been evaluated.",
      },
    };
  } finally {
    worker?.terminate();
    v.removeAttribute("src");
    v.load();
  }
}
function Overlay({
  video,
  result,
}: {
  video: RefObject<HTMLVideoElement | null>;
  result: Output;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const {
    source: { width, height },
    settings,
  } = result.metrics;
  useEffect(() => {
    const ctx = ref.current!.getContext("2d")!,
      v = video.current!;
    let id = 0,
      last = -1;
    function draw() {
      if (!v.paused) id = requestAnimationFrame(draw);
      const frame = Math.min(
        result.frames.length - 1,
        Math.floor(v.currentTime * fps),
      );
      if (frame === last) return;
      last = frame;
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = "#37f3bf";
      ctx.fillRect(Math.round(width * settings.line) - 1, 0, 3, height);
      const s = Math.max(1, width / 960);
      ctx.font = "bold " + 14 * s + "px sans-serif";
      for (const b of result.frames[frame]) {
        const [x, y, r, d] = b.box;
        const color = b.direction ? "#ffd338" : "#62ecff";
        ctx.strokeStyle = color;
        ctx.lineWidth = s * (b.direction ? 5 : 2);
        ctx.strokeRect(x, y, r - x, d - y);
        const title = b.label + " #" + b.id,
          base = Math.max(y, 19 * s);
        ctx.fillStyle = color;
        ctx.fillRect(
          x,
          base - 19 * s,
          ctx.measureText(title).width + 8 * s,
          19 * s,
        );
        ctx.fillStyle = "#0e1c30";
        ctx.fillText(title, x + 4 * s, base - 4 * s);
      }
    }
    const refresh = () => {
      cancelAnimationFrame(id);
      draw();
    };
    const triggers = ["play", "seeked", "pause"];
    triggers.forEach((name) => v.addEventListener(name, refresh));
    refresh();
    return () => {
      cancelAnimationFrame(id);
      triggers.forEach((name) => v.removeEventListener(name, refresh));
    };
  }, [video, result, width, height, settings]);
  return <canvas ref={ref} width={width} height={height} />;
}
function BrowserApp() {
  const video = useRef<HTMLVideoElement>(null),
    input = useRef<HTMLInputElement>(null);
  const [config, setConfig] = useState(defaults),
    [file, setFile] = useState<File>(),
    [src, setSrc] = useState("");
  const [result, setResult] = useState<Output>(),
    [error, setError] = useState("");
  const [download, setDownload] = useState(0);
  const [job, setJob] = useState<AbortController>(),
    [progress, setProgress] = useState([0, 0]);
  useEffect(() => {
    // Blob playback also supports exact seeking on hosts without byte ranges.
    const controller = new AbortController();
    let url = "";
    setSrc("");
    async function load() {
      const media =
        file ??
        (await fetch(sample, { signal: controller.signal }).then((r) => {
          if (!r.ok) throw Error();
          return r.blob();
        }));
      if (controller.signal.aborted || !media) return;
      url = URL.createObjectURL(media);
      setSrc(url);
    }
    load().catch(() => {
      if (!controller.signal.aborted)
        setError("Sample unavailable. Reload the page or open a local video.");
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [file]);
  useEffect(() => {
    if (!result) return;
    const timer = setTimeout(() => setResult(undefined), 30 * 60 * 1000);
    return () => clearTimeout(timer);
  }, [result]);
  function reset(f?: File) {
    setResult(undefined);
    setError("");
    setFile(f);
  }
  async function submit() {
    if (job || !src) return;
    const controller = new AbortController();
    setError("");
    setJob(controller);
    setDownload(0);
    setProgress([0, 0]);
    video.current?.pause();
    try {
      const output = await analyze(
        src,
        config,
        controller.signal,
        (a, b) => setProgress([a, b]),
        setDownload,
      );
      if (!controller.signal.aborted) {
        setResult(output);
        video.current!.currentTime = 0;
      }
    } catch (e) {
      if (!controller.signal.aborted)
        setError(
          e instanceof Error ? e.message : "Analysis failed. Try the sample.",
        );
    } finally {
      setJob(undefined);
    }
  }
  const [done, total] = progress;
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
          <span className="edition tag">Browser edition</span>
          <a className="push link" href={repo}>
            Source <ArrowUpRight size={16} />
          </a>
        </div>
      </header>
      <main className="shell">
        <div className="title">
          <div>
            <h1>Crossing analysis</h1>
            <p>
              {result
                ? "Select a crossing to inspect the highlighted object."
                : "Count people and vehicles as they cross the mint line."}
            </p>
          </div>
          <div className="actions">
            {result && (
              <button className="secondary" onClick={() => reset(file)}>
                <RotateCcw size={16} />
                Adjust line
              </button>
            )}
            {file && (
              <button
                disabled={!!job}
                className="secondary"
                onClick={() => reset()}
              >
                Use sample
              </button>
            )}
            <input
              ref={input}
              hidden
              type="file"
              aria-label="Open local clip"
              accept="video/*"
              onChange={(e) => {
                const f = e.target.files?.[0];
                e.target.value = "";
                if (!f) return;
                if (
                  !f.size ||
                  f.size > 20 * 1024 * 1024 ||
                  !f.type.startsWith("video/")
                ) {
                  setError("Choose a playable video up to 20 MiB.");
                  return;
                }
                reset(f);
              }}
            />
            <button
              disabled={!!job}
              className="secondary"
              onClick={() => input.current?.click()}
            >
              <Film size={16} />
              Open video
            </button>
          </div>
        </div>
        {error && (
          <div role="alert">
            <AlertCircle size={18} />
            {error}
          </div>
        )}
        <div className="grid">
          {!src ? (
            <section className="card progress">Loading video…</section>
          ) : (
            <Player
              video={video}
              sample={!file}
              src={src}
              name={file?.name || "Ljubljana · Street traffic"}
              frame={0}
              setFrame={() => {}}
              line={config.line}
              move={(line) => !job && setConfig({ ...config, line })}
              overlay={result && <Overlay video={video} result={result} />}
            />
          )}
          {!src ? (
            <></>
          ) : job ? (
            <section role="status" className="card progress">
              <LoaderCircle size={32} />
              <h2>
                {total
                  ? "Analyzing video"
                  : download === 100
                    ? "Starting detector"
                    : "Loading video and model"}
              </h2>
              {total > 0 ? (
                <>
                  <progress value={done} max={total} />
                  <p>
                    {done} / {total} frames
                  </p>
                </>
              ) : (
                <>
                  <progress
                    aria-label="Loading model"
                    value={download}
                    max={100}
                  />
                  <p>{download}% · 24 MiB before compression</p>
                </>
              )}
              <button className="link" onClick={() => job.abort()}>
                Cancel
              </button>
            </section>
          ) : result ? (
            <Results
              run={{ id: "browser", metrics: result.metrics }}
              events={result.events}
              downloadUrl={json(result.events)}
              seek={(e) => {
                const v = video.current!;
                v.pause();
                v.currentTime = Math.min(
                  (e.frame + 0.25) / fps,
                  v.duration - 0.001,
                );
                if (innerWidth <= 840)
                  v.scrollIntoView({ block: "center", behavior: "smooth" });
              }}
            />
          ) : (
            <Settings
              config={config}
              change={setConfig}
              submit={submit}
              action={file ? "Analyze video" : "Analyze sample"}
            />
          )}
        </div>
        <div className="notes">
          <span>
            <Activity size={16} />
            YOLOv8n · {config.size} px · CPU · 15 fps sampling
          </span>
          {result ? (
            <a
              className="link"
              href={json(result.metrics)}
              download="metrics.json"
            >
              <Download size={15} />
              {result.frames.length} frames in{" "}
              {result.metrics.processing_s.toFixed(1)} s · Metrics JSON
            </a>
          ) : (
            <span>Videos stay on this device · 15 s max · 20 MiB</span>
          )}
        </div>
        <footer className="credit">
          {!file && (
            <div>
              Sample from{" "}
              <a href="https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm">
                Sounds of Changes
              </a>{" "}
              ·{" "}
              <a href="https://creativecommons.org/licenses/by/3.0/">
                CC BY 3.0
              </a>{" "}
              · Trimmed, muted and resized
            </div>
          )}
          <div>
            <a href={repo}>VisionFlow &amp; Ultralytics YOLOv8n · AGPL-3.0</a> ·{" "}
            <a href="./NOTICE.txt">Notices</a>
          </div>
          <div>
            Results expire after 30 minutes.{" "}
            <a href={repo + "#quick-start-on-macos-or-linux"}>Local Docker</a>{" "}
            adds history, manual labels and annotated MP4 export.
          </div>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<BrowserApp />);
