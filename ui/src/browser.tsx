import { useEffect, useRef, useState, type RefObject } from "react";
import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import {
  Scan,
  Play,
  ChartNoAxesColumn,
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

import firstFrame from "./sample/22.webp?inline";
import secondFrame from "./sample/107.webp?inline";
import savedEvents from "./sample/events.json";
import savedMetrics from "./sample/metrics.json";
import { prepare, releaseEngine, type Stage, type Report } from "./engine";
const sample = "./ljubljana.mp4";
const repo = "https://github.com/cyash24f3/VisionFlow";
const fps = 15;
const snapshots: Record<number, string> = { 22: firstFrame, 107: secondFrame };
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
async function analyze(
  src: string,
  config: Config,
  signal: AbortSignal,
  report: Report,
) {
  const v = document.createElement("video");
  v.muted = true;
  v.playsInline = true;
  v.preload = "auto";
  let completed = false;
  try {
    report({
      title: "Checking video",
      detail: "Reading dimensions and duration",
    });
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
    const { worker, mode, payload, transfer } = await prepare(signal, report);
    const init = performance.now();
    signal.throwIfAborted();
    async function exchange(data: object, transfer: Transferable[] = []) {
      const response = next(worker!, "message", signal, 90000);
      worker!.postMessage(data, transfer);
      const msg = await response;
      if (msg.error) throw Error(msg.error);
      return msg;
    }
    await exchange(
      {
        ...payload,
        config,
        geometry: { width, height, w, h, left, top, scale },
      },
      transfer,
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
    let inferenceMs = 0;
    report({
      title: "Analyzing frames",
      detail: "Timing the first frames…",
      done: 0,
      total,
    });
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
      inferenceMs += result.inferenceMs;
      const done = frame + 1,
        seconds = (performance.now() - loaded) / 1000;
      const speed = done / seconds;
      report({
        title: "Analyzing frames",
        detail: done + " / " + total + " frames · " + speed.toFixed(1) + " fps",
        done,
        total,
        eta: done >= 5 ? (total - done) / speed : undefined,
      });
    }
    completed = true;
    const right = events.filter((e) => e.direction === "right_to_left").length;
    return {
      frames,
      events,
      metrics: {
        source: { width, height, sampling_fps: fps },
        settings: config,
        frames_processed: total,
        engine_source: mode,
        asset_load_s: (init - start) / 1000,
        initialization_s: (loaded - init) / 1000,
        inference_s: inferenceMs / 1000,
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
    releaseEngine(completed);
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
function Loading({ stage, cancel }: { stage: Stage; cancel: () => void }) {
  const { title, detail, done, total, eta } = stage;
  const seconds = eta === undefined ? undefined : Math.max(1, Math.ceil(eta));
  return (
    <section className="card progress" role="status">
      <LoaderCircle size={30} />
      <h2>{title}</h2>
      <progress aria-label={title} value={done} max={total || 1} />
      <strong>{detail}</strong>
      <p>
        {seconds
          ? "About " +
            (seconds < 60
              ? seconds + " s"
              : Math.floor(seconds / 60) + " min " + (seconds % 60) + " s") +
            " left in this stage"
          : title === "Analyzing frames"
            ? "Estimating remaining time…"
            : "Live analysis · on this device"}
      </p>
      <button className="link" onClick={cancel}>
        Cancel
      </button>
    </section>
  );
}
function BrowserApp() {
  const video = useRef<HTMLVideoElement>(null),
    input = useRef<HTMLInputElement>(null);
  const [config, setConfig] = useState(defaults),
    [file, setFile] = useState<File>(),
    [src, setSrc] = useState("");
  const [saved, setSaved] = useState(false),
    [result, setResult] = useState<Output>(),
    [error, setError] = useState("");
  const [stage, setStage] = useState<Stage>({
    title: "Preparing video",
    detail: "Opening the selected clip",
  });
  const [job, setJob] = useState<AbortController>();
  const [still, setStill] = useState<Crossing>();
  const pendingSeek = useRef<number | undefined>(undefined);
  const [retry, setRetry] = useState(0);
  const [clipProgress, setClipProgress] = useState<Stage>();
  const media = useRef<Promise<string> | undefined>(undefined);
  // Event metadata is part of the UI bundle. Opening it never waits for video or a detector.
  useEffect(() => {
    const controller = new AbortController();
    let url = "";
    if (saved) {
      media.current = undefined;
      return;
    }
    setClipProgress(undefined);
    async function downloadSample() {
      const res = await fetch(sample, { signal: controller.signal });
      if (!res.ok || !res.body)
        throw Error("Sample unavailable. Retry or choose a local clip.");
      const total = Number(res.headers.get("Content-Length"));
      const reader = res.body.getReader();
      const chunks: Uint8Array<ArrayBuffer>[] = [];
      const start = performance.now();
      let count = 0,
        last = -1;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        count += value.length;
        const pct = total
          ? Math.min(100, Math.floor((100 * count) / total))
          : 0;
        if (pct !== last && !controller.signal.aborted) {
          last = pct;
          const elapsed = (performance.now() - start) / 1000;
          setClipProgress({
            title: "Preparing video",
            detail: total
              ? "Loading sample · " + pct + "%"
              : "Loading sample video…",
            done: total ? pct : undefined,
            total: 100,
            eta:
              total > count && elapsed > 1
                ? ((total - count) * elapsed) / count
                : undefined,
          });
        }
      }
      return new Blob(chunks, { type: "video/mp4" });
    }
    async function load() {
      const clip = file ?? (await downloadSample());
      controller.signal.throwIfAborted();
      if (!clip) throw Error("Cannot read this clip.");
      url = URL.createObjectURL(clip);
      setClipProgress(undefined);
      setSrc(url);
      return url;
    }
    media.current = load();
    media.current.catch(() => {
      if (!controller.signal.aborted)
        setError("Could not open the clip. Retry or choose a local video.");
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [file, saved, retry]);
  useEffect(() => {
    if (!result) return;
    const timer = setTimeout(() => setResult(undefined), 30 * 60 * 1000);
    return () => clearTimeout(timer);
  }, [result]);
  function reset(f?: File, preview = false) {
    video.current?.pause();
    pendingSeek.current = undefined;
    setStill(undefined);
    if (f !== file || saved !== preview) setSrc("");
    setSaved(preview);
    setFile(f);
    setError("");
    setResult(undefined);
  }
  function showSample() {
    reset(undefined, true);
  }
  function seek(e: Crossing) {
    const v = video.current!;
    v.pause();
    const time = (e.frame + 0.25) / fps;
    if (saved) setStill(e);
    if (v.readyState < 1) pendingSeek.current = time;
    else v.currentTime = Math.min(time, v.duration - 0.001);
    if (innerWidth <= 840)
      v.scrollIntoView({ block: "center", behavior: "smooth" });
  }
  async function submit() {
    if (job) return;
    const controller = new AbortController();
    const signal = controller.signal;
    setError("");
    setJob(controller);
    setStage({
      title: "Preparing video",
      detail: file
        ? "Opening local clip"
        : "Loading the 10-second street scene",
    });
    video.current?.pause();
    // The sample results always represent the defaults. Start a fresh live run from that view.
    const settings = saved ? defaults : config;
    if (saved)
      flushSync(() => {
        reset();
        setConfig(defaults);
      });
    try {
      const source = await Promise.race([
        media.current,
        new Promise<never>((_, reject) =>
          signal.addEventListener("abort", () => reject(signal.reason), {
            once: true,
          }),
        ),
      ]);
      signal.throwIfAborted();
      if (!source) throw Error("Video is still loading. Please retry.");
      const output = await analyze(source, settings, signal, setStage);
      if (!signal.aborted) {
        setResult(output);
        video.current!.currentTime = 0;
      }
    } catch (e) {
      if (!signal.aborted)
        setError(
          e instanceof Error && e.name !== "TypeError"
            ? e.message
            : "Analysis failed. Check the video and connection, then retry.",
        );
    } finally {
      setJob(undefined);
    }
  }
  const reviewing = saved || !!result;
  const metrics = saved ? savedMetrics : result?.metrics;
  const events = saved ? savedEvents : result?.events;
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
            <h1>
              {saved
                ? "Precomputed sample results"
                : result
                  ? "Live analysis results"
                  : "Crossing analysis"}
            </h1>
            <p>
              {saved
                ? "Recorded YOLOv8n predictions · 50% line · 30% confidence"
                : result
                  ? "Choose a crossing to see the highlighted object."
                  : job
                    ? "Keep this tab open while the video is analyzed."
                    : "Explore precomputed crossings instantly or run YOLOv8n on your device."}
            </p>
          </div>
          <div className="actions">
            {!job && !saved && (
              <button className="primary sampleAction" onClick={showSample}>
                <ChartNoAxesColumn size={18} />
                View Sample Results
              </button>
            )}
            {reviewing && (
              <button className="secondary" onClick={() => reset(file)}>
                <RotateCcw size={16} />
                Adjust line
              </button>
            )}
            {saved && (
              <button className="primary sampleAction" onClick={submit}>
                <Play size={16} />
                Run Live Analysis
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
            {!saved && !job && (
              <button
                disabled={!!job}
                className="secondary"
                onClick={() => input.current?.click()}
              >
                <Film size={16} />
                Open video
              </button>
            )}
          </div>
        </div>
        {error && (
          <div role="alert">
            <AlertCircle size={18} />
            {error}
            {!src && !saved && !job && (
              <button
                className="link"
                onClick={() => {
                  setRetry(retry + 1);
                  setError("");
                }}
              >
                Retry
              </button>
            )}
          </div>
        )}
        <div className="grid">
          <Player
            key={saved ? "saved" : file ? "file" : "sample"}
            video={video}
            sample={!file}
            src={saved ? "./annotated.mp4" : src}
            poster={
              file ? undefined : saved ? "./annotated.jpg" : "./ljubljana.jpg"
            }
            precomputed={saved}
            clearStill={() => setStill(undefined)}
            loadingText={
              !saved && !file && !src && !error
                ? (clipProgress?.detail ?? "Loading sample video…")
                : undefined
            }
            ready={(duration) => {
              if (pendingSeek.current !== undefined) {
                video.current!.currentTime = Math.min(
                  pendingSeek.current,
                  duration - 0.001,
                );
                pendingSeek.current = undefined;
              }
            }}
            name={file?.name || "Ljubljana · Street traffic"}
            frame={0}
            setFrame={() => {}}
            line={config.line}
            move={(line) => !job && setConfig({ ...config, line })}
            overlay={
              saved && still ? (
                <img
                  className="instantFrame"
                  src={snapshots[still.frame]}
                  alt={
                    "Precomputed crossing at " +
                    still.time_s.toFixed(2) +
                    " seconds"
                  }
                />
              ) : (
                result && <Overlay video={video} result={result} />
              )
            }
          />
          {job ? (
            <Loading
              stage={!src && clipProgress ? clipProgress : stage}
              cancel={() => job.abort()}
            />
          ) : metrics && events ? (
            <Results
              key={saved ? "sample" : "live"}
              run={{ id: "browser", metrics }}
              events={events}
              downloadUrl={json(events)}
              seek={seek}
              precomputed={saved}
              snapshots={saved ? snapshots : undefined}
            />
          ) : (
            <Settings
              config={config}
              change={setConfig}
              submit={submit}
              action="Run Live Analysis"
            />
          )}
        </div>
        <div className="notes">
          <span>
            <Activity size={16} />
            {saved ? "Precomputed · PyTorch" : "Live · WebAssembly"} · YOLOv8n ·{" "}
            {saved ? savedMetrics.config.size : config.size} px ·{" "}
            {metrics ? metrics.frames_processed + " frames" : "15 fps sampling"}
          </span>
          {metrics ? (
            <div className="actions">
              {saved && (
                <a className="link" href="./annotated.mp4" download>
                  <Download size={15} />
                  Annotated MP4
                </a>
              )}
              <a
                className="link"
                href={json(metrics)}
                download={saved ? "precomputed-metrics.json" : "metrics.json"}
              >
                <Download size={15} />
                {!saved && metrics.processing_s.toFixed(1) + " s · "}Metrics
                JSON
              </a>
            </div>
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
              · Trimmed, muted and resized{saved ? " · Annotations added" : ""}
            </div>
          )}
          <div>
            <a href={repo}>VisionFlow &amp; Ultralytics YOLOv8n · AGPL-3.0</a> ·{" "}
            <a href="./NOTICE.txt">Notices</a>
          </div>
          <div>
            Live results expire after 30 minutes.{" "}
            <a href={repo + "#quick-start-on-macos-or-linux"}>Local Docker</a>{" "}
            adds history, manual labels and MP4 export for your own runs.
          </div>
        </footer>
      </main>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<BrowserApp />);
