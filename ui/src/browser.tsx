import { useRef, useState, useEffect } from "react";
import { createRoot } from "react-dom/client";
import { Studio } from "./Studio";
import { defaults, type Config, type Crossing } from "./types";
import { sampleReview, type Box, type Review } from "./analysis";
import { prepare, releaseEngine, type Stage, type Report } from "./engine";
const fps = 15;
const sample = "./ljubljana.mp4";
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

function BrowserApp() {
  const video = useRef<HTMLVideoElement>(null),
    input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File>();
  const [config, setConfig] = useState(defaults);
  const [error, setError] = useState("");
  const [result, setResult] = useState<Review | undefined>(() =>
    sampleReview("./annotated.mp4"),
  );
  const [stage, setStage] = useState<Stage>();
  const [job, setJob] = useState<AbortController>();
  const [url, setURL] = useState("");
  const [retry, setRetry] = useState(0);
  const [clipProgress, setClipProgress] = useState<Stage>();
  const media = useRef<Promise<string> | undefined>(undefined);
  useEffect(() => {
    const controller = new AbortController();
    let url = "";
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
      setURL(url);
      return url;
    }
    media.current = load();
    media.current.catch(() => {
      if (!controller.signal.aborted) {
        setClipProgress(undefined);
        setError(
          "Could not open the clip. Run again to retry the download or choose a local video.",
        );
      }
    });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [file, retry]);
  useEffect(() => {
    if (result?.kind !== "live") return;
    const timer = setTimeout(() => setResult(undefined), 30 * 60 * 1000);
    return () => clearTimeout(timer);
  }, [result]);
  function reset(f?: File, reference = false) {
    video.current?.pause();
    if (file !== f) setURL("");
    setFile(f);
    setError("");
    setConfig(defaults);
    setResult(f ? undefined : sampleReview("./annotated.mp4", reference));
  }
  async function run() {
    if (job) return;
    const controller = new AbortController();
    const signal = controller.signal;
    if (!url && error) {
      setRetry((n) => n + 1);
      setError("");
      return;
    }
    setJob(controller);
    video.current?.pause();
    setResult(undefined);
    setError("");
    setStage({ title: "Preparing video", detail: "Opening source clip" });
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
      if (!source) throw Error("Cannot decode video. Try another file.");
      const data = await analyze(source, config, signal, setStage);
      if (!signal.aborted) {
        if (video.current) video.current.currentTime = 0;
        setResult({ ...data, kind: "live", key: crypto.randomUUID() });
      }
    } catch (e) {
      if (!signal.aborted)
        setError(
          e instanceof Error && e.name !== "TypeError"
            ? e.message
            : "Cannot decode this video or load the detector. Check the file and retry.",
        );
    } finally {
      setStage(undefined);
      setJob(undefined);
    }
  }
  return (
    <>
      <input
        hidden
        ref={input}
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
      <Studio
        mode="browser"
        health="Browser edition"
        storage={
          result?.kind === "live"
            ? "Private · Results expire in 30 min"
            : "Local video · 15 s max · 20 MiB"
        }
        video={video}
        src={url}
        name={file?.name || "Ljubljana · Street traffic"}
        sample={!file}
        config={config}
        result={result}
        progress={job ? clipProgress || stage : undefined}
        error={error}
        run={run}
        change={(c) => {
          video.current?.pause();
          setConfig(c);
          setResult(undefined);
          setError("");
        }}
        edit={() => setResult(undefined)}
        reset={() => reset()}
        saved={() => reset(undefined, true)}
        upload={() => input.current?.click()}
        cancel={() => job?.abort()}
      />
    </>
  );
}
createRoot(document.getElementById("root")!).render(<BrowserApp />);
