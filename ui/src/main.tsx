import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import { X, ChevronRight, Trash2, History, Video } from "lucide-react";
import annotated from "./sample/annotated.mp4?url";
import { Studio } from "./Studio";
import { Annotation } from "./Annotation";
import {
  api,
  createRun,
  defaults,
  type Run,
  type Item,
  type Config,
} from "./types";
import { sampleReview, type Review } from "./analysis";
import type { Stage } from "./engine";

const server = import.meta.env.MODE === "server";
function App() {
  const [durable, setDurable] = useState<boolean>();
  const [annotating, setAnnotating] = useState(
    !server && location.hash === "#annotate",
  );
  const [config, setConfig] = useState(defaults),
    [file, setFile] = useState<File>(),
    [src, setSrc] = useState("/sample.mp4");
  const [error, setError] = useState(""),
    [health, setHealth] = useState("Checking"),
    [history, setHistory] = useState<Item[]>([]);
  const [progress, setProgress] = useState<Stage>();
  const [pending, setPending] = useState("");
  const [result, setResult] = useState<Review | undefined>(() =>
    server ? sampleReview(annotated) : undefined,
  );
  const input = useRef<HTMLInputElement>(null),
    video = useRef<HTMLVideoElement>(null),
    dialog = useRef<HTMLDialogElement>(null);
  const [name, setName] = useState("");
  useEffect(() => {
    const check = () =>
      api("/health")
        .then(() => setHealth("System online"))
        .catch(() => setHealth("Offline"));
    check();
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
      setSrc("/sample.mp4");
      return;
    }
    const url = URL.createObjectURL(file);
    setSrc(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);
  function reset(f?: File, show = false) {
    video.current?.pause();
    setFile(f);
    setName("");
    setResult(show ? sampleReview(annotated) : undefined);
    setError("");
    if (show) setConfig(defaults);
  }
  function change(c: Config) {
    video.current?.pause();
    if (!server && !file && name && name !== "ljubljana.mp4") {
      setError(
        "Reopen the original video to analyze it with different settings.",
      );
      return;
    }
    setConfig(c);
    setResult(undefined);
    setError("");
  }
  function fail(e: unknown) {
    setProgress(undefined);
    setError(e instanceof Error ? e.message : "Request failed.");
  }
  async function inspect(id: string, fromHistory = false) {
    dialog.current?.close();
    setError("");
    setResult(undefined);
    setProgress({ title: "Opening run", detail: "Reading metadata" });
    try {
      let data: Run;
      const start = performance.now();
      do {
        data = await api("/api/runs/" + id);
        if (data.status !== "processing") break;
        const { done, total } = data;
        const elapsed = (performance.now() - start) / 1000;
        const finishing = total > 0 && done >= total;
        setProgress({
          title: finishing ? "Encoding video" : "Analyzing video",
          detail:
            done +
            " / " +
            total +
            " frames · " +
            (server ? "Server CPU" : "Local CPU"),
          done,
          total,
          eta:
            !fromHistory && !finishing && done > 1
              ? ((total - done) * elapsed) / done
              : undefined,
        });
        await new Promise((r) => setTimeout(r, server ? 1000 : 450));
      } while (true);
      setConfig(data.settings);
      if (data.error || !data.metrics)
        throw Error(data.error || "Run unavailable.");
      const events = await api("/api/runs/" + id + "/events");
      setName(data.name);
      setResult({
        key: id,
        kind: "live",
        metrics: data.metrics,
        events,
        api: "/api/runs/" + id,
      });
      setProgress(undefined);
    } catch (e) {
      fail(e);
    }
  }
  async function run() {
    if (!server && !file && name && name !== "ljubljana.mp4") {
      setError("Reopen the original video before starting another analysis.");
      return;
    }
    video.current?.pause();
    setProgress({
      title: "Checking video",
      detail: "Submitting analysis settings",
    });
    setError("");
    setResult(undefined);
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
  function annotation(active: boolean) {
    video.current?.pause();
    setAnnotating(active);
    setError("");
    window.history.replaceState(
      null,
      "",
      location.pathname + (active ? "#annotate" : ""),
    );
  }
  async function list() {
    video.current?.pause();
    try {
      setError("");
      setHistory(await api("/api/runs"));
      annotation(false);
      dialog.current?.showModal();
    } catch (e) {
      fail(e);
    }
  }
  const storage = server
    ? durable === undefined
      ? "Checking run storage…"
      : durable
        ? "Private runs · Saved for 24 hours"
        : "Private runs · Up to 30 minutes · May reset on sleep"
    : "Up to 30 seconds · 50 MiB · 1080p";
  return (
    <>
      {!server && (
        <input
          hidden
          type="file"
          accept="video/*"
          ref={input}
          aria-label="Upload a clip"
          onChange={(e) => {
            const f = e.target.files?.[0];
            e.target.value = "";
            if (!f) return;
            if (f.size > 50 * 1024 ** 2) {
              setError("Video exceeds 50 MiB. Choose a shorter clip.");
              return;
            }
            reset(f);
          }}
        />
      )}
      <Studio
        mode={server ? "server" : "local"}
        {...{ health, storage, config, change, video, src, result, error, run }}
        progress={
          progress ||
          (pending ? { title: pending, detail: "Local CPU" } : undefined)
        }
        name={name || file?.name || "Ljubljana · Street traffic"}
        sample={!file && (server || !name || name === "ljubljana.mp4")}
        reset={() => reset()}
        saved={() => reset(undefined, true)}
        history={list}
        edit={() => change(config)}
        upload={server ? undefined : () => input.current?.click()}
        annotate={server ? undefined : () => annotation(true)}
        exitAnnotation={() => annotation(false)}
        annotation={
          !server && annotating ? (
            <div className="annotation-work">
              <Annotation
                key={src}
                {...{ src, file, config, setPending, pending }}
              />
            </div>
          ) : undefined
        }
      />
      <dialog ref={dialog} className="history" aria-label="Run history">
        <div className="panel-title">
          <History />
          <h2>Run history</h2>
          <span className="grow" />
          <button
            aria-label="Close history"
            onClick={() => dialog.current?.close()}
          >
            <X />
          </button>
        </div>
        <p>
          {!server
            ? "Eight most recent runs on this device"
            : durable === undefined
              ? "Checking storage…"
              : durable
                ? "Private to this browser. Runs expire 24 hours after submission."
                : "Private to this browser for up to 30 minutes. Sleep or a restart may clear the history."}
        </p>
        {!history.length && (
          <p>No runs yet. Run an analysis to save it here.</p>
        )}
        {history.map((row) => (
          <div className="row" key={row.id}>
            <button
              onClick={() => {
                setFile(undefined);
                inspect(row.id, true);
              }}
            >
              <Video />
              <strong>{row.name}</strong>
              <span>
                {row.settings.size} px · {Math.round(row.settings.line * 100)}%
                line
              </span>
              <time>{new Date(row.created).toLocaleString()}</time>
              <small>{row.status}</small>
              <ChevronRight />
            </button>
            {!server && (
              <button
                aria-label={"Delete " + row.name}
                disabled={row.status === "processing"}
                onClick={async () => {
                  if (confirm("Delete this run and its files?"))
                    try {
                      await api("/api/runs/" + row.id, { method: "DELETE" });
                      if (result?.key === row.id) reset();
                      list();
                    } catch (e) {
                      dialog.current?.close();
                      fail(e);
                    }
                }}
              >
                <Trash2 />
              </button>
            )}
          </div>
        ))}
      </dialog>
    </>
  );
}
createRoot(document.getElementById("root")!).render(<App />);
