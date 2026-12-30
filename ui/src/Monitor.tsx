import { useEffect, useRef, useState, type PointerEvent } from "react";
import {
  Maximize,
  Minimize,
  Play,
  Pause,
  StepBack,
  StepForward,
  Eye,
  EyeOff,
  MoveHorizontal,
  Film,
  Repeat2,
  Diamond,
  Scan,
  Layers,
} from "lucide-react";
import { type Box, type Workspace } from "./analysis";
import { stamp, type Crossing } from "./types";
import compactStrip from "./sample/compact.webp";
import strip from "./sample/strip.webp";
import preview from "./sample/preview.jpg";
import first from "./sample/22.webp?inline";
import last from "./sample/107.webp?inline";
export const stills: Record<number, string> = { 22: first, 107: last };

function draw(
  canvas: HTMLCanvasElement,
  frames: Box[][],
  frame: number,
  sourceWidth: number,
  focus?: number,
) {
  const boxes = frames[frame] ?? [];
  const ctx = canvas.getContext("2d")!;
  const compact = canvas.clientWidth < 560;
  const scale = canvas.width / 960;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.save();
  ctx.scale(scale, scale);
  ctx.font = "500 " + (compact ? 23 : 12) + 'px "IBM Plex Mono", monospace';
  if (focus !== undefined) {
    // Keep the gap when association is lost. Never draw a guessed position.
    const factor = 960 / sourceWidth;
    let connected = false;
    ctx.beginPath();
    for (const detections of frames.slice(Math.max(0, frame - 30), frame + 1)) {
      const box = detections.find((b) => b.id === focus)?.box;
      if (!box) {
        connected = false;
        continue;
      }
      const x = ((box[0] + box[2]) / 2) * factor,
        y = box[3] * factor;
      if (connected) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      connected = true;
    }
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#081211aa";
    ctx.lineWidth = compact ? 9 : 5;
    ctx.stroke();
    ctx.strokeStyle = "#ffda69";
    ctx.lineWidth = compact ? 5 : 2.5;
    ctx.stroke();
  }
  const occupied: number[][] = [];
  for (const b of [...boxes].sort(
    (a, b) =>
      Number(!!b.direction) - Number(!!a.direction) || b.score - a.score,
  )) {
    if (focus !== undefined && b.id !== focus) continue;
    const [x, y, r, d] = b.box.map((n) => (n * 960) / sourceWidth);
    const color = b.direction ? "#ffd338" : "#54f7d5";
    ctx.strokeStyle = color;
    ctx.lineWidth = compact ? 3.4 : b.direction ? 2.5 : 1.6;
    ctx.strokeRect(x, y, r - x, d - y);
    if (r - x > 60 && d - y > 60) {
      ctx.lineWidth = compact ? 5 : 3.2;
      for (const [cx, cy, dx, dy] of [
        [x, y, 1, 1],
        [x, d, 1, -1],
        [r, d, -1, -1],
        [r, y, -1, 1],
      ]) {
        ctx.beginPath();
        ctx.moveTo(cx + 10 * dx, cy);
        ctx.lineTo(cx, cy);
        ctx.lineTo(cx, cy + 10 * dy);
        ctx.stroke();
      }
    }
    const title =
      compact && !b.direction
        ? "#" + b.id
        : b.label.charAt(0).toUpperCase() +
          b.label.slice(1) +
          " #" +
          b.id +
          "  " +
          (b.score * 100).toFixed(0) +
          "%";
    const lineHeight = compact ? 31 : 21;
    const width = Math.ceil(ctx.measureText(title).width) + 12;
    const tx = Math.min(960 - width, Math.max(x, 0));
    let ty = Math.max(0, y - lineHeight);
    while (
      ty >= lineHeight + 2 &&
      occupied.some(
        ([l, t, w]) =>
          Math.abs(ty - t) < lineHeight + 1 &&
          tx < l + w + 3 &&
          l < tx + width + 3,
      )
    )
      ty -= lineHeight + 2;
    if (ty < y - lineHeight - 1) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x, ty + lineHeight);
      ctx.stroke();
    }
    occupied.push([tx, ty, width]);
    ctx.fillStyle = color;
    ctx.fillRect(tx, ty, width, lineHeight);
    ctx.fillStyle = "#071512";
    ctx.fillText(title, tx + 6, ty + lineHeight - 6);
  }
  ctx.restore();
}

type Props = Pick<
  Workspace,
  | "video"
  | "src"
  | "name"
  | "sample"
  | "config"
  | "change"
  | "result"
  | "progress"
> & {
  ready?: (d: number) => void;
  selected?: Crossing;
  select?: (event?: Crossing) => void;
  jump?: React.MutableRefObject<(t: number) => void>;
};
export function Monitor({
  video,
  src,
  name,
  sample,
  config,
  change,
  result,
  progress,
  selected,
  select = () => {},
  jump,
  ready,
}: Props) {
  const m = result?.metrics;
  const fps = m?.source.fps || m?.source.sampling_fps || 15;
  const recorded = result && result.kind !== "live";
  const [dim, setDim] = useState([
    m?.source.width || (sample ? 960 : 0),
    m?.source.height || (sample ? 540 : 0),
  ]);
  const [duration, setDuration] = useState(
    m ? m.frames_processed / fps : sample ? 10 : 0,
  );
  const [playing, setPlaying] = useState(false),
    [failed, setFailed] = useState(false),
    [speed, setSpeed] = useState(1),
    [loop, setLoop] = useState(false),
    [full, setFull] = useState(false);
  const [show, setShow] = useState(true);
  const [focus, setFocus] = useState<number>();
  useEffect(() => setFocus(undefined), [result?.key]);
  useEffect(() => {
    if (selected)
      setFocus((previous) =>
        previous === undefined ? undefined : selected.track_id,
      );
  }, [selected]);
  const [size, setSize] = useState(0);
  const [still, setStill] = useState<number | undefined>(
    result?.kind === "sample" ? result.events[0].frame : undefined,
  );
  const initial = result?.kind === "sample" ? result.events[0].frame : 0;
  const [time, setTime] = useState(initial / fps);
  const pending = useRef<number | undefined>(
    initial ? (initial + 0.25) / fps : undefined,
  );
  const canvas = useRef<HTMLCanvasElement>(null),
    deck = useRef<HTMLDivElement>(null);
  const [width, height] = dim;
  // Keep small labels crisp without allocating a 4K canvas for full-HD uploads.
  const canvasWidth = Math.min(1920, width * 2);
  const total = m?.frames_processed || Math.ceil(duration * fps);
  const frame = Math.max(
    0,
    Math.min(total - 1, Math.floor(time * fps + 0.00001)),
  );
  const fallback = !!result?.api && (failed || m?.output !== "annotated.mp4");
  const baked = !!result && !result.frames;
  const editable = !progress && !baked && !ready;
  const videoSrc = result?.api
    ? result.api + "/video"
    : result?.kind === "reference"
      ? result.video
      : src;
  useEffect(() => {
    if (!canvas.current || !result?.frames) return;
    draw(canvas.current, result.frames, frame, width, focus);
  }, [frame, result?.frames, show, width, height, size, focus]);
  useEffect(() => {
    const resize = new ResizeObserver(([entry]) =>
      setSize(entry.contentRect.width),
    );
    resize.observe(deck.current!);
    return () => resize.disconnect();
  }, []);
  useEffect(() => {
    const v = video.current;
    if (!v || !playing) return;
    let id = 0;
    function tick() {
      setTime(v!.currentTime);
      id = requestAnimationFrame(tick);
    }
    tick();
    return () => cancelAnimationFrame(id);
  }, [playing, video]);
  function seek(t: number, exact = false) {
    const v = video.current;
    const next = Math.max(0, Math.min(t, duration || t));
    v?.pause();
    setTime(next);
    setPlaying(false);
    if (!exact) select(undefined);
    if (v && v.readyState >= 1) {
      v.currentTime = next;
      pending.current = undefined;
    } else pending.current = next;
    if (recorded && exact && (!v || v.readyState < 2 || v.seeking))
      setStill(Math.floor(next * fps));
    else setStill(undefined);
  }
  if (jump) jump.current = (t) => seek(t, true);
  function event(e: Crossing) {
    select(e);
    seek((e.frame + 0.25) / fps, true);
  }
  useEffect(() => {
    if (result?.kind === "sample" && video.current?.readyState)
      seek((initial + 0.25) / fps, true);
    if (!recorded) setStill(undefined);
  }, [result?.key]);
  function toggle() {
    const v = video.current;
    if (!v || failed) return;
    if (v.paused) {
      setStill(undefined);
      v.play().catch((e) => {
        if (e.name !== "AbortError") setFailed(true);
      });
    } else v.pause();
  }
  function step(n: number) {
    seek((Math.max(0, Math.min(total - 1, frame + n)) + 0.25) / fps);
  }
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.altKey ||
        e.ctrlKey ||
        e.metaKey ||
        (e.target instanceof HTMLElement &&
          (e.target.closest(
            "input,select,a,summary,textarea,dialog,[contenteditable]",
          ) ||
            (e.code === "Space" && e.target.closest("button"))))
      )
        return;
      if (e.code === "Space" && !fallback) toggle();
      else if (e.key === "ArrowLeft") step(-1);
      else if (e.key === "ArrowRight") step(1);
      else return;
      e.preventDefault();
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  });
  useEffect(() => {
    const sync = () => setFull(!!document.fullscreenElement);
    document.addEventListener("fullscreenchange", sync);
    return () => document.removeEventListener("fullscreenchange", sync);
  }, []);
  function position(e: PointerEvent<HTMLDivElement>) {
    const bounds = e.currentTarget.getBoundingClientRect();
    const percent = Math.min(
      95,
      Math.max(5, Math.round(((e.clientX - bounds.left) * 100) / bounds.width)),
    );
    if (percent !== Math.round(config.line * 100)) {
      video.current?.pause();
      change({ ...config, line: percent / 100 });
    }
  }
  const displayTime = m && !playing && time < duration ? frame / fps : time;
  const scale = duration ? displayTime / duration : 0;

  const viewLine = show && (!baked || !result);
  return (
    <div className="deck" ref={deck}>
      <div className="sourcebar">
        <Film size={16} />
        <strong>{name}</strong>
        {recorded && (
          <span className="recorded">
            <Layers size={13} />
            Precomputed{result.kind === "reference" ? " · MP4" : ""}
          </span>
        )}
        <span className="grow" />
        {width > 0 && (
          <span className="resolution">
            {width} × {height}
          </span>
        )}
        {m && <span className="sourcefps">{fps.toFixed(0)} fps</span>}
        {result?.frames && (selected || focus !== undefined) && (
          <button
            className="isolate"
            aria-pressed={focus !== undefined}
            aria-label="Isolate track"
            title={
              focus === undefined
                ? "Isolate the selected track"
                : "Show all tracks"
            }
            onClick={() => {
              setShow(true);
              setFocus(focus === undefined ? selected?.track_id : undefined);
            }}
          >
            <Scan />
            <span>{focus === undefined ? "Isolate" : "Following"}</span> #
            {focus ?? selected?.track_id}
          </button>
        )}
        {!baked && (
          <button
            title={show ? "Hide overlays" : "Show overlays"}
            aria-label="Overlays"
            aria-pressed={show}
            onClick={() => {
              setShow(!show);
              setFocus(undefined);
            }}
          >
            {show ? <Eye /> : <EyeOff />}
            <span>Overlays</span>
          </button>
        )}
      </div>
      <div className="mat">
        <div
          className="picture"
          style={
            {
              "--ratio": (width || 960) / (height || 540),
            } as React.CSSProperties
          }
        >
          {fallback ? (
            <img
              src={result!.api + "/frames/" + frame}
              alt={"Annotated frame " + frame}
            />
          ) : (
            <>
              <video
                ref={video}
                src={videoSrc || undefined}
                poster={sample && !baked ? preview : undefined}
                playsInline
                muted
                loop={loop}
                preload="auto"
                aria-label={name}
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setDim([v.videoWidth, v.videoHeight]);
                  setDuration(v.duration);
                  ready?.(v.duration);
                  if (pending.current !== undefined) {
                    v.currentTime = pending.current;
                    pending.current = undefined;
                  }
                }}
                onSeeked={(e) => {
                  if (!e.currentTarget.seeking) {
                    setStill(undefined);
                    setTime(e.currentTarget.currentTime);
                  }
                }}
                onPlay={() => {
                  setPlaying(true);
                  select(undefined);
                }}
                onPause={(e) => {
                  setPlaying(false);
                  setTime(e.currentTarget.currentTime);
                }}
                onError={() => setFailed(true)}
              />
              {show && result?.frames && (
                <canvas
                  ref={canvas}
                  width={canvasWidth}
                  height={Math.round((canvasWidth * height) / width)}
                  aria-hidden="true"
                />
              )}
              {viewLine && (
                <div
                  className={"placement" + (editable ? "" : " locked")}
                  onPointerDown={(e) => {
                    if (editable) {
                      e.currentTarget.setPointerCapture(e.pointerId);
                      position(e);
                    }
                  }}
                  onPointerMove={(e) => {
                    if (e.currentTarget.hasPointerCapture(e.pointerId))
                      position(e);
                  }}
                >
                  {(ready || (!result && config.band > 0)) && (
                    <div
                      className="deadband"
                      style={{
                        left: config.line * 100 + "%",
                        width: (200 * config.band) / (width || 960) + "%",
                      }}
                    />
                  )}
                  <div
                    className="guide-line"
                    style={{ left: 100 * config.line + "%" }}
                  >
                    <b>{Math.round(config.line * 100)}%</b>
                    {editable && (
                      <span title="Drag crossing line">
                        <MoveHorizontal size={16} />
                      </span>
                    )}
                  </div>
                </div>
              )}
              {still !== undefined && stills[still] && (
                <img
                  className="instantFrame"
                  src={stills[still]}
                  alt={"Precomputed crossing frame " + still}
                />
              )}
              {focus !== undefined &&
                result?.frames &&
                !result.frames[frame]?.some((b) => b.id === focus) && (
                  <span className="track-missing">
                    Track #{focus} absent from this frame
                  </span>
                )}
              {failed && (
                <div className="media-error">
                  Cannot decode this clip. Try a supported MP4.
                </div>
              )}
            </>
          )}
        </div>
      </div>
      <div className="transport">
        {fallback ? (
          <strong>MP4 unavailable. Inspect the annotated frames.</strong>
        ) : (
          <>
            <button
              title="Previous frame (←)"
              aria-label="Previous frame"
              onClick={() => step(-1)}
              disabled={frame === 0}
            >
              <StepBack />
            </button>
            <button
              className="play"
              title={playing ? "Pause (Space)" : "Play (Space)"}
              aria-label={playing ? "Pause" : "Play"}
              onClick={toggle}
              disabled={!videoSrc || failed}
            >
              {playing ? (
                <Pause fill="currentColor" />
              ) : (
                <Play fill="currentColor" />
              )}
            </button>
            <button
              title="Next frame (→)"
              aria-label="Next frame"
              onClick={() => step(1)}
              disabled={frame >= total - 1}
            >
              <StepForward />
            </button>
            <div className="position">
              <b>{stamp(displayTime, true)}</b> / {stamp(duration, true)}
            </div>
            <button
              title="Loop playback"
              aria-label="Loop playback"
              aria-pressed={loop}
              onClick={() => setLoop(!loop)}
            >
              <Repeat2 />
            </button>
            <span className="grow" />
            {m && (
              <span className="framenum">
                Frame <b>{String(frame).padStart(3, "0")}</b> / {total}
              </span>
            )}
            <select
              aria-label="Playback speed"
              value={speed}
              onChange={(e) => {
                setSpeed(+e.target.value);
                video.current!.playbackRate = +e.target.value;
              }}
            >
              {[0.25, 0.5, 1, 1.5, 2].map((n) => (
                <option key={n} value={n}>
                  {n}×
                </option>
              ))}
            </select>
            <button
              title="Fullscreen"
              aria-label="Fullscreen"
              onClick={() => {
                if (full) document.exitFullscreen();
                else if (deck.current?.requestFullscreen)
                  deck.current.requestFullscreen();
                else
                  (
                    video.current as HTMLVideoElement & {
                      webkitEnterFullscreen: () => void;
                    }
                  ).webkitEnterFullscreen();
              }}
            >
              {full ? <Minimize /> : <Maximize />}
            </button>
          </>
        )}
      </div>
      <div className="ruler">
        <div className="ticks" aria-hidden="true">
          {Array.from({ length: 11 }, (_, i) => (
            <span key={i}>
              {stamp((duration * i) / 10, duration > 0 && duration < 10)}
            </span>
          ))}
        </div>
        <div
          className={
            "filmstrip" +
            (sample ? "" : " plain") +
            (size < 560 ? " compact" : "")
          }
          style={{
            backgroundImage: sample
              ? "url(" + (size < 560 ? compactStrip : strip) + ")"
              : undefined,
          }}
        >
          <div className="elapsed" style={{ width: 100 * scale + "%" }} />
          <input
            aria-label={fallback ? "Annotated frame" : "Seek video"}
            type="range"
            min={0}
            max={fallback ? total - 1 : duration}
            step={fallback ? 1 : 0.001}
            onKeyDown={(e) => {
              if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
                e.preventDefault();
                step(e.key === "ArrowLeft" ? -1 : 1);
              }
            }}
            value={fallback ? frame : time}
            aria-valuetext={
              "Frame " + frame + " at " + stamp(displayTime, true)
            }
            onChange={(e) =>
              seek(fallback ? (+e.target.value + 0.25) / fps : +e.target.value)
            }
          />
          {result?.events.map((e, i) => (
            <button
              key={i}
              className="cue"
              aria-pressed={e === selected}
              style={{ left: (100 * e.frame) / total + "%" }}
              title={
                e.class + " #" + e.track_id + " · " + stamp(e.time_s, true)
              }
              aria-label={
                "Crossing at frame " + e.frame + ", track " + e.track_id
              }
              onClick={() => event(e)}
            >
              <Diamond fill="currentColor" />
            </button>
          ))}
          <div className="playhead" style={{ left: 100 * scale + "%" }} />
        </div>
      </div>
    </div>
  );
}
