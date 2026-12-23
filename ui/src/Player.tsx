import { useState, useRef, useEffect, type RefObject } from "react";
import {
  Play,
  Pause,
  Maximize,
  MoveHorizontal,
  Film,
  ScanLine,
} from "lucide-react";
import { stamp, type Run } from "./types";

type Props = {
  video: RefObject<HTMLVideoElement | null>;
  src: string;
  name: string;
  sample: boolean;
  run?: Run;
  band?: number;
  precomputed?: boolean;
  clearStill?: () => void;
  loadingText?: string;
  poster?: string;
  overlay?: React.ReactNode;
  ready?: (duration: number) => void;
  line: number;
  move: (x: number) => void;
  frame: number;
  setFrame: (x: number) => void;
};
export function Player({
  video,
  src,
  name,
  sample,
  run,
  band,
  precomputed,
  clearStill,
  loadingText,
  poster,
  overlay,
  ready,
  line,
  move,
  frame,
  setFrame,
}: Props) {
  const [time, setTime] = useState(0),
    [duration, setDuration] = useState(0),
    [playing, setPlaying] = useState(false),
    [resolution, setResolution] = useState(""),
    [speed, setSpeed] = useState(1),
    [failed, setFailed] = useState(false);
  const [buffering, setBuffering] = useState(!!precomputed);
  const stage = useRef<HTMLDivElement>(null);
  const metrics = run?.metrics;
  const fallback = metrics && (failed || metrics.output !== "annotated.mp4");
  useEffect(() => {
    setTime(0);
    setDuration(0);
    setPlaying(false);
    setFailed(false);
    setResolution("");
    setSpeed(1);
  }, [src]);
  function position(e: React.PointerEvent) {
    const box = e.currentTarget.getBoundingClientRect();
    move(
      Math.min(
        95,
        Math.max(5, Math.round(((e.clientX - box.left) / box.width) * 100)),
      ) / 100,
    );
  }
  return (
    <section className="card viewer">
      <div className="bar">
        <Film size={18} />
        <strong className="trim">{name}</strong>
        {sample && !metrics && (
          <span className="tag">{precomputed ? "Precomputed" : "Sample"}</span>
        )}
        <span className="push meta">
          {resolution}
          {metrics ? " · " + metrics.source.fps.toFixed(1) + " fps" : ""}
        </span>
      </div>
      <div ref={stage} className="stage">
        {fallback ? (
          <>
            <img
              src={"/api/runs/" + run.id + "/frames/" + frame}
              alt={"Annotated frame " + frame}
            />
            <div className="controls">
              Frame {frame}{" "}
              <input
                aria-label="Annotated frame"
                type="range"
                min={0}
                max={metrics.frames_processed - 1}
                value={frame}
                onChange={(e) => setFrame(+e.target.value)}
              />
            </div>
          </>
        ) : (
          <>
            <div className="screen">
              <video
                key={src}
                ref={video}
                src={src || undefined}
                poster={poster}
                playsInline
                muted
                preload="auto"
                onLoadedMetadata={(e) => {
                  const v = e.currentTarget;
                  setResolution(v.videoWidth + " × " + v.videoHeight);
                  setDuration(v.duration);
                  ready?.(v.duration);
                }}
                onLoadedData={() => setBuffering(false)}
                onSeeking={() => setBuffering(true)}
                onWaiting={() => setBuffering(true)}
                onCanPlay={() => setBuffering(false)}
                onSeeked={(e) => {
                  if (!e.currentTarget.seeking) clearStill?.();
                  setTime(e.currentTarget.currentTime);
                  setBuffering(false);
                }}
                onTimeUpdate={(e) => setTime(e.currentTarget.currentTime)}
                onPlay={() => {
                  clearStill?.();
                  setPlaying(true);
                }}
                onPause={() => setPlaying(false)}
                onError={() => setFailed(true)}
              />
              {overlay}
              {!metrics && !precomputed && !overlay && !failed && (
                <div
                  className={
                    band === undefined ? "placement" : "placement fixed"
                  }
                  onPointerDown={(e) => {
                    e.currentTarget.setPointerCapture(e.pointerId);
                    position(e);
                  }}
                  onPointerMove={(e) => {
                    if (e.currentTarget.hasPointerCapture(e.pointerId))
                      position(e);
                  }}
                >
                  {band !== undefined && band > 0 && (
                    <div
                      className="guide"
                      style={{
                        left: line * 100 + "%",
                        width:
                          (200 * band) / (video.current?.videoWidth || 960) +
                          "%",
                      }}
                    />
                  )}
                  <div className="countline" style={{ left: line * 100 + "%" }}>
                    <span>{Math.round(line * 100)}%</span>
                    {band === undefined && (
                      <i>
                        <MoveHorizontal size={18} />
                      </i>
                    )}
                  </div>
                </div>
              )}
              {failed && (
                <div className="noPreview">
                  Preview unavailable for this video.
                </div>
              )}
            </div>
            <div className="controls">
              <button
                aria-label={playing ? "Pause" : "Play"}
                disabled={!duration}
                onClick={() =>
                  playing
                    ? video.current?.pause()
                    : video.current?.play().catch(() => setFailed(true))
                }
              >
                {playing ? (
                  <Pause size={18} fill="currentColor" />
                ) : (
                  <Play size={18} fill="currentColor" />
                )}
              </button>
              <span>
                {stamp(time, true)} <b>/</b>{" "}
                {stamp(isFinite(duration) ? duration : 0)}
              </span>
              <input
                type="range"
                aria-label="Seek video"
                max={isFinite(duration) ? duration : 0}
                min="0"
                step=".01"
                value={time}
                style={
                  {
                    "--fill": (time / duration || 0) * 100 + "%",
                  } as React.CSSProperties
                }
                onChange={(e) => {
                  clearStill?.();
                  if (video.current)
                    video.current.currentTime = +e.target.value;
                  setTime(+e.target.value);
                }}
              />
              <button
                aria-label="Playback speed"
                onClick={() => {
                  const rate =
                    speed === 1
                      ? 1.5
                      : speed === 1.5
                        ? 2
                        : speed === 2
                          ? 0.5
                          : 1;
                  setSpeed(rate);
                  if (video.current) video.current.playbackRate = rate;
                }}
              >
                {speed}×
              </button>
              <button
                aria-label="Fullscreen"
                onClick={() =>
                  document.fullscreenElement
                    ? document.exitFullscreen()
                    : stage.current?.requestFullscreen()
                }
              >
                <Maximize size={17} />
              </button>
            </div>
          </>
        )}
      </div>
      <div className="hint">
        <ScanLine size={16} />
        {loadingText
          ? loadingText
          : precomputed && overlay
            ? "Precomputed crossing frame · " +
              (failed ? "Playback unavailable." : "Waiting for video playback…")
            : precomputed && buffering && !failed
              ? "Loading annotated footage · You can select events now."
              : fallback
                ? "MP4 unavailable. Inspect the annotated frames."
                : failed
                  ? "Try another MP4, MOV or WebM video."
                  : precomputed
                    ? "Precomputed footage · Choose an event to jump to its crossing."
                    : metrics || overlay
                      ? "Annotated video · Select an event to inspect its frame."
                      : band !== undefined
                        ? "Mark when the object’s bottom centre first clears the shaded band on the opposite side."
                        : "Drag the line on the video or use the position slider."}
      </div>
    </section>
  );
}
