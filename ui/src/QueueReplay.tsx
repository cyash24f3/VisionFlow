import { useEffect, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import recording from "./queue-replay.json";

type Update = [number, string, number];
const jobs = (recording as Update[][])
  .slice()
  .sort((a, b) => a[0][0] - b[0][0]);
const duration = Math.max(...jobs.map((trace) => trace.at(-1)![0]));

export function QueueReplay() {
  const [time, setTime] = useState(2);
  const [playing, setPlaying] = useState(false);
  useEffect(() => {
    if (!playing) return;
    const start = performance.now() / 1000 - time;
    const timer = setInterval(() => {
      const elapsed = performance.now() / 1000 - start;
      setTime(Math.min(duration, elapsed));
      if (elapsed >= duration) setPlaying(false);
    }, 100);
    return () => clearInterval(timer);
  }, [playing]);
  return (
    <section className="queue-replay" aria-label="Recorded queue">
      <header>
        <h3>Four jobs on two workers</h3>
        <button
          onClick={() => {
            if (time === duration) setTime(0);
            setPlaying(!playing);
          }}
        >
          {playing ? <Pause /> : time === duration ? <RotateCcw /> : <Play />}
          {playing
            ? "Pause replay"
            : time === duration
              ? "Restart replay"
              : "Play replay"}
        </button>
      </header>
      <p>
        Recorded WebSocket updates from four signed-in users · 150 frames each
      </p>
      {jobs.map((trace, i) => {
        const [, state, frames] = trace.filter(([t]) => t <= time).at(-1) ?? [
          0,
          "submitting",
          0,
        ];
        return (
          <div className="queue-job" key={i} data-state={state}>
            <span>User {i + 1}</span>
            <progress
              aria-label={"User " + (i + 1) + " frames"}
              value={frames}
              max="150"
            />
            <span>
              {state === "processing"
                ? frames === 150
                  ? "encoding"
                  : frames + " / 150"
                : state}
            </span>
          </div>
        );
      })}
      <footer>
        <input
          aria-label="Replay time"
          type="range"
          min={0}
          max={duration}
          step="0.001"
          value={time}
          onChange={(e) => {
            setPlaying(false);
            setTime(+e.target.value);
          }}
        />
        <output>
          {time.toFixed(1)} / {duration.toFixed(1)} s
        </output>
      </footer>
    </section>
  );
}
