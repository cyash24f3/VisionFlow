import { useState } from "react";
import {
  CarFront,
  PersonStanding,
  Bike,
  Bus,
  Truck,
  Settings2,
  RotateCcw,
  Check,
  ChevronDown,
  Play,
  ScanLine,
  Download,
  ArrowRight,
  ArrowLeft,
  ChevronRight,
  FileJson,
} from "lucide-react";
import {
  defaults,
  classes,
  stamp,
  type Config,
  type Crossing,
  type Run,
} from "./types";
const icons = [PersonStanding, Bike, CarFront, Bike, Bus, Truck];
export function Settings({
  config: c,
  change,
  submit,
  action = "Analyze video",
}: {
  config: Config;
  change: (v: Config) => void;
  submit: () => void;
  action?: string;
}) {
  return (
    <section className="card settings">
      <div className="bar">
        <Settings2 size={19} />
        <h2>Analysis settings</h2>
        <button
          className="push reset"
          title="Reset settings"
          aria-label="Reset settings"
          onClick={() => change(defaults)}
        >
          <RotateCcw size={16} />
        </button>
      </div>
      <div className="pad">
        {(["line", "confidence"] as const).map((k) => (
          <label className="range" key={k}>
            <span>
              {k === "line" ? "Line position" : "Confidence threshold"}
              <output aria-hidden="true">{Math.round(c[k] * 100)}%</output>
            </span>
            <input
              type="range"
              aria-label={
                k === "line" ? "Line position" : "Confidence threshold"
              }
              min={5}
              max={95}
              value={Math.round(c[k] * 100)}
              style={
                {
                  "--fill": ((c[k] - 0.05) / 0.9) * 100 + "%",
                } as React.CSSProperties
              }
              onChange={(e) => change({ ...c, [k]: +e.target.value / 100 })}
            />
          </label>
        ))}
        <div className="row">
          <strong>Object classes</strong>
          <button
            className="link push"
            onClick={() =>
              change({ ...c, classes: c.classes.length === 6 ? [] : classes })
            }
          >
            {c.classes.length === 6 ? "Clear all" : "Select all"}
          </button>
        </div>
        <div className="classes">
          {classes.map((cls, i) => {
            const Icon = icons[i],
              active = c.classes.includes(cls);
            return (
              <button
                key={cls}
                aria-pressed={active}
                onClick={() =>
                  change({
                    ...c,
                    classes: active
                      ? c.classes.filter((x) => x !== cls)
                      : [...c.classes, cls],
                  })
                }
              >
                <Icon size={16} />
                {cls}
                {active && <Check size={14} className="push" />}
              </button>
            );
          })}
        </div>
        <details>
          <summary>
            Advanced settings <ChevronDown size={16} />
          </summary>
          <label>
            Input size
            <select
              value={c.size}
              onChange={(e) => change({ ...c, size: +e.target.value })}
            >
              {[320, 416, 640].map((n) => (
                <option key={n} value={n}>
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
                change({
                  ...c,
                  band: Math.min(80, Math.max(0, Math.round(+e.target.value))),
                })
              }
            />
          </label>
        </details>
        <button
          disabled={!c.classes.length}
          className="primary"
          onClick={submit}
        >
          <Play fill="currentColor" size={16} />
          {action}
        </button>
      </div>
    </section>
  );
}

export function Results({
  run,
  events,
  seek,
  downloadUrl,
  precomputed,
  snapshots,
}: {
  run: {
    metrics?: Pick<
      NonNullable<Run["metrics"]>,
      | "crossings"
      | "left_to_right"
      | "right_to_left"
      | "crossing_tracks"
      | "track_ids"
      | "accuracy"
    >;
    id: string;
  };
  events: Crossing[];
  seek: (e: Crossing) => void;
  downloadUrl?: string;
  precomputed?: boolean;
  snapshots?: Record<number, string>;
}) {
  const m = run.metrics!;
  const [selected, setSelected] = useState(-1);
  return (
    <section className="card results">
      <div className="bar">
        <ScanLine size={18} />
        <h2>Crossing events</h2>
        <span className="tag">{m.crossings}</span>
        <a
          className="push link"
          href={downloadUrl ?? "/api/runs/" + run.id + "/events"}
          download={precomputed ? "precomputed-events.json" : "events.json"}
        >
          <Download size={15} />
          JSON
        </a>
      </div>
      <div className="counts">
        <div>
          <ArrowRight />
          Left to right<strong>{m.left_to_right}</strong>
        </div>
        <div>
          <ArrowLeft />
          Right to left<strong>{m.right_to_left}</strong>
        </div>
      </div>
      <p className="small">
        {m.crossing_tracks} distinct crossing IDs · {m.track_ids} total track
        IDs
      </p>
      <div className="events">
        {events.map((e, i) => {
          const Icon = icons[classes.indexOf(e.class)];
          return (
            <button
              key={i}
              className={i === selected ? "selected" : ""}
              onClick={() => {
                setSelected(i);
                seek(e);
              }}
            >
              {snapshots?.[e.frame] ? (
                <img className="eventFrame" src={snapshots[e.frame]} alt="" />
              ) : (
                <span className="object">
                  <Icon size={20} />
                </span>
              )}
              <span>
                <strong>
                  {e.class} #{e.track_id}
                </strong>
                <small>
                  {e.direction.replaceAll("_", " ")} ·{" "}
                  {Math.round(e.confidence * 100)}%
                </small>
              </span>
              <time className="push">{stamp(e.time_s, true)}</time>
              <ChevronRight size={15} />
            </button>
          );
        })}
        {!m.crossings && (
          <div className="empty">
            No crossings detected. Try moving the line closer to the path of a
            moving object.
          </div>
        )}
      </div>
      {selected >= 0 && events[selected] && (
        <div className="snippet">
          <FileJson size={15} />
          Event JSON<pre>{JSON.stringify(events[selected], null, 2)}</pre>
        </div>
      )}
      <div className="resultFoot">{m.accuracy}</div>
    </section>
  );
}
