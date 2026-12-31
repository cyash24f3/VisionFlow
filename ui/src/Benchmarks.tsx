import { useRef, useState } from "react";
import { createPortal } from "react-dom";
import { ArrowUpRight, ChartColumn, Download, X } from "lucide-react";
import { jsonLink } from "./analysis";
import study from "./thresholds.json";
import ucsd from "./ucsd.json";
import report from "./mot17.json";
import timing from "./inference.json";
import hardware from "./hardware.json";
import identity from "./identity.json";
import finetune from "./finetune.json";
import batches from "./load.json";
import shorter from "./load-short.json";
import replay from "./queue-replay.json";
import { QueueReplay } from "./QueueReplay";
import "./benchmarks.css";

const pct = (value: number | null) =>
  value == null ? "—" : (100 * value).toFixed(1) + "%";
const baseline = report.runs[0];
const models = report.runs.filter((run) => run.light === 1);
const dark = report.runs.find((run) => run.light < 1)!;
const resultsUrl = jsonLink({
  mot17: report,
  study,
  ucsd,
  identity,
  finetune,
  timing,
  hardware,
  batches,
  shorter,
  replay,
});
function latency(model: string, size: number) {
  return (
    timing
      .find((row) => row.model === model && row.size === size)!
      .p50_ms.toFixed(1) + " ms"
  );
}
function median(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const i = Math.floor(sorted.length / 2);
  return (sorted[i] + sorted[sorted.length - 1 - i]) / 2;
}
function Workers() {
  const [short, setShort] = useState(false);
  const runs = short ? shorter : batches;
  const rows = [1, 2, 4, 8].map((count) => {
    const data = runs.filter((row) => row.clients === count);
    return {
      count,
      fps: median(data.map((row) => row.frames_per_s)),
      wait: median(data.flatMap((row) => row.jobs.map((job) => job.queue_s))),
      latency: median(data.map((row) => row.p50_s)),
    };
  });
  const peak = Math.max(...rows.map((row) => row.fps));
  return (
    <>
      <QueueReplay />
      <div role="group" className="queue-variants" aria-label="Benchmark clip">
        <button aria-pressed={!short} onClick={() => setShort(false)}>
          960 × 540 · 10 s
        </button>
        <button aria-pressed={short} onClick={() => setShort(true)}>
          480 × 270 · 4 s
        </button>
      </div>
      <p>
        Each client used a separate account. Two Celery workers shared Redis and
        Garage storage.
      </p>
      <div className="throughput">
        <h3>
          Combined throughput <small>frames per second</small>
        </h3>
        {rows.map((row) => (
          <div key={row.count}>
            <span>
              {row.count} {row.count === 1 ? "client" : "clients"}
            </span>
            <div>
              <i style={{ width: pct(row.fps / peak) }} />
            </div>
            <b>{row.fps.toFixed(1)}</b>
          </div>
        ))}
      </div>
      <table aria-label="Queue latency">
        <thead>
          <tr>
            <th>Clients</th>
            <th>Queue wait</th>
            <th>End to end</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.count}>
              <th scope="row">{row.count}</th>
              <td>{row.wait.toFixed(2)} s</td>
              <td>{row.latency.toFixed(2)} s</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p>
        Median of three batches per load. Queue wait pools individual jobs.
        End-to-end latency includes upload, queueing, processing and the
        completion message. All jobs passed input hash, frame count and video
        range checks.
      </p>
    </>
  );
}
const methods =
  "https://github.com/cyash24f3/VisionFlow/blob/main/docs/mot17.md";
const title = (model: string) =>
  model.startsWith("yolov8s") ? "YOLOv8s" : "YOLOv8n";
const precision = (model: string) =>
  model.split("-")[1]?.toUpperCase() ?? "FP32";

function Meter({ value }: { value: number | null }) {
  return (
    <span className="meter">
      <span>
        <i style={{ width: pct(value ?? 0) }} />
      </span>
      {pct(value)}
    </span>
  );
}

function Detectors() {
  const [index, setIndex] = useState(0);
  const run = models[index];
  const scores = run.tracking.VisionFlow;
  return (
    <>
      <p>
        Select a configuration to inspect missed detections and recall by
        condition.
      </p>
      <div className="bench-scroll">
        <table aria-label="Detector comparison">
          <thead>
            <tr>
              <th>Detector</th>
              <th>Format</th>
              <th>Precision</th>
              <th>Recall</th>
              <th>F1</th>
              <th>p50</th>
            </tr>
          </thead>
          <tbody>
            {models.map(({ model, size, tracking: { VisionFlow: m } }, i) => (
              <tr
                key={model + size}
                data-selected={i === index}
                onClick={() => setIndex(i)}
              >
                <th scope="row">
                  <button
                    aria-pressed={i === index}
                    aria-label={
                      title(model) + " " + size + " " + precision(model)
                    }
                    onClick={() => setIndex(i)}
                  >
                    <i />
                    {title(model)}{" "}
                    <small>
                      {size} px
                      <span className="compact-format">
                        {" "}
                        · {precision(model)}
                      </span>
                    </small>
                  </button>
                </th>
                <td>{precision(model)}</td>
                <td>{pct(m.precision)}</td>
                <td>{pct(m.recall)}</td>
                <td>
                  <Meter value={m.f1} />
                </td>
                <td>{latency(model, size)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <div className="bench-detail" aria-live="polite">
        <div>
          <h3>
            {title(run.model)} · {run.size} px · {precision(run.model)}
          </h3>
          <dl>
            {[
              ["Matched", scores.tp],
              ["False positives", scores.fp],
              ["Missed", scores.fn],
              ["Inference p50", latency(run.model, run.size)],
            ].map(([key, count]) => (
              <div key={key}>
                <dt>{key}</dt>
                <dd>{count.toLocaleString("en-US")}</dd>
              </div>
            ))}
          </dl>
        </div>
        <div>
          <h3>Recall by condition</h3>
          <dl>
            {[
              ["Visibility ≥ 50%", scores.visible_recall],
              ["Visibility < 50%", scores.occluded_recall],
              ["30+ pedestrians", scores.crowded_recall],
            ].map(([key, value]) => (
              <div key={key}>
                <dt>{key}</dt>
                <dd>
                  <Meter value={Number(value)} />
                </dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
      <p>
        At 30% simulated brightness, the 416 px FP32 nano model’s recall went
        from {pct(baseline.tracking.VisionFlow.recall)} to{" "}
        {pct(dark.tracking.VisionFlow.recall)}. Visibility comes from the
        dataset labels.
      </p>
      <p>
        Boxes match once at IoU ≥ 0.50. Confidence &gt; 0.30. Median CPU
        inference uses a separate rotating test. The CPU ran FP16 convolutions
        in FP32 and used quantized convolutions for INT8.
      </p>
      <h3>CPU, Apple GPU (MPS / CoreML) &amp; INT8 inference</h3>
      <div className="bench-scroll">
        <table aria-label="Hardware inference comparison">
          <thead>
            <tr>
              <th>Runtime</th>
              <th>Precision</th>
              <th>Input</th>
              <th>p50</th>
              <th>p95</th>
              <th>FPS</th>
            </tr>
          </thead>
          <tbody>
            {hardware.rows.map((row) => (
              <tr key={row.id}>
                <th scope="row">{row.runtime}</th>
                <td>{row.precision}</td>
                <td>{row.size} px</td>
                <td>{row.p50_ms.toFixed(1)} ms</td>
                <td>{row.p95_ms.toFixed(1)} ms</td>
                <td>{row.fps.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>{hardware.note}</p>
    </>
  );
}

function Trackers() {
  return (
    <>
      <p>
        YOLOv8n · 416 px · FP32. The first row uses the app threshold. The
        remaining trackers share detections above 10% confidence.
      </p>
      <div className="bench-scroll">
        <table aria-label="Tracker comparison">
          <thead>
            <tr>
              <th>Tracker</th>
              <th>IDF1</th>
              <th>Count</th>
              <th>Count MAE</th>
              <th>Event F1</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(baseline.tracking).map(
              ([name, m]) =>
                m && (
                  <tr key={name}>
                    <th scope="row">
                      {name === "VisionFlow"
                        ? "VisionFlow · 30%"
                        : name === "VisionFlow 0.10"
                          ? "VisionFlow · 10%"
                          : name}
                    </th>
                    <td>
                      <Meter value={m.idf1} />
                    </td>
                    <td>
                      {m.crossings} / {m.actual}
                    </td>
                    <td>{m.count_mae.toFixed(2)}</td>
                    <td>{pct(m.event_f1)}</td>
                  </tr>
                ),
            )}
          </tbody>
        </table>
      </div>
      <h3>Crossings by sequence</h3>
      <div className="bench-scroll">
        <table aria-label="Crossings by sequence">
          <thead>
            <tr>
              <th>Sequence</th>
              <th>Reference</th>
              <th>VisionFlow · 30%</th>
              <th>ByteTrack</th>
              <th>BoT-SORT</th>
            </tr>
          </thead>
          <tbody>
            {baseline.sequences.map(({ sequence, tracking }) => (
              <tr key={sequence}>
                <th scope="row">{sequence.replace("-FRCNN", "")}</th>
                <td>{tracking.VisionFlow.actual}</td>
                <td>{tracking.VisionFlow.crossings}</td>
                <td>
                  {"ByteTrack" in tracking && tracking.ByteTrack?.crossings}
                </td>
                <td>
                  {"BoT-SORT" in tracking && tracking["BoT-SORT"]?.crossings}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        IDF1 measures whether the same person keeps one identity. Count MAE
        averages absolute crossing errors per sequence. Event F1 pairs crossings
        in the same direction within one second.
      </p>
      <p>
        Reference events come from annotated tracks crossing the centre line
        with a ±6 px band. A matching total can hide missed and extra events.
      </p>
      <h3>Held-out identity ablation (MOT17 05, 10, 11, 13)</h3>
      <div className="bench-scroll">
        <table aria-label="Held-out tracker ablation">
          <thead>
            <tr>
              <th>Tracker variant</th>
              <th>Precision</th>
              <th>Det F1</th>
              <th>IDF1</th>
              <th>Event F1</th>
              <th>Extra</th>
            </tr>
          </thead>
          <tbody>
            {identity.results.map((row) => (
              <tr key={row.name}>
                <th scope="row">{row.name}</th>
                <td>{pct(row.precision)}</td>
                <td>{pct(row.f1)}</td>
                <td>
                  <Meter value={row.idf1} />
                </td>
                <td>{pct(row.event_f1)}</td>
                <td>{row.crossings - row.matched}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Paired ablation on 3,141 unseen frames using identical stock YOLOv8n
        detections. Kalman + two-stage ByteTrack raises pedestrian IDF1 from{" "}
        {pct(identity.results[3].idf1)} to {pct(identity.results[5].idf1)} while
        cutting extra crossings from{" "}
        {identity.results[3].crossings - identity.results[3].matched} to{" "}
        {identity.results[5].crossings - identity.results[5].matched}.
      </p>
    </>
  );
}

function Holdout() {
  const { selected, holdout } = study;
  const [baseline, preset] = holdout;
  const metrics = [
    ["Precision", "precision"],
    ["Recall", "recall"],
    ["Detection F1", "f1"],
    ["IDF1", "idf1"],
    ["Occluded recall", "occluded_recall"],
    ["Crowd recall", "crowded_recall"],
    ["Crossing F1", "event_f1"],
  ] as const;
  return (
    <>
      <p>
        We tested {study.validation.length} settings on sequences 02, 04 and 09.
        Giving detection F1 and IDF1 equal weight selected {selected.size} px,{" "}
        {selected.confidence * 100}% confidence, {selected.track_iou} track IoU
        and a {selected.max_missing}-frame gap.
      </p>
      <div className="bench-scroll">
        <table aria-label="Held-out comparison">
          <thead>
            <tr>
              <th>Sequences 05, 10, 11, 13</th>
              <th>Default</th>
              <th>Pedestrian preset</th>
            </tr>
          </thead>
          <tbody>
            {metrics.map(([label, k]) => (
              <tr key={k}>
                <th scope="row">{label}</th>
                <td>
                  <Meter value={baseline[k]} />
                </td>
                <td>
                  <Meter value={preset[k]} />
                </td>
              </tr>
            ))}
            <tr>
              <th scope="row">Crossings matched</th>
              {holdout.map((row) => (
                <td key={row.profile.size}>
                  {row.matched} / {row.actual}
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </div>
      <p>
        The preset finds more people but increases false positives and slightly
        reduces identity consistency. MOT17 crossings are derived from labelled
        tracks.
      </p>
      <div className="bench-scroll">
        <table aria-label="UCSD independent crossing counts">
          <thead>
            <tr>
              <th>UCSD · {ucsd.actual} crossings</th>
              <th>Matched</th>
              <th>Missed</th>
              <th>Extra</th>
              <th>F1</th>
            </tr>
          </thead>
          <tbody>
            {ucsd.runs.map((run, i) => (
              <tr key={i}>
                <th scope="row">{i ? "Pedestrian preset" : "Default"}</th>
                <td>{run.matched}</td>
                <td>{run.missed}</td>
                <td>{run.extra}</td>
                <td>{pct(run.f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p>
          Ma and Chan’s published line counts on 2,000 grayscale frames. Each
          prediction can match one event in the same direction within one
          second.
        </p>
      </div>
      <h3>Fine-tuned pedestrian YOLOv8n (sequence-disjoint)</h3>
      <div className="bench-scroll">
        <table aria-label="Fine-tuned detector comparison">
          <thead>
            <tr>
              <th>Detector · Tracker (640 px)</th>
              <th>Precision</th>
              <th>Det F1</th>
              <th>IDF1</th>
              <th>Crowd R</th>
              <th>Event F1</th>
            </tr>
          </thead>
          <tbody>
            {[
              ["Stock COCO · Greedy preset", finetune.holdout.base.preset_greedy],
              ["Stock COCO · Kalman + 2-Stage", finetune.holdout.base.kalman_two_stage],
              ["Fine-tuned · Kalman + 2-Stage", finetune.holdout.tuned.kalman_two_stage],
              [
                "Fine-tuned · Kalman high-recall",
                finetune.holdout.tuned.kalman_high_recall,
              ],
            ].map(([label, row]) => (
              <tr key={label as string}>
                <th scope="row">{label as string}</th>
                <td>{pct((row as typeof finetune.holdout.base.preset_greedy).precision)}</td>
                <td>{pct((row as typeof finetune.holdout.base.preset_greedy).f1)}</td>
                <td>
                  <Meter value={(row as typeof finetune.holdout.base.preset_greedy).idf1} />
                </td>
                <td>
                  {pct((row as typeof finetune.holdout.base.preset_greedy).crowded_recall)}
                </td>
                <td>{pct((row as typeof finetune.holdout.base.preset_greedy).event_f1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p>
        Backbone-frozen YOLOv8n fine-tuned on MOT17 sequences 02 and 04,
        calibrated on sequence 09, and scored on unseen sequences 05, 10, 11 and
        13. Fine-tuning improves calibrated IDF1 and high-recall crowd crossing
        F1, while stock COCO stays the general-purpose default across moving
        viewpoints.
      </p>
    </>
  );
}
export function Benchmarks({ pause }: { pause: () => void }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [section, setSection] = useState("Holdout");
  const load = section === "Queue";
  const held = section === "Holdout";
  return (
    <>
      <button
        className="bench-open"
        aria-label="Benchmarks"
        title="Benchmarks"
        onClick={() => {
          pause();
          ref.current?.showModal();
        }}
      >
        <ChartColumn />
        <span>Benchmarks</span>
      </button>
      {createPortal(
        <dialog
          ref={ref}
          onClose={() => setSection("Holdout")}
          className="bench"
          aria-labelledby="bench-title"
        >
          <div className="panel-title">
            <ChartColumn />
            <h2 id="bench-title">Benchmarks</h2>
            <span className="grow" />
            <button
              aria-label="Close benchmarks"
              onClick={() => ref.current?.close()}
            >
              <X />
            </button>
          </div>
          <div className="bench-body">
            <div className="bench-head">
              <div>
                <h3>
                  {load ? (
                    <>
                      Queue <span>/</span> Concurrency
                    </>
                  ) : (
                    <>
                      MOT17 <span>/</span> Pedestrians
                    </>
                  )}
                </h3>
                <p>
                  {held ? (
                    <>
                      3,141 held-out frames ·{" "}
                      {study.holdout[0].gt.toLocaleString("en-US")} labelled
                      boxes · 4 sequences
                    </>
                  ) : load ? (
                    <>
                      {[...batches, ...shorter].reduce(
                        (n, b) => n + b.jobs.length,
                        0,
                      )}{" "}
                      jobs · 2 workers · 2 clips · 3 rounds
                    </>
                  ) : (
                    <>
                      {report.frames} frames ·{" "}
                      {baseline.tracking.VisionFlow.gt.toLocaleString("en-US")}{" "}
                      labelled boxes · {baseline.sequences.length} training
                      sequences
                    </>
                  )}
                </p>
              </div>
              <a download="visionflow-benchmarks.json" href={resultsUrl}>
                <Download />
                Results JSON
              </a>
            </div>
            <div
              className="bench-switch"
              role="group"
              aria-label="Benchmark section"
            >
              {["Holdout", "Detection", "Tracking", "Queue"].map((label) => (
                <button
                  key={label}
                  aria-pressed={section === label}
                  onClick={() => setSection(label)}
                >
                  {label}
                </button>
              ))}
            </div>
            {held ? (
              <Holdout />
            ) : load ? (
              <Workers />
            ) : section === "Tracking" ? (
              <Trackers />
            ) : (
              <Detectors />
            )}
            <div className="bench-foot">
              Recorded experiment on Apple M5 · Separate from your video
              <a
                href={load ? methods.replace("mot17.md", "queue.md") : methods}
                target="_blank"
                rel="noreferrer"
              >
                Methodology <ArrowUpRight />
              </a>
            </div>
          </div>
        </dialog>,
        document.body,
      )}
    </>
  );
}
