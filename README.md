# VisionFlow

**[Live Docker app](https://cyash24f3-visionflow.onrender.com/)** · No login required

The workstation opens on a precomputed crossing. Select **Run server analysis** to process the sample on the server, play the annotated video and download the events and metrics as JSON.

Render Free sleeps after 15 idle minutes. Allow about a minute to wake up. The live app uses [PostgreSQL](deploy/README.md#durable-postgresql-mode) to keep completed results for 24 hours from submission. Reopen **Run history** in the same browser to continue reviewing them.

**[Live browser demo](https://cyash24f3.github.io/VisionFlow/)** · No account required · The workstation opens on a precomputed crossing.

Count people and vehicles crossing a line in short videos. Pick a crossing to see its bounding box, direction, timestamp and track ID. Export events and performance metrics as JSON.

![VisionFlow showing a precomputed car crossing in Ljubljana](docs/crossing.png)

## Crossing report

Select **Report** beside Crossing events to check event totals, unique track IDs and both travel directions against the run metrics. Filter by class or direction, jump to a frame, or export the selected rows as CSV. The checks cover internal consistency. Detector accuracy requires annotated ground truth.

## Workstation controls

The opening frame shows a recorded event. Amber marks the crossing and teal marks other detections. Drag the line or adjust its slider to configure the next analysis. Changing the settings clears the previous measurements. A result with annotations encoded into its video must be reopened with **Adjust** to drag the line on the source.

- Select a diamond or crossing row to jump to its frame. The track plot shows the detection box’s horizontal center over time. It appears for the recorded sample and browser runs where individual boxes are available. The server returns an annotated video and event records.
- Use Space for playback and the arrow keys to step through the analysis when player controls are not focused. The frame index starts at zero. Browser runs sample the source at 15 fps.
- Download event JSON from the log and metrics from the toolbar. The sample and server results include a video download. Browser-only live results have canvas overlays and JSON exports.
- The sample shows processing measurements from the recorded PyTorch run. Live results report only measured quantities. Detector latency includes more than model inference. The browser reports mean inference time. Server runs show median inference time when available.

To regenerate the review tracks and filmstrip after setup, run `.venv/bin/python -m scripts.sample_tracks` from the root. This replays the sample with the existing native detector and verifies the events against the published JSON before writing the assets. The MP4 in the UI source is byte-identical to the licensed sample export and is included for the restricted Docker build context.

## Full-stack Docker edition

[Build and test the public FastAPI service](deploy/README.md) with `Dockerfile.public`. The React player submits fresh jobs to a server-side CPU detector with private run history, guest isolation and annotated video playback. The browser demo runs separately on GitHub Pages.

## Browser edition

### View Sample Results

Open the **precomputed** results to inspect two recorded crossings without loading the model or running inference. The event list, counts, metrics and two small crossing frames ship with the interface. You can inspect a selected crossing while the video buffers. The player draws saved tracks over the source clip. **Sample Results** opens the annotated MP4 separately. Click either event to seek, play the clip or download the MP4 and both JSON files.

The [events](ui/src/sample/events.json) and [metrics](ui/src/sample/metrics.json) came from a real local PyTorch YOLOv8n run on the [Ljubljana sample](samples/ljubljana.mp4), with a 416 px long side, 50% line, ±6 px band and 30% confidence. The [annotated clip](samples/annotated.mp4) was re-encoded for streaming at the original resolution and frame rate. The metrics describe the original native run. [Regression tests](tests/test_sample.py) check the source hash, media and agreement with a new model run. There are no independent labels.

### Run Live Analysis

Use **Run Live Analysis** for fresh in-browser inference. Starting from the preview uses the sample defaults. For custom settings, drag the line to 35% and run again. Try **Open video** for your own permitted clip. Event times and track IDs can differ from the recorded sample.

The first live analysis needs roughly 24 MiB of model and WebAssembly assets before compression. Live analysis shows video preparation, download progress, runtime startup, frame count, throughput and stage estimates based on measured progress. Network estimates can fluctuate. The [loader](ui/src/engine.ts) checks both assets against build-time SHA-256 hashes, caches verified bytes when storage permits, and reuses the initialized worker for five idle minutes. Each run resets tracks and settings. A reload initializes a new worker and can use cached bytes. Storage eviction or private browsing restrictions can cause fresh downloads. The cache contains only the model and runtime.

Use a modern browser with WebAssembly SIMD, module workers and H.264 playback. Keep the tab open while the progress bar advances. The app samples at 15 fps, up to 225 frames, 15 seconds, 20 MiB and 1920 × 1080 pixels. Local videos remain on the device. One job runs per tab. Live results expire after 30 minutes, on replacement or on reload.

The browser shares the React player, controls and event list with the local app. It uses the same checkpoint, RGB normalization, stride-32 letterboxing, confidence threshold, best-class selection, class-aware NMS and tracking rules. [Worker](web/infer.mjs) runs the FP32 graph on a single WASM CPU thread. [Detection and tracking](web/detection.mjs) ports the Python logic. Browser decoding, canvas interpolation, floating-point rounding and sampling can change boxes, IDs and events. The sample has 150 frames at 15 fps. Other clips are resampled and may miss short crossings.

Use the local stack for original-rate processing, annotated MP4 export for new runs, persistent history, manual labels, CSV scoring and the REST API. The static site has no backend or upload endpoint. Its relative `health.json` identifies the published source revision and graph hash only.

```mermaid
flowchart LR
  Clip[Video] --> UI[React player]
  UI -->|RGB frames| Worker[ONNX Runtime Web]
  Worker --> Track[IoU tracking and crossing rules]
  Track --> View[Canvas overlay and JSON]
  UI -->|Local edition| API[FastAPI]
  API --> CPU[One YOLOv8n worker]
  CPU --> Art[Annotated MP4 and JSON]
  API --> DB[(SQLite history)]
```

### Build and test the browser edition

Use Node.js 24 with npm and a Git checkout. The reviewed static build uses relative paths and writes only to `publish/`. Publish the contents of that directory on the Pages branch after testing.

```sh
(cd web && npm ci --ignore-scripts --no-audit --no-fund && node --test test.mjs)
(cd ui && npm ci --no-audit --no-fund && npm run lint && node pages.mjs)
(cd publish && ../ui/node_modules/.bin/vite preview --outDir . --host 127.0.0.1 --port 8080 --strictPort)
# In another terminal
cd ui
npx playwright install chromium
export APP_URL=http://127.0.0.1:8080/
node sample-smoke.mjs
node pages-smoke.mjs
node engine-smoke.mjs
node performance.mjs
```

### Browser timing check

One paired local check in Chromium 160 on Apple Silicon. Each build used a fresh signed-out browser context, a loopback static server and the same 150-frame sample at 416 px. The cold run started with an empty cache. The warm run repeated identical settings immediately in the same tab. Times in seconds run from the live button action to visible events after video readiness. Detector setup includes asset reads, worker startup and session initialization. The processing column includes frame seeking, inference and tracking.

| Build | Run | Detector setup | Processing | Click to events |
| --- | --- | ---: | ---: | ---: |
| Previous, e26d16b | Cold | 0.262 | 14.736 | 15.474 |
| Previous, e26d16b | Warm | 0.233 | 14.630 | 15.420 |
| Updated | Cold | 0.302 | 14.405 | 14.991 |
| Updated | Warm | <0.001 | 14.334 | 14.898 |
| Updated | Reload with cached assets | 0.217 | 16.388 | 16.923 |

These individual observations do not establish an inference speedup. The updated cold setup took slightly longer. The updated warm run made zero model or runtime requests. Reload read the cached assets and rebuilt the session. Live metrics also separate asset time, initialization and cumulative ONNX session calls. Timing varies with device load, caching and connection quality. The precomputed path skips this entire stage.

Run [performance.mjs](ui/performance.mjs) as above against each static build, setting `BASELINE=1` when testing the previous UI. For a matched timing comparison both builds can use `python3 -m http.server 8080 --bind 127.0.0.1 -d publish`. Use a byte-range capable server such as the Vite preview above for seeking in the streamed MP4.

## Quick start on macOS or Linux

Run from this directory. Use Python 3.12 via uv, Node.js 24 with npm, curl and a current H.264-capable browser. The native target is Apple Silicon or Linux CPU. On a minimal Debian/Ubuntu install, OpenCV may need the system libraries for GL, GLib and OpenMP. The Dockerfile lists the Debian packages.

```sh
./demo setup
./demo start
curl -fsS http://127.0.0.1:8011/health
# In a separate terminal, run ./demo test when ready.
# Run ./demo stop after the demo.
```

Open [VisionFlow](http://127.0.0.1:8011/) while running. [Swagger](http://127.0.0.1:8011/docs) and [OpenAPI JSON](http://127.0.0.1:8011/openapi.json) share the port. The successful health body is `{"service":"visionflow","status":"ok"}`. A missing detector or unavailable database yields 503 with status `unavailable`. Health checks read the SQLite index and check readiness, without running inference.

- Setup creates `.venv` from `uv.lock`, verifies or downloads the 6.2 MiB detector into `models/` and builds `ui/dist` using `ui/package-lock.json`. The first setup needs internet. The bundled sample, built UI, cached model and native runtime work locally afterwards. Swagger's interactive assets may need network access. No account, cloud service, training or GPU is required.
- The model extra is optional for development tests and required for analysis. With the venv installed, `.venv/bin/python scripts/weights.py` restores a missing model. Restart after correcting a startup failure. No HOG fallback was needed. Never substitute an untrusted checkpoint.
- Start launches one local Uvicorn process and waits for readiness. Logs and the PID record are in `.cache/`. If 8011 is occupied, use `VISIONFLOW_PORT=8021 ./demo start` and the printed URL. Set `VISIONFLOW_DATA` for a separate writable data directory. Export variables in the shell for native use. Compose also reads `.env`.
- The API runs even if the UI is missing. After the Python and weights steps, `./demo start` will serve an API hint at the root. Restore the UI with `(cd ui && npm ci && npm run build)` and restart. For development, `(cd ui && npm run dev)` proxies the default API from port 5171.
- `./demo test` runs Ruff, fast model-free tests, TypeScript checks, the production build and a separate real-model test. It does not require a running server. A smaller CI-style run uses `UV_PROJECT_ENVIRONMENT=.cache/ci uv sync --frozen` and `.cache/ci/bin/python -m pytest -q -m 'not model'`. Tests use temporary storage.
- The [CI workflow](.github/workflows/check.yml) checks pull requests and main pushes on public Ubuntu runners with lint, model-free tests, tracking tests, both UI builds and Docker. To exercise both browser suites, run the following commands in separate terminals. They use a separate history directory, submit a synthetic test clip and the real sample, and write screenshots to `.cache/screens/`. Set `CHROME_BIN` to reuse an installed compatible Chromium.

```sh
# Terminal 1, stop this test process with Ctrl+C
VISIONFLOW_DATA=.cache/browser-data .venv/bin/python -m uvicorn visionflow.api:app --host 127.0.0.1 --port 18012
# Terminal 2
cd ui
npx playwright install chromium
export APP_URL=http://127.0.0.1:18012
node annotation-smoke.mjs && node smoke.mjs
```

## Label the original clip yourself

Start with [Annotate](http://127.0.0.1:8011/#annotate) before viewing results. This view shows the original video with a fixed reference line and its shaded tolerance band. It never fills in predictions. If you have already seen the demonstration results, use a fresh clip or a second reviewer who has not seen them for a blind evaluation.


1. **Decide the rules first.** For the benchmark use the included clip, line at 50%, ±6 source pixels and all six classes. For another clip, select **Upload video** and set the line, band and classes on **Analysis** before switching to **Annotate**. Decide in advance how to classify ambiguous objects such as vans. Record that rule with your review.
2. **Watch from the beginning.** The bottom centre of each visible object must first be outside the band. Mark the first instant it clears the opposite edge. Ignore initial appearances, motion within the band and objects that never cross. Mark a genuine return as another event. Use clip time, including for simultaneous crossings.
3. **Pause and mark.** Choose direction as seen on screen and object class. Use the scrubber and ±0.05 s buttons, then **Mark current time** or press **M** with the player or a button focused. Click a saved time to seek, use its class menu or arrow to correct it, and delete and re-mark an incorrect time.
4. **Keep an independent copy.** Export CSV before looking at any predictions. The draft lives in browser session storage for that tab, keyed by the original file hash, line, band and classes. Keep the export filename to preserve that context during UI import. A plain three-column CSV has no source metadata. Verify the source and settings yourself before importing. Reopen the original file for historical uploads because the server deletes its source copy.
5. **Compare only when finished.** Check the review box, choose a new analysis size or a compatible completed run and click **Compare**. A new run consumes one of the eight history slots. Export **Score JSON** for audit. Changes to the labels clear the score and confirmation. Scores are calculated on demand and do not overwrite run metrics. An empty draft needs explicit confirmation that no crossings occurred.

[CSV template](samples/labels.csv) · UTF-8 · header `time_s,direction,class` · time in seconds from zero up to but excluding the clip duration · `left_to_right` or `right_to_left` · `person`, `bicycle`, `car`, `motorcycle`, `bus` or `truck`. The interface accepts 500 rows and 64 KiB per CSV. The validation endpoint receives CSV text locally, with no permanent label storage on the server.

## CPU benchmarks

Apple M5, macOS arm64, YOLOv8n PyTorch CPU, one 10-second static-camera sample, 150 frames, 960 × 540 at 15 FPS. Three fresh processes per size, rotating order, identical clip bytes and detector and tracker thresholds. Each row reports the median across three trials, including medians of individual trial percentiles. Counts were stable across repeats.

| Long side | Processing FPS | Inference p50 / p95 (ms) | Processing (s) | Peak RSS (MiB) | Crossings | Event accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 320 | 46.024 | 9.585 / 9.913 | 3.259 | 326.62 | 3 | Not evaluated |
| 416 | 39.160 | 13.702 / 14.163 | 3.830 | 336.91 | 2 | Not evaluated |
| 640 | 26.848 | 24.029 / 25.828 | 5.587 | 366.05 | 3 | Not evaluated |

Run `.venv/bin/python -m scripts.extended data/three-sizes` in a fresh directory. Use `--video path/to/clip.mp4` for another authorised clip. The original two-size script remains available.

Inference latency uses the framework's per-frame forward-pass timing. The JSON also includes full detector latency with preprocessing and suppression. Peak RSS uses the operating system's high-water mark for the Python process including loading and warm-up, excluding the FFmpeg subprocess. It measures total resident memory, not incremental model allocation. See [timing boundaries](#timing-and-accuracy).

The default 416 setting avoided a duplicate on this sample. At 320 a single van produced two classes on the same frame. At 640 the car event and truck event occurred three frames apart on the same van. These observations do not establish general accuracy.

### Optional ONNX Runtime comparison

The native API and UI use PyTorch. The CLI also accepts a local ONNX graph. Start with `./demo setup`, then install the optional dependencies and export the same checkpoint with dynamic input dimensions. The default setup omits this extra. Reinstall the extra if you run setup again.

```sh
uv sync --frozen --extra model --extra onnx
.venv/bin/python -m scripts.export_onnx
.venv/bin/python -m visionflow.cli samples/ljubljana.mp4 --backend onnx --size 416 --out data/ort-416
.venv/bin/python -m scripts.extended data/paired-runtimes --paired
```

Each pair uses the same clip, CPU, batch size one, FP32 tensor shape, configured intra-op threads, classes, thresholds, tracker and video writer. The script alternates runtime order and checks matching settings before accepting a pair. Both use Ultralytics preprocessing and suppression. The ONNX path still imports PyTorch through Ultralytics and measures ONNX Runtime as the forward engine. Model export, session creation and warm-up are outside measured throughput.

| Long side | PyTorch median FPS | ONNX Runtime median FPS | Exported event rows |
| ---: | ---: | ---: | --- |
| 320 | 42.083 | 34.222 | Identical across each pair |
| 416 | 34.846 | 26.212 | Identical across each pair |
| 640 | 23.627 | 22.343 | Identical across each pair |

PyTorch had higher full-pipeline throughput at all three sizes on this machine. These are new paired measurements. The earlier three-size table is a separate experiment.

These Apple M5 timings describe local runs only. There are no independent labels for the sample, so event accuracy remains unevaluated. To run both real model tests, install both extras as above and run `./demo test`. The checked-in ONNX graph is available without a local re-export.

## Local service

`visionflow.api.submit` is a synchronous route executed in FastAPI's thread pool. It validates the multipart settings with Pydantic, acquires a single slot, checks the first frame and submits to a one-thread executor. A second submission receives 409. One model is loaded at startup. The worker calls stateless detection and creates fresh tracking and counting state per run. Use one server process per data directory. Multiple Uvicorn workers would each own a lock and model.

The history stores generated IDs, original display names, settings, status, progress and safe errors. Source uploads are deleted after processing. An interrupted run is marked failed on restart. The eight most recent accepted runs are retained. Use the trash control or `DELETE /api/runs/{id}` to remove an inactive run and files. CLI output stays in the directory you choose and is outside the retention policy.

### Inputs and limits

Use authorised static-camera footage. MP4, MOV and WebM require a supported codec, a known frame count, even dimensions of at least 64 px, at most 1920 on the long side and at most 1920 × 1080 pixels overall. The file limit is 50 MiB, with up to 30 seconds, 1–60 FPS and 1,800 frames. Shorter or smaller clips may be necessary to stay within the 256 MiB intermediate budget. Generated filenames prevent browser-supplied paths from becoming destinations. Uploads require Content-Length. No URL import or audio track is used. The app is a local demo without authentication or a sandbox for hostile media. Keep it on loopback.

OpenCV writes an annotated MJPEG intermediate. Bundled FFmpeg via `imageio-ffmpeg` encodes H.264, yuv420p and fast-start MP4. On encoder failure the AVI remains downloadable, and the browser uses a JPEG frame slider. A browser playback failure also switches to frame viewing. Position and seek use HTML video controls implemented in React. A selected event seeks one quarter of a frame inside the target frame to avoid boundary rounding.

## CLI and API

| Method and route | Contract |
| --- | --- |
| GET `/health`, `/docs`, `/openapi.json` | Readiness, interactive docs and machine-readable API |
| POST `/api/runs` | Multipart `file` and optional JSON string `settings`. Returns 202 with run ID |
| GET `/api/runs` and `/api/runs/{id}` | Recent runs and detailed progress, failure or complete metrics |
| GET `/api/runs/{id}/events` or `/metrics` | Download immutable run JSON |
| GET `/api/runs/{id}/video` or `/frames/{index}` | Annotated video or one zero-based JPEG |
| POST `/api/labels/parse` | Body `text/csv`. Returns validated rows or 422 |
| POST `/api/runs/{id}/score` | Reviewed JSON with `input_sha256`, `line`, `band`, `classes`, `reviewed: true` and `labels`. Returns counts, ratios, matched pairs and errors. Mismatched scope returns 409 |
| DELETE `/api/runs/{id}` | Removes an inactive run and artifacts, returning 204 |

```sh
.venv/bin/python -m scripts.prove samples/ljubljana.mp4
.venv/bin/python -m visionflow.cli samples/ljubljana.mp4 --line 0.5 --confidence 0.3 --size 416 --band 6 --out data/demo-1
cat data/demo-1/events.json
cat data/demo-1/metrics.json
.venv/bin/python -m scripts.benchmark data/paired-trials
```

Use new output directories. Specify `--classes person car bus` to restrict classes. Input size choices are 320, 416 and 640. Fractional line and confidence settings each allow 0.05 to 0.95. Band is the half-width in source pixels, from 0 to 80.

```sh
base=http://127.0.0.1:8011
curl -fsS "$base/health"
id=$(curl -fsS -F file=@samples/ljubljana.mp4 -F 'settings={"line":0.5,"confidence":0.3,"size":416,"band":6}' "$base/api/runs" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$base/api/runs"
curl -fsS "$base/api/runs/$id"
# Repeat the preceding GET until complete, then download the artifacts.
curl -fsS "$base/api/runs/$id/events" -o .cache/events.json
curl -fsS "$base/api/runs/$id/metrics" -o .cache/metrics.json
curl -fsS "$base/api/runs/$id/video" -o .cache/annotated.mp4
curl -fsS "$base/api/runs/$id/frames/22" -o .cache/crossing.jpg
printf invalid > .cache/broken.mp4
curl -i -F file=@.cache/broken.mp4 "$base/api/runs"
```

A POST returns 202 and a generated ID. Poll for `processing`, `complete` or `failed`. Unknown IDs give 404, unfinished artifacts 409, oversized requests 413 and invalid content or settings 422. The video endpoint supports range requests. The sample is available at `/sample.mp4`.

## What counts as a crossing

The detector runs once per decoded frame. Within a class, match boxes greedily by highest intersection over union (IoU) of at least 0.20, with one assignment per box and track. Five intervening missing frames are tolerated. A new track starts with no side. The anchor is the box's bottom centre. Only its x coordinate matters for a vertical line. Ignore positions inside or on the band, establish the first stable side without counting, then emit one event on every change to the other stable side. A return counts again.

Timestamps use zero-based frame index divided by source FPS. A variable-frame-rate file can drift from its original presentation times. The output is constant-rate. The event marks confirmation beyond the band, which can lag the geometric crossing. Confidence belongs to that frame's detection. Track IDs can fragment or switch after occlusion, abrupt motion or a class change. The number of IDs is an imperfect proxy for unique objects. Camera motion, perspective and duplicate boxes can all change the count.

### Timing and accuracy

One detector call on the first frame warms up the model. The same frame is decoded again for the measured run. `perf_counter` measures from reopening the video through final transcode, including decoding, model calls, tracking, rendering, progress updates, closing writers and encoding. Throughput divides actual processed frames by this time. Setup, upload, validation, first writer creation, model load, warm-up, input hashing, JSON writes and network delivery are excluded. Decode includes reopen and reads. Render measures annotations and MJPEG writes. Detector p50/p95 include preprocessing, prediction, NMS and conversion to Python detections. Transcoding has its own timer. Overhead and tracking explain the remainder. Offline throughput cannot predict camera-to-display latency.

**Accuracy not evaluated** for the real sample. Follow the [manual review procedure](#label-the-original-clip-yourself) to supply independent labels.

## Known limitations

- The benchmark covers one camera and clip, with no independent labels. The timing distribution will vary with hardware and load. Neither frame throughput nor event counts establish accuracy.
- IoU association has no motion prediction or re-identification. A class flip can keep two tracks alive for one object. The dead band can delay or hide a short crossing. Timing assumes constant FPS.
- Annotation needs a browser-decodable original file. Use H.264 MP4 for portability. Re-upload the original for saved runs. The analysis output has a JPEG fallback, while the source preview depends on browser codec support.
- The single worker, local SQLite database and eight-run history are intended for one trusted laptop. Keep private media, labels and downloaded checkpoints out of Git. The local API has no multi-worker coordination.


## Local Docker

With Docker, Compose, Python 3.12 and curl installed, run these commands from the checkout. Use a different loopback port if 8011 is already occupied.

```sh
python3 scripts/weights.py
export VISIONFLOW_PORT=18011
docker compose up --build -d
docker compose ps
# Wait for the service to be healthy
curl -fsS http://127.0.0.1:18011/health
# Open http://127.0.0.1:18011/ and use Analyze video
docker compose down
```

The non-root container mounts the verified checkpoint read-only. Compose keeps its own SQLite volume. Use a separate Compose project name with `-p` if another copy is already running.

## Licence and credits

VisionFlow is distributed under the [GNU AGPL v3](LICENSE). Source for both editions, build scripts and dependency locks are in this repository. See [third-party notices](NOTICE.txt). The browser graph is the dynamic FP32 opset 17 conversion of the [Ultralytics YOLOv8n COCO checkpoint](https://huggingface.co/Ultralytics/YOLOv8) under [AGPL-3.0](https://www.ultralytics.com/license). [Download and verify the original](scripts/weights.py) before running the [exporter](scripts/export_onnx.py). Export metadata such as the date can change the file hash. No training data is bundled.

[Traffic on a cobbled street – soundscape](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm) by Sounds of Changes, Ljubljana, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The excerpt begins at 3.7 seconds, lasts 10 seconds and was muted, scaled to 960 × 540 and encoded at 15 fps. The screenshot, video posters and annotated MP4 use this excerpt. The interface adds controls and the annotated footage adds detector and tracking overlays.

### Workstation browser checks

With the two preview builds running, set `SERVER_URL` and `PAGES_URL` to their respective root URLs and run `node ui/workstation-smoke.mjs`. Use `CHROME_BIN` for a custom Chromium executable. Set `AXE_PATH` to a local copy of axe-core's axe.min.js to include automated accessibility checks. This optional test injection only affects the disposable test context. The other smoke scripts run with the normal content security policy.
