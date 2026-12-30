# Tracking and evaluation

See the [labelled MOT17 experiment](mot17.md) and [concurrent video workload](queue.md) for independent measurements. This page describes the local single-worker edition and its Ljubljana sample.

## Label the original clip yourself

Start with [Annotate](http://127.0.0.1:8011/#annotate) before viewing results. This view shows the original video with a fixed reference line and its shaded tolerance band. It never fills in predictions. If you have already seen the demonstration results, use a fresh clip or a second reviewer who has not seen them for a blind evaluation.


1. **Decide the rules first.** For the benchmark use the included clip, line at 50%, ±6 source pixels and all six classes. For another clip, select **Upload video** and set the line, band and classes on **Analysis** before switching to **Annotate**. Decide in advance how to classify ambiguous objects such as vans. Record that rule with your review.
2. **Watch from the beginning.** The bottom centre of each visible object must first be outside the band. Mark the first instant it clears the opposite edge. Ignore initial appearances, motion within the band and objects that never cross. Mark a genuine return as another event. Use clip time, including for simultaneous crossings.
3. **Pause and mark.** Choose direction as seen on screen and object class. Use the scrubber and ±0.05 s buttons, then **Mark current time** or press **M** with the player or a button focused. Click a saved time to seek, use its class menu or arrow to correct it, and delete and re-mark an incorrect time.
4. **Keep an independent copy.** Export CSV before looking at any predictions. The draft lives in browser session storage for that tab, keyed by the original file hash, line, band and classes. Keep the export filename to preserve that context during UI import. A plain three-column CSV has no source metadata. Verify the source and settings yourself before importing. Reopen the original file for historical uploads because the server deletes its source copy.
5. **Compare only when finished.** Check the review box, choose a new analysis size or a compatible completed run and click **Compare**. A new run consumes one of the eight history slots. Export **Score JSON** for audit. Changes to the labels clear the score and confirmation. Scores are calculated on demand and do not overwrite run metrics. An empty draft needs explicit confirmation that no crossings occurred.

[CSV template](../samples/labels.csv) · UTF-8 · header `time_s,direction,class` · time in seconds from zero up to but excluding the clip duration · `left_to_right` or `right_to_left` · `person`, `bicycle`, `car`, `motorcycle`, `bus` or `truck`. The interface accepts 500 rows and 64 KiB per CSV. The validation endpoint receives CSV text locally, with no permanent label storage on the server.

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
