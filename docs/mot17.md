# Pedestrian detection and tracking on MOT17

At 416 px the stock detector found 5,447 of 19,581 pedestrian boxes. It made 352 false detections and missed 14,134 labelled instances. Increasing the input to 640 px improved recall by 9.9 percentage points and more than doubled median forward time. Only 22 reference crossings occurred, so even a one-event difference matters.

![Recorded benchmark in the workstation](benchmarks.png)

## Detector comparison

The same 750 frames were used for every row. Precision, recall, F1 and IDF1 are percentages. Detection uses a person confidence threshold above 0.30. IDF1 uses the VisionFlow tracker. Timing comes from a separate interleaved run on an Apple M5 with 24 GB of memory.

| YOLOv8 | Input | Graph | Precision | Recall | F1 | IDF1 | p50 / p95 ms |
|---|---:|---|---:|---:|---:|---:|---:|
| n | 416 | FP32 | 93.93 | 27.82 | 42.92 | 35.79 | 28.91 / 39.09 |
| s | 416 | FP32 | 91.73 | 30.59 | 45.88 | 38.11 | 58.32 / 86.14 |
| n | 416 | FP16 | 93.99 | 27.82 | 42.93 | 35.79 | 30.92 / 39.07 |
| n | 416 | INT8 | 92.73 | 27.70 | 42.65 | 35.15 | 25.80 / 35.64 |
| n | 640 | FP32 | 86.54 | 37.69 | 52.51 | 44.46 | 65.57 / 88.42 |

**Precision caveat.** The ONNX Runtime CPU profile showed float32 inputs on all 64 convolution kernels for the FP16 export. These timings include promotion and cannot establish native half-precision speed. The INT8 graph used 64 QLinearConv kernels with unsigned 8-bit activations. Other operations can remain floating point. Static per-channel signed weights and activation ranges were calibrated on 30 frames of the separate Ljubljana traffic clip, every fifth frame starting at zero. Better matched calibration data may change this result.

**Timing.** The [timing script](../scripts/inference.py) takes frames 1, 26, …, 226 from each sequence, rotates all five execution orders per frame and measures 150 calls per configuration after five warm-ups. Times cover ONNX session execution on one CPU thread. Model load, decoding, resize, NMS and operator profiling are excluded. The original sequential accuracy run also logged timings. Background load varied considerably during that pass, so the workstation uses the [rotating measurements](../ui/src/inference.json). Both experiments ran on a shared laptop.

## Tracking and counting

| Tracker | Candidate threshold | IDF1 | Predicted / reference | Matched | Count MAE | Event F1 |
|---|---:|---:|---:|---:|---:|---:|
| VisionFlow default | 0.30 | 35.79% | 13 / 22 | 13 | 3.00 | 74.29% |
| VisionFlow | 0.10 | 39.43% | 16 / 22 | 15 | 2.00 | 78.95% |
| ByteTrack | 0.10 | 40.57% | 13 / 22 | 13 | 3.00 | 74.29% |
| BoT-SORT | 0.10 | 40.66% | 14 / 22 | 14 | 2.67 | 77.78% |

The last three rows share the exact post-NMS detections. Both baselines use the locked Ultralytics implementations and packaged tracker settings including a high threshold of 0.25 and a low threshold of 0.10. BoT-SORT receives the original frames for camera motion compensation, with ReID disabled. The shipped tracker assigns every candidate a track. Its lower threshold recovered two matched events but increased false-positive boxes from 352 to 2,847. The default stays at 0.30.

**Stress cases.** At the default setting recall was 45.81% on the 11,131 boxes at least half visible and 4.12% on the 8,450 below half visibility. Visibility is a proxy for occlusion and can include truncation. On 361 frames with at least 30 labelled pedestrians recall was 25.60%. These groups overlap. Multiplying the decoded image channels by 0.30 lowered overall recall to 25.99%. This paired brightness test omits real night noise, motion blur and glare.

## Protocol

- Use frames 1–250 inclusive at the original 30 fps from each of MOT17-02, 04 and 09 in the [MOT17 training split](https://motchallenge.net/data/MOT17/). Use one FRCNN directory per sequence to avoid duplicate footage. Ignore the public detector files. The ground truth comes from the dataset. No VisionFlow predictions were used to label frames.
- Keep marked class 1 pedestrians at all visibility levels. Convert one-based top-left origins to zero-based coordinates. Unmatched predictions count as false positives, including detections of distractors. This is a strict project-specific subset protocol. No official leaderboard, held-out test, vehicle, browser or six-class accuracy claim follows from it.
- Use the server preprocessing, stride-32 letterbox, person-only selection, NMS IoU 0.50 and 100-box cap. Detect once above 0.10 and filter to 0.30 for the default setting. VisionFlow emits the unchanged box of each detection exactly once. This makes its per-frame precision and recall detector metrics.
- Maximize the number of one-to-one matches at IoU ≥ 0.50, breaking ties by total IoU. Pool TP, FP and FN across sequences before calculating precision, recall and F1. An undefined ratio is null.
- For IDF1, count every eligible frame per ground-truth and predicted ID pair. Solve a separate maximum-weight one-to-one trajectory assignment in each sequence. Sum the matched frame counts as IDTP. IDF1 is twice IDTP divided by the sum of ground-truth and predicted box counts.
- Derive reference events from the annotated IDs with the same 50% line and ±6 source-pixel hysteresis as predictions. The [event scorer](../visionflow/score.py) greedily pairs same-direction events within one second, nearest first. Pool matched events for F1. Average the absolute total count difference across the three sequences for MAE. The dataset has box and identity labels. The crossing times are derived.

## Reproduce

Use Python 3.12 from the repository root. Review the dataset terms and download [MOT17.zip](https://motchallenge.net/data/MOT17.zip). Only the three sequence directories listed above are needed. Keep the archive and footage outside Git.

```sh
uv sync --frozen --extra model --extra onnx
.venv/bin/python -m scripts.eval_models
.venv/bin/python -m scripts.mot /path/to/MOT17/train --output .cache/mot17.json
.venv/bin/python -m scripts.inference /path/to/MOT17/train > .cache/inference.json
.venv/bin/python -m pytest -q tests/test_mot.py
```

The exporter verifies the bundled nano graph and the downloaded [Ultralytics small checkpoint](https://huggingface.co/Ultralytics/YOLOv8). The model variants stay local. Use `--frames 5` for a smoke test. [Published results](../ui/src/mot17.json) include versions, graph hashes, per-sequence counts, and a digest of each full ground-truth file followed by the selected JPEG bytes in frame order. Export timestamps can change ONNX hashes. The UI uses checked-in measurements and never benchmarks a user's video implicitly.
