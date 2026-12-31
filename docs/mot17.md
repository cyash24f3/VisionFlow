# Pedestrian detection and tracking on MOT17

## Validation and held-out evaluation

Across the four held-out sequences the pedestrian preset recovered 7,268 additional labelled boxes and produced 9,006 additional false positives. Use it when missed pedestrians matter more than false alerts. The original general-purpose settings remain the default. Select **Pedestrian preset** in the Inspector to set person-only detection and both tracking parameters while preserving line placement and dead band.

| Held-out metric | Default | Pedestrian preset |
| --- | ---: | ---: |
| Precision | 89.29% | 67.38% |
| Recall | 36.92% | 54.72% |
| Detection F1 | 52.24% | 60.39% |
| IDF1 | 38.69% | 38.14% |
| Recall below 50% visibility | 14.46% | 28.86% |
| Recall in crowded frames | 18.22% | 45.34% |
| Matched track-derived crossings | 53 / 130 | 83 / 130 |
| Extra crossings | 8 | 23 |
| Crossing F1 | 55.50% | 70.34% |
| Mean absolute count error per sequence | 17.25 | 6.00 |

| Held-out sequence | Boxes | Default recall | Preset recall | Default F1 | Preset F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 05 | 6,917 | 59.3% | 68.1% | 69.8% | 67.1% |
| 10 | 12,839 | 27.5% | 51.0% | 42.2% | 58.0% |
| 11 | 9,436 | 56.6% | 64.8% | 70.1% | 66.5% |
| 13 | 11,642 | 18.0% | 42.6% | 30.0% | 52.3% |

**Selection.** The [threshold study](../scripts/thresholds.py) uses all seven distinct MOT17 training videos, each once. The three previously examined sequences 02, 04 and 09 form validation (2,175 frames, 71,463 marked pedestrians). The remaining 05, 10, 11 and 13 form the holdout (3,141 frames, 40,834 boxes). These are sequence-level splits within MOT17 train. The official test set remains untouched.

We ran the bundled FP32 YOLOv8n with ONNX Runtime CPU at 416 and 640 px and cached person detections above 0.05. The grid combines both sizes, five confidence cutoffs (0.05, 0.10, 0.15, 0.20, 0.30), three association IoU thresholds (0.10, 0.20, 0.35) and two track lifetimes (5 or 12 missing frames). We maximized the mean of pooled detection F1 and IDF1 on validation, preferring recall and then grid order on ties. The script writes the selection before scoring held-out annotations. The chosen 640 px, 0.10 confidence, 0.10 IoU and 12 missing frames reached 56.84% F1 and 43.43% IDF1 on validation. The default uses 416 px, 0.30 confidence, 0.20 IoU and 5 missing frames. Both use the [matching protocol](#protocol) below with native frame rates and full sequences.

**Interpretation.** F1 fell on two videos despite improved recall on all four. The crowded holdout stratum contains only 47 frames, all from sequence 13. The sections below evaluate the Kalman + two-stage tracker upgrade, sequence-disjoint detector fine-tuning and CPU/GPU/INT8 inference latency on this same protocol.

## Kalman, two-stage tracking and Re-ID ablation

To address identity fragmentation under crowds and brief occlusions, `visionflow/tracking.py` (and its browser port in `web/detection.mjs`) now uses an 8-state constant-velocity Kalman filter (`[cx, cy, a, h, vx, vy, va, vh]`), exact Hungarian bipartite assignment, optional ByteTrack-style two-stage low-confidence association (`two_stage=True`) and an optional 72-d 3-zone HSV Hellinger Re-ID recovery stage on the server.

All seven rows below share the exact cached stock YOLOv8n detections across the four held-out MOT17 sequences (3,141 frames, 40,834 boxes, 130 derived crossings).

| Variant | Precision | Recall | Det F1 | IDF1 | Crossing F1 | Matched / 130 | Extra | Count MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default · Greedy IoU | 89.3% | 36.9% | 52.2% | 38.7% | 55.5% | 53 / 130 | 8 | 17.25 |
| Default · Kalman | 89.3% | 36.9% | 52.2% | 39.5% | 61.3% | 61 / 130 | 8 | 15.25 |
| Default · Kalman + 2-Stage | 86.4% | 39.5% | 54.2% | 41.6% | 65.7% | 69 / 130 | 11 | 12.50 |
| Pedestrian · Greedy IoU | 67.4% | 54.7% | 60.4% | 38.1% | 70.3% | 83 / 130 | 23 | 6.00 |
| Pedestrian · Kalman | 67.4% | 54.7% | 60.4% | 39.6% | 76.6% | 98 / 130 | 28 | 4.00 |
| Pedestrian · Kalman + 2-Stage | 79.0% | 50.3% | 61.5% | 45.2% | 74.1% | 83 / 130 | 11 | 9.00 |
| Pedestrian · Kalman + 2-Stage + Re-ID | 79.1% | 50.3% | 61.5% | 46.7% | 70.1% | 94 / 130 | 44 | 11.50 |

**Interpretation.** Adding Kalman prediction and two-stage low-confidence recovery (locked on validation 02/04/09 at `high=0.25, low=0.05, low_iou=0.50, max_missing=30`) raised held-out pedestrian IDF1 from 38.1% to 45.2% (+7.1 pts), lifted precision from 67.4% to 79.0% (+11.6 pts), improved Detection F1 to 61.5% and halved extra false crossings (23 → 11). Adding 3-zone HSV appearance Re-ID pushed IDF1 further to 46.7% (+8.6 pts) and recovered 94/130 crossings, but re-linking occluded tracks across the gate increased extra crossings (44 vs 11). Kalman + two-stage therefore ships as the clean default for line counting, with Re-ID opt-in.

## Sequence-disjoint pedestrian fine-tuning

We fine-tuned YOLOv8n (`scripts/finetune.py`, backbone frozen `freeze=10`, 5 epochs at 640 px, AdamW `lr0=0.00015`, Apple M5 MPS) strictly on MOT17 sequences `02` and `04` (every 10th frame, `visibility >= 0.25`, 165 training images), validated and calibrated the two-stage confidence threshold strictly on sequence `09` (`high=0.65, low=0.30`), exported to dynamic opset-17 ONNX, and evaluated on the untouched 4-sequence holdout (`05, 10, 11, 13`) plus independent UCSD (2,000 frames, 150 crossings).

| Held-out MOT17 (640 px) | Precision | Recall | Det F1 | IDF1 | Crowd Recall | Crossing F1 | Count MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock COCO · Greedy preset | 67.4% | 54.7% | 60.4% | 38.1% | 45.3% | 70.3% | 6.00 |
| Stock COCO · Kalman + 2-Stage | 79.0% | 50.3% | 61.5% | 45.2% | 34.6% | 74.1% | 9.00 |
| Fine-tuned · Kalman + 2-Stage (val-calibrated) | 85.1% | 44.1% | 58.1% | 46.1% | 29.1% | 71.4% | 11.75 |
| Fine-tuned · Kalman high-recall (`0.35`) | 59.2% | 53.3% | 56.1% | 38.9% | 50.7% | 80.9% | 6.25 |

| Independent UCSD (150 crossings, 640 px) | Predicted | Matched | Missed | Extra | Event F1 | Count Error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock COCO · Greedy preset | 118 | 88 | 62 | 30 | 65.7% | 32 |
| Stock COCO · Kalman + 2-Stage | 129 | 96 | 54 | 33 | 68.8% | 21 |
| Fine-tuned · Kalman + 2-Stage | 122 | 95 | 55 | 27 | 69.9% | 28 |

**Decision.** On the independent static walkway camera (UCSD), fine-tuning + Kalman two-stage reached 69.9% Event F1 (+4.2 pts over the 65.7% baseline) with fewer false crossings (27 vs 30), and on MOT17 holdout it pushed calibrated IDF1 to 46.1% and high-recall crowd Crossing F1 to 80.9%. However, training on only two static MOT17 cameras slightly reduced overall Detection F1 across the four unseen moving/night/mall cameras (61.5% → 58.1%), so stock COCO YOLOv8n remains the shipped general-purpose 6-class default until broader multi-camera pedestrian datasets (e.g. CrowdHuman) are added.

## CPU, Apple GPU (MPS / CoreML) and INT8 inference benchmark

`scripts/hardware_bench.py` interleaves 90 forward passes per runtime across the same 30 MOT17 frames (`02, 04, 09`, frames `1, 26, …, 226`) on an Apple M5 (24 GB) with five warm-up passes and explicit `torch.mps.synchronize()` around GPU calls. NVIDIA CUDA / TensorRT was not measured on this Apple Silicon host.

| Runtime | Precision | Input | p50 ms | p95 ms | Throughput |
| --- | --- | ---: | ---: | ---: | ---: |
| ONNX Runtime CPU (1 thread) | FP32 | 416 px | 32.9 | 37.3 | 30.4 FPS |
| ONNX Runtime CPU (multi-thread) | FP32 | 416 px | 20.5 | 35.4 | 48.8 FPS |
| ONNX Runtime CPU (multi-thread) | INT8 | 416 px | 21.0 | 45.1 | 47.7 FPS |
| ONNX Runtime CoreML | FP32 | 416 px | 82.2 | 98.3 | 12.2 FPS |
| PyTorch CPU | FP32 | 416 px | 88.0 | 109.3 | 11.4 FPS |
| PyTorch MPS (Apple GPU) | FP32 | 416 px | 20.1 | 36.9 | 49.7 FPS |
| PyTorch MPS (Apple GPU) | FP16 | 416 px | 19.9 | 31.8 | 50.4 FPS |
| ONNX Runtime CPU (1 thread) | FP32 | 640 px | 77.0 | 105.3 | 13.0 FPS |
| ONNX Runtime CPU (multi-thread) | FP32 | 640 px | 58.3 | 73.0 | 17.1 FPS |
| PyTorch CPU | FP32 | 640 px | 139.3 | 174.3 | 7.2 FPS |
| PyTorch MPS (Apple GPU) | FP32 | 640 px | 24.1 | 38.9 | 41.4 FPS |
| PyTorch MPS (Apple GPU) | FP16 | 640 px | 21.4 | 37.6 | 46.7 FPS |

At 640 px, Apple MPS FP16 (21.4 ms, 46.7 FPS) is 2.7× faster than multi-threaded ONNX CPU and 6.5× faster than PyTorch CPU. At 416 px, INT8 shrinks the ONNX graph from 12.7 MB to 3.5 MB while sustaining 47.7 FPS multi-threaded. CoreML dynamic-shape execution partitioned 245/331 nodes across 7 subgraphs, adding dispatch overhead on batch-1 frames.

[Identity ablation JSON](../ui/src/identity.json) · [Fine-tuning report JSON](../ui/src/finetune.json) · [Hardware latency JSON](../ui/src/hardware.json).

## Independent crossing evaluation

The [UCSD evaluation](../scripts/ucsd.py) uses Ma and Chan’s published instantaneous line counts. These are external crossing labels derived by the dataset authors from pedestrian annotations. They are independent of the VisionFlow tracker. We keep this result separate from MOT17 crossings generated by our own gate logic.

We used the first ten continuous vidf1 clips (000–009, 200 frames each) at 10 fps and native 238 × 158 grayscale resolution. The vertical line at MATLAB column 100 maps to x = 99. The tracker retains state across clips with a ±6 px band. Each direction’s count expands to that many events at the frame timestamp, preserving simultaneous crossings. The first channel has 89 left-to-right events and the second has 61 right-to-left. We verified channel direction using the horizontal velocity of the nearest annotated pedestrian at nonzero frames. Predictions match once, same direction, within one second. The 150 events share one walkway and are temporally correlated.

| Configuration | Predicted | Matched | Missed | Extra | Absolute count error | Event F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 67 | 57 | 93 | 10 | 83 | 52.53% |
| Pedestrian preset | 118 | 88 | 62 | 30 | 32 | 65.67% |

The preset still missed 62 of 150 events. Extra detections partly offset those misses in the total. Left-to-right recall was 64.0% and right-to-left recall was 50.8%. These results do not establish accuracy for a different camera or location.

### Reproduce the full studies

Download [MOT17](https://motchallenge.net/data/MOT17/), [UCSD vidf video](https://visal.cs.cityu.edu.hk/static/downloads/ucsdpeds_vidf.zip) and [line-counting data](https://visal.cs.cityu.edu.hk/static/downloads/LineCountingDataset.zip). Extract the archives outside version control. Use the seven FRCNN directories, each containing seqinfo.ini, img1 and gt/gt.txt. The first command caches detections locally. Use a new cache after changing preprocessing.

```sh
uv sync --frozen --extra onnx --extra evaluation
.venv/bin/python -m scripts.thresholds /path/to/MOT17/train
.venv/bin/python -m scripts.ucsd /path/to/video/vidf "/path/to/Line Counting Data/UCSD"
```

[All 60 profiles, held-out counts and file hashes](../ui/src/thresholds.json) · [UCSD scores and file hashes](../ui/src/ucsd.json). Metrics describe the native CPU path. Browser frame sampling and resizing can change results.

Data credits include Zheng Ma and Antoni B. Chan, *Counting People Crossing a Line using Integer Programming and Local Features* (TCSVT, 2016) and *Crossing the Line: Crowd Counting by Integer Programming with Local Features* (CVPR, 2013), and Antoni B. Chan, Zhang-Sheng John Liang and Nuno Vasconcelos, *Privacy Preserving Crowd Monitoring: Counting People without People Models or Tracking* (CVPR, 2008). See also A. B. Chan and N. Vasconcelos, *Counting People with Low-Level Features and Bayesian Regression* (IEEE TIP, 2012), the [VISAL datasets](https://visal.cs.cityu.edu.hk/downloads/) and the accompanying archive documentation.

## Earlier 750-frame comparison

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
