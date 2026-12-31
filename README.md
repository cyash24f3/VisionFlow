# VisionFlow

Count people and vehicles crossing a line in video. Move the line, run the detector and select a crossing to inspect the frame, track ID and direction.

[Open VisionFlow](https://cyash24f3.github.io/VisionFlow/) · [Start server demo](https://cyash24f3.github.io/VisionFlow/#server) · [Docker and PostgreSQL](deploy/README.md)

The server launcher checks readiness while you work in the browser. The free server can take about a minute to wake up. It processes the sample clip and keeps private runs for 24 hours. The browser edition runs locally with ONNX Runtime Web using an 8-state Kalman + Hungarian tracker with optional two-stage ByteTrack low-confidence recovery. Open **Report** to check event totals against the run metrics and export filtered rows as CSV, or use **Ask video** for natural-language queries with clickable timestamped evidence (and optional Ollama / OpenAI-compatible VLM inspection via `VISIONFLOW_VLM_URL`). Choose **Isolate** on a sample or browser crossing to follow one ID as you step through the clip. Its trail breaks when detections disappear.

![Crossing review](docs/crossing.png)

## Measured results

Open **Benchmarks** for the recorded experiments and downloadable JSON. These results are separate from the video currently in the player.

| Experiment | Result |
| --- | --- |
| [Held-out pedestrians](docs/mot17.md#validation-and-held-out-evaluation) | On 3,141 frames from four unseen MOT17 sequences, the pedestrian preset raised recall from 36.9% to 54.7% and F1 from 52.2% to 60.4%. Precision fell from 89.3% to 67.4% and IDF1 from 38.7% to 38.1%. |
| [Independent crossing labels](docs/mot17.md#independent-crossing-evaluation) | On 150 published UCSD events the preset matched 88, missed 62 and added 30 extra crossings. Event F1 improved from 52.5% to 65.7% and absolute count error fell from 83 to 32. |
| [Earlier model comparison](docs/mot17.md) | 750 frames, 19,581 labelled boxes. At 416 px, YOLOv8n reached 93.9% precision, 27.8% recall and 42.9% F1. At 640 px F1 rose to 52.5%. |
| [Tracking and counting](docs/mot17.md#tracking-and-counting) | The default tracker matched 13 of 22 crossings. On identical low-threshold detections, VisionFlow, ByteTrack and BoT-SORT scored 39.4%, 40.6% and 40.7% IDF1. |
| [Held-out identity ablation](docs/mot17.md#kalman-two-stage-tracking-and-re-id-ablation) | On 3,141 unseen MOT17 frames with identical detections, Kalman + two-stage ByteTrack lifted pedestrian IDF1 from 38.1% to 45.2% (+7.1 pts), precision from 67.4% to 79.0%, and halved extra crossings (23 → 11). Optional HSV Re-ID reached 46.7% IDF1. |
| [Fine-tuned YOLOv8n](docs/mot17.md#sequence-disjoint-pedestrian-fine-tuning) | Backbone-frozen fine-tuning on MOT17 02/04 (calibrated on 09) reached 69.9% Event F1 on independent UCSD (up from 65.7%) and 46.1% IDF1 / 80.9% high-recall Crossing F1 on MOT17 holdout. |
| [CPU, GPU & INT8 inference](docs/mot17.md#cpu-apple-gpu-mps--coreml-and-int8-inference-benchmark) | On Apple M5 at 640 px, PyTorch MPS FP16 reached 21.4 ms (46.7 FPS) vs 58.3 ms multi-thread ONNX CPU and 139.3 ms PyTorch CPU; INT8 cut graph size 3.7× (3.5 MB) at 47.7 FPS (416 px). |
| [Concurrent video jobs](docs/queue.md#concurrent-workload) | 90 authenticated uploads across two clip sizes and three rounds. Open **Benchmarks → Queue** to replay four concurrent jobs on two workers and compare wait times. |

Use **Pedestrian preset** for person-only analysis with higher recall. We selected it from 60 configurations on three complete MOT17 training videos and evaluated it on the four remaining training videos. It matched 83 of 130 crossings derived from the held-out tracks. The [protocol](docs/mot17.md#protocol) covers occlusion, crowds, simulated dim light, YOLOv8n versus YOLOv8s and FP32, FP16 and INT8 graph formats. The [queue edition](docs/queue.md) uses Redis, private S3-compatible storage and WebSocket progress. It supports resumable uploads, per-user limits, fair dispatch, worker readiness, automatic recovery and configurable retention. The queue CI job tests recovery after terminating a worker during processing.

## Run locally

Use Python 3.12, uv, Node 24 and an H.264-capable browser on macOS or Linux.

```sh
./demo setup
./demo start
```

Open [localhost:8011](http://127.0.0.1:8011). Run `./demo test` for checks and `./demo stop` to shut down. See [tracking and benchmarks](docs/analysis.md) and [build instructions](docs/build.md).

## Licence and credits

VisionFlow is distributed under the [GNU AGPL v3](LICENSE). Source for both editions, build scripts and dependency locks are in this repository. See [third-party notices](NOTICE.txt). The browser graph is the dynamic FP32 opset 17 conversion of the [Ultralytics YOLOv8n COCO checkpoint](https://huggingface.co/Ultralytics/YOLOv8) under [AGPL-3.0](https://www.ultralytics.com/license). [Download and verify the original](scripts/weights.py) before running the [exporter](scripts/export_onnx.py). Export metadata such as the date can change the file hash. No training data is bundled.

[Traffic on a cobbled street – soundscape](https://commons.wikimedia.org/wiki/File:Traffic_on_a_cobbled_street_-_soundscape.webm) by Sounds of Changes, Ljubljana, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The excerpt begins at 3.7 seconds, lasts 10 seconds and was muted, scaled to 960 × 540 and encoded at 15 fps. The screenshot, video posters and annotated MP4 use this excerpt. The interface adds controls and the annotated footage adds detector and tracking overlays.
