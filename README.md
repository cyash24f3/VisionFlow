# VisionFlow

Count people and vehicles crossing a line in video. Move the line, run the detector and select a crossing to inspect the frame, track ID and direction.

[Server demo](https://cyash24f3-visionflow.onrender.com/) · [Browser demo](https://cyash24f3.github.io/VisionFlow/) · [Docker and PostgreSQL](deploy/README.md)

The server processes the sample clip and keeps private runs for 24 hours. The browser edition runs locally with ONNX Runtime Web. Open **Report** to check event totals against the run metrics and export filtered rows as CSV. Choose **Isolate** on a sample or browser crossing to follow one ID as you step through the clip. Its trail breaks when detections disappear.

![Crossing review](docs/crossing.png)

## Measured results

Open **Benchmarks** for the recorded experiments and downloadable JSON. These results are separate from the video currently in the player.

| Experiment | Result |
| --- | --- |
| [MOT17 pedestrians](docs/mot17.md) | 750 frames, 19,581 labelled boxes. At 416 px, YOLOv8n reached 93.9% precision, 27.8% recall and 42.9% F1. At 640 px F1 rose to 52.5%. |
| [Tracking and counting](docs/mot17.md#tracking-and-counting) | The default tracker matched 13 of 22 crossings. On identical low-threshold detections, VisionFlow, ByteTrack and BoT-SORT scored 39.4%, 40.6% and 40.7% IDF1. |
| [Concurrent video jobs](docs/queue.md#concurrent-workload) | 45 uploads across three rounds. Two Celery workers handled two simultaneous videos at a median 41.3 combined frames/s. With eight clients the median wait reached 11.7 s. |

The pedestrian study uses three labelled training sequences. The [protocol](docs/mot17.md#protocol) covers occlusion, crowds, simulated dim light, YOLOv8n versus YOLOv8s and FP32, FP16 and INT8 graph formats. The [queue edition](docs/queue.md) uses Redis, private S3-compatible storage and WebSocket progress. It supports background work, cancellation and retries in a trusted workspace.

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
