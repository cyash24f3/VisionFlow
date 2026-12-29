# VisionFlow

Count people and vehicles crossing a line in video. Move the line, run the detector and select a crossing to inspect the frame, track ID and direction.

[Server demo](https://cyash24f3-visionflow.onrender.com/) · [Browser demo](https://cyash24f3.github.io/VisionFlow/) · [Docker and PostgreSQL](deploy/README.md)

The server processes the sample clip and keeps private runs for 24 hours. The browser edition runs locally with ONNX Runtime Web. Open **Report** to check event totals against the run metrics and export filtered rows as CSV. Measuring detection accuracy requires separate ground-truth labels.

![Crossing review](docs/crossing.png)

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
