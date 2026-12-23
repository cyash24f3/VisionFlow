"""Three alternating paired trials. Only JSON is retained for these repeats."""

import argparse
import json
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

from visionflow import ROOT
from visionflow.detector import Config, Detector
from visionflow.pipeline import process

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
detector = Detector()
results = {320: [], 416: []}
for trial in range(3):
    for size in [320, 416] if trial % 2 == 0 else [416, 320]:
        with TemporaryDirectory() as tmp:
            metrics = process(
                ROOT / "samples/ljubljana.mp4", Path(tmp), Config(size=size), detector
            )
            events = json.loads((Path(tmp) / "events.json").read_text())
        record = {"metrics": metrics, "events": events}
        (args.output / f"{trial + 1}-{size}.json").write_text(json.dumps(record, indent=2) + "\n")
        results[size].append(metrics)
        print(trial + 1, size, metrics["processing_fps"], metrics["crossings"], flush=True)
for size, rows in results.items():
    for key in ("processing_fps", "detector_p50_ms", "detector_p95_ms"):
        print(size, key, statistics.median(row[key] for row in rows))
