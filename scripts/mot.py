"""Evaluate a fixed, labelled MOT17 slice with the server inference path."""

import argparse
import configparser
import csv
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np

from scripts.mot_metrics import Gates, Metrics, summarize
from visionflow.cpu import GRAPH, CpuDetector
from visionflow.detector import Config
from visionflow.tracking import Tracker

SEQUENCES = ["MOT17-" + n + "-FRCNN" for n in ("02", "04", "09")]
CASES = [
    ("yolov8n", 416, 1),
    ("yolov8n", 416, 0.3),
    ("yolov8s", 416, 1),
    ("yolov8n-fp16", 416, 1),
    ("yolov8n-int8", 416, 1),
    ("yolov8n", 640, 1),
]


def labels(path, limit):
    boxes = [{} for _ in range(limit)]
    visibility = [{} for _ in range(limit)]
    with path.open() as file:
        for row in csv.reader(file):
            f, identity, x, y, w, h, valid, category = map(int, row[:8])
            if 1 <= f <= limit and valid == category == 1:
                if identity in boxes[f - 1] or w <= 0 or h <= 0:
                    raise ValueError(f"Invalid annotation at {f}")
                boxes[f - 1][identity] = (x - 1, y - 1, x - 1 + w, y - 1 + h)
                visibility[f - 1][identity] = float(row[8])
    if not any(boxes):
        raise ValueError("No labelled pedestrians")
    return list(zip(boxes, visibility, strict=True))


def tracker(name):
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    if name.startswith("VisionFlow"):
        return Tracker(motion=False)
    args = IterableSimpleNamespace(**YAML.load(check_yaml(name.lower().replace("-", "") + ".yaml")))
    return (BYTETracker if name == "ByteTrack" else BOTSORT)(args)


def update(engine, index, frame, detections):
    from ultralytics.engine.results import Boxes

    if isinstance(engine, Tracker):
        return {k: t.detection.box for k, t in engine.update(index, detections).items()}
    data = np.asarray([(*d.box, d.confidence, 0) for d in detections], dtype=np.float32).reshape(
        -1, 6
    )
    rows = engine.update(Boxes(data, frame.shape[:2]), frame)
    return {int(r[4]): tuple(r[:4].tolist()) for r in rows}


def sequence(folder, limit, detector, size, light, compare):
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    source = info["Sequence"]
    width, height, fps = (int(source[k]) for k in ("imWidth", "imHeight", "frameRate"))
    gt = folder / "gt/gt.txt"
    annotations = labels(gt, limit)
    digest = hashlib.sha256(gt.read_bytes())
    config = Config(size=size, classes=["person"], confidence=0.1)
    timings = []
    reference = Gates(round(width / 2), fps)
    names = (
        ["VisionFlow", "VisionFlow 0.10", "ByteTrack", "BoT-SORT"] if compare else ["VisionFlow"]
    )
    engines = {name: tracker(name) for name in names}
    # Ultralytics trackers share a process-global ID allocator. They can safely
    # interleave updates after construction, since each assignment is unique.
    gates = {name: Gates(round(width / 2), fps) for name in names}
    scores = {name: Metrics() for name in names}
    for index, (truth, visibility) in enumerate(annotations, 1):
        data = (folder / "img1" / f"{index:06d}.jpg").read_bytes()
        digest.update(data)
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (height, width):
            raise ValueError(f"Invalid frame {index}")
        if light != 1:
            frame = cv2.convertScaleAbs(frame, alpha=light)
        if index == 1:
            for _ in range(5):
                detector(frame, config)
        low = detector(frame, config)
        timings.append(detector.inference_ms)
        high = [d for d in low if d.confidence > 0.3]
        reference.update(index, truth)
        for name, engine in engines.items():
            boxes = update(engine, index, frame, high if name == "VisionFlow" else low)
            scores[name].update(truth, boxes, visibility)
            gates[name].update(index, boxes)
    return {
        "sequence": folder.name,
        "frames": limit,
        "sha256": digest.hexdigest(),
        "tracking": {
            name: value.finish(reference.events, gates[name].events)
            for name, value in scores.items()
        },
    }, timings


def evaluate(root, limit, case):
    model, size, light = case
    graph = GRAPH.with_name(model + ".onnx")
    detector = CpuDetector()
    if graph != GRAPH:
        detector._load(graph)
    sequences, latencies = [], []
    for name in SEQUENCES:
        print(model, size, light, name, flush=True)
        data, ms = sequence(root / name, limit, detector, size, light, case == CASES[0])
        sequences.append(data)
        latencies.extend(ms)
    return {
        "model": model,
        "size": size,
        "light": light,
        "graph_sha256": hashlib.sha256(graph.read_bytes()).hexdigest(),
        "graph_bytes": graph.stat().st_size,
        "p50_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_ms": round(float(np.percentile(latencies, 95)), 3),
        "sequences": sequences,
        "tracking": {
            key: summarize([s["tracking"][key] for s in sequences])
            for key in sequences[0]["tracking"]
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--frames", type=int, default=250, choices=range(1, 526), metavar="1..525")
    parser.add_argument("--output", type=Path, default=Path(".cache/mot17.json"))
    args = parser.parse_args()
    report = {
        "dataset": "MOT17 train",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "versions": {
            k: version(k) for k in ("ultralytics", "onnxruntime", "opencv-python", "numpy", "lap")
        },
        "frames": args.frames * len(SEQUENCES),
        "runs": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(".partial.json")
    for case in CASES:
        run = evaluate(args.train, args.frames, case)
        report["runs"].append(run)
        partial.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    partial.replace(args.output)


if __name__ == "__main__":
    main()
