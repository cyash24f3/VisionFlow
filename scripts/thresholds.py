"""Select on three MOT17 sequences, then evaluate a locked profile on four others."""

import argparse
import configparser
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.mot import labels
from scripts.mot_metrics import Gates, Metrics, summarize
from visionflow.cpu import DIGEST, CpuDetector
from visionflow.detector import Config
from visionflow.tracking import Detection, Tracker

VALIDATION = ("02", "04", "09")
HOLDOUT = ("05", "10", "11", "13")
DEFAULT = dict(size=416, confidence=0.30, track_iou=0.20, max_missing=5)


def metadata(folder):
    info = configparser.ConfigParser()
    info.read(folder / "seqinfo.ini")
    return tuple(int(info["Sequence"][k]) for k in ("seqLength", "frameRate", "imWidth"))


def predict(folder, cache):
    count, _, _ = metadata(folder)
    engine = CpuDetector()
    digest = hashlib.sha256()
    rows = []
    for index in range(1, count + 1):
        data = (folder / "img1" / f"{index:06d}.jpg").read_bytes()
        digest.update(data)
        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        row = {}
        for size in (416, 640):
            config = Config(size=size, classes=["person"], confidence=0.05)
            row[str(size)] = [[*d.box, d.confidence] for d in engine(frame, config)]
        rows.append(row)
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / (folder.name + ".json")
    temp = output.with_suffix(".tmp")
    temp.write_text(
        json.dumps(dict(images=digest.hexdigest(), graph=DIGEST, rows=rows), allow_nan=False)
    )
    temp.replace(output)


def grid():
    from itertools import product

    return [
        dict(size=s, confidence=c, track_iou=t, max_missing=m)
        for s, c, t, m in product(
            (416, 640), (0.05, 0.10, 0.15, 0.20, 0.30), (0.1, 0.2, 0.35), (5, 12)
        )
    ]


def load(train, cache, code):
    folder = train / f"MOT17-{code}-FRCNN"
    n, fps, width = metadata(folder)
    file = cache / (folder.name + ".json")
    if not file.exists():
        predict(folder, cache)
    data = json.loads(file.read_text())
    gt = folder / "gt/gt.txt"
    digest = hashlib.sha256()
    for index in range(1, n + 1):
        digest.update((folder / "img1" / f"{index:06d}.jpg").read_bytes())
    if len(data["rows"]) != n or data["graph"] != DIGEST or digest.hexdigest() != data["images"]:
        raise ValueError(f"Stale prediction cache: {file}")
    info = dict(frames=n, images=data["images"], labels=hashlib.sha256(gt.read_bytes()).hexdigest())
    return info, (data["rows"], labels(gt, n), fps, round(width / 2))


def evaluate(profile, rows, annotations, fps, line):
    tracker = Tracker(
        motion=profile.get("motion", False),
        track_iou=profile["track_iou"],
        max_missing=profile["max_missing"],
    )
    reference, predicted = Gates(line, fps), Gates(line, fps)
    metrics = Metrics()
    for index, (row, (truth, visibility)) in enumerate(zip(rows, annotations, strict=True), 1):
        detections = [
            Detection(tuple(d[:4]), "person", d[4])
            for d in row[str(profile["size"])]
            if d[4] > profile["confidence"]
        ]
        visible = {k: t.detection.box for k, t in tracker.update(index, detections).items()}
        metrics.update(truth, visible, visibility)
        reference.update(index, truth)
        predicted.update(index, visible)
    return metrics.finish(reference.events, predicted.events)


def select(rows):
    # Equal weight to detection and identity F1. Ties prefer recall, then grid order.
    return max(rows, key=lambda row: (row["f1"] + row["idf1"], row["recall"]))["profile"]


def split(args, codes, profiles):
    from concurrent.futures import ProcessPoolExecutor
    from itertools import repeat

    results = [{} for _ in profiles]
    manifest = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for code in codes:
            print("Scoring", code, flush=True)
            manifest[code], data = load(args.train, args.cache, code)
            for row, score in zip(
                results,
                pool.map(evaluate, profiles, *(repeat(d) for d in data), chunksize=3),
                strict=True,
            ):
                row[code] = score
    return manifest, [
        dict(profile=p, **summarize(list(scores.values())), sequences=scores)
        for p, scores in zip(profiles, results, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/predictions"))
    parser.add_argument("--output", type=Path, default=Path(".cache/thresholds.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    sources, validation = split(args, VALIDATION, grid())
    chosen = select(validation)
    print("Selected", chosen, flush=True)
    report = dict(graph=DIGEST, validation=validation, selected=chosen, sources=sources)
    args.output.with_suffix(".validation.json").write_text(json.dumps(report, indent=2) + "\n")
    held, report["holdout"] = split(args, HOLDOUT, [DEFAULT, chosen])
    sources.update(held)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
