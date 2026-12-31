"""Paired tracker ablation on the MOT17 holdout (05, 10, 11, 13) with identical detections."""

import argparse
import json
from pathlib import Path

import cv2

from scripts.mot_metrics import Gates, Metrics, summarize
from scripts.thresholds import DEFAULT, HOLDOUT, load
from visionflow import ROOT
from visionflow.tracking import Detection, Tracker

VARIANTS = [
    ("Default · Greedy IoU", dict(DEFAULT, motion=False)),
    ("Default · Kalman", dict(DEFAULT, motion=True)),
    (
        "Default · Kalman + 2-Stage",
        dict(
            size=416,
            confidence=0.10,
            high_conf=0.30,
            low_conf=0.10,
            track_iou=0.20,
            low_iou=0.50,
            max_missing=15,
            motion=True,
        ),
    ),
    (
        "Pedestrian · Greedy IoU",
        dict(size=640, confidence=0.10, track_iou=0.10, max_missing=12, motion=False),
    ),
    (
        "Pedestrian · Kalman",
        dict(size=640, confidence=0.10, track_iou=0.10, max_missing=12, motion=True),
    ),
    (
        "Pedestrian · Kalman + 2-Stage",
        dict(
            size=640,
            confidence=0.05,
            high_conf=0.25,
            low_conf=0.05,
            track_iou=0.20,
            low_iou=0.50,
            max_missing=30,
            motion=True,
        ),
    ),
    (
        "Pedestrian · Kalman + 2-Stage + Re-ID",
        dict(
            size=640,
            confidence=0.05,
            high_conf=0.25,
            low_conf=0.05,
            track_iou=0.20,
            low_iou=0.50,
            max_missing=30,
            motion=True,
            reid_thresh=0.86,
        ),
    ),
]


def evaluate_variant(train: Path, code: str, profile: dict, rows, annotations, fps, line):
    tracker = Tracker(
        motion=profile.get("motion", True),
        track_iou=profile["track_iou"],
        max_missing=profile["max_missing"],
        high_conf=profile.get("high_conf"),
        low_conf=profile.get("low_conf"),
        low_iou=profile.get("low_iou", 0.5),
        reid_thresh=profile.get("reid_thresh"),
    )
    use_image = profile.get("reid_thresh") is not None
    reference, predicted = Gates(line, fps), Gates(line, fps)
    metrics = Metrics()
    seq_dir = train / f"MOT17-{code}-FRCNN/img1"
    min_conf = profile["confidence"]
    for index, (row, (truth, visibility)) in enumerate(zip(rows, annotations, strict=True), 1):
        detections = [
            Detection(tuple(d[:4]), "person", d[4])
            for d in row[str(profile["size"])]
            if d[4] > min_conf
        ]
        image = cv2.imread(str(seq_dir / f"{index:06d}.jpg")) if use_image else None
        visible = {k: t.detection.box for k, t in tracker.update(index, detections, image).items()}
        metrics.update(truth, visible, visibility)
        reference.update(index, truth)
        predicted.update(index, visible)
    return metrics.finish(reference.events, predicted.events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/predictions"))
    parser.add_argument("--output", type=Path, default=Path(".cache/identity.json"))
    args = parser.parse_args()
    original = json.loads((ROOT / "ui/src/thresholds.json").read_text())
    loaded = {}
    sources = {}
    for code in HOLDOUT:
        info, data = load(args.train, args.cache, code)
        if info != original["sources"][code]:
            raise ValueError(f"Holdout inputs differ from published split for {code}")
        sources[code] = info
        loaded[code] = data
    rows = []
    for name, profile in VARIANTS:
        per_seq = {
            code: evaluate_variant(args.train, code, profile, *loaded[code]) for code in HOLDOUT
        }
        summary = summarize(list(per_seq.values()))
        rows.append(dict(name=name, profile=profile, **summary, sequences=per_seq))
        print(
            f"{name:40s} | P={summary['precision'] * 100:5.1f} R={summary['recall'] * 100:5.1f} "
            f"F1={summary['f1'] * 100:5.1f} IDF1={summary['idf1'] * 100:5.1f} "
            f"EvF1={summary['event_f1'] * 100:5.1f} MAE={summary['count_mae']:5.2f} "
            f"Matched={summary['matched']}/{summary['actual']} Extra={summary['crossings'] - summary['matched']}",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(dict(sources=sources, results=rows), indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
