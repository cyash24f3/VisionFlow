"""Score the locked MOT17 profile on Ma and Chan's UCSD line counts."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.thresholds import DEFAULT
from visionflow.cpu import DIGEST, CpuDetector
from visionflow.detector import Config
from visionflow.score import score
from visionflow.tracking import Tracker

DIRECTIONS = ("left_to_right", "right_to_left")


def expand(counts):
    events = []
    for direction, series in zip(DIRECTIONS, counts, strict=True):
        for frame, count in enumerate(series):
            if count < 0 or int(count) != count:
                raise ValueError("Invalid crossing count")
            events.extend(
                {"time_s": frame / 10, "direction": direction, "class": "person"}
                for _ in range(int(count))
            )
    return sorted(events, key=lambda e: e["time_s"])


def annotations(folder):
    from scipy.io import loadmat

    info = loadmat(folder / "lineInfo.mat", simplify_cells=True)["lineInfo"]
    if list(info["lx"]) != [100, 100] or list(info["ly"]) != [1, 158] or info["theta"] != 0:
        raise ValueError("Expected UCSD vertical gate at MATLAB column 100")
    counts = loadmat(folder / "cgt_s_all.mat", simplify_cells=True)["cgt_s_all"]
    if len(counts) != 2 or any(len(row) != 2000 for row in counts):
        raise ValueError("Expected two 2,000-frame directions")
    return expand(counts)


def summarize(events, truth):
    result = score(events, truth)
    return {
        k: result[k]
        for k in (
            "matched",
            "missed",
            "extra",
            "precision",
            "recall",
            "f1",
            "absolute_counting_error",
        )
    }


def evaluate(root, profile, truth):
    detector = CpuDetector()
    config = Config(size=profile["size"], confidence=profile["confidence"], classes=["person"])
    tracker = Tracker(
        motion=False, track_iou=profile["track_iou"], max_missing=profile["max_missing"]
    )
    digest = hashlib.sha256()
    events = []
    for index in range(2000):
        clip = f"vidf1_33_{index // 200:03d}"
        data = (root / (clip + ".y") / f"{clip}_f{index % 200 + 1:03d}.png").read_bytes()
        digest.update(data)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.shape[:2] != (158, 238):
            raise ValueError(f"Invalid UCSD frame {index + 1}")
        for track in tracker.update(index, detector(frame, config)).values():
            if direction := track.cross(99, config.band):
                events.append({"time_s": index / 10, "direction": direction, "class": "person"})
    by_direction = {
        d: summarize(
            [e for e in events if e["direction"] == d], [e for e in truth if e["direction"] == d]
        )
        for d in DIRECTIONS
    }
    return dict(
        profile=profile,
        images=digest.hexdigest(),
        predicted=len(events),
        **summarize(events, truth),
        directions=by_direction,
    )


def main():
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path, help="Extracted video/vidf directory")
    parser.add_argument("labels", type=Path, help="Line Counting Data/UCSD directory")
    parser.add_argument("--thresholds", type=Path, default=Path(".cache/thresholds.json"))
    parser.add_argument("--output", type=Path, default=Path(".cache/ucsd.json"))
    args = parser.parse_args()
    selected = json.loads(args.thresholds.read_text())["selected"]
    truth = annotations(args.labels)
    with ProcessPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(evaluate, [args.video] * 2, [DEFAULT, selected], [truth] * 2))
    result = dict(
        graph=DIGEST,
        labels=hashlib.sha256((args.labels / "cgt_s_all.mat").read_bytes()).hexdigest(),
        frames=2000,
        fps=10,
        line=99,
        band=6,
        actual=len(truth),
        runs=runs,
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
