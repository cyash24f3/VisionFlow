"""Rebuild review overlays with the existing detector. Run as a module at repo root."""

import hashlib
import json

import cv2

from visionflow import ROOT
from visionflow.detector import Config, Detector
from visionflow.tracking import Tracker


def generate():
    folder = ROOT / "ui/src/sample"
    clip = ROOT / "samples/ljubljana.mp4"
    metrics = json.loads((folder / "metrics.json").read_text())
    assert hashlib.sha256(clip.read_bytes()).hexdigest() == metrics["input_sha256"]
    source = metrics["source"]
    config = Config()
    assert all(metrics["config"][k] == v for k, v in config.model_dump().items())
    detect = Detector()
    tracker = Tracker(motion=False)
    frames, events, strip, compact, crops = [], [], [], [], {}
    capture = cv2.VideoCapture(str(clip))
    try:
        for index in range(metrics["frames_processed"]):
            ok, frame = capture.read()
            assert ok
            if index % 10 == 5:
                strip.append(cv2.resize(frame, (144, 81), interpolation=cv2.INTER_AREA))
            if index % 25 == 12:
                compact.append(cv2.resize(frame, (144, 81), interpolation=cv2.INTER_AREA))
            boxes = []
            for identity, track in tracker.update(index, detect(frame, config)).items():
                item = track.detection
                direction = track.cross(round(config.line * source["width"]), config.band)
                score = round(item.confidence, 5)
                boxes.append(
                    {
                        "id": identity,
                        "label": item.label,
                        "score": score,
                        "direction": direction,
                        "box": [round(float(v), 1) for v in item.box],
                    }
                )
                if direction:
                    events.append(
                        {
                            "frame": index,
                            "time_s": round(index / source["fps"], 6),
                            "track_id": identity,
                            "direction": direction,
                            "confidence": score,
                            "class": item.label,
                        }
                    )
                    x, y, r, b = map(round, item.box)
                    crop = frame[max(0, y - 18) : b + 18, max(0, x - 28) : r + 28]
                    crops[str(index) + "-car"] = cv2.resize(
                        crop, (166, 104), interpolation=cv2.INTER_AREA
                    )
            frames.append(boxes)
    finally:
        capture.release()
    if (
        events != json.loads((folder / "events.json").read_text())
        or tracker.created != metrics["track_ids"]
    ):
        raise ValueError("Native tracks disagree with the published run")
    (folder / "tracks.json").write_text(json.dumps(frames, separators=(",", ":")) + "\n")
    for name, image in {
        "strip": cv2.hconcat(strip),
        "compact": cv2.hconcat(compact),
        **crops,
    }.items():
        assert cv2.imwrite(str(folder / (name + ".webp")), image, [cv2.IMWRITE_WEBP_QUALITY, 82])
    print("Verified", len(frames), "frames and", len(events), "events against saved results")


if __name__ == "__main__":
    generate()
