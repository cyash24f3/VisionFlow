"""Keep the browser preview tied to the licensed native run."""

import hashlib
import json

import cv2
import pytest

from visionflow import ROOT
from visionflow.detector import Config, Detector
from visionflow.pipeline import process

SAMPLE = ROOT / "samples" / "ljubljana.mp4"
RESULT = ROOT / "ui" / "src" / "sample"
EVENTS = json.loads((RESULT / "events.json").read_text())
METRICS = json.loads((RESULT / "metrics.json").read_text())


def test_precomputed_media():
    assert hashlib.sha256(SAMPLE.read_bytes()).hexdigest() == METRICS["input_sha256"]
    assert METRICS["config"]["size"] == 416
    assert METRICS["config"]["line"] == 0.5
    assert len(EVENTS) == METRICS["crossings"] > 0
    for direction in ("left_to_right", "right_to_left"):
        assert sum(e["direction"] == direction for e in EVENTS) == METRICS[direction]
    clip = cv2.VideoCapture(str(ROOT / "samples" / "annotated.mp4"))
    try:
        assert clip.get(cv2.CAP_PROP_FPS) == METRICS["source"]["fps"]
        for _ in range(METRICS["frames_processed"]):
            ok, frame = clip.read()
            assert ok and frame.shape[:2] == (540, 960)
        assert not clip.read()[0]
    finally:
        clip.release()
    for event in EVENTS:
        assert 0 <= event["frame"] < METRICS["frames_processed"]
        assert event["time_s"] == pytest.approx(event["frame"] / METRICS["source"]["fps"])


@pytest.mark.model
def test_precomputed_events_match_live_native_run(tmp_path):
    process(SAMPLE, tmp_path, Config(), Detector())
    actual = json.loads((tmp_path / "events.json").read_text())
    for detected, saved in zip(actual, EVENTS, strict=True):
        assert detected["confidence"] == pytest.approx(saved["confidence"], abs=0.001)
        for key in ("class", "direction", "frame", "time_s", "track_id"):
            assert detected[key] == saved[key]


def test_workstation_overlays_and_export():
    tracks = json.loads((RESULT / "tracks.json").read_text())
    assert len(tracks) == METRICS["frames_processed"]
    assert len({box["id"] for frame in tracks for box in frame}) == METRICS["track_ids"]
    found = []
    for frame, boxes in enumerate(tracks):
        for box in boxes:
            x, y, right, bottom = box["box"]
            assert 0 <= x < right <= METRICS["source"]["width"]
            assert 0 <= y < bottom <= METRICS["source"]["height"]
            if box["direction"]:
                found.append((frame, box["id"], box["label"], box["direction"], box["score"]))
    assert found == [
        (e["frame"], e["track_id"], e["class"], e["direction"], e["confidence"]) for e in EVENTS
    ]
    assert (RESULT / "annotated.mp4").read_bytes() == (ROOT / "samples/annotated.mp4").read_bytes()
