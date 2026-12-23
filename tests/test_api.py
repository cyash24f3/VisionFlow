import time
from threading import Event

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from visionflow import ROOT, video
from visionflow.api import create_app
from visionflow.detector import Config
from visionflow.history import KEEP, History
from visionflow.tracking import Detection


@pytest.fixture
def clip(tmp_path):
    """Model-free fixture only. Never used in the demo or benchmark."""
    path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for _ in range(10):
        writer.write(np.zeros((96, 160, 3), dtype=np.uint8))
    writer.release()
    return path.read_bytes()


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path / "test-runs", lambda: lambda *_: [])) as c:
        yield c


def upload(client, content, settings="{}"):
    return client.post(
        "/api/runs", files={"file": ("../../video.mp4", content)}, data={"settings": settings}
    )


def wait(client, key, timeout=8):
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        row = client.get("/api/runs/" + key).json()
        if row["status"] != "processing":
            return row
        time.sleep(0.05)
    pytest.fail("Processing timeout")


def test_health_missing_run(client):
    assert client.get("/health").json() == {"service": "visionflow", "status": "ok"}
    assert client.get("/api/runs/unknown").status_code == 404
    assert client.get("/api/runs/unknown/events").status_code == 404
    assert client.get("/docs").status_code == 200


def test_no_model(tmp_path):
    def missing():
        raise FileNotFoundError("sensitive path")

    with TestClient(create_app(tmp_path, missing)) as c:
        response = c.get("/health")
        assert response.status_code == 503
        assert response.json() == {"service": "visionflow", "status": "unavailable"}


def test_missing_db(client, tmp_path):
    (tmp_path / "test-runs/visionflow.sqlite3").unlink()
    assert client.get("/health").status_code == 503


@pytest.mark.parametrize(
    "data", [b"not a video", b"1234ftypcorrupt", b"https://example.com/video.mp4"]
)
def test_invalid_upload(client, data):
    assert upload(client, data).status_code == 422
    assert client.get("/api/runs").json() == []


@pytest.mark.parametrize(
    "bad", ['{"line":2}', '{"classes":[]}', '{"size":111}', '{"classes":["face"]}']
)
def test_invalid_settings(client, clip, bad):
    assert upload(client, clip, bad).status_code == 422


def test_limits(client, clip, monkeypatch):
    monkeypatch.setattr(video, "MAX_BYTES", 100)
    assert upload(client, clip).status_code == 413


def test_health_and_busy_during_job(tmp_path, clip):
    entered = Event()
    resume = Event()

    def slow(*args):
        entered.set()
        resume.wait(4)
        return []

    with TestClient(create_app(tmp_path, lambda: slow)) as c:
        key = upload(c, clip).json()["id"]
        try:
            assert entered.wait(2)
            assert c.get("/health").status_code == 200
            assert upload(c, clip).status_code == 409
            assert c.delete("/api/runs/" + key).status_code == 409
            assert c.get("/api/runs/" + key + "/metrics").status_code == 409
        finally:
            resume.set()
        assert wait(c, key)["status"] == "complete"


def test_end_to_end_fixture(tmp_path, clip):
    positions = iter([15, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130])

    def fake(*args):
        x = next(positions)
        return [Detection((x - 20, 0, x + 20, 80), "car", 0.82)]

    with TestClient(create_app(tmp_path, lambda: fake)) as c:
        result = upload(c, clip)
        assert result.status_code == 202
        key = result.json()["id"]
        url = "/api/runs/" + key
        row = wait(c, key)
        assert row["status"] == "complete" and row["name"] == "video.mp4"
        assert c.get(url + "/events").json() == [
            {
                "class": "car",
                "track_id": 1,
                "time_s": 0.5,
                "frame": 5,
                "direction": "left_to_right",
                "confidence": 0.82,
            }
        ]
        assert c.get(url + "/metrics").json()["frames_processed"] == 10
        assert c.get(url + "/video", headers={"Range": "bytes=0-19"}).status_code == 206
        assert c.get(url + "/frames/5").headers["content-type"] == "image/jpeg"
        assert c.get(url + "/frames/10").status_code == 404
        assert not (tmp_path / key / "source.video").exists()
        assert c.delete(url).status_code == 204
        assert not (tmp_path / key).exists()


def test_frame_fallback(client, clip, monkeypatch):
    def missing():
        raise RuntimeError("ffmpeg missing")

    monkeypatch.setattr(video.imageio_ffmpeg, "get_ffmpeg_exe", missing)
    key = upload(client, clip).json()["id"]
    assert wait(client, key)["metrics"]["output"] == "frames.avi"
    assert client.get(f"/api/runs/{key}/frames/0").content.startswith(b"\xff\xd8")


def test_failure_and_recovery(tmp_path, clip):
    attempts = []

    def flaky(*_):
        if not attempts:
            attempts.append(1)
            raise RuntimeError("private detail")
        return []

    with TestClient(create_app(tmp_path, lambda: flaky)) as c:
        key = upload(c, clip).json()["id"]
        run = wait(c, key)
        assert run["status"] == "failed" and "private" not in run["error"]
        assert wait(c, upload(c, clip).json()["id"])["status"] == "complete"


def test_restart_and_retention(tmp_path):
    h = History(tmp_path)
    h.setup()
    for i in range(KEEP + 1):
        (tmp_path / str(i)).mkdir()
        h.add(str(i), "video", 10, Config())
    h.setup()
    assert len(h.all()) == KEEP
    assert not (tmp_path / "0").exists()
    assert all(row["status"] == "failed" for row in h.all())


@pytest.mark.model
def test_real_yolo(tmp_path):
    with TestClient(create_app(tmp_path)) as c:
        key = upload(c, (ROOT / "samples/ljubljana.mp4").read_bytes()).json()["id"]
        row = wait(c, key, 120)
        assert row["status"] == "complete"
        assert row["metrics"]["frames_processed"] == 150
        assert row["metrics"]["output"] == "annotated.mp4"
        events = c.get(f"/api/runs/{key}/events").json()
        assert any(
            e["direction"] == "right_to_left" and abs(e["time_s"] - 1.47) < 0.25 for e in events
        )


@pytest.mark.parametrize(
    ("width", "height", "fps", "count"), [(1940, 80, 15, 1), (128, 96, 1, 31), (160, 96, 90, 1)]
)
def test_video_limits(client, tmp_path, width, height, fps, count):
    path = tmp_path / "outside.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    for _ in range(count):
        writer.write(np.zeros((height, width, 3), dtype=np.uint8))
    writer.release()
    assert upload(client, path.read_bytes()).status_code == 422


def test_other_origin(client, clip):
    assert (
        client.post(
            "/api/runs", headers={"Sec-Fetch-Site": "cross-site"}, files={"file": ("a.mp4", clip)}
        ).status_code
        == 403
    )


def test_annotation_import(client):
    body = '\ufefftime_s,direction,class\r\n0.1,left_to_right,"bicycle"\r\n'
    r = client.post(
        "/api/labels/parse", headers={"Content-Type": "text/csv"}, content=body.encode()
    )
    assert r.json() == [{"time_s": 0.1, "direction": "left_to_right", "class": "bicycle"}]


@pytest.mark.parametrize(
    "line",
    [
        "-1,left_to_right,car",
        "nan,right_to_left,bus",
        "1,left,car",
        "1,left_to_right,boat",
        "1,left_to_right,car,extra",
        "1,left_to_right",
        "1,left_to_right,car\n" * 501,
    ],
)
def test_annotation_import_rejects_invalid(client, line):
    body = "time_s,direction,class\n" + line
    assert (
        client.post(
            "/api/labels/parse", headers={"Content-Type": "text/csv"}, content=body
        ).status_code
        == 422
    )


def test_score_requires_same_reviewed_clip_and_settings(client, clip):
    key = upload(client, clip, '{"classes":["car"]}').json()["id"]
    metrics = wait(client, key)["metrics"]
    url = f"/api/runs/{key}/score"
    review = {
        "line": 0.5,
        "band": 6,
        "classes": ["car"],
        "reviewed": True,
        "labels": [],
        "input_sha256": metrics["input_sha256"],
    }
    for wrong in [{"line": 0.4}, {"band": 0}, {"classes": ["bus"]}, {"input_sha256": "f" * 64}]:
        assert client.post(url, json={**review, **wrong}).status_code == 409
    assert client.post(url, json={**review, "reviewed": False}).status_code == 422
    empty = client.post(url, json=review).json()
    assert empty["absolute_counting_error"] == 0 and empty["f1"] is None
    for t, c in [(1, "car"), (0.5, "bus")]:
        review["labels"] = [{"time_s": t, "direction": "right_to_left", "class": c}]
        assert client.post(url, json=review).status_code == 422
    review["labels"] = [{"time_s": 0.3, "direction": "left_to_right", "class": "car"}]
    assert client.post(url, json=review).json()["false_negatives"] == 1
    assert client.get(f"/api/runs/{key}/metrics").json() == metrics


def test_run_picker_has_settings_without_prediction_rows(client, clip):
    key = upload(client, clip, '{"size":320}').json()["id"]
    wait(client, key)
    row = client.get("/api/runs").json()[0]
    assert row["settings"]["size"] == 320
    assert not {"metrics", "events", "crossings"} & row.keys()


@pytest.mark.model
def test_onnx_frame_parity():
    """Optional graph, identical clip pixels and postprocessing on each side."""
    from visionflow import WEIGHTS
    from visionflow.detector import Detector

    if not WEIGHTS.with_suffix(".onnx").is_file():
        pytest.skip("Optional ONNX graph has not been exported")
    pytest.importorskip("onnxruntime")
    cap = cv2.VideoCapture(str(ROOT / "samples/ljubljana.mp4"))
    ok, frame = cap.read()
    cap.release()
    assert ok
    torch_detector = Detector()
    onnx_detector = Detector("onnx")
    for size in [320, 416, 640]:
        config = Config(size=size)
        expected = torch_detector(frame, config)
        actual = onnx_detector(frame, config)
        assert [d.label for d in actual] == [d.label for d in expected]
        for a, b in zip(actual, expected, strict=True):
            assert a.confidence == pytest.approx(b.confidence, abs=1e-4)
            assert a.box == pytest.approx(b.box, abs=0.05)
