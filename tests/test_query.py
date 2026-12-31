"""Tests for natural-language video queries and VLM evidence fallback."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import cv2
import numpy as np
from fastapi.testclient import TestClient

from visionflow import ROOT
from visionflow.api import create_app
from visionflow.query import answer_structured, query_run
from visionflow.tracking import Detection

SAMPLE_EVENTS = json.loads((ROOT / "ui/src/sample/events.json").read_text())
SAMPLE_METRICS = json.loads((ROOT / "ui/src/sample/metrics.json").read_text())


def test_structured_queries_return_grounded_timestamped_evidence():
    res = answer_structured("How many cars crossed right to left?", SAMPLE_EVENTS, SAMPLE_METRICS)
    assert res["mode"] == "structured"
    assert res["matched_events"] == 2
    assert [c["frame"] for c in res["evidence"]] == [22, 107]
    assert res["evidence"][0]["timestamp"] == "00:01.47"

    window = answer_structured(
        "Show crossings between 0:05 and 0:10", SAMPLE_EVENTS, SAMPLE_METRICS
    )
    assert window["matched_events"] == 1
    assert [c["frame"] for c in window["evidence"]] == [107]

    by_track = answer_structured("When did track #6 cross?", SAMPLE_EVENTS, SAMPLE_METRICS)
    assert by_track["matched_events"] == 1
    assert by_track["evidence"][0]["track_id"] == 6

    first = answer_structured("What was the first crossing?", SAMPLE_EVENTS, SAMPLE_METRICS)
    assert first["evidence"][0]["frame"] == 22

    last = answer_structured("What was the last crossing?", SAMPLE_EVENTS, SAMPLE_METRICS)
    assert last["evidence"][0]["frame"] == 107

    none = answer_structured(
        "How many trucks crossed left to right?", SAMPLE_EVENTS, SAMPLE_METRICS
    )
    assert none["matched_events"] == 0
    assert none["evidence"] == []


def test_vlm_integration_and_graceful_fallback(monkeypatch, tmp_path):
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers["Content-Length"])
            received["body"] = json.loads(self.rfile.read(length))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(
                json.dumps(
                    {
                        "message": {
                            "content": "A silver car (#6) crosses right to left at 00:01.47 (F22)."
                        }
                    }
                ).encode()
            )

        def log_message(self, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        monkeypatch.setenv("VISIONFLOW_VLM_URL", f"http://127.0.0.1:{port}/api/chat")
        monkeypatch.setenv("VISIONFLOW_VLM_MODEL", "qwen3.5:9b")
        res = query_run(
            "What color is the car at 00:01.47?",
            SAMPLE_EVENTS,
            SAMPLE_METRICS,
            ROOT / "samples/annotated.mp4",
        )
        assert res["mode"] == "vlm"
        assert res["model"] == "qwen3.5:9b"
        assert "F22" in res["answer"]
        assert len(received["body"]["messages"][0]["images"]) >= 1
    finally:
        server.shutdown()
        server.server_close()

    # Unreachable VLM falls back cleanly to structured timestamped evidence.
    monkeypatch.setenv("VISIONFLOW_VLM_URL", "http://127.0.0.1:1/api/chat")
    monkeypatch.setenv("VISIONFLOW_VLM_TIMEOUT", "1")
    fallback = query_run(
        "What color is the car?",
        SAMPLE_EVENTS,
        SAMPLE_METRICS,
        ROOT / "samples/annotated.mp4",
    )
    assert fallback["mode"] == "structured"
    assert fallback["vlm_fallback"] is True
    assert len(fallback["evidence"]) == 2


def test_api_query_endpoint(tmp_path):
    clip_path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 96))
    for _ in range(10):
        writer.write(np.zeros((96, 160, 3), dtype=np.uint8))
    writer.release()
    positions = iter([15, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130])

    def fake(*args):
        x = next(positions)
        return [Detection((x - 20, 0, x + 20, 80), "car", 0.82)]

    with TestClient(create_app(tmp_path / "runs", lambda: fake)) as client:
        key = client.post(
            "/api/runs",
            files={"file": ("clip.mp4", clip_path.read_bytes())},
            data={"settings": "{}"},
        ).json()["id"]
        import time

        for _ in range(100):
            if client.get(f"/api/runs/{key}").json()["status"] == "complete":
                break
            time.sleep(0.05)
        resp = client.post(f"/api/runs/{key}/query", json={"question": "How many cars crossed?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["matched_events"] == 1
        assert body["evidence"][0]["label"] == "car"
        assert client.post(f"/api/runs/{key}/query", json={"question": ""}).status_code == 422
