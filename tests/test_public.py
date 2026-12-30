"""Volume lifecycle and API boundaries independent of model downloads."""

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from visionflow import public
from visionflow.detector import Config


def test_guest_scope_and_retention(tmp_path):
    store = public.GuestHistory(tmp_path)
    store.setup()
    for index in range(8):
        key = str(index)
        store.start(key, "first", Config(), 150)
        store.finish(key, "test run")
    with pytest.raises(HTTPException) as exc:
        store.start("full", "first", Config(), 150)
    assert exc.value.status_code == 429
    store.start("next", "second", Config(), 150)
    assert len(store.mine("first")) == 8
    assert len(store.mine("second")) == 1
    with pytest.raises(HTTPException) as exc:
        store.owned("second", "2")
    assert exc.value.status_code == 404
    store.setup()
    assert store.owned("second", "next")["status"] == "failed"
    assert "guest" not in store.owned("first", "1")
    folder = tmp_path / "2"
    folder.mkdir()
    (folder / "events.json").write_text("[]")
    store.execute(
        "UPDATE runs SET created=? WHERE id='2'",
        (datetime.now(UTC) - timedelta(minutes=31)).isoformat(),
    )
    assert len(store.mine("first")) == 7
    store.expire()
    assert not folder.exists() and not store.get("2")


def test_demo_only(tmp_path, monkeypatch):
    dist = tmp_path / "ui"
    dist.mkdir()
    (dist / "index.html").write_text("test")
    monkeypatch.setattr(public, "DIST", dist)
    with TestClient(
        public.create_public(tmp_path / "data", object), base_url="https://testserver"
    ) as client:
        assert client.get("/health").json() == {"service": "visionflow", "status": "ok"}
        assert (
            client.get("/health").headers["access-control-allow-origin"]
            == "https://cyash24f3.github.io"
        )
        assert "access-control-allow-origin" not in client.get("/api/storage").headers
        headers = {"X-VisionFlow": "sample"}
        assert client.post("/api/runs", json={}, headers=headers).status_code == 403
        first = client.get("/")
        assert first.status_code == 200
        assert "HttpOnly" in first.headers["set-cookie"]
        assert first.headers["x-request-id"] != client.get("/health").headers["x-request-id"]
        assert client.get("/api/runs").json() == []
        assert client.post("/api/runs", json={}).status_code == 403
        assert (
            client.post("/api/runs", headers=headers, json={"file": "private.mp4"}).status_code
            == 422
        )
        assert client.post("/api/runs", headers=headers, json={"url": "invalid"}).status_code == 422
        assert client.post("/api/runs", headers=headers, json={"line": 0.98}).status_code == 422
        assert client.post("/api/runs", headers=headers, content=b"x" * 1025).status_code == 413
        assert (
            client.post("/api/runs", headers=headers, files={"file": b"broken"}).status_code == 415
        )
        assert client.delete("/api/runs/invalid").status_code == 405
        for path in ["/docs", "/openapi.json", "/models/yolov8n.onnx", "/api/runs/test/metrics"]:
            assert client.get(path).status_code == 404
        (dist / "index.html").unlink()
        assert client.get("/health").status_code == 503


def test_storage_configuration_requires_matching_mode_and_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("VISIONFLOW_DATABASE_URL", raising=False)
    monkeypatch.setenv("VISIONFLOW_STORAGE", "postgres")
    with pytest.raises(public.StorageError):
        public.configured_store(tmp_path)
    monkeypatch.setenv("VISIONFLOW_STORAGE", "sqlite")
    monkeypatch.setenv("VISIONFLOW_DATABASE_URL", "invalid")
    with pytest.raises(public.StorageError):
        public.configured_store(tmp_path)
    monkeypatch.setenv("VISIONFLOW_STORAGE", "unknown")
    with pytest.raises(public.StorageError):
        public.configured_store(tmp_path)
    assert not list(tmp_path.iterdir())
