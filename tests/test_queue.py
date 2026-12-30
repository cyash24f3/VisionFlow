"""Opt in against a private Redis database and S3 test bucket. No global flushes."""

import base64
import hashlib
import json
import os
import secrets
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from visionflow import ROOT
from visionflow.detector import Config
from visionflow.video import InvalidVideo

pytestmark = pytest.mark.skipif(
    os.getenv("VISIONFLOW_TEST_QUEUE") != "1", reason="requires queue services"
)


TOKENS = {user: secrets.token_urlsafe(32) for user in ("alice", "bob")}


def headers(name):
    encoded = base64.b64encode(f"{name}:{TOKENS[name]}".encode()).decode()
    return {"Authorization": "Basic " + encoded}


@pytest.fixture
def job(monkeypatch):
    monkeypatch.setenv(
        "VISIONFLOW_QUEUE_USERS",
        json.dumps(
            {user: hashlib.sha256(token.encode()).hexdigest() for user, token in TOKENS.items()}
        ),
    )
    from visionflow import queue
    from visionflow.cluster import Cluster

    jobs = Cluster()
    key = uuid4().hex
    monkeypatch.setattr(queue.analyze, "apply_async", lambda **kw: None)
    row = jobs.submit(key, "sample", ROOT / "samples/ljubljana.mp4", 150, Config(), user="alice")
    try:
        yield jobs, key, row["generation"]
    finally:
        if jobs.get(key):
            if jobs.get(key)["status"] in queue.ACTIVE:
                jobs.cancel(key)
            jobs.remove(key)


def test_cancel_invalidates_both_waiting_and_running_deliveries(job):
    from visionflow.cluster import app
    from visionflow.queue import Superseded, execute

    jobs, key, generation = job
    path = "/api/runs/" + key
    with TestClient(app, headers=headers("alice")) as client:
        with client.websocket_connect(path + "/progress") as socket:
            assert socket.receive_json()["status"] == "queued"
            assert client.delete(path).status_code == 409
            assert client.post(path + "/cancel").json()["status"] == "cancelled"
            while (row := socket.receive_json())["status"] == "queued":
                pass
            assert row["status"] == "cancelled"
        assert client.post(path + "/retry").status_code == 409
        assert client.get(path + "/video").status_code == 409
    with pytest.raises(Superseded):
        execute(jobs, key, generation, redelivered=True)
    assert not jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["KeyCount"]


def test_mid_run_cancellation_cannot_publish(job, monkeypatch):
    from visionflow import queue

    jobs, key, generation = job

    def process(path, folder, config, detector, progress):
        progress(2, 150)
        assert jobs.get(key)["done"] == 2
        jobs.cancel(key)
        progress(12, 150)
        pytest.fail("cancelled job was still running")

    monkeypatch.setattr(queue, "process", process)
    monkeypatch.setattr(queue, "detector", object)
    with pytest.raises(queue.Superseded):
        queue.execute(jobs, key, generation)
    assert jobs.get(key)["status"] == "cancelled"


def test_transient_errors_then_manual_retry(job, monkeypatch):
    from visionflow import queue
    from visionflow.cluster import app

    jobs, key, generation = job

    def fail(*args, **kwargs):
        raise OSError("transient storage failure")

    monkeypatch.setattr(jobs.s3, "download_file", fail)
    assert queue.execute(jobs, key, generation) == 2
    assert jobs.get(key)["status"] == "retrying"
    assert queue.execute(jobs, key, generation) == 4
    assert queue.execute(jobs, key, generation) is None
    assert jobs.get(key)["status"] == "failed"
    assert jobs.s3.head_object(Bucket=jobs.bucket, Key=key + "/source")["ContentLength"] > 0
    with TestClient(app, headers=headers("alice")) as client:
        row = client.post(f"/api/runs/{key}/retry").json()
        assert row["status"] == "queued" and row["attempt"] == 0
        assert row["generation"] != generation
    with pytest.raises(queue.Superseded):
        queue.execute(jobs, key, generation)


def test_invalid_input_is_not_automatically_retried(job, monkeypatch):
    from visionflow import queue

    jobs, key, generation = job

    def invalid(*args):
        raise InvalidVideo("Corrupt input")

    monkeypatch.setattr(queue, "process", invalid)
    monkeypatch.setattr(queue, "detector", object)
    assert queue.execute(jobs, key, generation) is None
    assert jobs.get(key)["status"] == "failed"
    assert jobs.get(key)["error"] == "Corrupt input"


def test_queue_isolation(job):
    from visionflow.cluster import app

    jobs, key, _ = job
    url = "/api/runs/" + key
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/api/runs").status_code == 401
        assert client.post("/api/runs").status_code == 401
        assert client.get(url, headers={"Authorization": "Basic !!!"}).status_code == 401
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url + "/progress"):
            pytest.fail("anonymous websocket accepted")
        client.headers.update(headers("bob"))
        assert key not in [j["id"] for j in client.get("/api/runs").json()]
        for suffix in ("", "/metrics", "/events", "/video", "/frames/0"):
            assert client.get(url + suffix).status_code == 404
        for suffix in ("/cancel", "/retry"):
            assert client.post(url + suffix).status_code == 404
        review = dict(
            input_sha256="0" * 64, line=0.5, band=6, classes=["person"], reviewed=True, labels=[]
        )
        assert client.post(url + "/score", json=review).status_code == 404
        assert client.delete(url).status_code == 404
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url + "/progress"):
            pytest.fail("foreign websocket accepted")
        client.headers.update(headers("alice"))
        assert (
            client.post(url + "/cancel", headers={"Origin": "https://foreign.test"}).status_code
            == 403
        )
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(url + "/progress", headers={"Origin": "https://foreign.test"}),
        ):
            pytest.fail("cross-origin websocket accepted")
        assert jobs.get(key)["status"] == "queued"
        assert key in [j["id"] for j in client.get("/api/runs").json()]
        assert client.get(url).headers["cache-control"] == "private, no-store"
