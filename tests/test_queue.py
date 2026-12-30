"""Opt in against a private Redis database and S3 test bucket. No global flushes."""

import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from visionflow import ROOT
from visionflow.detector import Config
from visionflow.video import InvalidVideo

pytestmark = pytest.mark.skipif(
    os.getenv("VISIONFLOW_TEST_QUEUE") != "1", reason="requires queue services"
)


@pytest.fixture
def job(monkeypatch):
    from visionflow import queue
    from visionflow.cluster import Cluster

    jobs = Cluster()
    key = uuid4().hex
    monkeypatch.setattr(queue.analyze, "apply_async", lambda **kw: None)
    row = jobs.submit(key, "sample", ROOT / "samples/ljubljana.mp4", 150, Config())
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
    with TestClient(app) as client:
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
    with TestClient(app) as client:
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
