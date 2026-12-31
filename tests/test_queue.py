"""Only use disposable services. Fault injection sets retention and grace to zero."""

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


@pytest.fixture(scope="module", autouse=True)
def isolated_services():
    from visionflow.queue import Jobs

    jobs = Jobs()
    if jobs.db.dbsize() or jobs.s3.list_objects_v2(Bucket=jobs.bucket, MaxKeys=1)["KeyCount"]:
        pytest.fail("Use an empty test database and bucket via scripts/queue_check.sh")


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
        assert client.get("/health").status_code == 503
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


def test_worker_readiness(job):
    from time import time

    from visionflow.cluster import app
    from visionflow.queue import WORKERS

    jobs, _, _ = job
    jobs.db.set("vf:dispatcher", "1", ex=15)
    jobs.db.zadd(WORKERS, {"old": time() - 60, "fresh": time()})
    try:
        with TestClient(app) as client:
            info = client.get("/health").json()
            assert info["workers"] == 1 and info["ready"]
            assert info["heartbeat_s"][-1] >= 60
            jobs.db.zrem(WORKERS, "fresh")
            assert client.get("/health").status_code == 503
    finally:
        jobs.db.zrem(WORKERS, "old", "fresh")
        jobs.db.delete("vf:dispatcher")


def test_recover_upload_lost_publish_and_expired_worker(job, monkeypatch):
    from visionflow import maintenance as m
    from visionflow import queue

    jobs, key, _ = job
    jobs.change(key, {"queued"}, status="pending")
    monkeypatch.setattr(m, "GRACE", 0)
    m.sweep(jobs)
    row = jobs.get(key)
    assert row["status"] == "queued"
    deliveries = []

    def publish(**kw):
        deliveries.append(kw["args"])
        raise OSError("broker disconnected")

    monkeypatch.setattr(queue.analyze, "apply_async", publish)
    monkeypatch.setattr(jobs, "worker_count", lambda: 1)
    m.schedule(jobs)
    m.schedule(jobs)
    assert deliveries == [(key, row["generation"])]
    jobs.change(key, {"queued"}, reserved=0)
    m.schedule(jobs)
    assert deliveries == [(key, row["generation"])] * 2
    jobs.change(key, {"queued"}, status="processing", delivery=uuid4().hex)
    with pytest.raises(queue.Superseded):
        queue.execute(jobs, key, row["generation"], redelivered=True)
    monkeypatch.setattr(m, "LEASE", 0)
    m.schedule(jobs)
    assert jobs.get(key)["attempt"] == 1 and deliveries[-1][1] != row["generation"]
    with pytest.raises(queue.Superseded):
        queue.execute(jobs, key, row["generation"])


def test_orphan_delivery_cleanup_and_retention(job, monkeypatch):
    from visionflow import maintenance as m

    jobs, key, _ = job
    orphan = uuid4().hex + "/source"
    old = key + "/" + uuid4().hex + "/events.json"
    delivery = uuid4().hex
    current = f"{key}/{delivery}/events.json"
    unknown = uuid4().hex + "/other"
    for name in (orphan, old, current, unknown):
        jobs.s3.put_object(Bucket=jobs.bucket, Key=name, Body=b"data")
    jobs.change(key, {"queued"}, status="complete", delivery=delivery)
    m.sweep(jobs)
    assert jobs.s3.head_object(Bucket=jobs.bucket, Key=orphan)
    monkeypatch.setattr(m, "GRACE", 0)
    m.sweep(jobs)
    names = {obj["Key"] for obj in jobs.s3.list_objects_v2(Bucket=jobs.bucket)["Contents"]}
    assert {current, unknown} <= names
    assert not {orphan, old, key + "/source"} & names
    jobs.drop(unknown)
    monkeypatch.setitem(m.RETENTION, "complete", 0)
    m.sweep(jobs)
    assert jobs.get(key) is None and not jobs.all("alice")
    assert not jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["KeyCount"]


def test_partial_results_and_interrupted_delete(job, monkeypatch):
    from visionflow import maintenance as m
    from visionflow import queue

    jobs, key, generation = job

    def process(path, folder, *args):
        (folder / "events.json").write_text("[]")
        return {"frames_processed": 150, "output": "annotated.mp4"}

    monkeypatch.setattr(queue, "process", process)
    monkeypatch.setattr(queue, "detector", object)
    for _ in range(3):
        queue.execute(jobs, key, generation)
    assert jobs.get(key)["status"] == "failed"
    assert [
        obj["Key"]
        for obj in jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["Contents"]
    ] == [key + "/source"]
    monkeypatch.setitem(m.RETENTION, "failed", 0)
    with monkeypatch.context() as patch:

        def offline(name):
            raise OSError("Storage offline")

        patch.setattr(jobs, "drop", offline)
        m.sweep(jobs)
        assert jobs.get(key)["status"] == "deleting"
    m.sweep(jobs)
    assert not jobs.get(key)
    assert not jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["KeyCount"]


def test_admission_and_scheduling(job, monkeypatch):
    from visionflow import maintenance as m
    from visionflow import queue

    jobs, key, _ = job

    def add(owner):
        return jobs.submit(
            uuid4().hex, "clip", ROOT / "samples/ljubljana.mp4", 150, Config(), user=owner
        )["id"]

    jobs.quota = 1
    with pytest.raises(queue.Capacity, match="User"):
        add("alice")
    jobs.capacity = 1
    with pytest.raises(queue.Capacity, match="capacity"):
        add("bob")
    jobs.capacity = 3
    jobs.quota = 2
    second = add("alice")
    third = add("bob")
    deliveries = []
    monkeypatch.setattr(queue.analyze, "apply_async", lambda **kw: deliveries.append(kw["args"][0]))
    monkeypatch.setattr(jobs, "worker_count", lambda: 2)
    jobs.db.hdel("vf:turns", "alice", "bob")
    m.schedule(jobs)
    assert deliveries == [key, third]
    jobs.cancel(third)
    jobs.remove(third)
    monkeypatch.setattr(m, "ABANDONED", 0)
    m.sweep(jobs)
    assert not jobs.get(second) and not jobs.get(key)


def test_real_worker_and_dispatcher(monkeypatch):
    import subprocess
    import sys
    from time import monotonic, sleep

    from visionflow.api import create_app
    from visionflow.cluster import Cluster

    jobs = Cluster()
    monkeypatch.setenv(
        "VISIONFLOW_QUEUE_USERS",
        json.dumps({"alice": hashlib.sha256(TOKENS["alice"].encode()).hexdigest()}),
    )
    command = [
        sys.executable,
        "-m",
        "celery",
        "-A",
        "visionflow.queue:celery",
        "worker",
        "--pool=solo",
        "--concurrency=1",
        "--without-mingle",
        "--without-gossip",
    ]
    worker = subprocess.Popen(command)
    dispatcher = subprocess.Popen([sys.executable, "-m", "visionflow.maintenance"])
    try:
        with TestClient(create_app(ROOT, queue=jobs), headers=headers("alice")) as client:
            deadline = monotonic() + 120
            while not jobs.ready():
                assert (
                    monotonic() < deadline and worker.poll() is None and dispatcher.poll() is None
                )
                sleep(0.2)
            sample = ROOT / "samples/ljubljana.mp4"
            result = client.post("/api/runs", files={"file": (sample.name, sample.read_bytes())})
            assert result.status_code == 202
            key = result.json()["id"]
            url = "/api/runs/" + key
            while jobs.get(key)["status"] != "processing":
                assert monotonic() < deadline
                sleep(0.05)
            worker.kill()
            worker.wait(timeout=10)
            # Advance the dead delivery past its progress lease without a five-minute sleep.
            stalled = jobs.get(key)
            assert stalled["status"] == "processing"
            stalled["updated"] = "2000-01-01T00:00:00+00:00"
            jobs.db.set("vf:job:" + key, json.dumps(stalled))
            worker = subprocess.Popen(command)
            while (row := jobs.get(key))["status"] in {"queued", "processing", "retrying"}:
                assert monotonic() < deadline
                sleep(0.2)
            assert row["status"] == "complete" and row["done"] == 150
            assert row["generation"] != stalled["generation"] and row["attempt"] == 1
            assert row["metrics"]["input_sha256"] == hashlib.sha256(sample.read_bytes()).hexdigest()
            assert len(client.get(url + "/events").json()) == 2
            video = client.get(url + "/video", headers={"Range": "bytes=0-19"})
            assert video.status_code == 206 and len(video.content) == 20
            assert client.delete(url).status_code == 204
            assert not jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["KeyCount"]
    finally:
        for process in (dispatcher, worker):
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def test_resumable_upload(job, monkeypatch):
    from visionflow import uploads
    from visionflow.cluster import Cluster, app

    jobs, _, _ = job
    monkeypatch.setattr(Cluster, "ready", lambda self: True)
    sample = (ROOT / "samples/ljubljana.mp4").read_bytes()
    chunk = len(sample) // 2
    monkeypatch.setattr(uploads, "CHUNK", chunk)
    spec = {
        "name": "sample.mp4",
        "sha256": hashlib.sha256(sample).hexdigest(),
        "settings": {},
        "size": len(sample),
    }
    with TestClient(app, headers=headers("alice")) as client:
        first = client.post("/api/uploads", json=spec).json()
        key = first["id"]
        url = "/api/uploads/" + key

        def send(at):
            return client.post(
                url + "/parts?offset=" + str(at),
                headers={"content-type": "application/octet-stream"},
                content=sample[at : at + chunk],
            )

        assert send(0).json()["offset"] == chunk
        assert send(0).status_code == 409
        assert client.post(url + "/finish").status_code == 409
        assert client.post(url + "/finish", headers=headers("bob")).status_code == 404
        resume = client.post("/api/uploads", json=spec).json()
        assert resume["offset"] == chunk and resume["id"] == key
        for at in range(chunk, len(sample), chunk):
            assert send(at).status_code == 200
        assert client.post(url + "/finish").json()["status"] == "queued"
        assert client.post(url + "/finish").status_code == 409
        assert jobs.s3.get_object(Bucket=jobs.bucket, Key=key + "/source")["Body"].read() == sample
        assert not jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/parts/")["KeyCount"]
        jobs.cancel(key)
        jobs.remove(key)


def test_session_rotation_and_revocation(job):
    from visionflow.access import manage
    from visionflow.cluster import app

    jobs, key, _ = job
    with TestClient(app) as client:

        def login():
            response = client.post("/api/session", headers=headers("alice"))
            assert response.status_code == 200 and "HttpOnly" in response.headers["set-cookie"]
            return {"Authorization": "Bearer " + response.json()["token"]}

        session = login()
        assert client.get("/api/runs", headers=session).status_code == 200
        assert client.delete("/api/session", headers=session).status_code == 200
        assert client.get("/api/runs", headers=session).status_code == 401
        session = login()
        try:
            with client.websocket_connect(f"/api/runs/{key}/progress", headers=session) as socket:
                assert socket.receive_json()["id"] == key
                token = manage(jobs.db, "issue", "alice")
                jobs.db.publish("vf:job:" + key, "changed")
                with pytest.raises(WebSocketDisconnect):
                    while True:
                        socket.receive_json()
            assert client.get("/api/runs", headers=session).status_code == 401
            assert client.get("/api/runs", headers=headers("alice")).status_code == 401
            new = {
                "Authorization": "Basic " + base64.b64encode(("alice:" + token).encode()).decode()
            }
            assert client.get("/api/runs", headers=new).status_code == 200
            manage(jobs.db, "revoke", "alice")
            assert client.get("/api/runs", headers=new).status_code == 401
        finally:
            jobs.db.hdel("vf:accounts", "alice")


def test_completion_ack_lost_preserves_committed_delivery(job, monkeypatch):
    from visionflow import maintenance, queue

    jobs, key, generation = job

    def process(path, folder, *args):
        for name in ("events.json", "metrics.json", "annotated.mp4"):
            (folder / name).write_bytes(b"ok")
        return {"frames_processed": 150, "output": "annotated.mp4"}

    change = jobs.change

    def disconnect(*args, **kwargs):
        row = change(*args, **kwargs)
        if row["status"] == "complete":
            raise ConnectionError("commit response lost")
        return row

    monkeypatch.setattr(queue, "process", process)
    monkeypatch.setattr(queue, "detector", object)
    monkeypatch.setattr(jobs, "change", disconnect)
    with pytest.raises(ConnectionError):
        queue.execute(jobs, key, generation)
    monkeypatch.setattr(maintenance, "GRACE", 0)
    maintenance.sweep(jobs)
    assert jobs.read(key, "annotated.mp4")["Body"].read() == b"ok"
    assert jobs.s3.list_objects_v2(Bucket=jobs.bucket, Prefix=key + "/")["KeyCount"] == 3


def test_admission_race_and_http_backpressure(job, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    from visionflow.api import create_app
    from visionflow.queue import Capacity

    jobs, _, _ = job
    jobs.quota = 2

    def reserve(_):
        try:
            key = uuid4().hex
            jobs.change(key, {None}, id=key, status="uploading", owner="alice")
            return key
        except Capacity:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        admitted = list(filter(None, pool.map(reserve, range(12))))
    assert len(admitted) == 1
    monkeypatch.setattr(jobs, "ready", lambda: True)
    with TestClient(create_app(ROOT, queue=jobs), headers=headers("alice")) as client:
        response = client.post(
            "/api/runs",
            files={"file": ("sample.mp4", (ROOT / "samples/ljubljana.mp4").read_bytes())},
        )
        assert response.status_code == 429 and int(response.headers["Retry-After"]) > 0
    jobs.cancel(admitted[0])
    jobs.remove(admitted[0])


def test_interrupted_submission_before_and_after_put(job, monkeypatch):
    from visionflow import maintenance as m

    jobs, _, _ = job
    monkeypatch.setattr(m, "GRACE", 0)
    sample = ROOT / "samples/ljubljana.mp4"
    for stored in (True, False):
        key = uuid4().hex
        put = jobs.put

        def interrupt(name, path, stored=stored, put=put):
            if stored:
                put(name, path)
            raise OSError("interrupted upload")

        with monkeypatch.context() as patch, pytest.raises(OSError):
            patch.setattr(jobs, "put", interrupt)
            jobs.submit(key, "test", sample, 150, Config(), user="alice")
        row = jobs.get(key)
        assert row["status"] == "pending"
        if stored:
            m.reconcile(jobs, row)
            assert jobs.get(key)["status"] == "queued"
            jobs.cancel(key)
            jobs.remove(key)
        else:
            monkeypatch.setattr(m, "ABANDONED", 0)
            m.reconcile(jobs, row)
            assert not jobs.get(key)
