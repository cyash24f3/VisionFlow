"""Run an isolated PostgreSQL integration check on a disposable Docker network."""

import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4

PG = "postgres:17-alpine@sha256:b0f9560a2de083e2cc7382e75f808c7381a32852a7ec49117deedb300e552b24"


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def check(image):
    name = "vf-persist-" + uuid4().hex[:12]
    socket = name + "-socket"
    pg = name + "-db"
    origin = ""
    cookie = ""
    key = ""

    def request(path, body=None, status=200, guest=True):
        headers = {"Content-Type": "application/json", "X-VisionFlow": "sample"}
        if guest and cookie:
            headers["Cookie"] = cookie
        req = urllib.request.Request(origin + path, body, headers)
        try:
            res = urllib.request.urlopen(req, timeout=15)
        except urllib.error.HTTPError as e:
            res = e
        with res:
            assert res.status == status, (path, res.status)
            return res.read(), res.headers

    def fetch(path):
        return json.loads(request(path)[0])

    def sql(query):
        return docker("exec", pg, "psql", "-U", "postgres", "-At", "-c", query)

    def ready():
        nonlocal origin
        origin = "http://" + docker("port", name, "8011/tcp")
        for _ in range(120):
            try:
                if fetch("/health")["status"] == "ok":
                    info = fetch("/api/storage")
                    assert info["storage"] == "postgres" and info["retention_minutes"] == 1440
                    return info["instance"]
            except OSError:
                pass
            time.sleep(0.25)
        raise RuntimeError("API startup failed")

    def launch():
        docker(
            "run",
            "-d",
            "--name",
            name,
            "--memory=512m",
            "--memory-swap=512m",
            "--cpus=1",
            "--cap-drop=ALL",
            "--read-only",
            "--tmpfs",
            "/app/data:uid=10001,gid=10001,size=128m",
            "--tmpfs",
            "/tmp:size=32m",
            "-v",
            socket + ":/db:ro",
            "-e",
            "VISIONFLOW_STORAGE=postgres",
            "-e",
            "VISIONFLOW_DATABASE_URL=postgresql://postgres@/postgres?host=/db",
            "-p",
            "127.0.0.1::8011",
            image,
        )
        return ready()

    def snapshot():
        path = "/api/runs/" + key
        assert fetch(path)["status"] == "complete"
        assert [r["id"] for r in fetch("/api/runs")] == [key]
        assert json.loads(request("/api/runs", guest=False)[0]) == []
        hashes = []
        for suffix in ("", "/events", "/metrics", "/video", "/frames/22"):
            request(path + suffix, status=404, guest=False)
            content = request(path + suffix)[0]
            if suffix == "/video":
                assert b"avc1" in content
            if suffix == "/events":
                assert len(json.loads(content)) == 2
            hashes.append(hashlib.sha256(content).hexdigest())
        return hashes

    def restored(label, old, new, expected):
        assert old != new
        assert docker("exec", name, "ls", "-A", "/app/data") == ""
        assert snapshot() == expected
        print(label, "boot", new, "restored exact record and files from Postgres", flush=True)

    docker("volume", "create", socket)
    try:
        # An unexposed local socket only. The service has no routable TCP listener.
        docker(
            "run",
            "-d",
            "--name",
            pg,
            "--network",
            "none",
            "-v",
            socket + ":/var/run/postgresql",
            "-e",
            "POSTGRES_HOST_AUTH_METHOD=trust",
            PG,
            "-c",
            "listen_addresses=",
        )
        for _ in range(100):
            if docker("exec", pg, "sh", "-c", "cat /proc/1/comm") == "postgres":
                try:
                    if sql("SELECT 1") == "1":
                        break
                except subprocess.CalledProcessError:
                    pass
            time.sleep(0.3)
        first = launch()
        hdr = request("/")[1]["Set-Cookie"]
        assert "Max-Age=86400" in hdr and "HttpOnly" in hdr
        cookie = hdr.split(";")[0]
        key = json.loads(request("/api/runs", b'{"line":0.5}', 202)[0])["id"]
        print("run", key, "boot", first, flush=True)
        deadline = time.monotonic() + 440
        while True:
            row = fetch("/api/runs/" + key)
            if row["status"] != "processing":
                break
            assert time.monotonic() < deadline
            time.sleep(0.6)
        assert row["status"] == "complete" and row["done"] == 150, row.get("error")
        assert sql("SELECT id || ':' || done FROM visionflow_runs") == key + ":150"
        before = snapshot()
        print("artifact hashes", before, flush=True)
        docker("stop", name)
        docker("start", name)
        second = ready()
        restored("stop/start", first, second, before)
        docker("restart", name)
        third = ready()
        restored("restart", second, third, before)
        docker("rm", "-f", name)
        fourth = launch()
        restored("fresh container", third, fourth, before)
        docker("stop", pg)
        raw = request("/api/runs", status=503)[0]
        assert b"postgres" not in raw and b"password" not in raw
        assert docker("exec", name, "ls", "-A", "/app/data") == key
        docker("start", pg)
        for _ in range(60):
            try:
                if sql("SELECT 1") == "1":
                    break
            except subprocess.CalledProcessError:
                pass
            time.sleep(0.25)
        assert snapshot() == before
        sql("UPDATE visionflow_runs SET created=now()-interval '25 hours'")
        assert fetch("/api/runs") == []
        request("/api/runs/" + key + "/video", status=404)
        docker("restart", name)
        ready()
        assert sql("SELECT count(*) FROM visionflow_runs") == "0"
        print("Database restart, failure isolation, retention and cleanup passed.")
    finally:
        for container in [name, pg]:
            if docker("ps", "-aq", "--filter", "name=^/" + container + "$"):
                docker("rm", "-fv", container)
        docker("volume", "rm", socket)


if __name__ == "__main__":
    check(sys.argv[1])
