"""Exercise a disposable public image, including replacement on the original volume."""

import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from uuid import uuid4


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def check(image):
    name = "vf-test-" + uuid4().hex[:12]
    volume = name + "-runs"
    base = ""

    def http(path, cookie="", body=None, status=200, method=None, **extra):
        headers = {"Content-Type": "application/json", "X-VisionFlow": "sample", **extra}
        if cookie:
            headers["Cookie"] = cookie
        req = urllib.request.Request(base + path, data=body, headers=headers, method=method)
        try:
            result = urllib.request.urlopen(req, timeout=6)
        except urllib.error.HTTPError as exc:
            result = exc
        with result as response:
            assert response.status == status, (path, response.status, status)
            assert response.headers["X-Request-ID"]
            return response.read(), response.headers

    def fetch(path, cookie=""):
        return json.loads(http(path, cookie)[0])

    def start():
        nonlocal base
        t = time.monotonic()
        docker(
            "run",
            "-d",
            "--name",
            name,
            "--read-only",
            "--tmpfs",
            "/tmp:size=32m,noexec,nosuid,nodev",
            "--cap-drop=ALL",
            "--security-opt",
            "no-new-privileges",
            "--cpus=1",
            "--memory=512m",
            "--memory-swap=512m",
            "--pids-limit=128",
            "-v",
            volume + ":/app/data",
            "-e",
            "PORT=18018",
            "-p",
            "127.0.0.1::18018",
            image,
        )
        base = "http://" + docker("port", name, "18018/tcp")
        while True:
            try:
                assert fetch("/health") == {"service": "visionflow", "status": "ok"}
                break
            except (OSError, AssertionError):
                if time.monotonic() - t > 90:
                    raise
                time.sleep(0.10)
        print("Container start to health (s)", round(time.monotonic() - t, 3), flush=True)
        assert docker("exec", name, "id", "-u") == "10001"
        return t

    def session():
        html, headers = http("/")
        assert b"/assets/" in html
        cookie = headers["Set-Cookie"]
        assert "Secure" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie
        return cookie.split(";")[0]

    def stop():
        docker("rm", "-f", name)

    docker("volume", "create", volume)
    try:
        began = start()
        owner, other = session(), session()
        assert owner != other
        path = "/api/runs"
        for url in (
            "/docs",
            "/openapi.json",
            "/redoc",
            "/models/yolov8n.onnx",
            "/data/visionflow.sqlite3",
        ):
            http(url, status=404)
        http(path, body=b"{}", status=403)
        http(path, owner, b"{}", 403, **{"Sec-Fetch-Site": "cross-site"})
        http(path, owner, b"x" * 1025, 413)
        http(path, owner, b"corrupt", 415, **{"Content-Type": "multipart/form-data"})
        http(path, owner, b'{"url":"invalid"}', 422)
        http(path, owner, b'{"line":-1}', 422)
        rows = []
        for line in (0.5, 0.35):
            response, headers = http(path, owner, json.dumps({"line": line}).encode(), 202)
            key = json.loads(response)["id"]
            run = path + "/" + key
            rid = headers["X-Request-ID"]
            http(path, other, b"{}", 409)
            assert fetch(path, other) == []
            for suffix in ("", "/events", "/metrics", "/frames/22", "/video"):
                http(run + suffix, other, status=404)
            http(run, other, status=405, method="DELETE")
            http(run, owner, status=405, method="DELETE")
            deadline = time.monotonic() + 440
            while True:
                row = fetch(run, owner)
                assert "guest" not in row
                if row["status"] != "processing":
                    break
                assert time.monotonic() < deadline
                time.sleep(0.4)
            elapsed = round(time.monotonic() - began, 3)
            assert row["status"] == "complete" and row["done"] == 150
            events = fetch(run + "/events", owner)
            metrics = fetch(run + "/metrics", owner)
            assert metrics["config"]["line"] == line and metrics["frames_processed"] == 150
            assert events and metrics["crossings"] == len(events)
            assert metrics["backend"].endswith("ONNX Runtime CPU")
            assert metrics["output"] == "annotated.mp4"
            clip = http(run + "/video", owner)[0]
            assert b"avc1" in clip and b"ftyp" in clip[:16]
            assert http(run + "/video", owner, status=206, Range="bytes=0-15")[0] == clip[:16]
            assert http(run + "/frames/22", owner)[0].startswith(b"\xff\xd8")
            assert f"request={rid} run={key} complete frames=150" in subprocess.check_output(
                ["docker", "logs", name], stderr=subprocess.STDOUT, text=True
            )
            times = [e["time_s"] for e in events]
            peak = int(docker("exec", name, "cat", "/sys/fs/cgroup/memory.peak"))
            print(
                json.dumps(
                    dict(
                        id=key,
                        request=rid,
                        line=line,
                        times=times,
                        since_start_s=elapsed,
                        processing_s=metrics["processing_s"],
                        fps=metrics["processing_fps"],
                        peak_bytes=peak,
                        peak_mib=round(peak / 1048576, 2),
                    )
                ),
                flush=True,
            )
            rows.append((key, times, hashlib.sha256(clip).digest()))
        assert rows[0][1] != rows[1][1] and rows[0][0] != rows[1][0]
        db = docker(
            "exec",
            name,
            "python",
            "-c",
            """import sqlite3
db=sqlite3.connect('file:/app/data/visionflow.sqlite3?mode=ro',uri=True)
for row in db.execute('SELECT id,status,done FROM runs ORDER BY created'):
 print(*row)""",
        )
        assert db.splitlines() == [f"{r[0]} complete 150" for r in rows]
        print("SQLite", db)
        before = docker("inspect", "--format", "{{.Id}}", name)
        stop()
        start()
        assert docker("inspect", "--format", "{{.Id}}", name) != before
        assert len(fetch(path, owner)) == 2 and fetch(path, other) == []
        for key, times, digest in rows:
            run = path + "/" + key
            assert [e["time_s"] for e in fetch(run + "/events", owner)] == times
            assert hashlib.sha256(http(run + "/video", owner)[0]).digest() == digest
        print("Two runs restored after replacement with identical video and events.")
        docker(
            "exec",
            name,
            "python",
            "-c",
            """import sqlite3
with sqlite3.connect('/app/data/visionflow.sqlite3') as db:
 db.execute("UPDATE runs SET created='2001-01-01'")""",
        )
        assert fetch(path, owner) == []
        http(run + "/video", owner, status=404)
        stop()
        start()
        assert docker("exec", name, "ls", "/app/data") == "visionflow.sqlite3"
        print("Expiry, artifact removal, limits and guest isolation passed.")
    finally:
        if docker("ps", "-aq", "--filter", "name=^/" + name + "$"):
            stop()
        docker("volume", "rm", volume)


if __name__ == "__main__":
    check(sys.argv[1])
