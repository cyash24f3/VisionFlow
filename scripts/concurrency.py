"""Load test a private queue instance with batches of the bundled sample."""

import argparse
import base64
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import httpx2 as httpx
import numpy as np
from websockets.sync.client import connect

from visionflow import ROOT

SAMPLE = ROOT / "samples/ljubljana.mp4"


def job(base):
    started = perf_counter()
    credentials = os.environ["VISIONFLOW_QUEUE_USER"] + ":" + os.environ["VISIONFLOW_QUEUE_TOKEN"]
    headers = {"Authorization": "Basic " + base64.b64encode(credentials.encode()).decode()}
    with httpx.Client(timeout=60, headers=headers) as client, SAMPLE.open("rb") as clip:
        response = client.post(base + "/api/runs", files={"file": (SAMPLE.name, clip, "video/mp4")})
        response.raise_for_status()
        path = base + "/api/runs/" + response.json()["id"]
        updates = 0
        with connect(
            path.replace("http", "ws", 1) + "/progress", proxy=None, additional_headers=headers
        ) as socket:
            while True:
                row = json.loads(socket.recv(timeout=60))
                updates += 1
                if row["status"] in ("failed", "cancelled"):
                    raise RuntimeError(row.get("error") or row["status"])
                if row["status"] == "complete":
                    break
        elapsed = perf_counter() - started
        events = client.get(path + "/events").raise_for_status().json()
        video = client.get(path + "/video", headers={"Range": "bytes=0-19"})
        if video.status_code != 206 or len(video.content) != 20:
            raise ValueError("Video byte-range check failed")
        if (
            row["metrics"]["frames_processed"] != 150
            or row["metrics"]["input_sha256"] != hashlib.sha256(SAMPLE.read_bytes()).hexdigest()
        ):
            raise ValueError("Incomplete or unexpected input")
        expected = json.loads((ROOT / "ui/src/sample/events.json").read_text())
        if [(e["frame"], e["direction"], e["class"]) for e in events] != [
            (e["frame"], e["direction"], e["class"]) for e in expected
        ]:
            raise ValueError("Unexpected crossing results")
        client.delete(path).raise_for_status()
    return {
        "created": row["created"],
        "started": row["started"],
        "finished": row["finished"],
        "latency_s": round(elapsed, 3),
        "frames": row["done"],
        "events": len(events),
        "messages": updates,
        "queue_s": round(
            (
                datetime.fromisoformat(row["started"]) - datetime.fromisoformat(row["created"])
            ).total_seconds(),
            3,
        ),
        "processing_s": row["metrics"]["processing_s"],
    }


def batch(base, count):
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = list(pool.map(job, [base] * count))
    wall = perf_counter() - start
    active = peak = 0
    for _, delta in sorted((j[k], d) for j in jobs for k, d in (("started", 1), ("finished", -1))):
        active += delta
        peak = max(peak, active)
    latency = [j["latency_s"] for j in jobs]
    return {
        "clients": count,
        "max_active": peak,
        "wall_s": round(wall, 3),
        "frames_per_s": round(sum(j["frames"] for j in jobs) / wall, 3),
        "p50_s": round(float(np.percentile(latency, 50)), 3),
        "p95_s": round(float(np.percentile(latency, 95)), 3),
        "jobs": jobs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--clients", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--output", type=Path, default=Path(".cache/concurrency.json"))
    args = parser.parse_args()
    base = args.url.rstrip("/")
    if not httpx.get(base + "/health", timeout=15).json().get("queue"):
        parser.error("Expected the private queue API")
    if not all(1 <= n <= 32 for n in args.clients):
        parser.error("Use between 1 and 32 clients")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for count in args.clients:
        result = batch(base, count)
        runs.append(result)
        print({k: v for k, v in result.items() if k != "jobs"}, flush=True)
        args.output.write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
