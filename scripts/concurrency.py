"""Load test a private queue instance with batches of the bundled sample."""

import argparse
import base64
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from time import perf_counter

import httpx2 as httpx
import imageio_ffmpeg
import numpy as np
from websockets.sync.client import connect

from visionflow import ROOT
from visionflow.video import probe

SAMPLE = ROOT / "samples/ljubljana.mp4"


def job(base, sample, account, trace):
    started = perf_counter()
    credentials = ":".join(account)
    headers = {"Authorization": "Basic " + base64.b64encode(credentials.encode()).decode()}
    with httpx.Client(timeout=60, headers=headers) as client, sample.open("rb") as clip:
        response = client.post(base + "/api/runs", files={"file": (sample.name, clip, "video/mp4")})
        response.raise_for_status()
        path = base + "/api/runs/" + response.json()["id"]
        updates = 0
        with connect(
            path.replace("http", "ws", 1) + "/progress", proxy=None, additional_headers=headers
        ) as socket:
            while True:
                row = json.loads(socket.recv(timeout=60))
                updates += 1
                trace.append([row["updated"], row["status"], row["done"]])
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
            row["metrics"]["frames_processed"] != probe(sample).frames
            or row["metrics"]["input_sha256"] != hashlib.sha256(sample.read_bytes()).hexdigest()
        ):
            raise ValueError("Incomplete or unexpected input")
        expected = json.loads((ROOT / "ui/src/sample/events.json").read_text())
        if sample == SAMPLE and [(e["frame"], e["direction"], e["class"]) for e in events] != [
            (e["frame"], e["direction"], e["class"]) for e in expected
        ]:
            raise ValueError("Unexpected crossing results")
        if any(not 0 <= e["frame"] < row["done"] for e in events):
            raise ValueError("Crossing outside clip")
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


def batch(base, count, sample, accounts, trace_path=None):
    traces = [[] for _ in range(count)]
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=count) as pool:
        jobs = list(
            pool.map(
                job,
                [base] * count,
                [sample] * count,
                [accounts[i % len(accounts)] for i in range(count)],
                traces,
            )
        )
    wall = perf_counter() - start
    if trace_path:
        origin = min(datetime.fromisoformat(job["created"]) for job in jobs)
        for trace in traces:
            for event in trace:
                event[0] = round((datetime.fromisoformat(event[0]) - origin).total_seconds(), 3)
        trace_path.write_text(json.dumps(traces, indent=2) + "\n")
    active = peak = 0
    for _, delta in sorted((j[k], d) for j in jobs for k, d in (("started", 1), ("finished", -1))):
        active += delta
        peak = max(peak, active)
    latency = [j["latency_s"] for j in jobs]
    source = probe(sample)
    return {
        "clients": count,
        "accounts": min(len(accounts), count),
        "clip": sample.name,
        "bytes": sample.stat().st_size,
        "width": source.width,
        "height": source.height,
        "seconds": source.frames / source.fps,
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
    parser.add_argument("--short", action="store_true", help="Generate a 4 s, 480 × 270 variant")
    parser.add_argument("--trace", type=Path, help="Record the first four-client WebSocket replay")
    args = parser.parse_args()
    accounts = list(json.loads(os.getenv("VISIONFLOW_BENCH_USERS", "{}")).items())
    if not accounts:
        if not os.getenv("VISIONFLOW_QUEUE_USER") or not os.getenv("VISIONFLOW_QUEUE_TOKEN"):
            parser.error("Provide VISIONFLOW_BENCH_USERS or a queue username and token")
        accounts = [(os.environ["VISIONFLOW_QUEUE_USER"], os.environ["VISIONFLOW_QUEUE_TOKEN"])]
    if args.trace:
        if 4 not in args.clients:
            parser.error("Include a four-client batch to record a trace")
        args.trace.parent.mkdir(parents=True, exist_ok=True)
    sample = SAMPLE
    if args.short:
        sample = ROOT / ".cache/short.mp4"
        sample.parent.mkdir(exist_ok=True)
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(SAMPLE),
                "-t",
                "4",
                "-vf",
                "scale=480:270",
                "-c:v",
                "libx264",
                str(sample),
            ],
            check=True,
        )
    base = args.url.rstrip("/")
    health = httpx.get(base + "/health", timeout=15).json()
    if not health.get("queue") or not health.get("ready"):
        parser.error("Expected a ready private queue API")
    if not all(1 <= n <= 32 for n in args.clients):
        parser.error("Use between 1 and 32 clients")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    runs = []
    for count in args.clients:
        result = batch(base, count, sample, accounts, args.trace if count == 4 else None)
        if count == 4:
            args.trace = None
        runs.append(result)
        print({k: v for k, v in result.items() if k != "jobs"}, flush=True)
        args.output.write_text(json.dumps(runs, indent=2) + "\n")


if __name__ == "__main__":
    main()
