"""Run one queue dispatcher and an independent, periodic storage sweep."""

import json
import logging
import re
from datetime import UTC, datetime
from threading import Thread
from time import sleep, time

from botocore.exceptions import ClientError

from .queue import ACTIVE, INFLIGHT, Jobs, Superseded, analyze, setting

LEASE = setting("LEASE_SECONDS", 300)
GRACE = setting("GRACE_SECONDS", 600)
ABANDONED = setting("ABANDONED_SECONDS", 86400)
RETENTION = {
    "complete": setting("COMPLETE_SECONDS", 604800),
    "failed": setting("FAILED_SECONDS", 86400),
    "cancelled": ABANDONED,
}
OBJECT = re.compile(
    r"([a-f0-9]{32})/(source|parts/[a-f0-9]{32}|[a-f0-9]{32}/(?:events.json|metrics.json|annotated.mp4|frames.avi))"
)


def age(row, field):
    return time() - datetime.fromisoformat(row.get(field) or row["created"]).timestamp()


def schedule(jobs):
    """Limit reservations to live solo workers. Give the least recently served owner a turn."""
    db = jobs.db
    db.set("vf:dispatcher", "1", ex=15)
    keys = db.smembers(INFLIGHT)
    if not keys:
        return
    slots = jobs.worker_count()
    waiting = []
    for raw in db.mget(["vf:job:" + key for key in keys]):
        if not raw:
            continue
        row = json.loads(raw)
        status = row["status"]
        if status == "processing":
            if age(row, "updated") < LEASE:
                slots -= 1
                continue
            try:
                row = jobs.recover(row)
            except Superseded:
                continue
        if row["status"] not in {"queued", "retrying"}:
            continue
        if row.get("reserved", 0) > time():
            slots -= 1
        elif row.get("due", 0) <= time():
            waiting.append(row)
    if not waiting or slots <= 0:
        return
    turns = {u: float(db.hget("vf:turns", u) or 0) for u in {r["owner"] for r in waiting}}
    for _ in range(min(slots, len(waiting))):
        row = min(waiting, key=lambda r: (turns[r["owner"]], r["created"], r["id"]))
        waiting.remove(row)
        key, generation = row["id"], row["generation"]
        try:
            jobs.change(
                key, {row["status"]}, {"revision": row.get("revision")}, reserved=time() + 30
            )
            turns[row["owner"]] = time()
            db.hset("vf:turns", row["owner"], turns[row["owner"]])
            analyze.apply_async(args=(key, generation), task_id=generation, retry=False)
        except Superseded:
            continue
        except Exception:
            logging.exception("Dispatch uncertain for %s. Reservation will expire.", key)


def reconcile(jobs, row):
    key, status = row["id"], row["status"]
    expected = {"revision": row.get("revision")}
    if status == "deleting" or (status in RETENTION and age(row, "finished") >= RETENTION[status]):
        jobs.remove(key, expected)
    elif status == "pending" and age(row, "updated") >= GRACE:
        try:
            jobs.s3.head_object(Bucket=jobs.bucket, Key=key + "/source")
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            if row.get("parts"):
                jobs.change(key, {"pending"}, expected, status="uploading")
            elif age(row, "updated") >= ABANDONED:
                jobs.abandon(key, status, expected)
        else:
            jobs.dispatch(key, "pending", expected)
    elif (
        status in {"uploading", "queued", "retrying"}
        and age(row, "waiting_since" if status != "uploading" else "updated") >= ABANDONED
    ):
        jobs.abandon(key, status, expected)
    elif status in ACTIVE and not jobs.db.sismember(INFLIGHT, key):
        # Also enroll jobs from before the active index existed.
        jobs.change(key, {status}, expected, status=status)


def retained(row, suffix):
    if not row:
        return False
    status = row["status"]
    if suffix == "source":
        return status in ACTIVE or status == "failed"
    if suffix.startswith("parts/"):
        return status in {"uploading", "pending"}
    return status in {"complete", "processing"} and suffix.split("/")[0] == row.get("delivery")


def sweep(jobs):
    for name in jobs.db.scan_iter(match="vf:job:*"):
        try:
            row = jobs.get(name.removeprefix("vf:job:"))
            if (
                row
                and row.get("owner")
                and name == "vf:job:" + row["id"]
                and re.fullmatch("[a-f0-9]{32}", row["id"])
            ):
                reconcile(jobs, row)
        except Superseded:
            continue
        except Exception:
            logging.exception("Reconciliation failed for %s", name)
    cutoff = datetime.now(UTC).timestamp() - GRACE
    for page in jobs.s3.get_paginator("list_objects_v2").paginate(Bucket=jobs.bucket):
        for obj in page.get("Contents", []):
            match = OBJECT.fullmatch(obj["Key"])
            if match and obj["LastModified"].timestamp() <= cutoff:
                # Read after listing. Delivery and part IDs are never reused.
                row = jobs.get(match[1])
                if (not row or row.get("owner")) and not retained(row, match[2]):
                    jobs.cleanup(obj["Key"])


def repeat(action, interval):
    jobs = Jobs()
    while True:
        try:
            action(jobs)
        except Exception:
            logging.exception("Failed %s cycle", action.__name__)
        sleep(interval)


if __name__ == "__main__":
    Thread(target=repeat, args=(sweep, setting("SWEEP_SECONDS", 60)), daemon=True).start()
    repeat(schedule, 0.25)
