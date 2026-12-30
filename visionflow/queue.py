"""Optional multi-user queue. Only opaque run and generation IDs enter Celery."""

import json
import logging
import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import boto3
from botocore.config import Config as S3Config
from botocore.exceptions import BotoCoreError, ClientError
from celery import Celery
from redis import Redis, WatchError

from .cpu import CpuDetector
from .detector import Config
from .pipeline import process
from .video import InvalidVideo

URL = os.environ["VISIONFLOW_REDIS_URL"]
ACTIVE = {"processing", "queued", "retrying"}
INDEX = "vf:runs"
celery = Celery("visionflow", broker=URL)
celery.conf.update(
    task_default_queue="visionflow",
    task_ignore_result=True,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    broker_transport_options={"visibility_timeout": 3600},
)


def now():
    return datetime.now(UTC).isoformat()


class Superseded(Exception):
    """Cancellation or another delivery has taken ownership."""


class Jobs:
    def __init__(self):
        self.db = Redis.from_url(URL, decode_responses=True, socket_timeout=5)
        self.bucket = os.environ["VISIONFLOW_BUCKET"]
        self.s3 = boto3.client(
            "s3",
            config=S3Config(
                connect_timeout=5,
                read_timeout=30,
                retries={"max_attempts": 2},
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
            ),
        )

    def ready(self):
        self.db.ping()
        self.s3.head_bucket(Bucket=self.bucket)
        return True

    def get(self, key):
        raw = self.db.get("vf:job:" + key)
        return json.loads(raw) if raw else None

    def all(self, user):
        keys = self.db.zrevrange(INDEX + ":" + user, 0, 99)
        if not keys:
            return []
        rows = [json.loads(v) for v in self.db.mget(["vf:job:" + k for k in keys]) if v]
        for row in rows:
            row.pop("metrics", None)
        return [row for row in rows if row.get("owner") == user]

    def change(self, key, allowed, expected=None, **updates):
        """Compare-and-set prevents late workers from publishing after cancel/retry."""
        job = "vf:job:" + key
        with self.db.pipeline() as pipe:
            while True:
                try:
                    pipe.watch(job)
                    raw = pipe.get(job)
                    row = json.loads(raw) if raw else {}
                    if row.get("status") not in allowed or any(
                        row.get(k) != v for k, v in (expected or {}).items()
                    ):
                        raise Superseded
                    row.update(updates)
                    pipe.multi()
                    if not raw:
                        pipe.zadd(INDEX + ":" + row["owner"], {key: datetime.now(UTC).timestamp()})
                    if row["status"] == "deleted":
                        pipe.delete(job)
                        pipe.zrem(INDEX + ":" + row["owner"], key)
                    else:
                        pipe.set(job, json.dumps(row))
                    pipe.publish(job, "changed")
                    pipe.execute()
                    return row
                except WatchError:
                    continue

    def put(self, name, path):
        with path.open("rb") as stream:
            self.s3.put_object(Bucket=self.bucket, Key=name, Body=stream)

    def drop(self, name):
        self.s3.delete_object(Bucket=self.bucket, Key=name)

    def cleanup(self, name):
        try:
            self.drop(name)
        except (BotoCoreError, ClientError):
            logging.exception("Object cleanup failed for %s", name)

    def submit(self, key, name, path, frames, config, *, user):
        self.put(key + "/source", path)
        self.change(
            key,
            {None},
            id=key,
            owner=user,
            name=name,
            created=now(),
            total=frames,
            settings=config.model_dump(),
            status="pending",
        )
        return self.dispatch(key, "pending")

    def dispatch(self, key, previous="failed"):
        generation = uuid4().hex
        row = self.change(
            key,
            {previous},
            status="queued",
            generation=generation,
            done=0,
            attempt=0,
            error=None,
            started=None,
            finished=None,
        )
        try:
            analyze.apply_async(args=(key, generation), task_id=generation, retry=False)
        except Exception:
            logging.exception("Queue publish failed")
            return self.change(
                key,
                {"queued"},
                {"generation": generation},
                status="failed",
                error="Queue unavailable. Retry this run.",
                finished=now(),
            )
        return row

    def cancel(self, key):
        row = self.change(key, ACTIVE, status="cancelled", finished=now())
        self.cleanup(key + "/source")
        return row

    def remove(self, key):
        self.change(key, {"complete", "cancelled", "failed", "deleting"}, status="deleting")
        for page in self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=key + "/"
        ):
            for obj in page.get("Contents", []):
                self.drop(obj["Key"])
        self.change(key, {"deleting"}, status="deleted")

    def read(self, key, name, **options):
        row = self.get(key)
        if not row or row["status"] != "complete":
            raise Superseded
        return self.s3.get_object(
            Bucket=self.bucket, Key=f"{key}/{row['delivery']}/{name}", **options
        )


@lru_cache(maxsize=1)
def detector():
    return CpuDetector()


def execute(jobs, key, generation, redelivered=False):
    delivery = uuid4().hex
    owner = {"generation": generation, "delivery": delivery}
    allowed = {"queued", "retrying"}
    if redelivered:
        allowed.add("processing")
    row = jobs.change(
        key,
        allowed,
        {"generation": generation},
        status="processing",
        started=now(),
        delivery=delivery,
        done=0,
    )

    def progress(done, total):
        jobs.change(key, {"processing"}, owner, done=done)

    uploaded = []
    try:
        with TemporaryDirectory(prefix="visionflow-") as tmp:
            folder = Path(tmp)
            path = folder / "source"
            jobs.s3.download_file(jobs.bucket, key + "/source", str(path))
            metrics = process(
                path, folder, Config.model_validate(row["settings"]), detector(), progress
            )
            progress(metrics["frames_processed"], row["total"])
            for name in ("events.json", "metrics.json", metrics["output"]):
                obj = f"{key}/{delivery}/{name}"
                uploaded.append(obj)
                jobs.put(obj, folder / name)
            jobs.change(
                key,
                {"processing"},
                owner,
                status="complete",
                metrics=metrics,
                done=row["total"],
                finished=now(),
            )
            uploaded.clear()
            jobs.cleanup(key + "/source")
    except Superseded:
        raise
    except Exception as exc:
        logging.exception("Video job %s failed", key)
        if isinstance(exc, (BotoCoreError, ClientError, OSError)) and row["attempt"] < 2:
            jobs.change(
                key, {"processing"}, owner, status="retrying", attempt=row["attempt"] + 1, done=0
            )
            return 2 ** (row["attempt"] + 1)
        error = (
            str(exc)
            if isinstance(exc, InvalidVideo)
            else "Analysis failed. Check worker logs or retry."
        )
        jobs.change(key, {"processing"}, owner, status="failed", error=error, finished=now())
    finally:
        for obj in uploaded:
            jobs.cleanup(obj)
    return None


@celery.task(bind=True, max_retries=2)
def analyze(self, key, generation):
    try:
        delay = execute(Jobs(), key, generation, self.request.delivery_info.get("redelivered"))
    except Superseded:
        return
    if delay:
        raise self.retry(countdown=delay)
