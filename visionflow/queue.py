"""Optional multi-user queue. Only opaque run and generation IDs enter Celery."""

import json
import logging
import os
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import time
from uuid import uuid4

import boto3
from botocore.config import Config as S3Config
from botocore.exceptions import BotoCoreError, ClientError
from celery import Celery, signals
from redis import Redis, WatchError

from .cpu import CpuDetector
from .detector import Config
from .pipeline import process
from .video import InvalidVideo

URL = os.environ["VISIONFLOW_REDIS_URL"]
ACTIVE = {"uploading", "pending", "processing", "queued", "retrying"}
INFLIGHT = "vf:active"
WORKERS = "vf:workers"


def setting(name, default):
    value = int(os.getenv("VISIONFLOW_" + name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive")
    return value


class Capacity(Exception):
    """Admission failed before any source was stored."""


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
        self.capacity = setting("CAPACITY", 64)
        self.quota = setting("USER_LIMIT", 8)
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

    def worker_count(self):
        return self.db.zcount(WORKERS, time() - 15, "+inf")

    def health(self):
        self.s3.head_bucket(Bucket=self.bucket)
        self.db.zremrangebyscore(WORKERS, "-inf", time() - 300)
        beats = self.db.zrevrange(WORKERS, 0, -1, withscores=True)
        ages = [max(0, round(time() - stamp, 2)) for _, stamp in beats]
        count = self.worker_count()
        dispatcher = bool(self.db.exists("vf:dispatcher"))
        return dict(
            workers=count,
            heartbeat_s=ages,
            dispatcher=dispatcher,
            ready=bool(count and dispatcher),
            active=self.db.scard(INFLIGHT),
            capacity=self.capacity,
            broker_depth=self.db.llen("visionflow"),
        )

    def ready(self):
        return self.health()["ready"]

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
                    was_active = row.get("status") in ACTIVE
                    row.update(updates)
                    row.update(updated=now(), revision=uuid4().hex)
                    user_set = INFLIGHT + ":" + row["owner"]
                    if row["status"] in ACTIVE and not was_active:
                        pipe.watch(INFLIGHT, user_set)
                        if pipe.scard(user_set) >= self.quota:
                            raise Capacity("User job limit reached.")
                        if pipe.scard(INFLIGHT) >= self.capacity:
                            raise Capacity("Queue at capacity.")
                    pipe.multi()
                    if row["status"] in ACTIVE:
                        pipe.sadd(INFLIGHT, key)
                        pipe.sadd(user_set, key)
                    else:
                        pipe.srem(INFLIGHT, key)
                        pipe.srem(user_set, key)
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
            done=0,
        )
        self.put(key + "/source", path)
        return self.dispatch(key, "pending")

    def dispatch(self, key, previous="failed", expected=None):
        return self.change(
            key,
            {previous},
            expected,
            status="queued",
            generation=uuid4().hex,
            done=0,
            attempt=0,
            error=None,
            started=None,
            finished=None,
            delivery=None,
            reserved=0,
            due=0,
            waiting_since=now(),
            parts=[],
        )

    def recover(self, row):
        expected = {"revision": row["revision"]}
        if row["attempt"] >= 2:
            return self.change(
                row["id"],
                {"processing"},
                expected,
                status="failed",
                finished=now(),
                error="Worker stopped reporting progress.",
            )
        return self.change(
            row["id"],
            {"processing"},
            expected,
            status="retrying",
            attempt=row["attempt"] + 1,
            done=0,
            reserved=0,
            due=0,
            generation=uuid4().hex,
            delivery=None,
            waiting_since=now(),
        )

    def cancel(self, key):
        row = self.change(key, ACTIVE, status="cancelled", finished=now())
        self.cleanup(key + "/source")
        return row

    def abandon(self, key, status, expected):
        self.change(key, {status}, expected, status="deleting")
        self.remove(key)

    def remove(self, key, expected=None):
        self.change(
            key, {"complete", "cancelled", "failed", "deleting"}, expected, status="deleting"
        )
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
    # Broker redelivery never steals a live lease. Only the dispatcher recovers stalled jobs.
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
    committing = False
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
            committing = True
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
    except Exception as exc:
        if committing:
            # Redis may have committed completion before losing the response.
            # Only the sweeper can safely clean this delivery now.
            uploaded.clear()
            raise
        if isinstance(exc, Superseded):
            raise
        logging.exception("Video job %s failed", key)
        if isinstance(exc, (BotoCoreError, ClientError, OSError)) and row["attempt"] < 2:
            jobs.change(
                key,
                {"processing"},
                owner,
                status="retrying",
                attempt=row["attempt"] + 1,
                done=0,
                reserved=0,
                due=time() + 2 ** (row["attempt"] + 1),
                waiting_since=now(),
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


@celery.task
def analyze(key, generation):
    try:
        jobs = Jobs()
        row = jobs.get(key)
        if not row or row.get("due", 0) > time():
            # A duplicate from the prior attempt arrived during backoff.
            return
        execute(jobs, key, generation)
    except Superseded:
        return


_shutdown = Event()
_identity = uuid4().hex


@signals.worker_ready.connect
def worker_ready(sender, **kwargs):
    # The supported solo pool is busy during inference, including long encodes.
    def beat():
        jobs = Jobs()
        while not _shutdown.is_set():
            try:
                detector()
                jobs.db.zadd(WORKERS, {_identity: time()})
            except Exception:
                logging.exception("Worker not ready")
            _shutdown.wait(5)

    Thread(target=beat, daemon=True).start()


@signals.worker_shutdown.connect
def worker_stopped(**kwargs):
    _shutdown.set()
    Redis.from_url(URL, socket_timeout=2).zrem(WORKERS, _identity)
