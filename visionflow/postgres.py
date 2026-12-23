"""Durable sample runs. Only the video cache and active encoder use the container disk."""

import json
import os
import shutil
import tempfile
from contextlib import contextmanager, suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import BoundedSemaphore, Lock
from urllib.parse import urlsplit

from fastapi import HTTPException

MAX_CLIP = 6 * 1024**2
RETENTION = timedelta(hours=24)


class StorageError(Exception):
    """The database is unavailable. Never return connection details."""


class PostgresHistory:
    durable = True

    def __init__(self, root: Path, url: str):
        import psycopg
        from psycopg.rows import dict_row

        self.pg = psycopg
        self.rows = dict_row
        self.root = root
        self.slots = BoundedSemaphore(4)
        self.restore = Lock()
        try:
            self.options = psycopg.conninfo.conninfo_to_dict(url)
            host = self.options["host"]
            # A shared Unix socket is supported for isolated Docker integration tests.
            if not host.startswith("/") or "," in host:
                if urlsplit(url).scheme not in {"postgresql", "postgres"}:
                    raise ValueError()
                self.options.update(sslmode="verify-full", sslrootcert="system")
            self.options.update(connect_timeout=8, prepare_threshold=None, tcp_user_timeout=15000)
        except Exception:
            raise StorageError("Invalid PostgreSQL configuration") from None

    @contextmanager
    def transaction(self):
        if not self.slots.acquire(timeout=5):
            raise StorageError()
        try:
            with self.pg.connect(**self.options, row_factory=self.rows) as conn:
                conn.execute("SET LOCAL statement_timeout = '12s'")
                yield conn
        except self.pg.Error:
            raise StorageError("PostgreSQL operation failed") from None
        finally:
            self.slots.release()

    def probe(self):
        with self.transaction() as db:
            db.execute("SELECT id FROM public.visionflow_runs LIMIT 1")

    def setup(self):
        self.root.mkdir(parents=True, exist_ok=True)
        with self.transaction() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS public.visionflow_runs (
                id text PRIMARY KEY, guest text NOT NULL, created timestamptz NOT NULL DEFAULT now(),
                settings jsonb NOT NULL, status text NOT NULL, done integer NOT NULL DEFAULT 0,
                total integer NOT NULL, error text, metrics jsonb, events bytea, report bytea,
                clip bytea CHECK(octet_length(clip) <= 6291456),
                CHECK (status IN ('processing','complete','failed')),
                CHECK (status <> 'complete' OR
                  (clip IS NOT NULL AND report IS NOT NULL AND events IS NOT NULL AND metrics IS NOT NULL))
            )""")
            self.prune(db)

    def prune(self, db):
        db.execute("DELETE FROM public.visionflow_runs WHERE created <= now() - %s", (RETENTION,))
        # Leave another container's in-flight analysis alone during a rolling deployment.
        db.execute("""UPDATE public.visionflow_runs SET status='failed',
            error='Processing interrupted. Please retry.'
            WHERE status='processing' AND created < now() - interval '10 minutes'""")

    def expire(self):
        # Never keep a suspended database awake with periodic queries.
        oldest = (datetime.now(UTC) - RETENTION).timestamp()
        for folder in self.root.iterdir():
            if len(folder.name) == 32 and folder.is_dir() and folder.stat().st_mtime < oldest:
                shutil.rmtree(folder)

    def start(self, key, guest, config, total):
        with self.transaction() as db:
            db.execute("LOCK TABLE public.visionflow_runs IN SHARE ROW EXCLUSIVE MODE")
            self.prune(db)
            counts = db.execute(
                """SELECT count(*) AS n, count(*) FILTER(WHERE guest=%s) AS mine,
                count(*) FILTER(WHERE status='processing') AS busy FROM public.visionflow_runs""",
                (guest,),
            ).fetchone()
            if counts["busy"]:
                raise HTTPException(409, "Another sample is processing. Retry shortly.")
            if counts["n"] >= 64 or counts["mine"] >= 8:
                raise HTTPException(429, "Run history is full. Try again after older runs expire.")
            db.execute(
                """INSERT INTO public.visionflow_runs(id,guest,settings,status,total)
                       VALUES (%s,%s,%s::jsonb,'processing',%s)""",
                (key, guest, config.model_dump_json(), total),
            )

    def progress(self, key, done):
        with self.transaction() as db:
            db.execute(
                "UPDATE public.visionflow_runs SET done=%s WHERE id=%s AND status='processing'",
                (done, key),
            )

    def finish(self, key, error=None):
        if error:
            with self.transaction() as db:
                db.execute(
                    """UPDATE public.visionflow_runs SET error=%s,status='failed'
                           WHERE id=%s AND status='processing'""",
                    (error, key),
                )
            return
        folder = self.root / key
        report = (folder / "metrics.json").read_bytes()
        events = (folder / "events.json").read_bytes()
        output = folder / json.loads(report)["output"]
        if not 0 < output.stat().st_size <= MAX_CLIP:
            raise StorageError("Encoded clip out of bounds")
        # Store the exact downloadable bytes and the record atomically.
        with self.transaction() as db:
            updated = db.execute(
                """UPDATE public.visionflow_runs SET status='complete',done=total,
                metrics=%s::jsonb,events=%s,report=%s,clip=%s WHERE id=%s AND status='processing'""",
                (report.decode(), events, report, output.read_bytes(), key),
            )
            if updated.rowcount != 1:
                raise StorageError()

    def records(self, guest, key=None):
        if not guest:
            return []
        query = """SELECT id,'ljubljana.mp4' AS name,created,status,done,total,error,settings,metrics
                FROM public.visionflow_runs WHERE guest=%s AND created > now() - %s"""
        args = (guest, RETENTION)
        if key is not None:
            query += " AND id=%s"
            args += (key,)
        with self.transaction() as db:
            rows = db.execute(query + " ORDER BY created DESC", args).fetchall()
        for row in rows:
            if row["status"] == "processing" and datetime.now(UTC) - row["created"] > timedelta(
                minutes=10
            ):
                row.update(status="failed", error="Processing interrupted. Please retry.")
        return rows

    def owned(self, guest, key):
        rows = self.records(guest, key)
        if not rows:
            raise HTTPException(404, "Run not found or expired.")
        return rows[0]

    def artifact(self, guest, key, filename):
        # Authorization and expiry are checked before every cache hit.
        row = self.owned(guest, key)
        if row["status"] != "complete":
            raise HTTPException(409, "No completed results.")
        output = row["metrics"]["output"]
        if output not in ("annotated.mp4", "frames.avi"):
            raise StorageError()
        target = self.root / row["id"] / (filename or output)
        if target.is_file():
            return target
        with self.restore:
            if target.is_file():
                return target
            query = {
                "events.json": "SELECT events AS body FROM public.visionflow_runs",
                "metrics.json": "SELECT report AS body FROM public.visionflow_runs",
                None: "SELECT clip AS body FROM public.visionflow_runs",
            }[filename]
            with self.transaction() as db:
                stored = db.execute(
                    query + " WHERE guest=%s AND id=%s AND created > now() - %s",
                    (guest, key, RETENTION),
                    binary=True,
                ).fetchone()
            if not stored:
                raise HTTPException(404, "Run expired.")
            target.parent.mkdir(exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
                try:
                    tmp.write(stored["body"])
                    tmp.flush()
                    os.replace(tmp.name, target)
                finally:
                    with suppress(FileNotFoundError):
                        os.unlink(tmp.name)
            return target
