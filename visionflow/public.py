"""Isolated public service. No upload, arbitrary paths, URLs or local admin routes."""

import asyncio
import logging
import os
import re
import secrets
import shutil
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from threading import Lock
from time import monotonic
from uuid import uuid4

import cv2
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import ROOT, video
from .cpu import CpuDetector
from .detector import Config
from .history import History
from .pipeline import process
from .postgres import PostgresHistory, StorageError

SAMPLE = ROOT / "samples/ljubljana.mp4"
SAMPLE_HASH = "58768111f85379222aa4fa5c731c5f6a05b317f868f3606b2b8e470fe145a828"
DIST = ROOT / "ui/dist"
COOKIE = "__Host-visionflow"
TTL = timedelta(minutes=30)
log = logging.getLogger("uvicorn.error")


def cutoff():
    return (datetime.now(UTC) - TTL).isoformat()


class GuestHistory(History):
    durable = False

    def records(self, guest):
        return [self.owned(guest, row["id"]) for row in self.mine(guest)]

    def artifact(self, guest, key, filename):
        row = self.owned(guest, key)
        if row["status"] != "complete":
            raise HTTPException(409, "No completed results.")
        return self.root / key / (filename or row["metrics"]["output"])

    def setup(self):
        super().setup()
        if "guest" not in {c["name"] for c in self.execute("PRAGMA table_info(runs)")}:
            self.execute("ALTER TABLE runs ADD COLUMN guest TEXT")
        self.expire()

    def expire(self):
        for row in self.execute(
            "SELECT id FROM runs WHERE guest IS NOT NULL AND created <= ? AND status != 'processing'",
            cutoff(),
        ):
            folder = self.root / row["id"]
            if folder.exists():
                shutil.rmtree(folder)
            self.execute("DELETE FROM runs WHERE id=?", row["id"])

    def start(self, key, guest, config, total):
        if len(self.all()) >= 64 or len(self.mine(guest)) >= 8:
            raise HTTPException(429, "Run history is full. Try again after older runs expire.")
        self.execute(
            """INSERT INTO runs (id,name,created,status,done,total,settings,guest)
               VALUES(?,?,?,'processing',0,?,?,?)""",
            key,
            "ljubljana.mp4",
            datetime.now(UTC).isoformat(),
            total,
            config.model_dump_json(),
            guest,
        )

    def mine(self, guest):
        return self.execute(
            "SELECT id FROM runs WHERE guest=? AND created>? ORDER BY created DESC",
            guest,
            cutoff(),
        )

    def owned(self, guest, key):
        if not self.execute(
            "SELECT 1 FROM runs WHERE guest=? AND id=? AND created>?", guest, key, cutoff()
        ):
            raise HTTPException(404, "Run not found or expired.")
        try:
            result = self.get(key)
        except FileNotFoundError:
            result = None
        if not result:
            raise HTTPException(404, "Run expired.")
        result.pop("guest")
        return result


def visitor(request):
    token = request.cookies.get(COOKIE, "")
    if re.fullmatch("[a-f0-9]{64}", token):
        return sha256(token.encode()).hexdigest()
    return None


def configured_store(root):
    mode = os.getenv("VISIONFLOW_STORAGE", "sqlite")
    url = os.getenv("VISIONFLOW_DATABASE_URL")
    if mode == "postgres" and url:
        return PostgresHistory(root, url)
    if mode == "sqlite" and url is None:
        return GuestHistory(root)
    raise StorageError("Check storage mode and database configuration")


def create_public(root, factory=CpuDetector):
    store = configured_store(root)
    boot = uuid4().hex
    busy = Lock()
    decoding = Lock()

    async def cleanup():
        while True:
            await asyncio.sleep(60)
            try:
                await asyncio.to_thread(store.expire)
            except (OSError, sqlite3.Error):
                log.error("Expiry cleanup failed")

    @asynccontextmanager
    async def lifespan(app):
        if sha256(SAMPLE.read_bytes()).hexdigest() != SAMPLE_HASH:
            raise RuntimeError("Unexpected sample")
        store.setup()
        app.state.frames = video.probe(SAMPLE).frames
        app.state.detector = factory()
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            task = asyncio.create_task(cleanup())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(StorageError)
    async def unavailable(request: Request, exc):
        log.error("request=%s history unavailable", request.state.rid)
        return JSONResponse({"detail": "History temporarily unavailable. Retry shortly."}, 503)

    @app.get("/api/storage")
    def storage():
        if store.durable:
            store.probe()
        return {
            "storage": "postgres" if store.durable else "sqlite",
            "retention_minutes": 1440 if store.durable else 30,
            "instance": boot,
        }

    def ready():
        try:
            return bool(
                app.state.detector
                and os.access(root, os.W_OK)
                and SAMPLE.is_file()
                and (DIST / "index.html").is_file()
                and (
                    store.durable
                    or (store.db.is_file() and store.execute("SELECT count(*) AS total FROM runs"))
                )
            )
        except Exception:
            return False

    @app.get("/health")
    def health():
        ok = ready()
        return JSONResponse(
            {"service": "visionflow", "status": "ok" if ok else "unavailable"},
            200 if ok else 503,
            headers={"Access-Control-Allow-Origin": "https://cyash24f3.github.io"},
        )

    async def dispatch(request, call_next):
        if request.method not in {"GET", "HEAD", "POST"}:
            return JSONResponse({"detail": "Method disabled."}, 405)
        if request.method == "POST":
            h = request.headers
            size = h.get("content-length", "")
            if not size.isdecimal() or len(size) > 9 or "transfer-encoding" in h:
                return JSONResponse({"detail": "A known size is required."}, 411)
            if int(size) > 1024:
                return JSONResponse({"detail": "Settings exceed 1 KiB."}, 413)
            if h.get("content-type", "").split(";")[0] != "application/json":
                return JSONResponse({"detail": "Sample settings only."}, 415)
            if (
                not visitor(request)
                or h.get("x-visionflow") != "sample"
                or h.get("sec-fetch-site", "same-origin") != "same-origin"
            ):
                return JSONResponse({"detail": "Open the demo and enable cookies."}, 403)
            try:
                await asyncio.wait_for(request.body(), timeout=5)
            except TimeoutError:
                return JSONResponse({"detail": "Request timed out."}, 408)
        return await call_next(request)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        start = monotonic()
        rid = request.state.rid = uuid4().hex
        response = await dispatch(request, call_next)
        opening = request.method == "GET" and request.url.path in {"/", "/api/runs"}
        refresh = store.durable and response.status_code == 202
        if (opening and not visitor(request)) or refresh:
            response.set_cookie(
                COOKIE,
                request.cookies[COOKIE] if refresh else secrets.token_hex(32),
                httponly=True,
                secure=True,
                samesite="strict",
                max_age=86400 if store.durable else None,
            )
        response.headers.update(
            {
                "X-Request-ID": rid,
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'",
            }
        )
        if not request.url.path.startswith("/assets/"):
            response.headers["Cache-Control"] = "private, no-store"
        log.info(
            "request=%s route=%s status=%s ms=%.1f",
            rid,
            getattr(request.scope.get("route"), "name", "other"),
            response.status_code,
            (monotonic() - start) * 1000,
        )
        return response

    def work(key, config, rid):
        start = monotonic()

        def progress(done, total):
            if monotonic() - start > 300:
                raise TimeoutError()
            store.progress(key, done)

        try:
            metrics = process(SAMPLE, root / key, config, app.state.detector, progress)
            store.finish(key)
            log.info(
                "request=%s run=%s complete frames=%d crossings=%d ms=%.1f",
                rid,
                key,
                metrics["frames_processed"],
                metrics["crossings"],
                (monotonic() - start) * 1000,
            )
        except Exception as exc:
            shutil.rmtree(root / key, ignore_errors=True)
            with suppress(StorageError):
                store.finish(key, "Server processing failed. Please try again.")
            log.error("request=%s run=%s failed=%s", rid, key, type(exc).__name__)
        finally:
            busy.release()

    @app.post("/api/runs", status_code=202)
    def submit(request: Request, config: Config):
        if not ready() or shutil.disk_usage(root).free < 100 * 1024**2:
            raise HTTPException(503, "Analysis is temporarily unavailable.")
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "The server is analyzing another sample. Retry shortly.")
        key = uuid4().hex
        try:
            store.start(key, visitor(request), config, app.state.frames)
            app.state.pool.submit(work, key, config, request.state.rid)
        except Exception:
            busy.release()
            raise
        return {"id": key, "status": "processing"}

    @app.get("/api/runs")
    def runs(request: Request):
        guest = visitor(request)
        return store.records(guest)

    @app.get("/api/runs/{key}")
    def get(request: Request, key: str):
        return store.owned(visitor(request), key)

    @app.get("/api/runs/{key}/events")
    def events(request: Request, key: str):
        return FileResponse(
            store.artifact(visitor(request), key, "events.json"), filename="events.json"
        )

    @app.get("/api/runs/{key}/metrics")
    def metrics(request: Request, key: str):
        return FileResponse(
            store.artifact(visitor(request), key, "metrics.json"), filename="metrics.json"
        )

    @app.get("/api/runs/{key}/video")
    def playback(request: Request, key: str):
        return FileResponse(store.artifact(visitor(request), key, None))

    @app.get("/api/runs/{key}/frames/{index}")
    def frame(request: Request, key: str, index: int):
        output = store.artifact(visitor(request), key, None)
        if not 0 <= index < app.state.frames:
            raise HTTPException(404, "Frame not found.")
        if not decoding.acquire(blocking=False):
            raise HTTPException(429, "Decoder busy.")
        try:
            cap = cv2.VideoCapture(str(output))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = cap.read()
                if not ok:
                    raise HTTPException(422, "Frame unavailable.")
                return Response(cv2.imencode(".jpg", image)[1].tobytes(), media_type="image/jpeg")
            finally:
                cap.release()
        finally:
            decoding.release()

    @app.get("/sample.mp4")
    def sample():
        return FileResponse(SAMPLE)

    @app.get("/NOTICE.txt")
    def notice():
        return FileResponse(ROOT / "NOTICE.txt")

    app.mount("/", StaticFiles(directory=DIST, html=True, check_dir=False))
    return app


app = create_public(Path("/app/data"))
