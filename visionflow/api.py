import json
import logging
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

import cv2
from fastapi import Body, FastAPI, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from . import ROOT, video
from .detector import Config, Detector
from .history import History
from .pipeline import process
from .query import QueryRequest, query_run
from .score import Review, evaluate, read_labels


def create_app(root: Path, factory=Detector, *, queue=None):
    history = queue or History(root)
    busy = Lock()
    engine = None

    @asynccontextmanager
    async def lifespan(app):
        nonlocal engine
        if queue:
            yield
            return
        with ThreadPoolExecutor(max_workers=1) as pool:
            app.state.pool = pool
            try:
                history.setup()
                engine = factory()
            except Exception as exc:
                logging.error(
                    "Startup failed (%s). Check storage and run setup.", type(exc).__name__
                )
            yield
        engine = None

    app = FastAPI(title="VisionFlow", lifespan=lifespan)

    def available():
        if queue:
            try:
                return queue.ready()
            except Exception:
                return False
        if engine is None or not history.db.is_file() or not os.access(root, os.W_OK):
            return False
        try:
            history.execute("SELECT id FROM runs LIMIT 1")
            return True
        except Exception:
            return False

    @app.get("/health")
    def health():
        details = {}
        if queue:
            try:
                details = queue.health()
            except Exception:
                details = {"ready": False}
            ok = details["ready"]
        else:
            ok = available()
        return JSONResponse(
            {
                "service": "visionflow",
                "status": "ok" if ok else "unavailable",
                **({"queue": True, **details} if queue else {}),
            },
            status_code=200 if ok else 503,
        )

    @app.middleware("http")
    async def guard(request: Request, call_next):
        if (
            request.method in ("POST", "DELETE")
            and request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Use the local app."}, 403)
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdigit() or "transfer-encoding" in request.headers:
                return JSONResponse({"detail": "A known upload size is required."}, 411)
            if (
                request.url.path.endswith(("/score", "/labels/parse", "/query"))
                and int(length) > 131072
            ):
                return JSONResponse({"detail": "Request exceeds 128 KiB."}, 413)
            if int(length) > video.MAX_BYTES + 65536:
                return JSONResponse({"detail": "Video exceeds 50 MiB."}, 413)
        return await call_next(request)

    def work(key, path, config):
        try:
            process(
                path, path.parent, config, engine, lambda done, total: history.progress(key, done)
            )
            path.unlink(missing_ok=True)
            history.finish(key)
        except Exception as exc:
            shutil.rmtree(path.parent, ignore_errors=True)
            message = (
                str(exc)
                if isinstance(exc, video.InvalidVideo)
                else ("Processing failed. Check local storage or try a shorter H.264 clip.")
            )
            history.finish(key, message)
        finally:
            busy.release()

    @app.post("/api/runs", status_code=202)
    def submit(
        request: Request,
        file: UploadFile,
        settings: str = Form("{}", description="JSON encoded analysis settings"),
    ):
        if not available():
            if queue:
                raise HTTPException(503, "Queue unavailable.", headers={"Retry-After": "15"})
            raise HTTPException(503, "Run setup and restart VisionFlow to load the detector.")
        try:
            config = Config.model_validate_json(settings)
        except ValidationError:
            raise HTTPException(422, "Check line, band, size, classes and confidence.") from None
        if file.size and file.size > video.MAX_BYTES:
            raise HTTPException(413, "Video exceeds 50 MiB.")
        if queue:
            with TemporaryDirectory(prefix="visionflow-upload-") as tmp:
                path = Path(tmp) / "source"
                with path.open("wb") as stream:
                    shutil.copyfileobj(file.file, stream)
                try:
                    source = video.probe(path)
                except (video.InvalidVideo, cv2.error) as exc:
                    raise HTTPException(422, "Unreadable video or outside clip limits.") from exc
                return queue.submit(
                    uuid4().hex,
                    Path(file.filename or "Video").name[:100],
                    path,
                    source.frames,
                    config,
                    user=request.state.user,
                )
        if not busy.acquire(blocking=False):
            raise HTTPException(409, "Another video is processing. Check run history and retry.")
        key = uuid4().hex
        folder = root / key
        path = folder / "source.video"
        dispatched = False
        try:
            folder.mkdir()
            with path.open("wb") as stream:
                shutil.copyfileobj(file.file, stream)
            source = video.probe(path)
            history.add(key, Path(file.filename or "Video").name[:100], source.frames, config)
            app.state.pool.submit(work, key, path, config)
            dispatched = True
            return {"id": key, "status": "processing"}
        except (video.InvalidVideo, cv2.error) as exc:
            raise HTTPException(
                422, str(exc) if isinstance(exc, video.InvalidVideo) else "Unreadable video."
            ) from exc
        finally:
            if not dispatched:
                shutil.rmtree(folder, ignore_errors=True)
                busy.release()

    @app.get("/api/runs")
    def runs(request: Request):
        if queue:
            return queue.all(request.state.user)
        rows = history.all()
        for row in rows:
            row["settings"] = json.loads(row["settings"])
        return rows

    @app.get("/api/runs/{key}")
    def get(key: str, request: Request):
        if queue:
            return queue.owned(key, request.state.user)
        row = history.get(key)
        if not row:
            raise HTTPException(404, "Run not found.")
        return row

    @app.delete("/api/runs/{key}", status_code=204)
    def delete(key: str, request: Request):
        if get(key, request)["status"] in ("queued", "retrying", "processing"):
            raise HTTPException(409, "Wait for this run to finish.")
        history.remove(key)

    def result(key, request):
        row = get(key, request)
        if row["status"] != "complete":
            raise HTTPException(409, "Run has no completed results.")
        return row["metrics"]

    @app.post("/api/labels/parse")
    def parse_csv(content: str = Body(media_type="text/csv", max_length=65536)):
        """Validate a UTF-8 annotation CSV. Nothing is persisted."""
        try:
            return read_labels(content)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/runs/{key}/score")
    def compare(key: str, review: Review, request: Request):
        """Score a completed run against an explicitly reviewed original clip."""
        metrics = result(key, request)
        config = metrics["config"]
        if (
            metrics["input_sha256"] != review.input_sha256
            or config["line"] != review.line
            or config["band"] != review.band
            or set(config["classes"]) != set(review.classes)
        ):
            raise HTTPException(
                409, "Use the same original video, line, band and classes as this run."
            )
        labels = [label.model_dump(by_alias=True) for label in review.labels]
        events = (
            queue.json_file(key, "events.json")
            if queue
            else json.loads((root / key / "events.json").read_text())
        )
        try:
            return {"run_id": key, **evaluate(metrics, events, labels, reviewed_empty=True)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/api/runs/{key}/query")
    def ask(key: str, query: QueryRequest, request: Request):
        """Answer a natural-language question over a completed run with timestamped evidence."""
        metrics = result(key, request)
        events = (
            queue.json_file(key, "events.json")
            if queue
            else json.loads((root / key / "events.json").read_text())
        )
        if queue:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / metrics["output"]
                if query.use_vlm:
                    queue.download(key, path)
                return query_run(
                    query.question,
                    events,
                    metrics,
                    path if path.is_file() else None,
                    use_vlm=query.use_vlm,
                )
        return query_run(
            query.question,
            events,
            metrics,
            root / key / metrics["output"],
            use_vlm=query.use_vlm,
        )

    @app.get("/api/runs/{key}/events")
    def events(key: str, request: Request):
        result(key, request)
        if queue:
            return queue.json_file(key, "events.json")
        return FileResponse(root / key / "events.json", filename="events.json")

    @app.get("/api/runs/{key}/metrics")
    def metrics(key: str, request: Request):
        if queue:
            return result(key, request)
        result(key, request)
        return FileResponse(root / key / "metrics.json", filename="metrics.json")

    @app.get("/api/runs/{key}/video")
    def playback(key: str, request: Request):
        if queue:
            return queue.playback(key, result(key, request)["output"], request.headers.get("range"))
        return FileResponse(root / key / result(key, request)["output"])

    @app.get("/api/runs/{key}/frames/{index}")
    def frame(key: str, index: int, request: Request):
        metrics = result(key, request)
        if not 0 <= index < metrics["frames_processed"]:
            raise HTTPException(404, "Frame not found.")
        if queue:
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / metrics["output"]
                queue.download(key, path)
                return extract(path, index)
        return extract(root / key / metrics["output"], index)

    def extract(path, index):
        cap = cv2.VideoCapture(str(path))
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, image = cap.read()
            if not ok:
                raise HTTPException(422, "Frame unavailable.")
            return Response(cv2.imencode(".jpg", image)[1].tobytes(), media_type="image/jpeg")
        finally:
            cap.release()

    @app.get("/sample.mp4")
    def sample():
        return FileResponse(ROOT / "samples/ljubljana.mp4")

    if queue:
        queue.install(app)

    dist = ROOT / "ui/dist"
    if (dist / "index.html").is_file():
        app.mount("/", StaticFiles(directory=dist, html=True))
    else:

        @app.get("/")
        def unbuilt():
            return {"message": "Run npm run build in ui and restart. API docs at /docs."}

    return app


app = create_app(Path(os.getenv("VISIONFLOW_DATA", "data")))
