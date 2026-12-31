"""Owner-scoped, sequential S3 chunks with a compare-and-set upload cursor."""

import hashlib
import shutil
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import cv2
from fastapi import Body, HTTPException, Request
from pydantic import BaseModel, Field

from . import video
from .detector import Config
from .queue import INFLIGHT, Superseded, now

CHUNK = 4 * 1024**2


class Upload(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    size: int = Field(gt=0, le=video.MAX_BYTES)
    sha256: str = Field(pattern="^[a-f0-9]{64}$")
    settings: Config


def install_uploads(app, jobs):
    @app.post("/api/uploads")
    def begin(request: Request, spec: Upload):
        if not jobs.ready():
            raise HTTPException(503, "Queue unavailable.", headers={"Retry-After": "15"})
        user = request.state.user
        for key in jobs.db.smembers(INFLIGHT + ":" + user):
            row = jobs.get(key)
            if (
                row
                and row["owner"] == user
                and row["status"] == "uploading"
                and row["upload"] == spec.model_dump(mode="json")
            ):
                return {"id": key, "offset": row["offset"], "chunk": CHUNK}
        key = uuid4().hex
        jobs.change(
            key,
            {None},
            status="uploading",
            owner=user,
            id=key,
            name=Path(spec.name).name,
            created=now(),
            settings=spec.settings.model_dump(),
            total=0,
            done=0,
            upload=spec.model_dump(mode="json"),
            offset=0,
            parts=[],
        )
        return {"id": key, "offset": 0, "chunk": CHUNK}

    @app.post("/api/uploads/{key}/parts")
    def append(
        key: str,
        offset: int,
        request: Request,
        data: bytes = Body(media_type="application/octet-stream"),
    ):
        row = jobs.owned(key, request.state.user)
        if row["status"] != "uploading" or offset != row["offset"]:
            raise Superseded
        if not data or len(data) != min(CHUNK, row["upload"]["size"] - offset):
            raise HTTPException(422, "Incorrect chunk size.")
        part = key + "/parts/" + uuid4().hex
        jobs.s3.put_object(Bucket=jobs.bucket, Key=part, Body=data)
        try:
            result = jobs.change(
                key,
                {"uploading"},
                {"revision": row["revision"]},
                offset=offset + len(data),
                parts=[*row["parts"], part],
            )
        except Superseded:
            jobs.cleanup(part)
            raise
        return {"offset": result["offset"]}

    @app.post("/api/uploads/{key}/finish", status_code=202)
    def finish(key: str, request: Request):
        row = jobs.owned(key, request.state.user)
        if row["status"] != "uploading" or row["offset"] != row["upload"]["size"]:
            raise Superseded
        with TemporaryDirectory(prefix="visionflow-upload-") as tmp:
            path = Path(tmp) / "source"
            with path.open("wb") as target:
                for part in row["parts"]:
                    with closing(jobs.s3.get_object(Bucket=jobs.bucket, Key=part)["Body"]) as body:
                        shutil.copyfileobj(body, target)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["upload"]["sha256"]:
                    jobs.cancel(key)
                    raise HTTPException(422, "Upload checksum mismatch. Start a new upload.")
            try:
                source = video.probe(path)
            except (video.InvalidVideo, cv2.error) as exc:
                jobs.cancel(key)
                raise HTTPException(422, "Unreadable video or outside clip limits.") from exc
            jobs.change(
                key,
                {"uploading"},
                {"revision": row["revision"]},
                status="pending",
                total=source.frames,
            )
            jobs.put(key + "/source", path)
            result = jobs.dispatch(key, "pending")
            for part in row["parts"]:
                jobs.cleanup(part)
            return result
