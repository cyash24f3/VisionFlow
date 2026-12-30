"""API entry point for the optional Redis and S3 deployment."""

import json
import re
import shutil
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

from botocore.exceptions import ClientError
from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from redis.asyncio import Redis

from .api import create_app
from .queue import ACTIVE, URL, Jobs, Superseded


class Cluster(Jobs):
    def json_file(self, key, name):
        with closing(self.read(key, name)["Body"]) as body:
            return json.load(body)

    def download(self, key, path):
        with closing(self.read(key, path.name)["Body"]) as body, path.open("wb") as stream:
            shutil.copyfileobj(body, stream)

    def playback(self, key, name, byte_range):
        if byte_range and not re.fullmatch(r"bytes=(?:\d+-\d*|-\d+)", byte_range):
            raise HTTPException(416, "Request one byte range.")
        try:
            obj = self.read(key, name, **({"Range": byte_range} if byte_range else {}))
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] == 416:
                raise HTTPException(416, "Range outside video.") from exc
            raise
        headers = {"Accept-Ranges": "bytes", "Content-Length": str(obj["ContentLength"])}
        if "ContentRange" in obj:
            headers["Content-Range"] = obj["ContentRange"]

        def chunks():
            with closing(obj["Body"]) as body:
                yield from body.iter_chunks(256 * 1024)

        return StreamingResponse(
            chunks(),
            status_code=206 if "ContentRange" in obj else 200,
            headers=headers,
            media_type="video/mp4" if name.endswith(".mp4") else "video/x-msvideo",
        )

    def install(self, app):
        @app.exception_handler(Superseded)
        async def conflict(request, exc):
            return JSONResponse({"detail": "Run state changed. Refresh history."}, 409)

        @app.post("/api/runs/{key}/cancel")
        def cancel(key: str):
            return self.cancel(key)

        @app.post("/api/runs/{key}/retry", status_code=202)
        def retry(key: str):
            return self.dispatch(key)

        @app.websocket("/api/runs/{key}/progress")
        async def progress(socket: WebSocket, key: str):
            origin = socket.headers.get("origin")
            if origin and urlsplit(origin).netloc != socket.headers.get("host"):
                await socket.close(code=1008)
                return
            await socket.accept()
            topic = "vf:job:" + key
            async with Redis.from_url(URL, decode_responses=True) as db, db.pubsub() as channel:
                await channel.subscribe(topic)
                try:
                    while True:
                        raw = await db.get(topic)
                        if not raw:
                            await socket.close(code=1008)
                            return
                        await socket.send_text(raw)
                        if json.loads(raw)["status"] not in ACTIVE:
                            await socket.close()
                            return
                        # Re-read on each signal or heartbeat so reconnects never miss completion.
                        await channel.get_message(ignore_subscribe_messages=True, timeout=10)
                except (WebSocketDisconnect, OSError):
                    return


app = create_app(Path("data"), queue=Cluster())
