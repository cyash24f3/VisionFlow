"""API entry point for the optional Redis and S3 deployment."""

import json
import os
import re
import shutil
from contextlib import closing
from pathlib import Path

from botocore.exceptions import ClientError
from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, StreamingResponse
from redis.asyncio import Redis
from starlette.concurrency import run_in_threadpool

from .access import COOKIE, SESSION_SECONDS, Accounts, session_key
from .api import create_app
from .queue import ACTIVE, URL, Capacity, Jobs, Superseded
from .uploads import install_uploads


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

    def owned(self, key, user):
        row = self.get(key)
        if not row or row.get("owner") != user:
            raise HTTPException(404, "Run not found.")
        return row

    def install(self, app):
        install_uploads(app, self)
        accounts = Accounts(os.getenv("VISIONFLOW_QUEUE_USERS") or "{}", self.db)

        async def identify(connection):
            return await run_in_threadpool(
                accounts.identify, connection.headers, connection.cookies.get(COOKIE)
            )

        def same_origin(connection):
            origin = connection.headers.get("origin")
            scheme = "https" if connection.url.scheme in {"https", "wss"} else "http"
            return origin is None or origin == scheme + "://" + connection.headers.get("host", "")

        @app.middleware("http")
        async def authenticate(request: Request, call_next):
            if request.url.path == "/health":
                return await call_next(request)
            user = await identify(request)
            if not user:
                return JSONResponse(
                    {"detail": "Sign in to VisionFlow."},
                    401,
                    headers={"WWW-Authenticate": 'Basic realm="VisionFlow"'},
                )
            if request.method not in ("GET", "HEAD") and (
                not same_origin(request)
                or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            ):
                return JSONResponse({"detail": "Use the queue origin."}, 403)
            request.state.user = user
            response = await call_next(request)
            response.headers["Cache-Control"] = "private, no-store"
            response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
            response.headers["X-Frame-Options"] = "DENY"
            return response

        @app.post("/api/session")
        def login(request: Request):
            token = accounts.login(request.headers)
            if not token:
                raise HTTPException(401, "Use account credentials.")
            response = JSONResponse({"token": token, "expires_in": SESSION_SECONDS})
            response.set_cookie(
                COOKIE,
                token,
                max_age=SESSION_SECONDS,
                secure=True,
                httponly=True,
                samesite="strict",
            )
            return response

        @app.delete("/api/session")
        def logout(request: Request):
            auth = request.headers.get("authorization", "")
            token = auth[7:] if auth.lower().startswith("bearer ") else request.cookies.get(COOKIE)
            if token:
                self.db.delete(session_key(token))
            response = JSONResponse({"signed_out": True})
            response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
            return response

        @app.exception_handler(Capacity)
        async def full(request, exc):
            return JSONResponse({"detail": str(exc)}, 429, headers={"Retry-After": "15"})

        @app.exception_handler(Superseded)
        async def conflict(request, exc):
            return JSONResponse({"detail": "Run state changed. Refresh history."}, 409)

        @app.post("/api/runs/{key}/cancel")
        def cancel(key: str, request: Request):
            self.owned(key, request.state.user)
            return self.cancel(key)

        @app.post("/api/runs/{key}/retry", status_code=202)
        def retry(key: str, request: Request):
            self.owned(key, request.state.user)
            return self.dispatch(key)

        @app.websocket("/api/runs/{key}/progress")
        async def progress(socket: WebSocket, key: str):
            user = await identify(socket)
            if not user or not same_origin(socket):
                await socket.close(code=1008)
                return
            topic = "vf:job:" + key
            async with Redis.from_url(URL, decode_responses=True) as db, db.pubsub() as channel:
                if not (raw := await db.get(topic)) or json.loads(raw).get("owner") != user:
                    await socket.close(code=1008)
                    return
                await socket.accept()
                await channel.subscribe(topic)
                try:
                    while True:
                        raw = await db.get(topic)
                        if (
                            not raw
                            or json.loads(raw).get("owner") != user
                            or await identify(socket) != user
                        ):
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
