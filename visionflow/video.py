"""Short local videos only. Store an intermediate so MP4 failures are recoverable."""

import math
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg

MAX_BYTES = 50 * 1024**2
MAX_OUTPUT = 256 * 1024**2


class InvalidVideo(ValueError):
    pass


@dataclass
class Source:
    width: int
    height: int
    fps: float
    frames: int


def probe(path: Path) -> Source:
    if path.stat().st_size > MAX_BYTES:
        raise InvalidVideo("Video exceeds 50 MiB.")
    with path.open("rb") as stream:
        header = stream.read(12)
    if header[4:8] != b"ftyp" and not header.startswith(b"\x1aE\xdf\xa3"):
        raise InvalidVideo("Cannot decode this file. Choose an MP4, MOV or WebM video.")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        width, height, fps, count = [cap.get(k) for k in (3, 4, 5, 7)]
        if not all(map(math.isfinite, (width, height, fps, count))) or not cap.isOpened():
            raise InvalidVideo("Cannot decode video. Check the codec and file integrity.")
        if (
            min(width, height) < 64
            or max(width, height) > 1920
            or width * height > 1920 * 1080
            or width % 2
            or height % 2
        ):
            raise InvalidVideo("Use even frame dimensions from 64 px up to 1080p.")
        if not 1 <= fps <= 60.01 or not 1 <= count <= 1800 or count / fps > 30.001:
            raise InvalidVideo("Use a clip up to 30 seconds at 1–60 FPS with known duration.")
        ok, frame = cap.read()
        if not ok or frame.shape[:2] != (height, width):
            raise InvalidVideo("Cannot decode the first frame at the declared size.")
        return Source(int(width), int(height), fps, round(count))
    finally:
        cap.release()


def transcode(directory: Path) -> bool:
    avi, mp4 = directory / "frames.avi", directory / "annotated.mp4"
    try:
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(avi),
                "-an",
                "-c:v",
                "libx264",
                *(["-threads", "1"] if os.getenv("VISIONFLOW_SINGLE_ENCODER") == "1" else []),
                "-preset",
                "veryfast",
                "-crf",
                "21",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(mp4),
            ],
            check=True,
            timeout=120,
        )
        if 0 < mp4.stat().st_size <= MAX_OUTPUT:
            avi.unlink()
            return True
    except (RuntimeError, OSError, subprocess.SubprocessError):
        pass
    mp4.unlink(missing_ok=True)
    return False


def render(frame, visible, line, crossed):
    teal = (211, 240, 65)
    cv2.line(frame, (line, 0), (line, frame.shape[0]), (21, 44, 38), 5)
    cv2.line(frame, (line, 0), (line, frame.shape[0]), teal, 2)
    for i, track in visible.items():
        d = track.detection
        x, y, r, b = map(round, d.box)
        color = (52, 204, 255) if i in crossed else teal
        cv2.rectangle(frame, (x, y), (r, b), color, 2)
        cv2.circle(frame, ((x + r) // 2, b), 5, color, -1)
        caption = f"{d.label} #{i}  {d.confidence:.0%}"
        width = cv2.getTextSize(caption, 0, 0.48, 1)[0][0] + 12
        top = max(0, y - 23)
        left = max(0, min(x, frame.shape[1] - width))
        cv2.rectangle(frame, (left, top), (left + width, top + 22), color, -1)
        cv2.putText(frame, caption, (left + 6, top + 16), 0, 0.48, (25, 32, 25), 1, cv2.LINE_AA)
