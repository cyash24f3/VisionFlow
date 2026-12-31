import hashlib
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter as clock

import cv2
import numpy as np

from . import video
from .detector import NMS, Config
from .tracking import Tracker


def process(path: Path, directory: Path, config: Config, detect, progress=lambda *_: None):
    source = video.probe(path)
    directory.mkdir(parents=True, exist_ok=True)
    low_conf = min(0.05, config.confidence) if config.two_stage else None
    detect_config = (
        config.model_copy(update={"confidence": low_conf}) if low_conf is not None else config
    )
    tracker = Tracker(
        track_iou=config.track_iou,
        max_missing=config.max_missing,
        high_conf=config.confidence if config.two_stage else None,
        low_conf=low_conf,
    )
    events = []
    line = round(source.width * config.line)
    intermediate = directory / "frames.avi"
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    out = cv2.VideoWriter(
        str(intermediate),
        cv2.VideoWriter_fourcc(*"MJPG"),
        source.fps,
        (source.width, source.height),
    )
    latency = []
    inference = []
    decode = render = 0.0
    try:
        if not out.isOpened():
            raise RuntimeError("MJPEG encoder unavailable")
        ok, frame = cap.read()
        if not ok:
            raise video.InvalidVideo("Cannot decode first frame.")
        start = clock()
        detect(frame, config)
        warmup = clock() - start
        cap.release()
        start = clock()
        cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        decode += clock() - start
        while True:
            before = clock()
            ok, frame = cap.read()
            decode += clock() - before
            index = len(latency)
            if not ok:
                if not index or index < source.frames - 1:
                    raise video.InvalidVideo("Video ended early. Check for damaged frames.")
                break
            if (
                frame.shape[:2] != (source.height, source.width)
                or index >= 1800
                or (index + 1) / source.fps > 30.001
            ):
                raise video.InvalidVideo("Video changed size or exceeded duration limits.")
            before = clock()
            detections = detect(frame, detect_config)
            latency.append((clock() - before) * 1000)
            if getattr(detect, "inference_ms", None) is not None:
                inference.append(detect.inference_ms)
            visible = tracker.update(index, detections)
            crossed = set()
            for i, t in visible.items():
                direction = t.cross(line, config.band)
                if direction:
                    events.append(
                        {
                            "frame": index,
                            "time_s": round(index / source.fps, 6),
                            "class": t.detection.label,
                            "direction": direction,
                            "track_id": i,
                            "confidence": round(t.detection.confidence, 5),
                        }
                    )
                    crossed.add(i)
            before = clock()
            video.render(frame, visible, line, crossed)
            out.write(frame)
            render += clock() - before
            if intermediate.stat().st_size > video.MAX_OUTPUT:
                raise video.InvalidVideo("Annotated output exceeds 256 MiB. Try a shorter clip.")
            if index % 10 == 0:
                progress(index + 1, source.frames)
    finally:
        cap.release()
        out.release()
    before = clock()
    mp4 = video.transcode(directory)
    end = clock()
    n = len(latency)
    metrics = {
        "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source": asdict(source),
        "frames_processed": n,
        "frame_stride": 1,
        "backend": getattr(detect, "backend", "Test detector"),
        "device": f"CPU · {platform.machine()}",
        "config": {
            **config.model_dump(),
            "line_px": line,
            "nms_iou": NMS,
            "max_detections": 100,
        },
        "crossings": len(events),
        "track_ids": tracker.created,
        "crossing_tracks": len({e["track_id"] for e in events}),
        **{d: sum(e["direction"] == d for e in events) for d in ("left_to_right", "right_to_left")},
        "accuracy": "Accuracy not evaluated",
        "output": "annotated.mp4" if mp4 else "frames.avi",
        "warmup_ms": round(warmup * 1000, 3),
        "processing_s": round(end - start, 5),
        "processing_fps": round(n / (end - start), 3),
        "decode_s": round(decode, 5),
        "render_s": round(render, 5),
        "transcode_s": round(end - before, 5),
        "detector_s": round(sum(latency) / 1000, 5),
        "detector_p50_ms": round(float(np.percentile(latency, 50)), 3),
        "detector_p95_ms": round(float(np.percentile(latency, 95)), 3),
    }
    if len(inference) == n:
        for percentile in (50, 95):
            metrics[f"inference_p{percentile}_ms"] = round(
                float(np.percentile(inference, percentile)), 3
            )
    for name, data in [("events", events), ("metrics", metrics)]:
        (directory / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n"
        )
    return metrics
