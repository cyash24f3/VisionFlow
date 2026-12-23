"""Smoke-check inference on a supplied clip, without the tracker or server."""

import sys
from pathlib import Path

import cv2

from visionflow.detector import Detector

model = Detector().model
for clip in sys.argv[1:]:
    cap = cv2.VideoCapture(clip)
    ok, frame = cap.read()
    assert ok, clip
    result = model.predict(frame, device="cpu", imgsz=416, conf=0.3)[0]
    print(clip, result.verbose(), result.speed)
    cv2.imwrite(f".cache/{Path(clip).stem}.jpg", cv2.resize(result.plot(), (720, 405)))
    cap.release()
