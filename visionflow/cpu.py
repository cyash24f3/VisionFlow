"""CPU-only inference on the existing dynamic FP32 YOLOv8n export."""

from hashlib import sha256
from time import perf_counter

import cv2
import numpy as np

from . import WEIGHTS
from .detector import CLASSES, NMS, Config
from .tracking import Detection

GRAPH = WEIGHTS.with_suffix(".onnx")
DIGEST = "15aa34835077785a9186f82f7cd943c776e6141b5c0191a0a2983f2da6fde86e"


def prepare(frame, size):
    height, width = frame.shape[:2]
    scale = size / max(width, height)
    w, h = round(width * scale), round(height * scale)
    dx, dy = -w % 32, -h % 32
    left, top = dx // 2, dy // 2
    padded = cv2.copyMakeBorder(
        cv2.resize(frame, (w, h)),
        top,
        dy - top,
        left,
        dx - left,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    tensor = cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True)
    return tensor, scale, left, top


class CpuDetector:
    backend = "YOLOv8n · ONNX Runtime CPU"

    def __init__(self):
        if sha256(GRAPH.read_bytes()).hexdigest() != DIGEST:
            raise RuntimeError("Unexpected graph")
        self._load(GRAPH)

    def _load(self, graph):
        import onnxruntime as ort

        ort.disable_telemetry_events()
        cv2.setNumThreads(1)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self.session = ort.InferenceSession(str(graph), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, frame, config: Config):
        height, width = frame.shape[:2]
        tensor, scale, left, top = prepare(frame, config.size)
        start = perf_counter()
        output = self.session.run(None, {self.input: tensor})[0]
        self.inference_ms = (perf_counter() - start) * 1000
        predictions = output[0].T
        ids = predictions[:, 4:].argmax(axis=1)
        scores = predictions[np.arange(len(ids)), ids + 4]
        detections = []
        for label in dict.fromkeys(config.classes):
            keep = (ids == CLASSES[label]) & (scores > config.confidence)
            if not keep.any():
                continue
            boxes = predictions[keep, :4].copy()
            boxes[:, :2] -= boxes[:, 2:] / 2
            probs = scores[keep]
            for i in cv2.dnn.NMSBoxes(boxes.tolist(), probs.tolist(), config.confidence, NMS):
                x, y, bw, bh = boxes[i]
                corners = np.array([x - left, y - top, x + bw - left, y + bh - top]) / scale
                box = np.clip(corners, 0, [width, height, width, height])
                detections.append(Detection(tuple(box.tolist()), label, float(probs[i])))
        return sorted(detections, key=lambda d: -d.confidence)[:100]
