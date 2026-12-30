"""Build the optional comparison graphs without touching the shipped detector."""

import hashlib
import subprocess

import cv2
import onnx
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from onnxruntime.transformers.float16 import convert_float_to_float16
from onnxruntime.transformers.onnx_model import OnnxModel

from visionflow import ROOT
from visionflow.cpu import DIGEST, GRAPH, prepare

MODELS = GRAPH.parent
SMALL_SHA = "268e5bb54c640c96c3510224833bc2eeacab4135c6deb41502156e39986b562d"


class Calibration(CalibrationDataReader):
    """One frame every five frames of the bundled, disjoint Ljubljana clip."""

    def __init__(self):
        self.frames = iter(self.samples())

    def samples(self):
        clip = cv2.VideoCapture(str(ROOT / "samples/ljubljana.mp4"))
        try:
            for i in range(150):
                ok, frame = clip.read()
                if not ok:
                    raise RuntimeError("Missing calibration frame")
                if i % 5 == 0:
                    yield {"images": prepare(frame, 416)[0]}
        finally:
            clip.release()

    def get_next(self):
        return next(self.frames, None)


def main():
    from ultralytics import YOLO

    if hashlib.sha256(GRAPH.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected YOLOv8n graph")
    checkpoint = MODELS / "yolov8s.pt"
    if not checkpoint.exists():
        temp = checkpoint.with_suffix(".download")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--retry",
                "2",
                "--max-time",
                "120",
                "https://huggingface.co/Ultralytics/YOLOv8/resolve/main/yolov8s.pt",
                "-o",
                str(temp),
            ],
            check=True,
        )
        if hashlib.sha256(temp.read_bytes()).hexdigest() != SMALL_SHA:
            raise ValueError("Unexpected download")
        temp.replace(checkpoint)
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != SMALL_SHA:
        raise ValueError("Unexpected YOLOv8s weights")
    path = YOLO(str(checkpoint)).export(
        format="onnx", imgsz=640, opset=17, dynamic=True, simplify=False, nms=False, device="cpu"
    )
    onnx.checker.check_model(path)
    half = convert_float_to_float16(onnx.load(GRAPH), keep_io_types=True)
    OnnxModel(half).topological_sort()
    onnx.checker.check_model(half)
    onnx.save(half, MODELS / "yolov8n-fp16.onnx")
    quantized = MODELS / "yolov8n-int8.onnx"
    quantize_static(
        str(GRAPH),
        str(quantized),
        Calibration(),
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        op_types_to_quantize=["Conv"],
    )
    onnx.checker.check_model(str(quantized))


if __name__ == "__main__":
    main()
