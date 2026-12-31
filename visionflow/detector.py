from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from . import WEIGHTS
from .tracking import MAX_MISSING, MIN_IOU, Detection

Label = Literal["person", "bicycle", "car", "motorcycle", "bus", "truck"]
CLASSES = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
NMS = 0.5


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    track_iou: float = Field(MIN_IOU, ge=0.05, le=0.95)
    max_missing: int = Field(MAX_MISSING, ge=0, le=30)
    line: float = Field(0.5, ge=0.05, le=0.95)
    band: int = Field(6, ge=0, le=80)
    confidence: float = Field(0.3, ge=0.05, le=0.95)
    size: Literal[320, 416, 640] = 416
    classes: list[Label] = Field(default_factory=lambda: list(CLASSES), min_length=1, max_length=6)
    two_stage: bool = False


class Detector:
    backend = "YOLOv8n · Ultralytics / PyTorch"

    def __init__(self, backend: Literal["torch", "onnx"] = "torch"):
        checkpoint = WEIGHTS
        if backend == "onnx":
            from importlib.util import find_spec

            checkpoint = WEIGHTS.with_suffix(".onnx")
            if not checkpoint.is_file() or not all(
                find_spec(module) for module in ("onnx", "onnxruntime")
            ):
                raise FileNotFoundError(
                    "Install the ONNX extra and run python -m scripts.export_onnx."
                )
            self.backend = "YOLOv8n · Ultralytics / ONNX Runtime"
        if not checkpoint.is_file():
            raise FileNotFoundError("Run ./demo setup for YOLOv8n weights.")
        from ultralytics import YOLO

        self.model = YOLO(str(checkpoint), task="detect")

    def __call__(self, frame, config: Config) -> list[Detection]:
        result = self.model.predict(
            frame,
            device="cpu",
            verbose=False,
            imgsz=config.size,
            conf=config.confidence,
            iou=NMS,
            classes=[CLASSES[c] for c in config.classes],
            max_det=100,
        )[0]
        self.inference_ms = result.speed["inference"]
        return [
            Detection((x, y, r, b), result.names[int(cls)], score)
            for x, y, r, b, score, cls in result.boxes.data.tolist()
        ]
