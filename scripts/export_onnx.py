"""Explicit local FP32 export of the same checkpoint used by the demo."""

from visionflow.detector import Detector


def main():
    import onnx

    path = Detector().model.export(
        format="onnx", imgsz=640, opset=17, dynamic=True, simplify=False, nms=False, device="cpu"
    )
    onnx.checker.check_model(path)
    print("Validated dynamic ONNX graph", path)


if __name__ == "__main__":
    main()
