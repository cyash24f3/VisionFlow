"""Interleaved CPU, Apple GPU (MPS / CoreML), and INT8 quantized inference benchmark."""

import argparse
import hashlib
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from scripts.mot import SEQUENCES
from visionflow import ROOT, WEIGHTS
from visionflow.cpu import GRAPH, prepare

INT8_GRAPH = GRAPH.with_name("yolov8n-int8.onnx")


def _ort_runner(graph: Path, provider: str, threads: int):
    ort.disable_telemetry_events()
    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = provider != "CPUExecutionProvider" or threads != 1
    session = ort.InferenceSession(str(graph), opts, providers=[provider])
    inp = session.get_inputs()[0].name
    active = session.get_providers()

    def run(tensor: np.ndarray) -> float:
        t0 = perf_counter()
        session.run(None, {inp: tensor})
        return (perf_counter() - t0) * 1000.0

    return run, active


def _torch_runner(weights: Path, device: str, half: bool):
    yolo = YOLO(str(weights))
    net = yolo.model.to(device).eval()
    if half:
        net = net.half()
    dtype = torch.float16 if half else torch.float32

    @torch.inference_mode()
    def run(tensor: np.ndarray) -> float:
        x = torch.from_numpy(tensor).to(device=device, dtype=dtype)
        if device == "mps":
            torch.mps.synchronize()
        t0 = perf_counter()
        net(x)
        if device == "mps":
            torch.mps.synchronize()
        return (perf_counter() - t0) * 1000.0

    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "ui/src/hardware.json")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    frames: list[np.ndarray] = []
    digest = hashlib.sha256()
    for seq in SEQUENCES:
        for index in range(1, 251, 25):
            path = args.train / seq / "img1" / f"{index:06d}.jpg"
            raw = path.read_bytes()
            digest.update(raw)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"Missing frame {path}")
            frames.append(img)

    tensors = {size: [prepare(f, size)[0] for f in frames] for size in (416, 640)}

    cases: list[dict] = []
    ort_cpu_1t_fp32, _ = _ort_runner(GRAPH, "CPUExecutionProvider", 1)
    cases.append(
        dict(
            id="ort_cpu_1t_fp32_416",
            runtime="ONNX Runtime CPU (1 thread)",
            precision="FP32",
            size=416,
            fn=ort_cpu_1t_fp32,
            device="CPU",
        )
    )
    cases.append(
        dict(
            id="ort_cpu_1t_fp32_640",
            runtime="ONNX Runtime CPU (1 thread)",
            precision="FP32",
            size=640,
            fn=ort_cpu_1t_fp32,
            device="CPU",
        )
    )

    ort_cpu_mt_fp32, _ = _ort_runner(GRAPH, "CPUExecutionProvider", 0)
    cases.append(
        dict(
            id="ort_cpu_mt_fp32_416",
            runtime="ONNX Runtime CPU (multi-thread)",
            precision="FP32",
            size=416,
            fn=ort_cpu_mt_fp32,
            device="CPU",
        )
    )
    cases.append(
        dict(
            id="ort_cpu_mt_fp32_640",
            runtime="ONNX Runtime CPU (multi-thread)",
            precision="FP32",
            size=640,
            fn=ort_cpu_mt_fp32,
            device="CPU",
        )
    )

    if INT8_GRAPH.is_file():
        ort_cpu_1t_int8, _ = _ort_runner(INT8_GRAPH, "CPUExecutionProvider", 1)
        ort_cpu_mt_int8, _ = _ort_runner(INT8_GRAPH, "CPUExecutionProvider", 0)
        cases.append(
            dict(
                id="ort_cpu_1t_int8_416",
                runtime="ONNX Runtime CPU (1 thread)",
                precision="INT8",
                size=416,
                fn=ort_cpu_1t_int8,
                device="CPU",
            )
        )
        cases.append(
            dict(
                id="ort_cpu_mt_int8_416",
                runtime="ONNX Runtime CPU (multi-thread)",
                precision="INT8",
                size=416,
                fn=ort_cpu_mt_int8,
                device="CPU",
            )
        )

    if "CoreMLExecutionProvider" in ort.get_available_providers():
        try:
            ort_coreml, providers = _ort_runner(GRAPH, "CoreMLExecutionProvider", 0)
            if "CoreMLExecutionProvider" in providers:
                cases.append(
                    dict(
                        id="ort_coreml_fp32_416",
                        runtime="ONNX Runtime CoreML",
                        precision="FP32",
                        size=416,
                        fn=ort_coreml,
                        device="Apple GPU / ANE",
                    )
                )
                cases.append(
                    dict(
                        id="ort_coreml_fp32_640",
                        runtime="ONNX Runtime CoreML",
                        precision="FP32",
                        size=640,
                        fn=ort_coreml,
                        device="Apple GPU / ANE",
                    )
                )
        except Exception as exc:
            print("Skipping CoreML:", exc, flush=True)

    torch_cpu = _torch_runner(WEIGHTS, "cpu", False)
    cases.append(
        dict(
            id="torch_cpu_fp32_416",
            runtime="PyTorch CPU",
            precision="FP32",
            size=416,
            fn=torch_cpu,
            device="CPU",
        )
    )
    cases.append(
        dict(
            id="torch_cpu_fp32_640",
            runtime="PyTorch CPU",
            precision="FP32",
            size=640,
            fn=torch_cpu,
            device="CPU",
        )
    )

    if torch.backends.mps.is_available():
        torch_mps_32 = _torch_runner(WEIGHTS, "mps", False)
        torch_mps_16 = _torch_runner(WEIGHTS, "mps", True)
        cases.append(
            dict(
                id="torch_mps_fp32_416",
                runtime="PyTorch MPS (Apple GPU)",
                precision="FP32",
                size=416,
                fn=torch_mps_32,
                device="Apple MPS GPU",
            )
        )
        cases.append(
            dict(
                id="torch_mps_fp16_416",
                runtime="PyTorch MPS (Apple GPU)",
                precision="FP16",
                size=416,
                fn=torch_mps_16,
                device="Apple MPS GPU",
            )
        )
        cases.append(
            dict(
                id="torch_mps_fp32_640",
                runtime="PyTorch MPS (Apple GPU)",
                precision="FP32",
                size=640,
                fn=torch_mps_32,
                device="Apple MPS GPU",
            )
        )
        cases.append(
            dict(
                id="torch_mps_fp16_640",
                runtime="PyTorch MPS (Apple GPU)",
                precision="FP16",
                size=640,
                fn=torch_mps_16,
                device="Apple MPS GPU",
            )
        )

    # Warm up every case on its exact input size before timing.
    for case in cases:
        t0 = tensors[case["size"]][0]
        for _ in range(5):
            case["fn"](t0)

    times = [[] for _ in cases]
    n_cases = len(cases)
    for rep in range(args.repeats):
        for f_idx in range(len(frames)):
            shift = (rep * len(frames) + f_idx) % n_cases
            for j in range(n_cases):
                i = (j + shift) % n_cases
                ms = cases[i]["fn"](tensors[cases[i]["size"]][f_idx])
                times[i].append(ms)

    rows = []
    for case, ms in zip(cases, times, strict=True):
        p50 = round(float(np.median(ms)), 3)
        p95 = round(float(np.percentile(ms, 95)), 3)
        rows.append(
            dict(
                id=case["id"],
                runtime=case["runtime"],
                device=case["device"],
                precision=case["precision"],
                size=case["size"],
                calls=len(ms),
                p50_ms=p50,
                p95_ms=p95,
                fps=round(1000.0 / p50, 1),
            )
        )
        print(
            f"{case['runtime']:34s} | {case['precision']:4s} | {case['size']}px | "
            f"p50={p50:6.2f} ms | p95={p95:6.2f} ms | {1000.0 / p50:6.1f} FPS",
            flush=True,
        )

    report = dict(
        platform=platform.platform(),
        machine=platform.machine(),
        python=sys.version.split()[0],
        cuda_available=torch.cuda.is_available(),
        mps_available=torch.backends.mps.is_available(),
        versions={
            "torch": version("torch"),
            "onnxruntime": version("onnxruntime"),
            "ultralytics": version("ultralytics"),
        },
        frames_sha256=digest.hexdigest(),
        frames=len(frames),
        repeats=args.repeats,
        graph_sha256=hashlib.sha256(GRAPH.read_bytes()).hexdigest(),
        int8_sha256=hashlib.sha256(INT8_GRAPH.read_bytes()).hexdigest()
        if INT8_GRAPH.is_file()
        else None,
        note="Interleaved forward-pass timing excluding decode, letterbox resize and NMS. NVIDIA CUDA/TensorRT was not measured on this Apple Silicon host.",
        rows=rows,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", args.output, flush=True)


if __name__ == "__main__":
    main()
