"""Rotate detector order on identical frames. Profile operators outside timed runs."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnxruntime as ort

from scripts.mot import CASES, SEQUENCES
from visionflow.cpu import GRAPH, CpuDetector, prepare
from visionflow.detector import Config


def convolutions(path, tensor):
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    options.enable_profiling = True
    with TemporaryDirectory() as folder:
        options.profile_file_prefix = str(Path(folder) / "trace")
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        session.run(None, {"images": tensor})
        records = json.loads(Path(session.end_profiling()).read_text())
        counts = Counter()
        for record in records:
            args = record.get("args", {})
            if "Conv" in args.get("op_name", "") and args.get("input_type_shape"):
                counts[args["op_name"] + " / " + next(iter(args["input_type_shape"][0]))] += 1
        return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    args = parser.parse_args()
    cases = [(name, size) for name, size, light in CASES if light == 1]
    detectors = []
    for model, _ in cases:
        d = CpuDetector()
        if model != "yolov8n":
            d._load(GRAPH.with_name(model + ".onnx"))
        detectors.append(d)
    times = [[] for _ in cases]
    n = len(cases)
    for seq in SEQUENCES:
        for index in range(1, 251, 25):
            frame = cv2.imread(str(args.train / seq / "img1" / f"{index:06d}.jpg"))
            if frame is None:
                raise ValueError("Missing frame")
            if not times[0]:
                for i, (_, size) in enumerate(cases):
                    for _ in range(5):
                        detectors[i](frame, Config(size=size))
            for shift in range(n):
                for j in range(n):
                    i = (j + shift) % n
                    detectors[i](frame, Config(size=cases[i][1], classes=["person"]))
                    times[i].append(detectors[i].inference_ms)
    rows = []
    for (model, size), ms in zip(cases, times, strict=True):
        rows.append(
            {
                "model": model,
                "size": size,
                "calls": len(ms),
                "p50_ms": round(float(np.median(ms)), 3),
                "p95_ms": round(float(np.percentile(ms, 95)), 3),
                "operators": convolutions(
                    GRAPH.with_name(model + ".onnx"), prepare(frame, size)[0]
                ),
            }
        )
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
