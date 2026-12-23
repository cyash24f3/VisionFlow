"""Rotating three-size CPU benchmark, one fresh interpreter per measurement."""

import argparse
import hashlib
import json
import platform
import resource
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from visionflow import ROOT, WEIGHTS
from visionflow.detector import Config, Detector
from visionflow.pipeline import process
from visionflow.score import evaluate, read_labels

SIZES = (320, 416, 640)
MEASURES = (
    "processing_fps",
    "processing_s",
    "inference_p50_ms",
    "inference_p95_ms",
    "detector_p50_ms",
    "detector_p95_ms",
    "peak_rss_mib",
    "crossings",
)


def trial(path, output, size, backend):
    import numpy as np
    import torch

    detector = Detector(backend)
    with TemporaryDirectory() as tmp:
        metrics = process(path, Path(tmp), Config(size=size), detector)
        events = json.loads((Path(tmp) / "events.json").read_text())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    metrics["peak_rss_mib"] = round(peak / (1024**2 if sys.platform == "darwin" else 1024), 2)
    metrics["weights_sha256"] = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    predictor = detector.model.predictor
    source = metrics["source"]
    probe = np.zeros((source["height"], source["width"], 3), dtype=np.uint8)
    # Inspect the configured preprocessor outside the timed run.
    tensor = predictor.preprocess([probe])
    metrics["tensor_shape"] = list(tensor.shape)
    metrics["dtype"] = str(tensor.dtype)
    metrics["intra_op_threads"] = torch.get_num_threads()
    metrics["runtime"] = predictor.model.format
    if backend == "onnx":
        session = predictor.model.backend.session
        metrics["providers"] = session.get_providers()
        metrics["intra_op_threads"] = session.get_session_options().intra_op_num_threads
        metrics["graph_sha256"] = hashlib.sha256(
            WEIGHTS.with_suffix(".onnx").read_bytes()
        ).hexdigest()
    output.write_text(json.dumps({"metrics": metrics, "events": events}, indent=2) + "\n")


def summarize(folder, labels=None, reviewed_empty=False):
    records = {
        path.stem: json.loads(path.read_text()) for path in sorted(folder.glob("[123]-*.json"))
    }
    if len(records) != 9:
        raise ValueError("Expected nine complete trials.")
    first = next(iter(records.values()))["metrics"]
    summary = {"input_sha256": first["input_sha256"], "backend": first["backend"], "medians": {}}
    for size in SIZES:
        group = [records[f"{i}-{size}"]["metrics"] for i in (1, 2, 3)]
        for row in group:
            if any(
                row[k] != first[k]
                for k in ("input_sha256", "backend", "frames_processed", "weights_sha256")
            ) or row["config"] != {**first["config"], "size": size}:
                raise ValueError("Trials differ in input, model or settings.")
        summary["medians"][size] = {k: median(row[k] for row in group) for k in MEASURES}
        summary["medians"][size]["counts"] = [row["crossings"] for row in group]
    if labels or reviewed_empty:
        summary["accuracy"] = {
            key: evaluate(r["metrics"], r["events"], labels or [], reviewed_empty)
            for key, r in records.items()
        }
    else:
        summary["accuracy"] = "Accuracy not evaluated"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--video", type=Path, default=ROOT / "samples/ljubljana.mp4")
    parser.add_argument(
        "--labels", type=Path, help="Score saved trials without running inference again"
    )
    parser.add_argument("--reviewed-empty", action="store_true")
    parser.add_argument("--trial", type=int, choices=SIZES, help=argparse.SUPPRESS)
    parser.add_argument(
        "--paired", action="store_true", help="Interleave PyTorch and ONNX Runtime on the same CPU"
    )
    parser.add_argument(
        "--backend", choices=["torch", "onnx"], default="torch", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if args.trial:
        trial(args.video, args.output, args.trial, args.backend)
        return
    if args.labels:
        rows = read_labels(args.labels.read_text(encoding="utf-8"))
        report = summarize(args.output, rows, args.reviewed_empty)
        if report["input_sha256"] != hashlib.sha256(args.video.read_bytes()).hexdigest():
            parser.error("Provide the original benchmark video.")
        print(json.dumps(report, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    env = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("ultralytics", "torch", "opencv-python", "numpy")},
        "trial_order": [],
    }
    runtimes = ["torch", "onnx"] if args.paired else ["torch"]
    folders = {name: args.output / name if args.paired else args.output for name in runtimes}
    if args.paired:
        for folder in folders.values():
            folder.mkdir()
        env["packages"].update({p: version(p) for p in ("onnx", "onnxruntime")})
    for i in range(3):
        for j, size in enumerate(SIZES[i:] + SIZES[:i]):
            pair = []
            for backend in runtimes if (i + j) % 2 == 0 else runtimes[::-1]:
                path = folders[backend] / f"{i + 1}-{size}.json"
                env["trial_order"].append(str(path.relative_to(args.output).with_suffix("")))
                print("Running", path, flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.extended",
                        str(path),
                        "--video",
                        str(args.video),
                        "--trial",
                        str(size),
                        "--backend",
                        backend,
                    ],
                    check=True,
                )
                pair.append(json.loads(path.read_text())["metrics"])
            if args.paired:
                for key in (
                    "input_sha256",
                    "weights_sha256",
                    "config",
                    "frames_processed",
                    "tensor_shape",
                    "dtype",
                    "intra_op_threads",
                    "output",
                ):
                    if pair[0][key] != pair[1][key]:
                        raise ValueError(f"Runtime settings differ for {key}")
    if args.paired:
        report = {**env, **{k: summarize(folder) for k, folder in folders.items()}}
    else:
        report = {**env, **summarize(args.output)}
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
