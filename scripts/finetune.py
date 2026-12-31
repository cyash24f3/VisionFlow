"""Fine-tune YOLOv8n (backbone-frozen) on sequence-disjoint MOT17 pedestrians and evaluate on holdout + UCSD."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.mot import labels
from scripts.mot_metrics import Gates, Metrics, summarize
from scripts.thresholds import HOLDOUT, metadata
from scripts.ucsd import DIRECTIONS
from scripts.ucsd import annotations as ucsd_annotations
from scripts.ucsd import evaluate as ucsd_evaluate
from scripts.ucsd import summarize as ucsd_summarize
from visionflow import ROOT, WEIGHTS
from visionflow.cpu import GRAPH, CpuDetector
from visionflow.detector import Config
from visionflow.tracking import Detection, Tracker

TRAIN_SEQ = ("02", "04")
VAL_SEQ = ("09",)
STRIDE = 10
MIN_VISIBILITY = 0.25


def build(root: Path, out: Path, names: dict[int, str]):
    for sub in ("images", "labels"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
    manifest = {}
    for split, codes in (("train", TRAIN_SEQ), ("val", VAL_SEQ)):
        images, annotations = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True, exist_ok=True)
        annotations.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        frames = boxes = skipped_invisible = 0
        for code in codes:
            folder = root / f"MOT17-{code}-FRCNN"
            length, _, width = metadata(folder)
            truth = labels(folder / "gt/gt.txt", length)
            for frame in range(1, length + 1, STRIDE):
                path = folder / "img1" / f"{frame:06d}.jpg"
                data = path.read_bytes()
                h, w = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[:2]
                if w != width:
                    raise ValueError("Unexpected frame width")
                key = f"{code}-{frame:06d}"
                frame_boxes, frame_vis = truth[frame - 1]
                lines = []
                for tid, (x, y, r, b) in frame_boxes.items():
                    if frame_vis[tid] < MIN_VISIBILITY:
                        skipped_invisible += 1
                        continue
                    x, y, r, b = max(x, 0.0), max(y, 0.0), min(r, float(w)), min(b, float(h))
                    if x < r and y < b:
                        lines.append(
                            f"0 {(x + r) / (2 * w):.6f} {(y + b) / (2 * h):.6f} "
                            f"{(r - x) / w:.6f} {(b - y) / h:.6f}\n"
                        )
                text = "".join(lines)
                (images / f"{key}.jpg").write_bytes(data)
                (annotations / f"{key}.txt").write_text(text)
                digest.update(data)
                digest.update(text.encode())
                frames += 1
                boxes += len(lines)
        manifest[split] = dict(
            sequences=list(codes),
            stride=STRIDE,
            min_visibility=MIN_VISIBILITY,
            frames=frames,
            boxes=boxes,
            skipped_below_visibility=skipped_invisible,
            sha256=digest.hexdigest(),
        )
    # Keep the 80-class COCO head layout so ONNX output stays [1, 84, N] (drop-in for CpuDetector).
    config = out / "dataset.yaml"
    config.write_text(
        json.dumps(
            dict(
                path=str(out),
                train="images/train",
                val="images/val",
                names=list(names.values()),
            ),
            indent=2,
        )
    )
    return config, manifest


def export_graph(weights: Path, dest: Path) -> Path:
    from ultralytics import YOLO

    exported = Path(
        YOLO(str(weights)).export(format="onnx", dynamic=True, opset=17, simplify=False)
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, dest)
    return dest


def predict_sequences(
    train: Path, codes: tuple[str, ...], graph: Path, cache_path: Path, size: int = 640
):
    graph_hash = hashlib.sha256(graph.read_bytes()).hexdigest()
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if (
            cached.get("graph") == graph_hash
            and cached.get("size") == size
            and set(codes).issubset(cached.get("sequences", {}))
        ):
            return cached
    detector = CpuDetector()
    if graph.resolve() != GRAPH.resolve():
        detector._load(graph)
    config = Config(size=size, classes=["person"], confidence=0.05)
    sequences = {}
    for code in codes:
        folder = train / f"MOT17-{code}-FRCNN"
        count, _, _ = metadata(folder)
        digest = hashlib.sha256()
        rows = []
        print(f"Predicting MOT17-{code} with {graph.name} @ {size}px...", flush=True)
        for index in range(1, count + 1):
            data = (folder / "img1" / f"{index:06d}.jpg").read_bytes()
            digest.update(data)
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            rows.append([[*d.box, d.confidence] for d in detector(frame, config)])
        sequences[code] = dict(images=digest.hexdigest(), rows=rows)
    payload = dict(graph=graph_hash, size=size, sequences=sequences)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload))
    return payload


def score_sequences(train: Path, codes: tuple[str, ...], predictions: dict, profile: dict):
    per_seq = {}
    for code in codes:
        folder = train / f"MOT17-{code}-FRCNN"
        count, fps, width = metadata(folder)
        truth_all = labels(folder / "gt/gt.txt", count)
        rows = predictions["sequences"][code]["rows"]
        tracker = Tracker(
            motion=profile.get("motion", True),
            track_iou=profile["track_iou"],
            max_missing=profile["max_missing"],
            high_conf=profile.get("high_conf"),
            low_conf=profile.get("low_conf"),
            low_iou=profile.get("low_iou", 0.5),
        )
        reference, predicted = Gates(round(width / 2), fps), Gates(round(width / 2), fps)
        metrics = Metrics()
        min_conf = profile["confidence"]
        for index, (row, (truth, vis)) in enumerate(zip(rows, truth_all, strict=True), 1):
            dets = [Detection(tuple(d[:4]), "person", d[4]) for d in row if d[4] > min_conf]
            visible = {k: t.detection.box for k, t in tracker.update(index, dets).items()}
            metrics.update(truth, visible, vis)
            reference.update(index, truth)
            predicted.update(index, visible)
        per_seq[code] = metrics.finish(reference.events, predicted.events)
    return dict(profile=profile, **summarize(list(per_seq.values())), sequences=per_seq)


def calibrate_on_val(train: Path, val_preds: dict) -> dict:
    """Select the two-stage confidence pair strictly on validation sequence MOT17-09."""
    candidates = [
        (hc, lc) for hc in (0.45, 0.50, 0.55, 0.60, 0.65) for lc in (0.20, 0.25, 0.30) if lc < hc
    ]
    best_profile = None
    best_score = (-1.0, -1.0)
    for hc, lc in candidates:
        prof = dict(
            size=640,
            confidence=lc,
            high_conf=hc,
            low_conf=lc,
            track_iou=0.20,
            low_iou=0.50,
            max_missing=30,
            motion=True,
        )
        row = score_sequences(train, VAL_SEQ, val_preds, prof)
        key = (row["f1"] + row["idf1"], row["recall"])
        if key > best_score:
            best_score = key
            best_profile = prof
    return best_profile


def evaluate_ucsd_graph(ucsd_video: Path, ucsd_labels: Path, graph: Path, profile: dict):
    truth = ucsd_annotations(ucsd_labels)
    detector = CpuDetector()
    if graph.resolve() != GRAPH.resolve():
        detector._load(graph)
    config = Config(size=profile["size"], confidence=profile["confidence"], classes=["person"])
    tracker = Tracker(
        motion=profile.get("motion", True),
        track_iou=profile["track_iou"],
        max_missing=profile["max_missing"],
        high_conf=profile.get("high_conf"),
        low_conf=profile.get("low_conf"),
        low_iou=profile.get("low_iou", 0.5),
    )
    digest = hashlib.sha256()
    events = []
    for index in range(2000):
        clip = f"vidf1_33_{index // 200:03d}"
        data = (ucsd_video / f"{clip}.y" / f"{clip}_f{index % 200 + 1:03d}.png").read_bytes()
        digest.update(data)
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        for track in tracker.update(index, detector(frame, config)).values():
            if direction := track.cross(99, config.band):
                events.append({"time_s": index / 10, "direction": direction, "class": "person"})
    by_direction = {
        d: ucsd_summarize(
            [e for e in events if e["direction"] == d], [e for e in truth if e["direction"] == d]
        )
        for d in DIRECTIONS
    }
    return dict(
        profile=profile,
        images=digest.hexdigest(),
        predicted=len(events),
        **ucsd_summarize(events, truth),
        directions=by_direction,
    )


def main():
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/pedestrian-frozen")
    parser.add_argument("--report", type=Path, default=ROOT / "ui/src/finetune.json")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--ucsd-video", type=Path, default=None)
    parser.add_argument("--ucsd-labels", type=Path, default=None)
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    best_pt = out / "run/weights/best.pt"
    if args.skip_train and best_pt.is_file():
        if (out / "manifest.json").is_file():
            manifest = json.loads((out / "manifest.json").read_text())
        else:
            _, manifest = build(args.train, out, model.names)
            (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    else:
        config, manifest = build(args.train, out, model.names)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if (out / "run").exists():
            shutil.rmtree(out / "run")
        model.train(
            data=str(config),
            project=str(out),
            name="run",
            device=args.device,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=8,
            workers=0,
            freeze=10,
            optimizer="AdamW",
            lr0=0.00015,
            lrf=0.01,
            cos_lr=True,
            warmup_epochs=1,
            weight_decay=0.001,
            seed=42,
            amp=False,
            plots=False,
            mosaic=0.7,
            close_mosaic=2,
            scale=0.6,
            hsv_v=0.5,
            verbose=False,
        )

    tuned_onnx = out / "yolov8n-pedestrian-frozen.onnx"
    if not tuned_onnx.is_file():
        tuned_onnx = export_graph(best_pt, tuned_onnx)

    # Calibrate tuned confidence strictly on validation sequence MOT17-09.
    val_preds = predict_sequences(args.train, VAL_SEQ, tuned_onnx, out / "val-preds.json", size=640)
    tuned_2stage = calibrate_on_val(args.train, val_preds)
    print("Calibrated tuned 2-stage profile on MOT17-09:", tuned_2stage, flush=True)

    tuned_preds = predict_sequences(
        args.train, HOLDOUT, tuned_onnx, out / "holdout-preds.json", size=640
    )

    # Load baseline cached 640px holdout predictions from the published MOT17 cache.
    base_cache = ROOT / ".cache/mot-cache"
    base_preds = {
        "graph": hashlib.sha256(GRAPH.read_bytes()).hexdigest(),
        "size": 640,
        "sequences": {},
    }
    for code in HOLDOUT:
        data = json.loads((base_cache / f"MOT17-{code}-FRCNN.json").read_text())
        base_preds["sequences"][code] = dict(
            images=data["images"], rows=[r["640"] for r in data["rows"]]
        )

    base_profiles = {
        "preset_greedy": dict(
            size=640, confidence=0.10, track_iou=0.10, max_missing=12, motion=False
        ),
        "kalman_two_stage": dict(
            size=640,
            confidence=0.05,
            high_conf=0.25,
            low_conf=0.05,
            track_iou=0.20,
            low_iou=0.50,
            max_missing=30,
            motion=True,
        ),
    }
    tuned_profiles = {
        "kalman_high_recall": dict(
            size=640, confidence=0.35, track_iou=0.20, max_missing=12, motion=True
        ),
        "kalman_two_stage": tuned_2stage,
    }

    holdout = {
        "base": {
            name: score_sequences(args.train, HOLDOUT, base_preds, prof)
            for name, prof in base_profiles.items()
        },
        "tuned": {
            name: score_sequences(args.train, HOLDOUT, tuned_preds, prof)
            for name, prof in tuned_profiles.items()
        },
    }
    for label, group in holdout.items():
        for name, row in group.items():
            print(
                f"HOLDOUT {label:5s} {name:18s} | P={row['precision'] * 100:5.1f} "
                f"R={row['recall'] * 100:5.1f} F1={row['f1'] * 100:5.1f} "
                f"IDF1={row['idf1'] * 100:5.1f} OccR={row['occluded_recall'] * 100:5.1f} "
                f"CrowdR={row['crowded_recall'] * 100:5.1f} EvF1={row['event_f1'] * 100:5.1f} "
                f"MAE={row['count_mae']:5.2f}",
                flush=True,
            )

    ucsd_out = None
    if args.ucsd_video and args.ucsd_labels:
        ucsd_out = {
            "base_greedy": ucsd_evaluate(
                args.ucsd_video,
                dict(size=640, confidence=0.10, track_iou=0.10, max_missing=12),
                ucsd_annotations(args.ucsd_labels),
            ),
            "base_kalman_2stage": evaluate_ucsd_graph(
                args.ucsd_video, args.ucsd_labels, GRAPH, base_profiles["kalman_two_stage"]
            ),
            "tuned_kalman_2stage": evaluate_ucsd_graph(
                args.ucsd_video, args.ucsd_labels, tuned_onnx, tuned_2stage
            ),
        }
        for name, row in ucsd_out.items():
            print(
                f"UCSD {name:20s} | Pred={row['predicted']:3d} Matched={row['matched']:3d}/150 "
                f"Missed={row['missed']:2d} Extra={row['extra']:2d} "
                f"F1={row['f1'] * 100:5.1f} Err={row['absolute_counting_error']}",
                flush=True,
            )

    report = dict(
        dataset=manifest,
        holdout_sequences=list(HOLDOUT),
        training=dict(
            epochs=args.epochs,
            imgsz=args.imgsz,
            device=args.device,
            optimizer="AdamW",
            lr0=0.00015,
            freeze=10,
            seed=42,
            calibrated_profile=tuned_2stage,
        ),
        weights=dict(
            base_onnx_sha256=hashlib.sha256(GRAPH.read_bytes()).hexdigest(),
            tuned_pt_sha256=hashlib.sha256(best_pt.read_bytes()).hexdigest(),
            tuned_onnx_sha256=hashlib.sha256(tuned_onnx.read_bytes()).hexdigest(),
            tuned_onnx_bytes=tuned_onnx.stat().st_size,
        ),
        holdout=holdout,
        ucsd=ucsd_out,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Wrote", args.report, flush=True)


if __name__ == "__main__":
    main()
