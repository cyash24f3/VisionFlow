"""Independent human labels, shared by the web UI, CLI and saved benchmarks."""

import argparse
import csv
import io
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .detector import CLASSES, Label

RULE = (
    "Same class and direction within 1.000 s inclusive. Sort all candidate pairs by "
    "absolute microsecond difference, prediction row, then label row. Consume each row once."
)
HEADER = ["time_s", "direction", "class"]
MAX_LABELS = 500


class Annotation(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    time_s: float = Field(ge=0, le=30)
    direction: Literal["left_to_right", "right_to_left"]
    category: Label = Field(alias="class")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    input_sha256: str = Field(pattern="^[a-f0-9]{64}$")
    line: float = Field(ge=0.05, le=0.95)
    band: int = Field(ge=0, le=80)
    classes: list[Label] = Field(min_length=1, max_length=6)
    reviewed: Literal[True]
    labels: list[Annotation] = Field(max_length=MAX_LABELS)


def read_labels(text: str) -> list[dict]:
    reader = csv.DictReader(io.StringIO(text.removeprefix("\ufeff")), strict=True)
    rows = []
    try:
        if reader.fieldnames != HEADER:
            raise ValueError("Expected CSV header time_s,direction,class")
        for row in reader:
            if len(rows) >= MAX_LABELS:
                raise ValueError(f"At most {MAX_LABELS} labels per clip.")
            rows.append(Annotation.model_validate(row).model_dump(by_alias=True))
    except (csv.Error, ValidationError) as exc:
        raise ValueError(
            f"Invalid CSV row {reader.line_num}. Check time, direction and class."
        ) from exc
    return rows


def score(predictions, labels):
    def micros(row):
        value = float(row["time_s"])
        if (
            not math.isfinite(value)
            or value < 0
            or row["class"] not in CLASSES
            or row["direction"] not in ("left_to_right", "right_to_left")
        ):
            raise ValueError("Invalid crossing row.")
        return round(value * 1_000_000)

    predicted = [micros(row) for row in predictions]
    actual = [micros(row) for row in labels]
    candidates = []
    for i, p in enumerate(predictions):
        for j, truth in enumerate(labels):
            delta = abs(predicted[i] - actual[j])
            if (
                delta <= 1_000_000
                and p["class"] == truth["class"]
                and p["direction"] == truth["direction"]
            ):
                candidates.append((delta, i, j))
                if len(candidates) > 500_000:
                    raise ValueError("Too many competing matches. Use a shorter clip.")
    used_p, used_l = set(), set()
    matches = []
    for delta, i, j in sorted(candidates):
        if i not in used_p and j not in used_l:
            used_p.add(i)
            used_l.add(j)
            matches.append({"prediction": i, "label": j, "delta_s": delta / 1e6})
    tp, n, m = len(matches), len(predictions), len(labels)
    return {
        "rule": RULE,
        "matched": tp,
        "missed": m - tp,
        "extra": n - tp,
        "true_positives": tp,
        "false_positives": n - tp,
        "false_negatives": m - tp,
        "absolute_counting_error": abs(n - m),
        "precision": tp / n if n else None,
        "recall": tp / m if m else None,
        "f1": 2 * tp / (n + m) if n + m else None,
        "pairs": matches,
        "missed_rows": sorted(set(range(m)) - used_l),
        "extra_rows": sorted(set(range(n)) - used_p),
    }


def evaluate(metrics, events, labels, reviewed_empty=False):
    config = metrics["config"]
    result = {k: metrics[k] for k in ("config", "input_sha256", "backend")}
    if not labels and not reviewed_empty:
        return {**result, "accuracy": "Accuracy not evaluated"}
    duration = metrics["frames_processed"] / metrics["source"]["fps"]
    for i, row in enumerate(labels, 1):
        if row["time_s"] >= duration or row["class"] not in config["classes"]:
            raise ValueError(f"Label {i} falls outside the clip or selected classes.")
    return {**result, **score(events, labels)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="Run directory or benchmark trial JSON")
    parser.add_argument("labels", type=Path)
    parser.add_argument(
        "--reviewed-empty", action="store_true", help="Confirm manual review found no events."
    )
    args = parser.parse_args()
    try:
        labels = read_labels(args.labels.read_text(encoding="utf-8"))
        if args.run.is_file():
            record = json.loads(args.run.read_text())
            metrics, events = record["metrics"], record["events"]
        else:
            metrics = json.loads((args.run / "metrics.json").read_text())
            events = json.loads((args.run / "events.json").read_text())
        result = evaluate(metrics, events, labels, args.reviewed_empty)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
