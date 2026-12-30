"""Pedestrian detection, global ID matching and crossing scores for one sequence."""

from collections import Counter
from dataclasses import dataclass, field

import lap
import numpy as np

from visionflow.score import score
from visionflow.tracking import Box, Detection, Track

IOU = 0.5


def overlaps(truth: list[Box], predicted: list[Box]) -> np.ndarray:
    a = np.asarray(truth, dtype=float).reshape(-1, 1, 4)
    b = np.asarray(predicted, dtype=float).reshape(1, -1, 4)
    extent = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    intersection = np.maximum(extent, 0).prod(axis=-1)
    area_a = (a[..., 2:] - a[..., :2]).prod(axis=-1)
    area_b = (b[..., 2:] - b[..., :2]).prod(axis=-1)
    return intersection / np.maximum(area_a + area_b - intersection, 1e-9)


def maximum(weights):
    if not weights.size:
        return []
    _, columns, _ = lap.lapjv(-weights.astype(float), extend_cost=True)
    return [(i, int(j)) for i, j in enumerate(columns) if j >= 0 and weights[i, j] > 0]


def match(matrix):
    # One more eligible match outweighs any possible sum of tie-breaking IoUs.
    return maximum(np.where(matrix >= IOU, min(matrix.shape) + 1 + matrix, 0))


def identity_tp(pairs):
    # Each edge counts ALL overlapping frames for a trajectory pair. Performing
    # per-frame assignment first would incorrectly discard competing identities.
    rows = {k: i for i, k in enumerate(sorted({a for a, _ in pairs}))}
    cols = {k: i for i, k in enumerate(sorted({b for _, b in pairs}))}
    counts = np.zeros((len(rows), len(cols)), dtype=int)
    for (a, b), n in pairs.items():
        counts[rows[a], cols[b]] = n
    return sum(int(counts[i, j]) for i, j in maximum(counts))


@dataclass
class Gates:
    line: int
    fps: float
    states: dict[int, Track] = field(default_factory=dict)
    events: list = field(default_factory=list)

    def update(self, frame, boxes):
        for key, box in boxes.items():
            d = Detection(box, "person", 1)
            track = self.states.setdefault(key, Track(d, frame))
            track.detection = d
            if direction := track.cross(self.line, 6):
                self.events.append(
                    {"time_s": (frame - 1) / self.fps, "direction": direction, "class": "person"}
                )


@dataclass
class Metrics:
    totals: Counter = field(default_factory=Counter)
    pairs: Counter = field(default_factory=Counter)

    def update(self, truth, predicted, visibility):
        matrix = overlaps(list(truth.values()), list(predicted.values()))
        gt, ids = list(truth), list(predicted)
        for i, j in zip(*np.nonzero(matrix >= IOU), strict=True):
            self.pairs[gt[i], ids[j]] += 1
        matches = match(matrix)
        self.totals.update(gt=len(gt), pred=len(ids), tp=len(matches))
        for key, condition in (("occluded", lambda v: v < 0.5), ("visible", lambda v: v >= 0.5)):
            self.totals[key + "_gt"] += sum(condition(visibility[t]) for t in gt)
            self.totals[key + "_tp"] += sum(condition(visibility[gt[i]]) for i, _ in matches)
        if len(gt) >= 30:
            self.totals.update(crowded_gt=len(gt), crowded_tp=len(matches), crowded_frames=1)

    def finish(self, labels, events):
        counts = self.totals.copy()
        counts["idtp"] = identity_tp(self.pairs)
        comparison = score(events, labels)
        counts.update(
            crossings=len(events),
            actual=len(labels),
            matched=comparison["matched"],
            abs_error=comparison["absolute_counting_error"],
        )
        return dict(counts)


def ratio(a, b):
    return round(a / b, 6) if b else None


def summarize(rows):
    totals = Counter()
    for row in rows:
        totals.update(row)
    n, m, tp = totals["gt"], totals["pred"], totals["tp"]
    return {
        **totals,
        "fp": m - tp,
        "fn": n - tp,
        "precision": ratio(tp, m),
        "recall": ratio(tp, n),
        "f1": ratio(2 * tp, n + m),
        "idf1": ratio(2 * totals["idtp"], n + m),
        "event_f1": ratio(2 * totals["matched"], totals["actual"] + totals["crossings"]),
        "count_mae": ratio(totals["abs_error"], len(rows)),
        **{
            k + "_recall": ratio(totals[k + "_tp"], totals[k + "_gt"])
            for k in ("visible", "occluded", "crowded")
        },
    }
