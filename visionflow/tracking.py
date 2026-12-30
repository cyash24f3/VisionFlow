"""Greedy class-aware assignment and per-track line crossing state."""

from dataclasses import dataclass

Box = tuple[float, float, float, float]
MIN_IOU = 0.2
MAX_MISSING = 5


@dataclass
class Detection:
    box: Box
    label: str
    confidence: float


def iou(a: Box, b: Box) -> float:
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


@dataclass
class Track:
    detection: Detection
    last_seen: int
    side: int = 0

    def cross(self, line: float, band: float) -> str | None:
        x1, _, x2, _ = self.detection.box
        offset = (x1 + x2) / 2 - line
        if abs(offset) <= band:
            return None
        previous = self.side
        self.side = 1 if offset > 0 else -1
        if previous and previous != self.side:
            return "left_to_right" if self.side == 1 else "right_to_left"
        return None


class Tracker:
    def __init__(self, *, track_iou=MIN_IOU, max_missing=MAX_MISSING):
        self.track_iou = track_iou
        self.max_missing = max_missing
        self.active: dict[int, Track] = {}
        self.created = 0

    def update(self, frame: int, detections: list[Detection]) -> dict[int, Track]:
        self.active = {
            i: t for i, t in self.active.items() if frame - t.last_seen <= self.max_missing + 1
        }
        candidates = sorted(
            (-iou(t.detection.box, d.box), i, j)
            for i, t in self.active.items()
            for j, d in enumerate(detections)
            if t.detection.label == d.label
        )
        visible = {}
        taken = set()
        for neg_overlap, i, j in candidates:
            if -neg_overlap < self.track_iou:
                break
            if i in visible or j in taken:
                continue
            track = self.active[i]
            track.detection, track.last_seen = detections[j], frame
            visible[i] = track
            taken.add(j)
        for j, d in enumerate(detections):
            if j not in taken:
                self.created += 1
                self.active[self.created] = visible[self.created] = Track(d, frame)
        return visible
