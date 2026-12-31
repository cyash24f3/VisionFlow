"""Kalman-predicted, two-stage class-aware tracking and line-crossing state."""

from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[float, float, float, float]
MIN_IOU = 0.2
MAX_MISSING = 5


@dataclass
class Detection:
    box: Box
    label: str
    confidence: float


def iou(a: Box, b: Box) -> float:
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def appearance_histogram(frame: np.ndarray, box: Box) -> np.ndarray | None:
    """Extract a 72-d 3-zone HSV Hellinger descriptor for lightweight Re-ID."""
    h_img, w_img = frame.shape[:2]
    x1 = max(0, int(box[0]))
    y1 = max(0, int(box[1]))
    x2 = min(w_img, int(box[2]))
    y2 = min(h_img, int(box[3]))
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    dx = int((x2 - x1) * 0.15)
    crop = frame[y1:y2, x1 + dx : max(x1 + dx + 1, x2 - dx)]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    ch = crop.shape[0]
    parts = []
    for strip in (hsv[: ch // 3], hsv[ch // 3 : 2 * ch // 3], hsv[2 * ch // 3 :]):
        if strip.size == 0:
            parts.append(np.zeros(24, dtype=np.float32))
            continue
        h_hist = cv2.calcHist([strip], [0], None, [12], [0, 180]).ravel()
        s_hist = cv2.calcHist([strip], [1], None, [6], [0, 256]).ravel()
        v_hist = cv2.calcHist([strip], [2], None, [6], [0, 256]).ravel()
        parts.append(np.concatenate([h_hist, s_hist, v_hist]))
    vec = np.concatenate(parts).astype(np.float32)
    total = float(vec.sum())
    if total <= 1e-6:
        return None
    vec = np.sqrt(vec / total)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


def linear_assign(
    cost: np.ndarray, limit: float
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Exact minimum-cost bipartite matching (Hungarian / Jonker-Volgenant) with cost gate."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    transposed = rows > cols
    mat = cost.T if transposed else cost
    n, m = mat.shape
    u = np.zeros(n + 1, dtype=np.float64)
    v = np.zeros(m + 1, dtype=np.float64)
    p = np.zeros(m + 1, dtype=np.int64)
    way = np.zeros(m + 1, dtype=np.int64)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf, dtype=np.float64)
        used = np.zeros(m + 1, dtype=bool)
        row_vals = mat[i - 1]
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = np.inf
            j1 = 0
            r = mat[i0 - 1] if i0 != i else row_vals
            for j in range(1, m + 1):
                if not used[j]:
                    cur = r[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    matches: list[tuple[int, int]] = []
    matched_r: set[int] = set()
    matched_c: set[int] = set()
    for j in range(1, m + 1):
        if p[j] > 0:
            r_idx, c_idx = (j - 1, int(p[j] - 1)) if transposed else (int(p[j] - 1), j - 1)
            if cost[r_idx, c_idx] < limit:
                matches.append((r_idx, c_idx))
                matched_r.add(r_idx)
                matched_c.add(c_idx)
    unmatched_r = [i for i in range(rows) if i not in matched_r]
    unmatched_c = [j for j in range(cols) if j not in matched_c]
    return matches, unmatched_r, unmatched_c


class KalmanBox:
    """8-state constant-velocity Kalman filter over [cx, cy, aspect, height, vx, vy, va, vh]."""

    _F = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _F[_i, _i + 4] = 1.0
    _H = np.eye(4, 8, dtype=np.float64)

    def __init__(self, box: Box):
        cx, cy, a, h = self._measure(box)
        self.mean = np.array([cx, cy, a, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        std = [
            0.10 * h,
            0.10 * h,
            1e-2,
            0.10 * h,
            0.0625 * h,
            0.0625 * h,
            1e-5,
            0.0625 * h,
        ]
        self.cov = np.diag(np.square(std))

    @staticmethod
    def _measure(box: Box) -> tuple[float, float, float, float]:
        w = max(box[2] - box[0], 1e-3)
        h = max(box[3] - box[1], 1e-3)
        return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0, w / h, h

    def predict(self, missing: int = 0) -> Box:
        if missing > 0:
            self.mean[7] = 0.0
            if missing > 5:
                self.mean[4] *= 0.9
                self.mean[5] *= 0.9
        if self.mean[3] + self.mean[7] <= 0:
            self.mean[7] = 0.0
        h = max(self.mean[3], 1.0)
        q_std = [0.05 * h, 0.05 * h, 1e-2, 0.05 * h, 0.00625 * h, 0.00625 * h, 1e-5, 0.00625 * h]
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + np.diag(np.square(q_std))
        return self.box()

    def update(self, box: Box) -> None:
        z = np.array(self._measure(box), dtype=np.float64)
        h = max(self.mean[3], 1.0)
        r_mat = np.diag(np.square([0.05 * h, 0.05 * h, 1e-1, 0.05 * h]))
        s_mat = self._H @ self.cov @ self._H.T + r_mat
        gain = np.linalg.solve(s_mat, (self.cov @ self._H.T).T).T
        self.mean = self.mean + gain @ (z - self._H @ self.mean)
        self.cov = (np.eye(8) - gain @ self._H) @ self.cov

    def box(self) -> Box:
        cx, cy, a, h = self.mean[:4]
        h = max(h, 1.0)
        w = max(a * h, 1.0)
        return (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)


@dataclass
class Track:
    detection: Detection
    last_seen: int
    side: int = 0
    hits: int = 1
    kalman: KalmanBox | None = field(default=None, repr=False)
    predicted: Box | None = field(default=None, repr=False)
    feature: np.ndarray | None = field(default=None, repr=False)

    def __post_init__(self):
        if self.kalman is None:
            self.kalman = KalmanBox(self.detection.box)
        if self.predicted is None:
            self.predicted = self.detection.box

    def predict(self, frame: int) -> Box:
        if self.kalman is None:
            self.predicted = self.detection.box
            return self.predicted
        self.predicted = self.kalman.predict(missing=max(0, frame - self.last_seen - 1))
        return self.predicted

    def observe(self, detection: Detection, frame: int, feature: np.ndarray | None = None) -> None:
        if self.kalman is not None:
            self.kalman.update(detection.box)
        self.detection = detection
        self.last_seen = frame
        self.hits += 1
        if feature is not None:
            if self.feature is None:
                self.feature = feature
            else:
                blended = 0.85 * self.feature + 0.15 * feature
                norm = float(np.linalg.norm(blended))
                self.feature = blended / norm if norm > 1e-6 else self.feature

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
    """Kalman-predicted tracker with optional ByteTrack two-stage association and HSV Re-ID."""

    def __init__(
        self,
        *,
        track_iou: float = MIN_IOU,
        max_missing: int = MAX_MISSING,
        motion: bool = True,
        high_conf: float | None = None,
        low_conf: float | None = None,
        low_iou: float = 0.5,
        reid_thresh: float | None = None,
        fuse_score: bool = True,
    ):
        self.motion = motion
        self.track_iou = track_iou
        self.max_missing = max_missing
        self.high_conf = high_conf
        self.low_conf = low_conf
        self.low_iou = low_iou
        self.reid_thresh = reid_thresh
        self.fuse_score = fuse_score
        self.active: dict[int, Track] = {}
        self.created = 0

    def update(
        self, frame: int, detections: list[Detection], image: np.ndarray | None = None
    ) -> dict[int, Track]:
        self.active = {
            i: t for i, t in self.active.items() if frame - t.last_seen <= self.max_missing + 1
        }
        if not self.motion:
            return self._update_greedy(frame, detections)

        for track in self.active.values():
            track.predict(frame)

        two_stage = self.high_conf is not None and self.low_conf is not None
        if two_stage:
            high = [d for d in detections if d.confidence >= self.high_conf]
            low = [d for d in detections if self.low_conf <= d.confidence < self.high_conf]
        else:
            high = list(detections)
            low = []

        track_ids = list(self.active.keys())
        visible: dict[int, Track] = {}
        u_tracks = list(range(len(track_ids)))
        u_high = list(range(len(high)))

        # Stage 1: match active tracks with high-confidence detections via Kalman IoU.
        if track_ids and high:
            cost = np.ones((len(track_ids), len(high)), dtype=np.float64)
            for ti, tid in enumerate(track_ids):
                track = self.active[tid]
                ref_box = track.predicted or track.detection.box
                for dj, det in enumerate(high):
                    if track.detection.label != det.label:
                        continue
                    ov = iou(ref_box, det.box)
                    if ov >= self.track_iou:
                        score = ov * det.confidence if (two_stage and self.fuse_score) else ov
                        cost[ti, dj] = 1.0 - score
            matches, u_tracks, u_high = linear_assign(cost, 1.0 - 1e-6)
            for ti, dj in matches:
                tid = track_ids[ti]
                det = high[dj]
                feat = (
                    appearance_histogram(image, det.box)
                    if (self.reid_thresh is not None and image is not None)
                    else None
                )
                track = self.active[tid]
                track.observe(det, frame, feat)
                visible[tid] = track

        # Stage 2: ByteTrack-style low-confidence recovery for recently tracked objects.
        rem_tracks = list(u_tracks)
        if two_stage and u_tracks and low:
            cand = [ti for ti in u_tracks if frame - self.active[track_ids[ti]].last_seen <= 1]
            if cand:
                cost = np.ones((len(cand), len(low)), dtype=np.float64)
                for ci, ti in enumerate(cand):
                    track = self.active[track_ids[ti]]
                    ref_box = track.predicted or track.detection.box
                    for dj, det in enumerate(low):
                        if track.detection.label != det.label:
                            continue
                        ov = iou(ref_box, det.box)
                        if ov >= self.low_iou:
                            cost[ci, dj] = 1.0 - ov
                matches, _, _ = linear_assign(cost, 1.0 - 1e-6)
                matched_ti = set()
                for ci, dj in matches:
                    ti = cand[ci]
                    matched_ti.add(ti)
                    tid = track_ids[ti]
                    track = self.active[tid]
                    track.observe(low[dj], frame)
                    visible[tid] = track
                rem_tracks = [ti for ti in u_tracks if ti not in matched_ti]

        # Stage 3: optional appearance Re-ID recovery for occluded confirmed tracks.
        if self.reid_thresh is not None and image is not None and rem_tracks and u_high:
            lost = [
                ti
                for ti in rem_tracks
                if self.active[track_ids[ti]].hits >= 2
                and self.active[track_ids[ti]].feature is not None
            ]
            if lost:
                det_feats = {dj: appearance_histogram(image, high[dj].box) for dj in u_high}
                cost = np.ones((len(lost), len(u_high)), dtype=np.float64)
                for li, ti in enumerate(lost):
                    track = self.active[track_ids[ti]]
                    px1, py1, px2, py2 = track.predicted or track.detection.box
                    pcx, pcy = (px1 + px2) / 2.0, (py1 + py2) / 2.0
                    ph = max(py2 - py1, 1.0)
                    gap = frame - track.last_seen
                    max_dist = ph * (1.0 + 0.12 * min(gap, 20))
                    for ui, dj in enumerate(u_high):
                        det = high[dj]
                        feat = det_feats[dj]
                        if track.detection.label != det.label or feat is None:
                            continue
                        dx1, dy1, dx2, dy2 = det.box
                        dh = max(dy2 - dy1, 1.0)
                        if not (0.5 <= dh / ph <= 2.0):
                            continue
                        if np.hypot((dx1 + dx2) / 2.0 - pcx, (dy1 + dy2) / 2.0 - pcy) > max_dist:
                            continue
                        sim = float(np.dot(track.feature, feat))
                        if sim >= self.reid_thresh:
                            cost[li, ui] = 1.0 - sim
                matches, _, _ = linear_assign(cost, 1.0 - self.reid_thresh + 1e-6)
                matched_high = set()
                for li, ui in matches:
                    ti = lost[li]
                    dj = u_high[ui]
                    matched_high.add(dj)
                    tid = track_ids[ti]
                    track = self.active[tid]
                    track.observe(high[dj], frame, det_feats[dj])
                    visible[tid] = track
                u_high = [dj for dj in u_high if dj not in matched_high]

        # Spawn new tracks only from unmatched high-confidence detections.
        for dj in u_high:
            det = high[dj]
            self.created += 1
            feat = (
                appearance_histogram(image, det.box)
                if (self.reid_thresh is not None and image is not None)
                else None
            )
            track = Track(det, frame, feature=feat)
            self.active[self.created] = visible[self.created] = track

        return visible

    def _update_greedy(self, frame: int, detections: list[Detection]) -> dict[int, Track]:
        candidates = sorted(
            (
                (-iou(t.detection.box, d.box), i, j)
                for i, t in self.active.items()
                for j, d in enumerate(detections)
                if t.detection.label == d.label
            )
        )
        visible: dict[int, Track] = {}
        taken: set[int] = set()
        for neg_overlap, i, j in candidates:
            if -neg_overlap < self.track_iou:
                break
            if i in visible or j in taken:
                continue
            track = self.active[i]
            track.detection, track.last_seen = detections[j], frame
            track.hits += 1
            visible[i] = track
            taken.add(j)
        for j, d in enumerate(detections):
            if j not in taken:
                self.created += 1
                self.active[self.created] = visible[self.created] = Track(d, frame)
        return visible
