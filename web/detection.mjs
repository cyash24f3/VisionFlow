// Port of visionflow/tracking.py and the postprocessing in detector.py.
export function iou(a, b) {
  const area = (x) => (x[2] - x[0]) * (x[3] - x[1]);
  const span = (i) =>
    Math.max(0, Math.min(a[i + 2], b[i + 2]) - Math.max(a[i], b[i]));
  const intersection = span(0) * span(1);
  return intersection / (area(a) + area(b) - intersection) || 0;
}
export function decode(
  { data, dims },
  config,
  { width, height, scale, left, top },
) {
  const labels = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    null,
    "bus",
    null,
    "truck",
  ];
  const n = dims[2],
    candidates = [];
  if (dims[0] !== 1 || dims[1] !== 84 || !n)
    throw Error("Unexpected YOLOv8 output shape.");
  const minScore = config.two_stage
    ? Math.min(0.05, config.confidence)
    : config.confidence;
  for (let i = 0; i < n; i++) {
    let cls = -1,
      score = minScore;
    for (let k = 0; k < 80; k++) {
      const prob = data[(4 + k) * n + i];
      if (prob > score) {
        score = prob;
        cls = k;
      }
    }
    const label = labels[cls];
    if (!label || !config.classes.includes(label)) continue;
    const x = data[i],
      y = data[n + i],
      w = data[2 * n + i] / 2,
      h = data[3 * n + i] / 2;
    candidates.push({ label, score, box: [x - w, y - h, x + w, y + h] });
  }
  const keep = [];
  for (const d of candidates.sort((a, b) => b.score - a.score)) {
    if (!keep.some((o) => o.label === d.label && iou(d.box, o.box) > 0.5))
      keep.push(d);
    if (keep.length === 100) break;
  }
  for (const d of keep) {
    d.box = d.box.map((v, i) =>
      Math.min(
        i % 2 ? height : width,
        Math.max(0, (v - (i % 2 ? top : left)) / scale),
      ),
    );
  }
  return keep;
}

// Exact minimum-cost bipartite matching (Hungarian / Jonker-Volgenant) with cost gate.
export function linearAssign(cost, limit) {
  const rows = cost.length;
  const cols = rows ? cost[0].length : 0;
  if (!rows || !cols)
    return {
      matches: [],
      unmatchedRows: Array.from({ length: rows }, (_, i) => i),
      unmatchedCols: Array.from({ length: cols }, (_, j) => j),
    };
  const transposed = rows > cols;
  const n = transposed ? cols : rows;
  const m = transposed ? rows : cols;
  const at = (i, j) => (transposed ? cost[j][i] : cost[i][j]);
  const u = new Float64Array(n + 1);
  const v = new Float64Array(m + 1);
  const p = new Int32Array(m + 1);
  const way = new Int32Array(m + 1);
  for (let i = 1; i <= n; i++) {
    p[0] = i;
    let j0 = 0;
    const minv = new Float64Array(m + 1).fill(Infinity);
    const used = new Uint8Array(m + 1);
    do {
      used[j0] = 1;
      const i0 = p[j0];
      let delta = Infinity;
      let j1 = 0;
      for (let j = 1; j <= m; j++) {
        if (!used[j]) {
          const cur = at(i0 - 1, j - 1) - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (let j = 0; j <= m; j++) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] !== 0);
    do {
      const j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 !== 0);
  }
  const matches = [],
    mr = new Set(),
    mc = new Set();
  for (let j = 1; j <= m; j++) {
    if (p[j] > 0) {
      const r = transposed ? j - 1 : p[j] - 1;
      const c = transposed ? p[j] - 1 : j - 1;
      if (cost[r][c] < limit) {
        matches.push([r, c]);
        mr.add(r);
        mc.add(c);
      }
    }
  }
  const unmatchedRows = [];
  for (let i = 0; i < rows; i++) if (!mr.has(i)) unmatchedRows.push(i);
  const unmatchedCols = [];
  for (let j = 0; j < cols; j++) if (!mc.has(j)) unmatchedCols.push(j);
  return { matches, unmatchedRows, unmatchedCols };
}

// 8-state decoupled constant-velocity Kalman filter matching KalmanBox in tracking.py.
class KalmanBox {
  constructor(box) {
    const z = KalmanBox.measure(box);
    this.mean = [z[0], z[1], z[2], z[3], 0, 0, 0, 0];
    const h = Math.max(z[3], 1);
    const std = [
      0.1 * h,
      0.1 * h,
      1e-2,
      0.1 * h,
      0.0625 * h,
      0.0625 * h,
      1e-5,
      0.0625 * h,
    ];
    // State decouples into 4 independent 2x2 position-velocity blocks: [p_i, v_i].
    this.p = [0, 1, 2, 3].map((i) => [
      std[i] * std[i],
      0,
      0,
      std[i + 4] * std[i + 4],
    ]);
  }
  static measure(box) {
    const w = Math.max(box[2] - box[0], 1e-3);
    const h = Math.max(box[3] - box[1], 1e-3);
    return [(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, w / h, h];
  }
  predict(missing = 0) {
    if (missing > 0) {
      this.mean[7] = 0;
      if (missing > 5) {
        this.mean[4] *= 0.9;
        this.mean[5] *= 0.9;
      }
    }
    if (this.mean[3] + this.mean[7] <= 0) this.mean[7] = 0;
    const h = Math.max(this.mean[3], 1);
    const qp = [0.05 * h, 0.05 * h, 1e-2, 0.05 * h];
    const qv = [0.00625 * h, 0.00625 * h, 1e-5, 0.00625 * h];
    for (let i = 0; i < 4; i++) {
      this.mean[i] += this.mean[i + 4];
      const [p00, p01, p10, p11] = this.p[i];
      this.p[i] = [
        p00 + p01 + p10 + p11 + qp[i] * qp[i],
        p01 + p11,
        p10 + p11,
        p11 + qv[i] * qv[i],
      ];
    }
    return this.box();
  }
  update(box) {
    const z = KalmanBox.measure(box);
    const h = Math.max(this.mean[3], 1);
    const r = [0.05 * h, 0.05 * h, 1e-1, 0.05 * h];
    for (let i = 0; i < 4; i++) {
      const [p00, p01, p10, p11] = this.p[i];
      const s = p00 + r[i] * r[i];
      const k0 = p00 / s;
      const k1 = p10 / s;
      const y = z[i] - this.mean[i];
      this.mean[i] += k0 * y;
      this.mean[i + 4] += k1 * y;
      this.p[i] = [
        (1 - k0) * p00,
        (1 - k0) * p01,
        p10 - k1 * p00,
        p11 - k1 * p01,
      ];
    }
  }
  box() {
    const [cx, cy, a] = this.mean;
    const h = Math.max(this.mean[3], 1);
    const w = Math.max(a * h, 1);
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2];
  }
}

export class Tracker {
  constructor({
    track_iou = 0.2,
    max_missing = 5,
    two_stage = false,
    confidence = 0.3,
    low_iou = 0.5,
  } = {}) {
    this.iouThreshold = track_iou;
    this.maxMissing = max_missing;
    this.twoStage = !!two_stage;
    this.highConf = confidence;
    this.lowConf = Math.min(0.05, confidence);
    this.lowIou = low_iou;
  }
  active = new Map();
  created = 0;
  update(frame, detections, line, band) {
    for (const [id, t] of this.active) {
      if (frame - t.last > this.maxMissing + 1) {
        this.active.delete(id);
      } else {
        t.pred = t.kf.predict(Math.max(0, frame - t.last - 1));
      }
    }
    const high = this.twoStage
      ? detections.filter((d) => (d.score ?? 1) >= this.highConf)
      : detections;
    const low = this.twoStage
      ? detections.filter(
          (d) => (d.score ?? 1) >= this.lowConf && (d.score ?? 1) < this.highConf,
        )
      : [];
    const trackIds = [...this.active.keys()];
    const visible = new Map();

    const commit = (id, d) => {
      const offset = (d.box[0] + d.box[2]) / 2 - line;
      const existing = this.active.get(id);
      const prev = existing?.side || 0;
      const side = Math.abs(offset) <= band ? prev : Math.sign(offset);
      const direction =
        prev && prev !== side
          ? side === 1
            ? "left_to_right"
            : "right_to_left"
          : null;
      const kf = existing ? existing.kf : new KalmanBox(d.box);
      if (existing) kf.update(d.box);
      const track = {
        ...d,
        id,
        last: frame,
        side,
        direction,
        kf,
        pred: d.box,
      };
      visible.set(id, track);
      this.active.set(id, track);
    };

    let unmatchedTracks = trackIds.map((_, i) => i);
    let unmatchedHigh = high.map((_, j) => j);

    // Stage 1: match active tracks against high-confidence detections via Kalman IoU.
    if (trackIds.length && high.length) {
      const cost = trackIds.map((tid) => {
        const t = this.active.get(tid);
        return high.map((d) => {
          if (d.label !== t.label) return 1;
          const ov = iou(t.pred, d.box);
          if (ov < this.iouThreshold) return 1;
          const score = this.twoStage ? ov * (d.score ?? 1) : ov;
          return 1 - score;
        });
      });
      const res = linearAssign(cost, 1 - 1e-6);
      for (const [ti, dj] of res.matches) commit(trackIds[ti], high[dj]);
      unmatchedTracks = res.unmatchedRows;
      unmatchedHigh = res.unmatchedCols;
    }

    // Stage 2: ByteTrack-style low-confidence recovery for recently tracked objects.
    if (this.twoStage && unmatchedTracks.length && low.length) {
      const cand = unmatchedTracks.filter(
        (ti) => frame - this.active.get(trackIds[ti]).last <= 1,
      );
      if (cand.length) {
        const cost = cand.map((ti) => {
          const t = this.active.get(trackIds[ti]);
          return low.map((d) => {
            if (d.label !== t.label) return 1;
            const ov = iou(t.pred, d.box);
            return ov >= this.lowIou ? 1 - ov : 1;
          });
        });
        const res = linearAssign(cost, 1 - 1e-6);
        for (const [ci, dj] of res.matches)
          commit(trackIds[cand[ci]], low[dj]);
      }
    }

    // Spawn new tracks only from unmatched high-confidence detections.
    for (const dj of unmatchedHigh) commit(++this.created, high[dj]);

    return [...visible.values()].map(
      ({ kf: _kf, pred: _pred, ...publicTrack }) => publicTrack,
    );
  }
}
