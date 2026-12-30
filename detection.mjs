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
  for (let i = 0; i < n; i++) {
    let cls = -1,
      score = config.confidence;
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
export class Tracker {
  constructor({ track_iou = 0.2, max_missing = 5 } = {}) {
    this.iouThreshold = track_iou;
    this.maxMissing = max_missing;
  }
  active = new Map();
  created = 0;
  update(frame, detections, line, band) {
    const pairs = [],
      visible = new Map(),
      used = new Set();
    for (const [id, t] of this.active) {
      if (frame - t.last > this.maxMissing + 1) {
        this.active.delete(id);
        continue;
      }
      detections.forEach((d, j) => {
        if (d.label !== t.label) return;
        const overlap = iou(t.box, d.box);
        if (overlap >= this.iouThreshold) pairs.push({ overlap, id, j });
      });
    }
    const assign = (id, j) => {
      const d = detections[j],
        offset = (d.box[0] + d.box[2]) / 2 - line;
      const prev = this.active.get(id)?.side || 0;
      const side = Math.abs(offset) <= band ? prev : Math.sign(offset);
      const direction =
        prev && prev !== side
          ? side === 1
            ? "left_to_right"
            : "right_to_left"
          : null;
      const track = { ...d, id, last: frame, side, direction };
      visible.set(id, track);
      this.active.set(id, track);
      used.add(j);
    };
    pairs.sort((a, b) => b.overlap - a.overlap || a.id - b.id || a.j - b.j);
    for (const { id, j } of pairs)
      if (!visible.has(id) && !used.has(j)) assign(id, j);
    detections.forEach((_, j) => {
      if (!used.has(j)) assign(++this.created, j);
    });
    return [...visible.values()];
  }
}
