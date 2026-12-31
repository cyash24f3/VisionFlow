import { test } from "node:test";
import assert from "node:assert/strict";
import { Tracker, decode } from "./detection.mjs";
test("band, return, gap and class isolation", () => {
  const t = new Tracker();
  const step = (frame, x, label = "car") =>
    t.update(frame, [{ label, box: [x - 20, 0, x + 20, 10] }], 50, 6)[0];
  assert.equal(step(0, 40).direction, null);
  assert.equal(step(1, 56).direction, null);
  assert.equal(step(7, 57).direction, "left_to_right");
  assert.equal(step(8, 42).direction, "right_to_left");
  assert.equal(step(9, 57, "truck").direction, null);
  assert.equal(step(15, 57).direction, null);
});
test("NMS follows winning class, ignores excluded classes and undoes letterbox", () => {
  const data = new Float32Array(84 * 3);
  [50, 30, 20, 20].forEach((v, k) => data.fill(v, 3 * k, 3 * k + 3));
  data.fill(0.8, 6 * 3, 7 * 3);
  data[8 * 3 + 2] = 0.95;
  const boxes = decode(
    { data, dims: [1, 84, 3] },
    { confidence: 0.3, classes: ["car"] },
    { width: 200, height: 100, left: 0, top: 5, scale: 0.5 },
  );
  assert.deepEqual(
    boxes.map((b) => b.box),
    [[80, 30, 120, 70]],
  );
});
test("pedestrian settings keep a lower-overlap track after 12 missed frames", () => {
  const t = new Tracker({ track_iou: 0.1, max_missing: 12 });
  const step = (frame, x) =>
    t.update(frame, [{ label: "person", box: [x, 0, x + 20, 20] }], 18, 0)[0];
  assert.equal(step(0, 0).id, 1);
  assert.equal(step(13, 15).direction, "left_to_right");
  assert.equal(step(27, 15).id, 2);
});
test("kalman prediction bridges brief occlusion and two-stage recovers low-conf detections without spurious births", () => {
  const t = new Tracker({
    track_iou: 0.2,
    max_missing: 10,
    two_stage: true,
    confidence: 0.3,
  });
  // Establish rightward velocity of +4 px/frame.
  assert.equal(
    t.update(0, [{ label: "person", score: 0.8, box: [10, 0, 30, 40] }], 50, 2)[0]
      .id,
    1,
  );
  assert.equal(
    t.update(1, [{ label: "person", score: 0.8, box: [14, 0, 34, 40] }], 50, 2)[0]
      .id,
    1,
  );
  assert.equal(
    t.update(2, [{ label: "person", score: 0.8, box: [18, 0, 38, 40] }], 50, 2)[0]
      .id,
    1,
  );
  // Frame 3: target drops to low confidence (0.12) while a spurious low-conf detection appears elsewhere.
  const recovered = t.update(
    3,
    [
      { label: "person", score: 0.12, box: [22, 0, 42, 40] },
      { label: "person", score: 0.12, box: [200, 0, 220, 40] },
    ],
    50,
    2,
  );
  assert.equal(recovered.length, 1);
  assert.equal(recovered[0].id, 1);
  assert.equal(t.created, 1);
});
