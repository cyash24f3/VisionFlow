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
