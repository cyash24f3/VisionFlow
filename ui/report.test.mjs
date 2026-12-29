import test from "node:test";
import assert from "node:assert/strict";
import { reconcile, eventCsv } from "./src/reconcile.ts";
import events from "./src/sample/events.json" with { type: "json" };
import metrics from "./src/sample/metrics.json" with { type: "json" };
test("check the event log independently of run metrics", () => {
  assert.ok(reconcile(events, metrics).matches);
  assert.ok(!reconcile(events.slice(1), metrics).matches);
  assert.ok(!reconcile([events[0], events[0]], metrics).matches);
  assert.ok(!reconcile(events, { ...metrics, right_to_left: 1 }).matches);
  assert.ok(
    reconcile([], { left_to_right: 0, right_to_left: 0, crossing_tracks: 0 })
      .matches,
  );
});
test("export selected frames with original precision", () => {
  assert.match(
    eventCsv(events.slice(1)),
    /107,7.133333,14,"car","right_to_left",0.66875\r\n$/,
  );
  assert.ok(!eventCsv([]).includes("undefined"));
});
