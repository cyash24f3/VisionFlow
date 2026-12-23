import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
try {
  const p = await browser.newPage();
  p.setDefaultTimeout(90000);
  const button = (name) => p.getByRole("button", { name, exact: true });
  const run = () => button("Run Live Analysis").click();
  const model = "**/yolov8n.onnx";
  const assetRequests = [];
  p.on("request", (r) => {
    if (/\.wasm$|\.onnx$/.test(r.url()))
      assetRequests.push(r.url().split("/").pop());
  });
  await p.route(model, (r) => r.abort());
  await p.goto(process.env.APP_URL);
  await button("View Sample Results").click();
  await p
    .getByRole("heading", { name: "Precomputed sample results" })
    .waitFor();
  assert.equal(assetRequests.length, 0);
  await run();
  await p
    .getByRole("alert")
    .getByText(/Model download/)
    .waitFor();
  await p.unroute(model);
  await run();
  await p.getByText(/left in this stage/).waitFor();
  await button("Cancel").click();
  await button("Run Live Analysis").waitFor();
  assert.equal(await p.locator(".events").count(), 0);
  await p.reload();
  const broken = await p.evaluate(async () => {
    const c = await caches.open("visionflow-engine-v1");
    const items = await c.keys();
    const key = items.find((req) => req.url.includes(".onnx?"));
    const bytes = new Uint8Array(await (await c.match(key)).arrayBuffer());
    bytes[1] ^= 1;
    await c.put(key, new Response(bytes));
    return items.length;
  });
  assert.equal(broken, 2);
  assetRequests.length = 0;
  await run();
  await p.locator(".events").waitFor();
  assert.deepEqual(assetRequests, ["yolov8n.onnx"]);
  assert.equal(await p.locator(".events button").count(), 2);
  console.log(
    "Model failure, retry, cancellation and recovery from a corrupt cache passed.",
  );
} finally {
  await browser.close();
}
