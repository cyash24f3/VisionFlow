import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

const url = process.env.QUEUE_URL;
assert(url, "Set QUEUE_URL to a disposable queue instance");
const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN,
  channel: "chromium",
});
const page = await browser.newPage({
  httpCredentials: {
    username: process.env.VISIONFLOW_QUEUE_USER,
    password: process.env.VISIONFLOW_QUEUE_TOKEN,
  },
  viewport: { width: 1280, height: 800 },
});
const ids = [];
const errors = [];
let frames = 0;
page.on("pageerror", (e) => errors.push(e.message));
page.on("websocket", (socket) => socket.on("framereceived", () => frames++));
const button = (name) => page.getByRole("button", { name, exact: true });
async function submit() {
  const response = page.waitForResponse(
    (r) => r.url().endsWith("/api/runs") && r.request().method() === "POST",
  );
  await button("Analyze video").click();
  const { id } = await (await response).json();
  ids.push(id);
  return id;
}
try {
  await page.goto(url);
  await page.getByText("Queue online").waitFor();
  const first = await submit();
  await button("Run in background").click();
  const second = await submit();
  await button("Cancel").click();
  await button("Analyze video").waitFor();
  const status = (id) =>
    page.request
      .get(new URL("/api/runs/" + id, url).href)
      .then((r) => r.json());
  assert.equal((await status(second)).status, "cancelled");
  await button("Run history").click();
  await page
    .locator(".history .row")
    .filter({ hasText: /processing|complete|queued/ })
    .first()
    .getByRole("button")
    .first()
    .click();
  await page.locator(".events button").first().waitFor({ timeout: 180000 });
  assert.equal((await status(first)).status, "complete");
  assert.equal(await page.locator(".events button").count(), 2);
  assert(frames >= 2);
  // A valid MP4 free box pushes the sample over the 4 MiB chunk boundary.
  const sample = await readFile(
    new URL("../samples/ljubljana.mp4", import.meta.url),
  );
  const padding = Buffer.alloc(3 * 1024 ** 2);
  padding.writeUInt32BE(padding.length);
  padding.write("free", 4);
  const file = {
    name: "resume.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.concat([sample, padding]),
  };
  const select = async () =>
    page
      .locator('input[type=file][aria-label="Upload a clip"]')
      .setInputFiles(file);
  await select();
  const interrupted = page.waitForEvent("requestfailed", (req) =>
    req.url().endsWith("/parts?offset=4194304"),
  );
  await page.route("**/parts?offset=4194304", (route) => route.abort(), {
    times: 1,
  });
  const begin = page.waitForResponse((r) => r.url().endsWith("/api/uploads"));
  await button("Analyze video").click();
  const partial = await (await begin).json();
  ids.push(partial.id);
  await interrupted;
  await page.reload();
  await page.getByText("Queue online").waitFor();
  await select();
  const resume = page.waitForResponse((r) => r.url().endsWith("/api/uploads"));
  await button("Analyze video").click();
  const resumed = await (await resume).json();
  assert.equal(resumed.id, partial.id);
  assert.equal(resumed.offset, 4194304);
  await page.locator(".events button").first().waitFor({ timeout: 180000 });
  assert.equal((await status(partial.id)).status, "complete");
  assert.deepEqual(errors, []);
  console.log(
    "Background processing, cancellation, history, WebSocket updates, playback and upload resumption passed.",
  );
} finally {
  for (const id of ids)
    await page.request.delete(new URL("/api/runs/" + id, url).href);
  await browser.close();
}
