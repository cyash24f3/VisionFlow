import { chromium } from "playwright";
import assert from "node:assert/strict";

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
  assert.deepEqual(errors, []);
  console.log(
    "Background processing, cancellation, history, WebSocket updates and playback passed.",
  );
} finally {
  for (const id of ids)
    await page.request.delete(new URL("/api/runs/" + id, url).href);
  await browser.close();
}
