import { chromium, devices } from "playwright";
import { readFile } from "node:fs/promises";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
const base = process.env.APP_URL;
const fixture = JSON.parse(await readFile("src/sample/events.json"));
const expected = JSON.parse(await readFile("src/sample/metrics.json"));
async function verify(mobile) {
  const context = await browser.newContext(
    mobile
      ? { ...devices["Pixel 7"] }
      : { viewport: { width: 1350, height: 950 } },
  );
  const page = await context.newPage();
  page.setDefaultTimeout(120000);
  const requests = [],
    errors = [];
  assert.deepEqual(await context.cookies(), []);
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("request", (r) => {
    if (r.url().startsWith("http")) requests.push(r.url());
  });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const shot = async (name) => {
    if (process.env.SHOT_DIR)
      await page.screenshot({
        path:
          process.env.SHOT_DIR +
          "/" +
          (mobile ? "phone-" : "desk-") +
          name +
          ".png",
        fullPage: true,
        scale: "css",
      });
  };
  const started = performance.now();
  const res = await page.goto(base, { waitUntil: "domcontentloaded" });
  assert(res.ok());
  if (base.startsWith("https:"))
    assert((await res.securityDetails())?.protocol.startsWith("TLS"));
  const open = button("View Sample Results");
  await open.waitFor();
  assert(await button("Run Live Analysis").isVisible());
  const ready = performance.now();
  if (process.env.CAPTURE_HOME) {
    await page.getByText("960 × 540").waitFor();
    await shot("home");
  }
  let resumeVideo;
  const gate = new Promise((resolve) => {
    resumeVideo = resolve;
  });
  await page.route("**/annotated.mp4", async (route) => {
    await gate;
    await route.continue();
  });
  const t = performance.now();
  await open.click();
  await page
    .getByRole("heading", { name: "Precomputed sample results" })
    .waitFor();
  await page.locator(".events button").first().waitFor();
  const clickTime = performance.now() - t;
  console.log({
    mobile,
    ready_ms: ready - started,
    clickToEvents_ms: clickTime,
  });
  assert.equal(await page.locator(".events button").count(), fixture.length);
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  const source = await page.locator("video").getAttribute("src");
  assert.equal(source, "./annotated.mp4");
  // An event selected before the media arrives must still seek when ready.
  await page.locator(".events button").first().click();
  await page.waitForFunction(
    () => document.querySelector(".instantFrame")?.naturalWidth === 480,
  );
  const still = await page.locator(".instantFrame").getAttribute("src");
  assert(still.startsWith("data:image/webp"));
  console.log("Selected frame visible before video (ms)", performance.now() - t);
  resumeVideo();
  const event = async (i) => {
    assert.deepEqual(
      JSON.parse(await page.locator(".snippet pre").innerText()),
      fixture[i],
    );
    await page.waitForFunction((t) => {
      const v = document.querySelector("video");
      return (
        !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime - t) < 0.065
      );
    }, fixture[i].time_s);
    await page.locator(".instantFrame").waitFor({ state: "hidden" });
  };
  await event(0);
  console.log(
    "first annotated crossing ready (ms after click)",
    performance.now() - t,
  );
  await shot("saved");
  await button("Play").click();
  await page.waitForFunction(
    () => document.querySelector("video").currentTime > 1.8,
  );
  await button("Pause").click();
  await page.locator(".events button").last().click();
  await event(1);
  for (const [locator, data] of [
    [page.locator(".results a"), fixture],
    [page.getByRole("link", { name: /Metrics JSON/ }), expected],
  ]) {
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      locator.click(),
    ]);
    assert(download.suggestedFilename().startsWith("precomputed-"));
    assert.deepEqual(JSON.parse(await readFile(await download.path())), data);
  }
  assert(!requests.some((u) => /\.onnx|\.wasm|infer\.mjs|ort\.wasm/.test(u)));
  assert(requests.every((u) => u.startsWith(base)));
  assert.deepEqual(errors, []);
  console.log(
    "Precomputed events, two seeks, playback and downloads passed without model or runtime requests.",
  );
  await context.close();
}
try {
  await verify(false);
  await verify(true);
} finally {
  await browser.close();
}
