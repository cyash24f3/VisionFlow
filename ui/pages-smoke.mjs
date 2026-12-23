import { chromium, devices } from "playwright";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
const base = process.env.APP_URL;
assert(
  base?.endsWith("/"),
  "Set APP_URL to the root of the browser edition with trailing slash",
);
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
async function check(mobile) {
  const context = await browser.newContext(
    mobile
      ? { ...devices["Pixel 7"] }
      : { viewport: { width: 1350, height: 950 } },
  );
  assert.equal((await context.cookies()).length, 0);
  const p = await context.newPage(),
    errors = [],
    requests = new Set();
  p.setDefaultTimeout(20000);
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("response", (r) => {
    if (r.url().startsWith("http")) {
      if (!r.ok() || !r.url().startsWith(base))
        errors.push(r.status() + " " + r.url());
      requests.add(new URL(r.url()).pathname.split("/").pop());
    }
  });
  const response = await p.goto(base, { timeout: 60000 });
  assert(response.ok());
  if (base.startsWith("https:"))
    assert((await response.securityDetails())?.protocol.startsWith("TLS"));
  const button = (name) => p.getByRole("button", { name, exact: true });
  async function download(locator) {
    const [d] = await Promise.all([
      p.waitForEvent("download"),
      locator.click(),
    ]);
    return JSON.parse(await readFile(await d.path(), "utf8"));
  }
  async function run() {
    const begin = Date.now();
    await button("Run Live Analysis").click();
    await p.waitForFunction(
      () =>
        document.querySelector("progress[max='150']")?.value > 0 ||
        document.querySelector("[role=alert]"),
      null,
      { timeout: 600000 },
    );
    assert.equal(
      await p.locator("[role=alert]").count(),
      0,
      await p.locator("body").innerText(),
    );
    await p.getByText(/left in this stage/).waitFor();
    await p.locator(".events").waitFor({ timeout: 180000 });
    const events = await download(p.locator(".results a"));
    const metrics = await download(p.locator(".notes a"));
    assert.equal(metrics.frames_processed, 150);
    assert.equal(metrics.crossings, events.length);
    console.log(
      mobile ? "mobile" : "desktop",
      metrics.settings.line,
      events.map((e) => [e.time_s, e.direction]),
      "wall seconds",
      (Date.now() - begin) / 1000,
    );
    return events;
  }
  try {
    await p.getByText("960 × 540").waitFor({ timeout: 180000 });
    assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
    const events = await run();
    assert(events.some((e) => e.direction === "right_to_left"));
    await button("Play").click();
    await p.waitForFunction(
      () => document.querySelector("video").currentTime > 0.35,
    );
    await button("Pause").click();
    await p.locator(".events button").first().click();
    await p.waitForFunction((t) => {
      const v = document.querySelector("video");
      return !v.seeking && Math.abs(v.currentTime - t) < 0.065;
    }, events[0].time_s);
    assert.deepEqual(
      JSON.parse(await p.locator(".snippet pre").innerText()),
      events[0],
    );
    await p.waitForFunction(() => {
      const c = document.querySelector("canvas");
      const a = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
      return a.some(
        (v, i) =>
          i % 4 === 0 && v === 255 && a[i + 1] === 211 && a[i + 2] === 56,
      );
    });
    assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
    if (process.env.SHOT_DIR)
      await p.screenshot({
        path: process.env.SHOT_DIR + (mobile ? "/mobile.png" : "/desktop.png"),
        fullPage: true,
      });
    for (const asset of [
      "yolov8n.onnx",
      "ort-wasm-simd-threaded.wasm",
      "infer.mjs",
      "ljubljana.mp4",
    ])
      assert(requests.has(asset), asset);
    if (!mobile) {
      await button("Adjust line").click();
      const line = p.getByRole("slider", { name: "Line position" });
      await line.fill("35");
      assert.equal(await line.inputValue(), "35");
      const changed = await run();
      assert.notDeepEqual(
        changed.map((e) => e.time_s),
        events.map((e) => e.time_s),
      );
    }
    await p.getByRole("heading", { name: "Live analysis results" }).waitFor();
    await p.locator("input[type=file]").setInputFiles({
      name: "corrupt.mp4",
      mimeType: "video/mp4",
      buffer: Buffer.from("invalid"),
    });
    await button("Run Live Analysis").click();
    await p
      .getByRole("alert")
      .getByText(/Cannot decode/)
      .waitFor();
    assert.deepEqual(errors, []);
    console.log(
      "Playback, seek, overlay, downloads, width, assets and invalid input passed.",
    );
  } catch (err) {
    console.error(await p.locator("body").innerText(), errors);
    throw err;
  } finally {
    await context.close();
  }
}
try {
  await check(false);
  await check(true);
} finally {
  await browser.close();
}
