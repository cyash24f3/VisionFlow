import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1390, height: 930 },
  });
  page.setDefaultTimeout(6000);
  const errors = [];
  page.on("pageerror", (err) => errors.push(err.message));
  await page.goto(process.env.APP_URL || "http://127.0.0.1:8011/");
  await page.getByText("System online").waitFor();
  await page.evaluate(() => document.fonts.ready);
  const shot = (name) =>
    page.screenshot({
      path: (process.env.SHOT_DIR || "../.cache/screens") + "/" + name + ".png",
      fullPage: true,
    });
  const button = (name) => page.getByRole("button", { name, exact: true });
  const player = page.locator("video");
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 2,
    null,
    { timeout: 6000 },
  );
  await shot("analysis");
  await page.setViewportSize({ width: 390, height: 844 });
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await shot("mobile");
  await page.setViewportSize({ width: 1390, height: 930 });
  const file = page.locator("input[type=file]");
  await file.setInputFiles({
    name: "broken.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("invalid"),
  });
  await button("Analyze video").click();
  await page
    .getByRole("alert")
    .getByText(/Cannot decode/)
    .waitFor({ timeout: 6000 });
  await shot("invalid");
  console.log("Invalid upload rejected");
  await file.setInputFiles("../samples/ljubljana.mp4");
  await page.getByText("960 × 540").waitFor();
  const line = page.getByRole("slider", { name: /Line position/ });
  await line.press("ArrowLeft");
  assert.equal(await line.inputValue(), "49");
  const placement = page.locator(".placement");
  const bounds = await placement.boundingBox();
  assert(bounds);
  await placement.click({
    position: { x: bounds.width * 0.35, y: bounds.height / 2 },
  });
  assert.equal(await line.inputValue(), "35");
  await button("Reset settings").click();
  assert.equal(await line.inputValue(), "50");
  await button("Clear all").click();
  assert(await button("Analyze video").isDisabled());
  await button("Select all").click();
  await button("Analyze video").click();
  await page.getByText("Analyzing video").waitFor();
  await shot("progress");
  const health = await page.request.get(new URL("/health", page.url()).href);
  assert.deepEqual(await health.json(), {
    service: "visionflow",
    status: "ok",
  });
  await page
    .getByText("Crossing events", { exact: true })
    .waitFor({ timeout: 90000 });
  await button("Play").click();
  await page.waitForFunction(
    () => document.querySelector("video").currentTime > 0.4,
    null,
    { timeout: 5000 },
  );
  await button("Pause").click();
  await page.locator(".events button").first().click();
  await page.waitForFunction(() => !document.querySelector("video").seeking);
  const t = await player.evaluate((v) => v.currentTime);
  assert(Math.abs(t - 22 / 15) < 1 / 15);
  console.log("Playback and seek verified at", t, "in", browser.version());
  await shot("results");
  for (const name of ["JSON", "Metrics JSON"]) {
    const [d] = await Promise.all([
      page.waitForEvent("download"),
      page.getByRole("link", { name, exact: true }).click(),
    ]);
    assert.equal(await d.failure(), null);
    console.log("Downloaded", d.suggestedFilename());
  }
  await button("Run history").click();
  await page.route("**/api/runs/*/video", (route) => route.abort());
  await page.locator(".history .row button").first().click();
  await page.getByText("Crossing events", { exact: true }).waitFor();
  await page.setViewportSize({ width: 390, height: 844 });
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  console.log("History reopened, no horizontal overflow at 390px");
  await page.getByText(/MP4 unavailable/).waitFor();
  await page.locator(".events button").last().click();
  await page.waitForFunction(
    () => document.querySelector("img")?.naturalWidth === 960,
  );
  assert.equal(
    await page.getByRole("slider", { name: "Annotated frame" }).inputValue(),
    "107",
  );
  console.log("Forced video failure, verified JPEG viewer at frame 107");
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
}
