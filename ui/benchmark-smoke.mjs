import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";

const browser = await chromium.launch({
  executablePath: process.env.CHROME_BIN,
  channel: "chromium",
});
const report = JSON.parse(
  await readFile(new URL("src/mot17.json", import.meta.url)),
);
const root = new URL("../publish/", import.meta.url);
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  // Exercise the static release without a network dependency.
  await page.route("https://visionflow.test/**", (route) => {
    const url = new URL(route.request().url());
    const file = new URL(url.pathname.slice(1) || "index.html", root);
    if (!file.href.startsWith(root.href)) return route.abort();
    return route.fulfill({ path: fileURLToPath(file) });
  });
  await page.goto("https://visionflow.test/");
  const button = (name) => page.getByRole("button", { name, exact: true });
  await page.waitForFunction(
    () => document.querySelector("video")?.readyState >= 2,
  );
  for (const width of [1440, 1280, 1101, 1024, 900, 851, 768, 390, 360, 320]) {
    await page.setViewportSize({ width, height: 900 });
    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - innerWidth,
    );
    assert.equal(overflow, 0, "layout overflow at " + width);
    if (width !== 1440 && width !== 390 && width !== 320) continue;
    if (process.env.SCREEN_DIR)
      await page.screenshot({
        path: process.env.SCREEN_DIR + "/studio-" + width + ".png",
      });
    await button("Benchmarks").click();
    const dialog = page.getByRole("dialog", { name: "Benchmarks" });
    await button("Holdout").click();
    await dialog.getByRole("table", { name: "Held-out comparison" }).waitFor();
    assert.match(await dialog.innerText(), /150 crossings/);
    assert.equal(
      await dialog.evaluate((el) => el.scrollWidth - el.clientWidth),
      0,
    );
    if (process.env.SCREEN_DIR)
      await page.screenshot({
        path: process.env.SCREEN_DIR + "/holdout-" + width + ".png",
      });
    await button("Detection").click();
    assert.equal(
      await dialog.evaluate((el) => el.scrollWidth - el.clientWidth),
      0,
    );
    if (process.env.SCREEN_DIR)
      await page.screenshot({
        path: process.env.SCREEN_DIR + "/detection-" + width + ".png",
      });
    await button("YOLOv8s 416 FP32").click();
    assert.match(await dialog.locator(".bench-detail").innerText(), /YOLOv8s/);
    await button("Tracking").click();
    assert.equal(
      await dialog
        .getByRole("table", { name: "Crossings by sequence" })
        .locator("tbody tr")
        .count(),
      3,
    );
    if (process.env.SCREEN_DIR)
      await page.screenshot({
        path: process.env.SCREEN_DIR + "/trackers-" + width + ".png",
      });
    await button("Queue").click();
    await dialog.getByRole("table", { name: "Queue latency" }).waitFor();
    const replay = dialog.getByRole("region", { name: "Recorded queue" });
    assert.equal(await replay.getByRole("progressbar").count(), 4);
    await button("Play replay").click();
    await button("Pause replay").click();
    await replay.getByRole("slider").press("End");
    assert.equal(
      await replay.getByText("complete", { exact: true }).count(),
      4,
    );
    await button("480 × 270 · 4 s").click();
    assert.equal(
      await dialog.evaluate((el) => el.scrollWidth - el.clientWidth),
      0,
    );
    const [file] = await Promise.all([
      page.waitForEvent("download"),
      dialog.getByRole("link", { name: "Results JSON" }).click(),
    ]);
    assert.deepEqual(
      JSON.parse(await readFile(await file.path())).mot17,
      report,
    );
    await page.keyboard.press("Escape");
    assert.equal(await dialog.count(), 0);
  }
  await button("Isolate track").click();
  await button("Next frame").click();
  assert.equal(
    await button("Isolate track").getAttribute("aria-pressed"),
    "true",
  );
  await page.locator(".cue").last().click();
  await page.locator(".isolate", { hasText: "#14" }).waitFor();
  await button("Overlays").click();
  assert.equal(
    await button("Isolate track").getAttribute("aria-pressed"),
    "false",
  );
  const querySection = page.getByRole("region", { name: "Ask video" });
  await querySection.getByRole("button", { name: "Summary" }).click();
  assert.match(await querySection.innerText(), /2 crossings/);
  await querySection.locator(".query-evidence button").first().click();
  assert.match(await page.locator(".snippet").innerText(), /Frame 22/);
  await button("Pedestrian preset").click();
  assert.equal(await page.locator("#confidence").inputValue(), "10");
  await page.getByRole("button", { name: /Advanced settings/ }).click();
  assert.equal(await page.getByLabel("Missing frames").inputValue(), "12");
  assert.equal(await page.getByLabel("Track IoU").inputValue(), "0.1");
  let calls = 0;
  await page.route(
    "https://cyash24f3-visionflow.onrender.com/health",
    (route) => {
      calls++;
      return route.fulfill({
        status: calls === 1 ? 502 : 200,
        headers: { "access-control-allow-origin": "*" },
        json: { service: "visionflow", status: "ok" },
      });
    },
  );
  await page.goto("https://visionflow.test/#server");
  await page.getByText(/Starting the server/).waitFor();
  await page.getByRole("link", { name: /Open server demo/ }).waitFor();
  assert.equal(calls, 2);
  await button("Dismiss server status").click();
  assert.deepEqual(errors, []);
  console.log("Benchmark report, track isolation and responsive layout passed");
} finally {
  await browser.close();
}
