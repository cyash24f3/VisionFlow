// Isolated browser regression only. Never save synthetic rows as demo labels.
import assert from "node:assert/strict";
import { chromium } from "playwright";
import { readFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
const url = process.env.APP_URL;
if (!url) throw Error("Set APP_URL to a disposable VisionFlow server.");
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
try {
  const page = await browser.newPage({
    viewport: { width: 1390, height: 930 },
  });
  const errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.setDefaultTimeout(10000);
  const button = (name) => page.getByRole("button", { name, exact: true });
  const shot = (name) =>
    page.screenshot({
      path: (process.env.SHOT_DIR || "../.cache/screens") + "/" + name + ".png",
      fullPage: true,
    });
  await page.goto(url);
  await button("Annotate").click();
  await page.getByText("960 × 540").waitFor();
  await page.getByText("System online").waitFor();
  await page.evaluate(() => document.fonts.ready);
  assert.equal(await page.locator("video").getAttribute("src"), "/sample.mp4");
  assert(await button("Compare").isDisabled());
  await shot("annotation");
  await page.setViewportSize({ width: 390, height: 844 });
  assert(await page.evaluate(() => document.body.scrollWidth <= innerWidth));
  await shot("annotation-mobile");
  await page.setViewportSize({ width: 1390, height: 930 });
  const tmp = "../.cache/empty-test.mp4";
  const ffmpeg = execFileSync(
    "../.venv/bin/python",
    ["-c", "import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())"],
    { encoding: "utf8" },
  ).trim();
  execFileSync(ffmpeg, [
    "-loglevel",
    "error",
    "-y",
    "-f",
    "lavfi",
    "-i",
    "color=c=black:s=320x180:r=10:d=1",
    "-c:v",
    "libx264",
    tmp,
  ]);
  await page.locator("input[accept='video/*']").setInputFiles(tmp);
  await page.getByText("320 × 180").waitFor();
  await button("+0.05 s").click();
  await button("Right to left").click();
  await page.getByLabel("Object class").selectOption("bus");
  await page.keyboard.press("m");
  const cls = page.getByLabel("Class for label 1");
  await cls.waitFor();
  assert.equal(await cls.inputValue(), "bus");
  await cls.selectOption("bicycle");
  await button("Reverse direction for label 1").click();
  const [dl] = await Promise.all([
    page.waitForEvent("download"),
    button("Export CSV").click(),
  ]);
  const bytes = await readFile(await dl.path());
  assert.match(bytes.toString(), /0.05,left_to_right,bicycle/);
  await button("Remove label 1").click();
  const upload = page.locator('input[accept*="csv"]');
  await upload.setInputFiles({
    name: "invalid.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("oops"),
  });
  await page.getByRole("alert").waitFor();
  await upload.setInputFiles({
    name: dl.suggestedFilename(),
    mimeType: "text/csv",
    buffer: bytes,
  });
  await cls.waitFor();
  assert.equal(await cls.inputValue(), "bicycle");
  await button("Analysis").click();
  await button("Annotate").click();
  await cls.waitFor();
  assert(await button("Compare").isDisabled());
  await page.getByRole("checkbox").check();
  await button("Compare").click();
  await button("Score JSON").waitFor({ timeout: 30000 });
  const [report] = await Promise.all([
    page.waitForEvent("download"),
    button("Score JSON").click(),
  ]);
  const r = JSON.parse(await readFile(await report.path(), "utf8"));
  assert.equal(r.false_negatives, 1);
  assert.equal(r.absolute_counting_error, 1);
  await button("Remove label 1").click();
  assert.deepEqual(errors, []);
  assert(await button("Compare").isDisabled());
  await page.getByLabel("Comparison run").selectOption(r.run_id);
  await page.getByRole("checkbox").check();
  await button("Compare").click();
  await button("Score JSON").waitFor();
  assert.equal(await page.getByText("Undefined").count(), 3);
  assert.deepEqual(errors, []);
  console.log(
    "PASS original preview, mobile width, keyboard mark, class and direction edits, CSV round trip, invalid CSV, draft restore, explicit review, new and saved run scoring, JSON export, reviewed-empty handling (synthetic black clip).",
  );
} finally {
  await browser.close();
}
