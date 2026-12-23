import { chromium } from "playwright";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
const b = await chromium.launch({
  executablePath: process.env.CHROME_BIN,
  channel: "chromium",
});
try {
  for (const url of [process.env.SERVER_URL, process.env.PAGES_URL]) {
    if (!url)
      throw Error("Provide SERVER_URL and PAGES_URL for disposable builds");
    const context = await b.newContext({
      viewport: { width: 1440, height: 900 },
      bypassCSP: !!process.env.AXE_PATH,
    });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    page.setDefaultTimeout(7000);
    const button = (name) => page.getByRole("button", { name, exact: true });
    await page.goto(url);
    await page.waitForFunction(
      () => document.querySelector("video")?.readyState >= 2,
    );
    if (process.env.AXE_PATH)
      await page.addScriptTag({
        content: readFileSync(process.env.AXE_PATH, "utf8"),
      });
    async function audit(label) {
      if (!process.env.AXE_PATH) return;
      const v = await page.evaluate(async () =>
        (
          await axe.run(document, {
            runOnly: {
              type: "tag",
              values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"],
            },
          })
        ).violations.map((i) => [
          i.id,
          i.nodes
            .slice(0, 4)
            .map((n) => [n.target, n.failureSummary.slice(0, 210)]),
        ]),
      );
      assert.deepEqual(v, [], label);
      console.log(label, "accessibility checks passed");
    }
    for (const [width, height] of [
      [1440, 900],
      [1280, 720],
      [1024, 768],
      [860, 720],
      [768, 1024],
      [390, 844],
      [360, 800],
      [320, 640],
    ]) {
      await page.setViewportSize({ width, height });
      const [wide, y] = await page.evaluate(() => [
        document.documentElement.scrollWidth,
        document.querySelector(".launch button").getBoundingClientRect().bottom,
      ]);
      console.log(width, wide, y);
      assert(wide <= width && y <= height);
      if (width === 1440 || width === 390) await audit("default " + width);
    }
    await page.setViewportSize({ width: 1280, height: 720 });
    await page.waitForFunction(
      () => document.querySelector("video")?.currentTime > 1.4,
    );
    await page.keyboard.press("ArrowRight");
    await page.waitForFunction(
      () => Math.floor(document.querySelector("video").currentTime * 15) === 23,
    );
    await page.keyboard.press("ArrowLeft");
    await page.waitForFunction(
      () => Math.floor(document.querySelector("video").currentTime * 15) === 22,
    );
    await page.keyboard.press("Space");
    await page.waitForFunction(() => !document.querySelector("video").paused);
    await page.keyboard.press("Space");
    await page.waitForFunction(() => document.querySelector("video").paused);
    await page.locator(".cue").first().click();
    await button("Next frame").click();
    await page.waitForFunction(
      () => Math.floor(document.querySelector("video").currentTime * 15) === 23,
    );
    await button("Previous frame").click();
    await page.waitForFunction(
      () => Math.floor(document.querySelector("video").currentTime * 15) === 22,
    );
    await button("Loop playback").click();
    assert(await page.locator("video").evaluate((v) => v.loop));
    await page.getByLabel("Playback speed").selectOption("0.5");
    assert.equal(
      await page.locator("video").evaluate((v) => v.playbackRate),
      0.5,
    );
    await button("Fullscreen").click();
    await page.waitForFunction(() => !!document.fullscreenElement);
    await button("Fullscreen").click();
    await page.waitForFunction(() => !document.fullscreenElement);
    await button("Overlays").click();
    assert.equal(await page.locator(".guide-line").count(), 0);
    await button("Overlays").click();
    await page.locator(".cue").last().click();
    await page.waitForFunction(
      () =>
        Math.floor(document.querySelector("video").currentTime * 15) === 107,
    );
    await page.getByRole("button", { name: /Frame 107/ }).click();
    assert.match(await page.locator("pre").innerText(), /0.66875/);
    await button("Run details").click();
    await audit("details");
    await page.keyboard.press("Escape");
    await button("Keyboard shortcuts").click();
    await button("Close shortcuts").click();
    for (const name of ["Metrics JSON", "JSON", "Export MP4"]) {
      const [d] = await Promise.all([
        page.waitForEvent("download"),
        page.getByRole("link", { name, exact: true }).click(),
      ]);
      const data = readFileSync(await d.path());
      if (name === "Export MP4")
        assert(
          data.equals(
            readFileSync(new URL("../samples/annotated.mp4", import.meta.url)),
          ),
        );
      else
        assert.deepEqual(
          JSON.parse(data),
          JSON.parse(
            readFileSync(
              new URL(
                "src/sample/" +
                  (name === "JSON" ? "events" : "metrics") +
                  ".json",
                import.meta.url,
              ),
            ),
          ),
        );
    }
    await page.getByLabel("Seek video").fill("4.5");
    await page.waitForFunction(
      () => Math.abs(document.querySelector("video").currentTime - 4.5) < 0.01,
    );
    const r = await page.locator(".placement").boundingBox();
    await page.mouse.move(r.x + r.width * 0.5, r.y + r.height * 0.4);
    await page.mouse.down();
    await page.mouse.move(r.x + r.width * 0.679, r.y + r.height * 0.4, {
      steps: 12,
    });
    await page.mouse.up();
    assert.equal(await page.locator("#line").inputValue(), "68");
    assert.equal(await page.locator(".events button").count(), 0);
    await page.getByRole("button", { name: /Advanced settings/ }).click();
    await page.getByLabel("Input size").selectOption("640");
    await page.getByLabel("Dead band").fill("12");
    await page.getByLabel("Confidence threshold").fill("64");
    await button("Clear all").click();
    assert(await page.locator(".primary").isDisabled());
    await page.getByLabel("bicycle", { exact: true }).check();
    assert(!(await page.locator(".primary").isDisabled()));
    await button("Reset settings").click();
    assert.equal(await page.locator("#line").inputValue(), "50");
    await audit("settings");
    await button("View Sample Results").click();
    assert.equal(await page.locator(".events button").count(), 2);
    if (url === process.env.SERVER_URL) {
      await button("Run history").click();
      await audit("history");
      await button("Close history").click();
    }
    assert.deepEqual(errors, []);
    console.log("Controls passed", url);
    await context.close();
  }
} finally {
  await b.close();
}
