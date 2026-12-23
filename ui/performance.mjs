import { chromium } from "playwright";
import assert from "node:assert/strict";
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
const base = process.env.APP_URL;
const old = process.env.BASELINE === "1";
try {
  const context = await browser.newContext({
    viewport: { width: 1350, height: 950 },
  });
  assert.equal((await context.cookies()).length, 0);
  const p = await context.newPage();
  p.setDefaultTimeout(240000);
  p.on("pageerror", (e) => console.error("Error", e.message));
  const nav = async () => {
    const response = await p.goto(base, { waitUntil: "domcontentloaded" });
    assert(response.ok());
    if (base.startsWith("https:"))
      assert((await response.securityDetails()).protocol.startsWith("TLS"));
    await p.getByText("960 × 540").waitFor();
    console.log(
      "player ready (s)",
      await p.evaluate(() => performance.now() / 1000),
    );
  };
  await nav();
  console.log(
    browser.version(),
    await p.evaluate(() => fetch("./health.json").then((r) => r.json())),
  );
  for (const phase of ["cold", "warm", ...(old ? [] : ["reload"])]) {
    if (phase === "warm")
      await p.getByRole("button", { name: "Adjust line" }).click();
    if (phase === "reload") await nav();
    const btn = p.getByRole("button", {
      name: old ? "Analyze sample" : "Run Live Analysis",
      exact: true,
    });
    await btn.waitFor();
    await p.evaluate(() => performance.clearResourceTimings());
    const start = performance.now();
    console.log("Starting", phase);
    const timer = setInterval(async () => {
      try {
        const status = await p.locator(".progress").innerText({ timeout: 500 });
        console.log(status.replaceAll("\n", " "));
      } catch {}
    }, 20000);
    timer.unref();
    await btn.click();
    await p
      .locator(".events,[role=alert]")
      .first()
      .waitFor({ timeout: 600000 });
    clearInterval(timer);
    const elapsed = (performance.now() - start) / 1000;
    assert.equal(
      await p.locator("[role=alert]").count(),
      0,
      await p.locator("body").innerText(),
    );
    const { metrics, events, assets } = await p.evaluate(() => {
      const read = (node) =>
        JSON.parse(decodeURIComponent(node.href.split(",")[1]));
      return {
        metrics: read(document.querySelector(".notes a")),
        events: read(document.querySelector(".results a")),
        assets: performance
          .getEntriesByType("resource")
          .filter((e) => /onnx|wasm$|infer.mjs/.test(e.name))
          .map((e) => [
            e.name.split("/").pop(),
            e.transferSize,
            Math.round(e.duration),
          ]),
      };
    });
    if (!old && phase === "warm") {
      assert.equal(metrics.engine_source, "session");
      assert.equal(assets.length, 0);
    }
    assert.equal(metrics.frames_processed, 150);
    assert.equal(metrics.settings.line, 0.5);
    console.log(JSON.stringify({ phase, elapsed, metrics, events, assets }));
  }
} finally {
  await browser.close();
}
