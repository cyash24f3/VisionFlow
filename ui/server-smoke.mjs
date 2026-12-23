import { chromium, devices } from "playwright";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
const base = process.env.APP_URL;
assert(base?.endsWith("/"));
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
try {
  const context = await browser.newContext(
    process.env.MOBILE
      ? devices["Pixel 7"]
      : { viewport: { width: 1360, height: 960 } },
  );
  assert.deepEqual(await context.cookies(), []);
  const p = await context.newPage();
  const errors = [],
    requests = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("request", (r) => {
    if (r.url().startsWith("http")) requests.push(r.url());
  });
  p.setDefaultTimeout(120000);
  const res = await p.goto(base);
  assert(res.ok());
  if (base.startsWith("https:"))
    assert((await res.securityDetails())?.protocol.startsWith("TLS"));
  const button = (name) => p.getByRole("button", { name, exact: true });
  await button("Run server analysis").waitFor();
  await p.getByText("System online").waitFor();
  assert.equal(await p.locator("input[type=file]").count(), 0);
  const session = (await context.cookies()).find(
    (c) => c.name === "__Host-visionflow",
  );
  assert(
    session?.httpOnly && session.secure && session.sameSite === "Strict",
    "session cookie missing",
  );
  async function download(link) {
    const [d] = await Promise.all([p.waitForEvent("download"), link.click()]);
    return JSON.parse(await readFile(await d.path()));
  }
  async function run(line) {
    await p.getByRole("slider", { name: "Line position" }).fill(String(line));
    const start = Date.now();
    const [post] = await Promise.all([
      p.waitForResponse(
        (r) => r.url() === base + "api/runs" && r.request().method() === "POST",
      ),
      button("Run server analysis").click(),
    ]);
    assert.equal(post.status(), 202);
    const { id } = await post.json();
    await p
      .locator(".events button,[role=alert]")
      .first()
      .waitFor({ timeout: 440000 });
    assert.equal(
      await p.locator("[role=alert]").count(),
      0,
      await p.locator("body").innerText(),
    );
    const seconds = (Date.now() - start) / 1000;
    const events = await download(p.locator(".results a"));
    const metrics = await download(
      p.getByRole("link", { name: "Metrics JSON" }),
    );
    assert.equal(metrics.frames_processed, 150);
    assert.equal(metrics.config.line, line / 100);
    assert.match(metrics.backend, /ONNX Runtime CPU/);
    assert.equal(metrics.output, "annotated.mp4");
    assert.equal(metrics.crossings, events.length);
    assert(events.length > 0);
    assert.equal(
      await p.locator("video").getAttribute("src"),
      "/api/runs/" + id + "/video",
    );
    await button("Play").click();
    await p.waitForFunction(
      () => document.querySelector("video").currentTime > 0.25,
    );
    await button("Pause").click();
    await p.locator(".events button").first().click();
    await p.waitForFunction((t) => {
      const v = document.querySelector("video");
      return v.paused && !v.seeking && Math.abs(v.currentTime - t) < 0.06;
    }, events[0].time_s);
    assert.deepEqual(
      JSON.parse(await p.locator(".snippet pre").innerText()),
      events[0],
    );
    assert(await p.evaluate(() => document.body.scrollWidth <= innerWidth));
    if (process.env.SHOT_DIR)
      await p.screenshot({
        path: process.env.SHOT_DIR + "/server-" + line + ".png",
        fullPage: true,
        scale: "css",
      });
    const times = events.map((e) => e.time_s);
    console.log(
      JSON.stringify({
        line,
        id,
        request: post.headers()["x-request-id"],
        seconds,
        times,
        fps: metrics.processing_fps,
      }),
    );
    return { id, times };
  }
  const a = await run(50);
  await button("Use sample").click();
  const b = await run(35);
  assert.notEqual(a.id, b.id);
  assert.notDeepEqual(a.times, b.times);
  await button("Run history").click();
  await p.locator(".history .row").first().waitFor();
  assert.equal(await p.locator(".history .row").count(), 2);
  await p.locator(".history .row button").last().click();
  await p.locator(".events").waitFor();
  assert.equal(
    await p.locator("video").getAttribute("src"),
    "/api/runs/" + a.id + "/video",
  );
  assert.equal(requests.filter((u) => u === base + "health").length, 1);
  assert.deepEqual(errors, []);
  assert(
    requests.every(
      (u) => u.startsWith(base) && !/[.](onnx|wasm)|infer\.mjs/.test(u),
    ),
  );
  console.log(
    "Playback, seek, both JSON downloads, history and server-only computation passed.",
  );
} finally {
  await browser.close();
}
