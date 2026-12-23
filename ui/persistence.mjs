// Hold the guest cookie in memory while an operator changes the host lifecycle.
// No background traffic to the app during the idle interval.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { createInterface } from "node:readline";
import { chromium } from "playwright";

const base = new URL(process.env.APP_URL);
assert.equal(base.pathname, "/");
assert(!base.username && !base.password && !base.search && !base.hash);
assert(
  base.protocol === "https:" ||
    ["localhost", "127.0.0.1"].includes(base.hostname),
);
const browser = await chromium.launch({
  channel: "chromium",
  executablePath: process.env.CHROME_BIN,
});
const input = createInterface({ input: process.stdin, terminal: false });
const lines = input[Symbol.asyncIterator]();
const digest = (buf) => createHash("sha256").update(buf).digest("hex");
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let cookie, expected, key, instance;
async function verify(phase) {
  const context = await browser.newContext({ baseURL: base.href });
  try {
    if (cookie) await context.addCookies([cookie]);
    const api = context.request;
    const started = Date.now();
    let info;
    while (Date.now() - started < 180000) {
      const res = await api
        .get("/api/storage", { timeout: 90000, maxRedirects: 0 })
        .catch(() => null);
      if (
        res?.status() === 200 &&
        res.headers()["content-type"]?.includes("application/json")
      ) {
        info = await res.json();
        break;
      }
      if (res) console.log("waiting for host", res.status());
      await delay(5000);
    }
    assert.equal(info?.storage, "postgres");
    assert.match(info.instance, /^[a-f0-9]{32}$/);
    const wake = Date.now() - started;
    if (instance === info.instance) {
      console.log("Unchanged process. Lifecycle transition is unverified.");
      return false;
    }
    const p = await context.newPage();
    p.setDefaultTimeout(120000);
    const response = await p.goto("/", { waitUntil: "domcontentloaded" });
    assert(response.ok());
    if (base.protocol === "https:")
      assert((await response.securityDetails()).protocol.startsWith("TLS"));
    const button = (name) => p.getByRole("button", { name, exact: true });
    await button("Run server analysis").waitFor();
    await p.getByText(/Private runs · Saved for 24 hours/).waitFor();
    if (!key) {
      assert.deepEqual(await (await api.get("/api/runs")).json(), []);
      const [post] = await Promise.all([
        p.waitForResponse(
          (r) =>
            r.request().method() === "POST" &&
            r.url() === base.href + "api/runs",
        ),
        button("Run server analysis").click(),
      ]);
      assert.equal(post.status(), 202);
      key = (await post.json()).id;
      console.log("Created", key, post.headers()["x-request-id"]);
      await p
        .locator(".events button,[role=alert]")
        .first()
        .waitFor({ timeout: 450000 });
      assert.equal(await p.locator("[role=alert]").count(), 0);
      cookie = (await context.cookies()).find(
        (c) => c.name === "__Host-visionflow",
      );
      assert(cookie?.secure && cookie.httpOnly);
    }
    const history = await (await api.get("/api/runs")).json();
    assert.equal(history.length, 1);
    assert.equal(history[0].id, key);
    assert.equal(history[0].status, "complete");
    await button("Run history").click();
    await p.locator(".history .row button").first().click();
    await p.locator(".events button").first().waitFor();
    await button("Play").click();
    await p.waitForFunction(
      () => document.querySelector("video").currentTime > 0.25,
    );
    await button("Pause").click();
    const path = "/api/runs/" + key;
    const hashes = {};
    for (const file of ["", "/events", "/metrics", "/video"]) {
      const result = await api.get(path + file);
      assert.equal(result.status(), 200);
      hashes[file || "record"] = digest(await result.body());
    }
    const unrelated = await browser.newContext({ baseURL: base.href });
    try {
      assert.deepEqual(
        await (await unrelated.request.get("/api/runs")).json(),
        [],
      );
      assert.equal(
        (await unrelated.request.get(path + "/video")).status(),
        404,
      );
    } finally {
      await unrelated.close();
    }
    if (expected) assert.deepEqual(hashes, expected);
    expected = hashes;
    instance = info.instance;
    console.log(
      JSON.stringify({
        phase,
        time: new Date(),
        key,
        instance,
        wake_ms: wake,
        hashes,
      }),
    );
    return true;
  } finally {
    await context.close();
  }
}
try {
  await verify("initial");
  for (const phase of ["sleep", "restart", "redeploy"]) {
    if (phase === "sleep") {
      const idleMs = base.protocol === "https:" ? 16 * 60000 : 0;
      console.log("Closing all contexts for idle test", idleMs, new Date());
      await delay(idleMs);
    } else console.log("Waiting for operator confirmation of", phase);
    while (true) {
      if (phase !== "sleep" || base.protocol !== "https:") {
        const answer = await lines.next();
        if (answer.done) throw Error("No operator confirmation");
        if (answer.value.trim() !== phase) continue;
      }
      if (await verify(phase)) break;
      if (phase === "sleep") throw Error("No observed spin-down");
    }
  }
} finally {
  input.close();
  await browser.close();
}
