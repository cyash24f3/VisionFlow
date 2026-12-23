import { build } from "vite";
import { copyFile, writeFile, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
const dir = "../publish/";
const revision =
  process.env.LOCAL_PREVIEW ||
  execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
await build({
  configFile: false,
  base: "./",
  plugins: [
    {
      name: "browser-edition",
      transformIndexHtml: {
        order: "pre",
        handler: (html) => html.replace("/src/main.tsx", "/src/browser.tsx"),
      },
    },
  ],
  build: { outDir: dir, emptyOutDir: true },
});
const files = [
  "../web/infer.mjs",
  "../web/detection.mjs",
  "../samples/ljubljana.mp4",
  "../models/yolov8n.onnx",
  "../NOTICE.txt",
  "../LICENSE",
];
const ort = "../web/node_modules/onnxruntime-web/dist/";
for (const name of [
  "ort.wasm.min.mjs",
  "ort-wasm-simd-threaded.mjs",
  "ort-wasm-simd-threaded.wasm",
])
  files.push(ort + name);
for (const path of files) await copyFile(path, dir + path.split("/").pop());
const hash = createHash("sha256")
  .update(await readFile(dir + "yolov8n.onnx"))
  .digest("hex");
await writeFile(
  dir + "health.json",
  JSON.stringify({
    service: "visionflow",
    mode: "browser",
    revision,
    model_sha256: hash,
  }) + "\n",
);
await writeFile(dir + ".nojekyll", "");
