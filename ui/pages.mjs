import { build } from "vite";
import { copyFile, writeFile, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
const dir = "../publish/";
const revision =
  process.env.LOCAL_PREVIEW ||
  execFileSync("git", ["rev-parse", "HEAD"], { encoding: "utf8" }).trim();
const ort = "../web/node_modules/onnxruntime-web/dist/";
const assets = await Promise.all(
  ["../models/yolov8n.onnx", ort + "ort-wasm-simd-threaded.wasm"].map(
    async (path) => {
      const bytes = await readFile(path);
      return {
        name: path.split("/").pop(),
        size: bytes.length,
        hash: createHash("sha256").update(bytes).digest("hex"),
      };
    },
  ),
);
await build({
  define: { __ENGINE_ASSETS__: JSON.stringify(assets) },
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
  "../samples/ljubljana.jpg",
  "../samples/annotated.mp4",
  "../samples/annotated.jpg",
  "../models/yolov8n.onnx",
  "../NOTICE.txt",
  "../LICENSE",
];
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
