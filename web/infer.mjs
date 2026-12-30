import * as ort from "./ort.wasm.min.mjs";
import { decode, Tracker } from "./detection.mjs?v=4";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
let tracker, floats;
let session, config, geometry;
self.onmessage = async ({ data }) => {
  try {
    if (data.config) {
      config = data.config;
      geometry = data.geometry;
      tracker = new Tracker(config);
      if (!session) {
        ort.env.wasm.wasmBinary = data.wasm;
        session = await ort.InferenceSession.create(data.model, {
          executionProviders: ["wasm"],
        });
      }
      floats = new Float32Array(3 * geometry.w * geometry.h);
      postMessage({ ready: true });
      return;
    }
    const { frame, pixels } = data;
    const { w, h, width } = geometry;
    const n = w * h;
    for (let i = 0; i < n; i++) {
      floats[i] = pixels[4 * i] / 255;
      floats[n + i] = pixels[4 * i + 1] / 255;
      floats[2 * n + i] = pixels[4 * i + 2] / 255;
    }
    const input = new ort.Tensor("float32", floats, [1, 3, h, w]);
    const begin = performance.now();
    const outputs = await session.run({ [session.inputNames[0]]: input });
    const inferenceMs = performance.now() - begin;
    const output = outputs[session.outputNames[0]];
    const detections = decode(output, config, geometry);
    input.dispose();
    output.dispose();
    const boxes = tracker.update(
      frame,
      detections,
      Math.round(config.line * width),
      config.band,
    );
    postMessage({ frame, boxes, created: tracker.created, inferenceMs });
  } catch {
    postMessage({
      error: session
        ? "Inference failed. Try a smaller input size."
        : "Model could not load. Check your connection and WebAssembly support, then retry.",
    });
  }
};
