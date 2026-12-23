import * as ort from "./ort.wasm.min.mjs";
import { decode, Tracker } from "./detection.mjs";
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL("./", import.meta.url).href;
const tracker = new Tracker();
let session, config, geometry;
self.onmessage = async ({ data }) => {
  try {
    if (data.config) {
      config = data.config;
      geometry = data.geometry;
      session = await ort.InferenceSession.create(
        new URL("./yolov8n.onnx", import.meta.url).href,
        { executionProviders: ["wasm"] },
      );
      postMessage({ ready: true });
      return;
    }
    const { frame, pixels } = data;
    const { w, h, width } = geometry;
    const n = w * h,
      floats = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      floats[i] = pixels[4 * i] / 255;
      floats[n + i] = pixels[4 * i + 1] / 255;
      floats[2 * n + i] = pixels[4 * i + 2] / 255;
    }
    const input = new ort.Tensor("float32", floats, [1, 3, h, w]);
    const outputs = await session.run({ [session.inputNames[0]]: input });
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
    postMessage({ frame, boxes, created: tracker.created });
  } catch {
    postMessage({
      error: session
        ? "Inference failed. Try a smaller input size."
        : "Model could not load. Check your connection and WebAssembly support, then retry.",
    });
  }
};
