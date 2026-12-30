import { defineConfig } from "vite";
export default defineConfig({
  server: {
    proxy: Object.fromEntries(
      ["/health", "/api", "/sample.mp4", "/docs", "/openapi.json"].map(
        (path) => [path, { target: "http://127.0.0.1:8011", ws: true }],
      ),
    ),
  },
});
