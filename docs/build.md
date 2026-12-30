# Build and test

### Build and test the browser edition

Use Node.js 24 with npm and a Git checkout. The reviewed static build uses relative paths and writes only to `publish/`. Publish the contents of that directory on the Pages branch after testing.

```sh
(cd web && npm ci --ignore-scripts --no-audit --no-fund && node --test test.mjs)
(cd ui && npm ci --no-audit --no-fund && npm run lint && node pages.mjs)
(cd publish && ../ui/node_modules/.bin/vite preview --outDir . --host 127.0.0.1 --port 8080 --strictPort)
# In another terminal
cd ui
npx playwright install chromium
export APP_URL=http://127.0.0.1:8080/
node benchmark-smoke.mjs
node sample-smoke.mjs
node pages-smoke.mjs
node engine-smoke.mjs
node performance.mjs
```

## CLI and API

| Method and route | Contract |
| --- | --- |
| GET `/health`, `/docs`, `/openapi.json` | Readiness, interactive docs and machine-readable API |
| POST `/api/runs` | Multipart `file` and optional JSON string `settings`. Returns 202 with run ID |
| GET `/api/runs` and `/api/runs/{id}` | Recent runs and detailed progress, failure or complete metrics |
| GET `/api/runs/{id}/events` or `/metrics` | Download immutable run JSON |
| GET `/api/runs/{id}/video` or `/frames/{index}` | Annotated video or one zero-based JPEG |
| POST `/api/labels/parse` | Body `text/csv`. Returns validated rows or 422 |
| POST `/api/runs/{id}/score` | Reviewed JSON with `input_sha256`, `line`, `band`, `classes`, `reviewed: true` and `labels`. Returns counts, ratios, matched pairs and errors. Mismatched scope returns 409 |
| DELETE `/api/runs/{id}` | Removes an inactive run and artifacts, returning 204 |

```sh
.venv/bin/python -m scripts.prove samples/ljubljana.mp4
.venv/bin/python -m visionflow.cli samples/ljubljana.mp4 --line 0.5 --confidence 0.3 --size 416 --band 6 --out data/demo-1
cat data/demo-1/events.json
cat data/demo-1/metrics.json
.venv/bin/python -m scripts.benchmark data/paired-trials
```

Use new output directories. Specify `--classes person car bus` to restrict classes. Input size choices are 320, 416 and 640. Fractional line and confidence settings each allow 0.05 to 0.95. Band is the half-width in source pixels, from 0 to 80.

```sh
base=http://127.0.0.1:8011
curl -fsS "$base/health"
id=$(curl -fsS -F file=@samples/ljubljana.mp4 -F 'settings={"line":0.5,"confidence":0.3,"size":416,"band":6}' "$base/api/runs" | .venv/bin/python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$base/api/runs"
curl -fsS "$base/api/runs/$id"
# Repeat the preceding GET until complete, then download the artifacts.
curl -fsS "$base/api/runs/$id/events" -o .cache/events.json
curl -fsS "$base/api/runs/$id/metrics" -o .cache/metrics.json
curl -fsS "$base/api/runs/$id/video" -o .cache/annotated.mp4
curl -fsS "$base/api/runs/$id/frames/22" -o .cache/crossing.jpg
printf invalid > .cache/broken.mp4
curl -i -F file=@.cache/broken.mp4 "$base/api/runs"
```

A POST returns 202 and a generated ID. Poll for `processing`, `complete` or `failed`. Unknown IDs give 404, unfinished artifacts 409, oversized requests 413 and invalid content or settings 422. The video endpoint supports range requests. The sample is available at `/sample.mp4`.

## Local Docker

With Docker, Compose, Python 3.12 and curl installed, run these commands from the checkout. Use a different loopback port if 8011 is already occupied.

```sh
python3 scripts/weights.py
export VISIONFLOW_PORT=18011
docker compose up --build -d
docker compose ps
# Wait for the service to be healthy
curl -fsS http://127.0.0.1:18011/health
# Open http://127.0.0.1:18011/ and use Analyze video
docker compose down
```

The non-root container mounts the verified checkpoint read-only. Compose keeps its own SQLite volume. Use a separate Compose project name with `-p` if another copy is already running.

### Workstation browser checks

With the two preview builds running, set `SERVER_URL` and `PAGES_URL` to their respective root URLs and run `node ui/workstation-smoke.mjs`. Use `CHROME_BIN` for a custom Chromium executable. Set `AXE_PATH` to a local copy of axe-core's axe.min.js to include automated accessibility checks. This optional test injection only affects the disposable test context. The other smoke scripts run with the normal content security policy.
