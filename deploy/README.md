# VisionFlow public Docker service

This release serves the React player and a Python FastAPI API from a single origin. The server opens the licensed ten-second sample, runs the dynamic YOLOv8n graph using ONNX Runtime CPU, tracks objects and renders the output with OpenCV and FFmpeg. The server supports private PostgreSQL history or a standalone SQLite volume. The [GitHub Pages demo](https://cyash24f3.github.io/VisionFlow/) remains a separate browser edition.

## Public entry point

Use the [server launcher](https://cyash24f3.github.io/VisionFlow/#server) for the hosted sample. The static workstation loads immediately. It probes only the public health route without credentials, checks for a VisionFlow success response and offers the server in another tab. The original video stays in the browser. A transient gateway failure triggers bounded retries. After roughly 90 seconds the launcher offers a manual retry. Closing the banner aborts the probe. Opening the browser edition without the hash makes no server request.

During a cold start the Render router may answer 502 with `x-render-routing: no-deploy` before a process is reachable. Changes inside the app cannot intercept that response at the direct Render URL. Once the workstation loads, read requests retry transient gateway errors. Submissions and deletion are never replayed. Check history before retrying an interrupted submission.

## Build and verify

From the repository root on a Linux Docker host with BuildKit and Compose v2, use the reviewed commit as the immutable local tag. Keep an existing working tag for rollback. The first build needs access to the pinned base images, npm and PyPI. There are no build secrets or required build arguments. An optional BuildKit context named `wheelhouse` accepts a complete set of Linux wheels for the target CPU and Python 3.12. The installer enforces hashes in both modes.

```sh
export VISIONFLOW_IMAGE="visionflow-server:$(git rev-parse HEAD)"
docker build --no-cache -f Dockerfile.public -t "$VISIONFLOW_IMAGE" .
python3 scripts/container_check.py "$VISIONFLOW_IMAGE"
docker compose -f compose.public.yaml up -d --no-build
curl --fail http://127.0.0.1:18011/health
```

The smoke test uses a disposable volume and an ephemeral loopback port. It changes the container port, starts a real server, submits two lines, checks logs and SQLite, verifies H.264 and byte ranges, recreates the container on the same volume and checks expiry. It removes only its own resources. The Compose service uses a separate long-lived volume.

Use a fresh Chromium context for browser tests. The browser requires a secure cookie. Run locally on loopback or use the actual HTTPS origin with its trailing slash.

```sh
cd ui
npm ci --no-audit --no-fund
npx playwright install chromium
export APP_URL=http://127.0.0.1:18011/
node server-smoke.mjs
MOBILE=1 node server-smoke.mjs
```

## Durable PostgreSQL mode

Use a dedicated database for this application. Configure both runtime variables together on the existing Docker service. Set `VISIONFLOW_STORAGE` to `postgres` and supply `VISIONFLOW_DATABASE_URL` through the host’s secret controls. Never include a connection string in a build, environment example, log or browser bundle. For a managed database use a PostgreSQL URI, preferably a pooled endpoint close to the server. The application enforces certificate and hostname verification with system CAs for network connections. Its role needs usage and create privileges on the dedicated public schema for bootstrap, plus access to its own table. Do not use a shared application database or a superuser.

The schema bootstraps on startup. Invalid or incomplete database configuration prevents startup. A database outage returns a generic 503 on history operations. The app does not write replacement SQLite rows during a PostgreSQL outage. The server still needs a writable /app/data for temporary encoding and caching. A fresh container restores private artifacts from the database on demand after checking the guest and expiry. No external database is used unless enabled. This is a cutover for new jobs. Export any existing temporary runs before switching.

The server stores the guest token digest, creation time, settings, state, progress and result metadata. One transaction marks completion and saves the original events, metrics and annotated MP4. Clips larger than 6 MiB fail the job. At most 64 runs and eight per guest can be active in a 24-hour window. Access expires 24 hours after submission. The cookie lifetime refreshes on submission. Physical cleanup of expired database rows runs at startup and on new submissions. The disk cache is swept every minute while running. An interrupted job is treated as failed after ten minutes. Database reads are demand-driven so the app does not keep a sleeping database awake. GET /health stays lightweight. GET /api/storage checks the database and returns only the mode, retention and a random process identifier.

[Neon Free](https://neon.com/docs/introduction/plans) is one possible host. Check that the actual project is Free, with no payment method or billable add-on, before provisioning. Review storage, compute and transfer quotas. Service can be unavailable at quota exhaustion. A single run can use several MiB of both storage and transfer. Use only the dedicated sample workflow.

### Reproduction

Run `python3 scripts/postgres_check.py "$VISIONFLOW_IMAGE"` from the repository root on a Linux Docker engine. This uses a disposable PostgreSQL service with no TCP listener. The app writes to tmpfs. The test checks a real analysis, ownership, downloads and recovery from an empty disk after stop/start, process restart and full replacement. It also checks database downtime, restart and expiry. This test is independent of a cloud deployment.

For a real Render check, stop all manual health checks and close other app tabs. Run `APP_URL=https://cyash24f3-visionflow.onrender.com/ node persistence.mjs` in ui/ with Playwright and Chromium installed. The script requires PostgreSQL mode. It keeps only the original visitor cookie in memory and closes all browser contexts during 16 minutes of idle time. Confirm the spin-down in provider events. Once the wake check passes, restart the service and enter `restart` after it is healthy. Redeploy the same reviewed commit and enter `redeploy` after the new instance is live. Each transition must show a new process ID, identical content hashes, successful video playback and denial to a second guest. A failed or unchanged instance is inconclusive. Do not call a local simulation a cloud sleep test.

For rollback, use a tested PostgreSQL-compatible image with the same variables. Reverting to a SQLite-only image hides PostgreSQL history. Keep the database intact and restore the PostgreSQL configuration to regain access before expiry.

## Single-host deployment with SQLite

- Route an HTTPS origin root to the API's internal port 8011 behind a TLS proxy. Forward cookies, range requests and the X-VisionFlow header. Disable proxy caching for the API. Limit request bodies, connections and request rates at the proxy. Expose only HTTPS publicly. The example Compose binds to host loopback on 18011. Override the host mapping with VISIONFLOW_PORT or connect a proxy to the private service network. For standalone containers, PORT overrides the internal listener and health check together.
- Use one Uvicorn process and one replica. Mount a **dedicated** writable volume at /app/data for UID and GID 10001. Use a read-only root filesystem and a small writable /tmp. Do not point at the local development database. A new named Docker volume inherits directory ownership from the image. For an externally created empty directory arrange the same ownership first.
- The Compose profile limits the service to one CPU, 512 MiB, no extra swap and 128 processes. Reserve disk for the image, build workspace, bounded logs and at least 2 GiB for run data. The graph and sample are verified against fixed SHA-256 digests at startup. No model fetch, external inference endpoint, database port or API key is needed.
- GET /health checks detector availability, UI and sample files, SQLite access and storage permissions. Expect HTTP 200 with service visionflow and status ok. A failed startup or 503 should keep the proxy from routing traffic. Health alone cannot verify inference.
- Check the source and license links in the footer. The ONNX graph and application are AGPL-3.0. See [notices](../NOTICE.txt) for the clip, model and other credits. The CPU runtime uses the MIT-licensed onnxruntime wheel, Apache-licensed OpenCV bindings and imageio-ffmpeg with its bundled GPL FFmpeg binary and libx264. Wheel versions and hashes are pinned in [server.txt](server.txt). Build from source on the target. Retain notices and comply with the corresponding-source obligations if redistributing binaries.

## API and lifecycle

GET / opens the UI and issues an opaque Secure, HttpOnly, SameSite Strict cookie. GET /api/runs lists only this visitor’s unexpired runs. POST /api/runs accepts a JSON settings object such as `{"line":0.35}` and requires the same cookie and `X-VisionFlow: sample`. It returns 202 with a fresh ID. Poll GET /api/runs/{id} until complete. The same prefix supports /events, /metrics, /video and /frames/{index}. The React UI uses these endpoints. Server-side JSON settings are capped at 1 KiB, with a five-second body timeout. File uploads, URL ingestion, deletion, scoring, docs and admin endpoints are disabled.

One worker accepts one job at a time with no waiting queue. Concurrent requests receive 409. A five-minute processing deadline is checked on progress callbacks, and FFmpeg has a separate 120-second timeout. A hung native call may still require a container restart. The player can fall back to JPEG frames when MP4 encoding or playback fails. Request logs contain generated IDs, route names, status and timing. Job logs correlate the submission request ID and run ID.

The server UI checks health on page load and polls run status only during analysis. It sends no periodic keepalive requests while idle. On [Render Free](https://render.com/docs/free), the service sleeps after 15 minutes without inbound traffic. With default SQLite, local records and files disappear on sleep, restart or redeployment. In PostgreSQL mode the application can recover unexpired records and clips from the external database.

In SQLite mode results expire 30 minutes after submission. Cleanup runs on startup and every minute while running. Each session can hold eight runs, with 64 overall. A full history returns 429. Losing the session cookie also loses access. Startup marks interrupted work as failed. A persistent volume survives container replacement. Without a persistent mount, replacing or removing the container loses its writable layer. A read-only deployment without the writable mount cannot start.

## Recovery

Keep the previous tested public server image on the host. With PREVIOUS_IMAGE set to that exact tag, roll back using the same Compose project and volume.

```sh
VISIONFLOW_IMAGE="$PREVIOUS_IMAGE" docker compose -f compose.public.yaml up -d --no-build --force-recreate
curl --fail http://127.0.0.1:18011/health
```

For a first deployment with no previous server release, remove its proxy route and run `docker compose -f compose.public.yaml down` without removing volumes. Never route public traffic to the local upload-enabled Dockerfile. After any deployment, confirm two new jobs, event changes, server logs, storage and playback over HTTPS before advertising a URL.
