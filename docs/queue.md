# Queue edition

This edition uses operator-provisioned accounts. The API requires HTTP Basic authentication for the workstation, uploads, history, progress and artifacts. Only the health probe is public. A browser prompts for a username and a random token. The hosted guest demo and static browser release use separate execution paths.

## Provision accounts

Run `.venv/bin/python -m visionflow.access` once per user on a private terminal. Give the private token to that user through a secure channel. Set `VISIONFLOW_QUEUE_USERS` to a JSON object mapping permanent usernames to the printed SHA-256 digests, for example `{"alice":"<64 hex digits>","bob":"<different 64 hex digits>"}`. Replace the placeholders. The API requires this variable and workers do not need it. Only use generated high-entropy tokens here. Never commit them or store plaintext tokens in the configuration.

Each new job records the authenticated username on submission. Redis indexes the latest 100 jobs per owner. Requests for other users’ jobs and legacy jobs without owners return 404. Never recycle a username, which would transfer access to historical jobs. Drain the previous deployment before upgrading and export or retire ownerless jobs separately. To rotate a token or revoke access, change the mapping and recreate all API containers. This also closes existing sockets. Use a private browser window and close it to clear cached Basic credentials.

Keep the loopback binding. Outside loopback require TLS and a trusted reverse proxy that forwards Host, Authorization, WebSocket upgrades and the correct scheme. Restrict trusted proxy IPs, rate-limit uploads and logins and disable shared caching. The browser checks same-origin requests for mutations and WebSockets. Keep Redis, workers and the bucket private. Operators with infrastructure access can read all jobs.

## Start with Docker Compose

Use a dedicated private S3-compatible bucket and a key with list, read, write and delete permissions for that bucket. Supply these variables through your shell or an untracked local environment file. Never put credentials in the UI.

| Variable | Value |
|---|---|
| VISIONFLOW_QUEUE_USERS | JSON mapping of usernames to token digests |
| VISIONFLOW_BUCKET | Existing bucket name |
| AWS_ENDPOINT_URL_S3 | URL reachable from the API and worker containers |
| AWS_DEFAULT_REGION | Bucket region, for example `garage` on the test instance |
| AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY | Bucket-scoped credentials |
| VISIONFLOW_PORT | Optional loopback port, default 8011 |

```sh
docker compose -f compose.queue.yaml up -d --build --scale worker=2
curl -fsS http://127.0.0.1:8011/health
docker compose -f compose.queue.yaml logs -f worker
# After the jobs finish
docker compose -f compose.queue.yaml down
```

Open [the workstation](http://127.0.0.1:8011/), start analysis and select **Run in background**. Submit another clip. **Run history** reopens a job, including after a reload. It lists the latest 100 submissions. Cancel active jobs or retry failed ones. The same file size, duration and resolution limits apply as in the [local API](build.md).

## Data flow

1. FastAPI validates the upload using temporary disk, puts the source in S3 and records job state in Redis. Celery receives only run and generation IDs. The health endpoint probes Redis and the bucket. Check worker readiness separately.
2. A worker downloads to its own temporary directory and uses the existing ONNX CPU detector and crossing pipeline. Each worker process reuses one session and handles one job at a time. Scale the number of replicas based on CPU, RAM and scratch space. Encoding can require hundreds of MiB per active job.
3. Redis transactions check status, generation and delivery ownership before committing updates. Pub/Sub wakes WebSocket subscribers. Each connection reads a fresh snapshot, then updates on progress or heartbeat. The UI falls back to REST polling if the socket closes.
4. The worker uploads JSON and annotated video under a delivery-specific prefix before committing completion. The API proxies video byte ranges to S3. A stale or cancelled delivery cannot replace the current result. Completed and cancelled jobs request source deletion. Failed jobs keep their input for retry. Delete a run to remove its metadata and objects.

| Action | Interface |
|---|---|
| Submit and inspect | Existing multipart POST `/api/runs` and GET `/api/runs/{id}` |
| Follow progress | WebSocket `/api/runs/{id}/progress` |
| Cancel | POST `/api/runs/{id}/cancel` |
| Retry failed job | POST `/api/runs/{id}/retry` |
| Remove inactive job | DELETE `/api/runs/{id}` |

The worker checks cancellation at progress callbacks about every ten frames, then again after encoding. A running encoder can finish before cleanup. Storage and I/O errors get two automatic retries with two- and four-second delays. Invalid video fails immediately. Manual retry creates a fresh generation. Late acknowledgement allows redelivery after worker loss. Redis uses append-only persistence and a one-hour broker visibility timeout.

**Limits.** This setup has one Redis instance. Redis and S3 writes are separate, so a crash between writes can leave an orphan or a stranded job. Use a dedicated bucket, monitor queue age and reconcile stale jobs and objects. History display limits do not expire data. Set a retention policy appropriate for the deployment and remove old jobs through the API. No automatic bucket provisioning, high availability or autoscaling is configured.

## Concurrent workload

Two native Celery solo workers, FastAPI on loopback, Redis 8.10.3 and Garage 2.5.0 in Docker, Apple M5 with 24 GB RAM. Each client submitted the same 10-second, 150-frame sample at 416 px. Three rounds covered 45 jobs and 6,750 processed frames. Results represent a repeated clip under variable laptop load. They measure simultaneous execution and queueing on one host.

| Clients | Peak active | Batch seconds | Combined frames/s | Queue wait s | End-to-end p50 s | End-to-end p95 s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 6.28 | 23.90 | 0.01 | 6.20 | 6.20 |
| 2 | 2 | 7.27 | 41.28 | 0.01 | 7.19 | 7.20 |
| 4 | 2 | 17.87 | 33.58 | 3.25 | 13.33 | 17.80 |
| 8 | 2 | 33.32 | 36.02 | 11.68 | 21.60 | 33.25 |

The published workload predates authentication. A separate [two-client functional check](queue-auth-check.json) used authenticated HTTP and WebSockets during the UCSD evaluation and other concurrent work. Both jobs overlapped and passed event and video checks. This single batch took 75.33 seconds (3.98 combined frames/s) under heavy host load. It does not isolate authentication overhead. The two-client median throughput was 1.73× the single-client value. More submissions raised queue wait as the two workers saturated. Peak activity uses overlapping worker start and completion timestamps. Queue wait is the pooled median from creation to worker start. Other columns are medians of three batch measurements. End-to-end time spans submission through the completion message. Batch wall time also includes event checks, a 20-byte video range request and cleanup. Small batches make tail percentiles descriptive only.

[All job records](../ui/src/load.json) include timestamps, latency, frame counts, event counts and WebSocket message counts. [The driver](../scripts/concurrency.py) checks input hashes, processed frames, expected event classes, directions and frame indices, and video range responses. It deletes its successful jobs. Use a disposable instance. Set client variables `VISIONFLOW_QUEUE_USER` and `VISIONFLOW_QUEUE_TOKEN` for an account provisioned above. The driver and browser test use these for HTTP and progress sockets.

```sh
uv sync --frozen --extra queue --extra onnx
.venv/bin/python -m scripts.concurrency http://127.0.0.1:8011 --clients 1 2 4 8 8 4 2 1 2 4 1 8
QUEUE_URL=http://127.0.0.1:8011/ node ui/queue-smoke.mjs
```

For native execution, build the UI and set the same bucket variables plus `VISIONFLOW_REDIS_URL` for a dedicated Redis instance. Use `VISIONFLOW_SINGLE_ENCODER=1`. Run `.venv/bin/python -m uvicorn visionflow.cluster:app --port 8011` and one `.venv/bin/celery -A visionflow.queue:celery worker --pool=solo --concurrency=1 -n vf1@%h` per worker with unique names. To exercise cancellation and fault injection against isolated services run `VISIONFLOW_TEST_QUEUE=1 .venv/bin/python -m pytest -q tests/test_queue.py`. Frontend smoke tests need the [UI dependencies and Playwright Chromium](build.md).
