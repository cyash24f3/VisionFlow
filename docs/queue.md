# Queue edition

Use **Benchmarks → Queue** in the browser release to play or scrub a recorded four-user batch. The replay uses actual WebSocket updates from the first four-client run of the full clip. Public visitors can compare two workloads without access to the private service. For live processing, start the queue edition below.

## Start with Docker Compose

Use a **dedicated private bucket and Redis database**. The dispatcher deletes expired jobs and unreferenced VisionFlow objects automatically. Back up existing data and review the retention periods before upgrading. Drain old workers first. Export or separately retire legacy records without owners. Do not share a bucket between deployments.

Provide the following through the environment or a local untracked env file.

| Variable | Value |
|---|---|
| VISIONFLOW_BUCKET | Existing bucket with list, read, write and delete permissions |
| AWS_ENDPOINT_URL_S3 | S3 endpoint reachable from the containers |
| AWS_DEFAULT_REGION | Bucket region, such as `garage` on the test instance |
| AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY | Bucket-scoped credentials |
| VISIONFLOW_PORT | Optional loopback port, default 8011 |
| VISIONFLOW_QUEUE_USERS | Optional bootstrap JSON mapping permanent usernames to distinct SHA-256 digests of random tokens |

```sh
docker compose -f compose.queue.yaml up -d --build --scale worker=2
docker compose -f compose.queue.yaml exec api python -m visionflow.access issue alice
curl -fsS http://127.0.0.1:8011/health
docker compose -f compose.queue.yaml logs -f dispatcher worker
```

Open [the workstation](http://127.0.0.1:8011/), sign in with the issued token, start analysis and select **Run in background**. Submit another clip. **Run history** refreshes while open and shows your latest 100 submissions. Select a job for live progress. Cancel active runs, retry failed jobs or delete inactive ones. The [clip limits](build.md) remain 50 MiB, 30 seconds and up to 1080p. Stop the services with `docker compose -f compose.queue.yaml down` after the jobs finish.

## Provision accounts

Run the issue command in a private terminal and deliver the printed token securely. Reissuing rotates it. Use `docker compose -f compose.queue.yaml exec api python -m visionflow.access revoke alice` to disable an account. Redis stores the managed credential digest or a disabled marker, overriding any bootstrap entry. Never recycle a username because it owns the run history. Keep Redis persistent and private. Restoring an older Redis backup can restore earlier credentials and sessions.

Without bootstrap or managed accounts, the queue denies all requests except health. To use bootstrap credentials, run `python -m visionflow.access` per user and configure the printed digests on the API. Changing that environment variable requires recreating the API. Managed changes take effect without a restart.

The workstation accepts HTTP Basic. Use a private window and close it to clear browser-cached credentials. Clients can exchange Basic credentials at `POST /api/session` for an eight-hour opaque Bearer token and a Secure, HttpOnly, SameSite=Strict cookie. `DELETE /api/session` revokes that session. It does not clear cached Basic credentials. Rotation and revocation invalidate sessions on the next request and open sockets on their next update or heartbeat (up to ten seconds). Other users’ runs return 404.

Keep the loopback binding. Outside loopback use TLS and a trusted proxy forwarding Host, Authorization, the original scheme and WebSocket upgrades. Restrict trusted proxy IPs, disable shared caching and rate-limit logins and uploads. Infrastructure operators can read jobs. Keep tokens out of logs and frontend bundles.

## Recovery and scheduling

1. FastAPI validates the file on temporary disk. One Redis transaction reserves capacity, indexes the owner and records a pending job before the S3 write. If the API dies, the sweep checks for the source after the grace period. It queues an existing upload and retires a missing one after the abandonment timeout. Storage errors other than a missing object defer the decision.
2. A queued Redis row is the durable request for work. Run **one dispatcher** per deployment. Every 250 ms it reserves up to the live worker count, subtracting processing jobs and outstanding reservations. The least recently served waiting owner goes first, then their oldest eligible job. Unclaimed reservations become eligible again after 30 seconds, including when publishing fails or its outcome is unknown. Celery messages contain only run and generation IDs.
3. A solo worker atomically claims a generation with a unique delivery ID. Redis compares status and ownership on progress and completion. A duplicate cannot take over a processing job. When progress stalls beyond the lease, the dispatcher changes the generation before retrying. Storage errors use two- and four-second delays. Automatic recovery and storage retries share a two-retry budget. Manual retry creates a new generation and rechecks quotas.
4. The worker writes JSON and video to its own delivery prefix before committing completion. Ambiguous completion leaves files for the sweep to inspect. Completed and cancelled jobs release their source. Failed jobs keep their source for retry. A deleting record persists until object removal succeeds, then the record and owner index entry disappear together.
5. A separate thread scans all job records and paginated S3 listings. It rechecks current metadata before removing aged, unreferenced sources, chunks or delivery files with recognized names. Active deliveries and committed results survive. Configure provider lifecycle rules separately for noncurrent versions on versioned buckets.

This provides at-least-once execution. Redis and S3 still have separate commit boundaries. Redis uses append-only persistence with a single instance. Losing job metadata can cause matching objects to be treated as orphans. Suspend the dispatcher during restores. Budget for a full scan each cycle and keep host clocks synchronized. Set the progress lease above the longest expected download, encode or upload without a progress update.

| Environment variable | Default | Meaning |
|---|---:|---|
| VISIONFLOW_USER_LIMIT | 8 | Active jobs per account, including partial uploads |
| VISIONFLOW_CAPACITY | 64 | Active jobs across all accounts |
| VISIONFLOW_LEASE_SECONDS | 300 | Maximum gap between processing updates |
| VISIONFLOW_SWEEP_SECONDS | 60 | Delay after each cleanup pass |
| VISIONFLOW_GRACE_SECONDS | 600 | Minimum orphan age and pending upload recovery delay |
| VISIONFLOW_COMPLETE_SECONDS | 604800 | Completed results and metadata |
| VISIONFLOW_FAILED_SECONDS | 86400 | Failed jobs and retry sources |
| VISIONFLOW_ABANDONED_SECONDS | 86400 | Idle uploads, stranded waiting jobs and cancelled records |

Use positive integers. Admission returns HTTP 429 and Retry-After when a limit is reached. The public `GET /health` checks S3, Redis, the dispatcher and workers. Each solo worker reports every five seconds after loading the detector. A heartbeat older than 15 seconds no longer counts. The response includes worker count, heartbeat ages, active slots, capacity and broker depth. HTTP 503 indicates unavailable dependencies or no fresh dispatcher or worker. A full but functioning queue still reports ready.

## API and resumable uploads

| Action | Interface |
|---|---|
| Submit or inspect | Multipart POST `/api/runs`, GET `/api/runs/{id}` |
| Follow progress | WebSocket `/api/runs/{id}/progress` with REST polling fallback |
| Cancel or retry | POST `/api/runs/{id}/cancel` or `/api/runs/{id}/retry` |
| Remove inactive job | DELETE `/api/runs/{id}` |
| Begin or resume | POST `/api/uploads` with JSON fields name, size in bytes, lowercase sha256 and settings |
| Append | POST `/api/uploads/{id}/parts?offset=N` with application/octet-stream, exactly the returned chunk size or remaining bytes |
| Verify and queue | POST `/api/uploads/{id}/finish` |

For files over 4 MiB in a secure browser context, reopen the identical file with the same settings and start analysis again to resume. The API returns the next committed offset. A stale cursor returns 409. Finish reconstructs the clip on temporary disk, verifies its digest and probes the video before queueing it. If interrupted during finalization, check history before starting again. Smaller files use the existing multipart path.

## Verification

```sh
uv sync --frozen --extra queue --extra onnx
PATH="$PWD/.venv/bin:$PATH" bash scripts/queue_check.sh
```

The queue CI job uses this same command on pull requests and pushes to main. It starts disposable Redis and Garage containers on randomly assigned loopback ports. Tests exercise storage faults, concurrent admission, interrupted uploads, session revocation, cancellation, retention and real ONNX inference. The recovery test kills the first worker, advances the stalled job timestamp past its lease, then checks replacement output, byte ranges and deletion. Only run the opt-in tests directly against empty, disposable services.

For native execution, build the UI and set the bucket variables, `VISIONFLOW_SINGLE_ENCODER=1` and `VISIONFLOW_REDIS_URL`. Run `python -m uvicorn visionflow.cluster:app --port 8011`, `python -m visionflow.maintenance` and one `celery -A visionflow.queue:celery worker --pool=solo --concurrency=1 -n vf1@%h` per worker with unique names. Use the project virtual environment.

## Concurrent workload

Two native Celery solo workers, FastAPI on loopback, Redis 8.10.3 and Garage 2.5.0 in Docker on Apple M5. Each client used its own authenticated account for HTTP and WebSocket progress. The two clips share the same scene and 416 px detector settings. Three rounds per clip covered 90 jobs and 9,450 frames under variable laptop load.

| Clip | Clients | Peak active | Batch s | Combined frames/s | Queue wait s | End-to-end p50 s | End-to-end p95 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 s | 1 | 1 | 7.37 | 20.35 | 0.06 | 7.27 | 7.27 |
| 10 s | 2 | 2 | 7.37 | 40.71 | 0.23 | 7.27 | 7.28 |
| 10 s | 4 | 2 | 13.54 | 44.32 | 3.46 | 10.18 | 13.44 |
| 10 s | 8 | 2 | 29.00 | 41.38 | 11.13 | 18.13 | 28.89 |
| 4 s | 1 | 1 | 1.96 | 30.55 | 0.24 | 1.89 | 1.89 |
| 4 s | 2 | 2 | 2.02 | 59.39 | 0.18 | 1.95 | 1.95 |
| 4 s | 4 | 2 | 5.53 | 43.44 | 1.21 | 4.09 | 5.44 |
| 4 s | 8 | 2 | 11.01 | 43.59 | 3.84 | 6.04 | 10.74 |

The full 960 × 540 clip contains 150 frames and 1,879,122 bytes. The 480 × 270 excerpt contains 60 frames and 256,003 bytes. At eight clients, two workers stayed busy while median wait rose to 11.13 seconds for the full clip and 3.84 seconds for the excerpt. Queue wait pools individual creation-to-start intervals. Other columns give medians of three batches. End-to-end latency runs from submission to the completion message. Batch time includes validation and deletion. The p95 values describe small samples. Host load varied and other tests ran during some batches, so these measurements cannot isolate the cost of authentication.

The [driver](../scripts/concurrency.py) checks the input digest, frame count, event bounds and a 20-byte video range. It also compares the full clip’s crossing classes, directions and frames with the bundled reference. Inspect the [full clip records](../ui/src/load.json), [short clip records](../ui/src/load-short.json), [replay](../ui/src/queue-replay.json) or [earlier unauthenticated data](queue-legacy.json).

To reproduce the workload, use a disposable deployment. Set the client variable `VISIONFLOW_BENCH_USERS` privately to a JSON object mapping eight different usernames to their private tokens. The driver cycles through the configured accounts. To run with one account instead, set `VISIONFLOW_QUEUE_USER` and `VISIONFLOW_QUEUE_TOKEN`. The browser smoke test uses that single-account pair and requires [Playwright Chromium](build.md).

```sh
python -m scripts.concurrency http://127.0.0.1:8011 --clients 4 2 1 8 8 4 2 1 1 2 4 8 --output .cache/full.json --trace .cache/replay.json
python -m scripts.concurrency http://127.0.0.1:8011 --clients 4 2 1 8 8 4 2 1 1 2 4 8 --short --output .cache/short.json
QUEUE_URL=http://127.0.0.1:8011/ node ui/queue-smoke.mjs
```
