FROM node:24-bookworm-slim AS ui
WORKDIR /ui
COPY ui/package*.json ./
RUN npm ci --no-audit --no-fund
COPY ui/ ./
RUN npm run build

# Optional BuildKit context for a local cache of wheel files.
FROM scratch AS wheelhouse
COPY pyproject.toml /

FROM python:3.12-slim-bookworm
ENV PYTHONUNBUFFERED=1 UV_NO_CACHE=1 PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/* && pip install --no-cache-dir uv==0.12.1
COPY pyproject.toml uv.lock ./
ARG EXTRAS="--extra model"
RUN --mount=type=bind,from=wheelhouse,target=/wheels \
    if ls /wheels/*.whl >/dev/null 2>&1; then \
      uv export --frozen $EXTRAS --no-dev --no-emit-project -o /tmp/requirements.txt && \
      uv venv && uv pip install --no-index --find-links /wheels --require-hashes -r /tmp/requirements.txt; \
    else uv sync --frozen $EXTRAS --no-dev; fi
COPY visionflow/ visionflow/
COPY samples/ljubljana.mp4 samples/
COPY --from=ui /ui/dist ui/dist
RUN useradd --create-home flow && mkdir -p data .cache models && chown flow:flow data .cache
USER flow
EXPOSE 8011
CMD ["python","-m","uvicorn","visionflow.api:app","--host","0.0.0.0","--port","8011"]
