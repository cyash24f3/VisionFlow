#!/usr/bin/env bash
# Disposable loopback-only services. Never use an operator's database or bucket.
set -euo pipefail
work=$(mktemp -d)
trap 'for id in "${redis:-}" "${garage:-}"; do if [[ -n "$id" ]]; then docker rm -f "$id" >/dev/null; fi; done; rm -f "$work/garage.toml"; rmdir "$work"' EXIT
cat > "$work/garage.toml" <<EOF
metadata_dir = "/tmp/meta"
data_dir = "/tmp/data"
db_engine = "sqlite"
replication_factor = 1
rpc_bind_addr = "[::]:3901"
rpc_public_addr = "127.0.0.1:3901"
rpc_secret = "$(openssl rand -hex 32)"
[s3_api]
s3_region = "garage"
api_bind_addr = "[::]:3900"
EOF
redis=$(docker run -d -p 127.0.0.1::6379 redis:8.10.3-alpine)
garage=$(docker run -d -p 127.0.0.1::3900 -v "$work/garage.toml:/etc/garage.toml:ro" dxflrs/garage:v2.5.0)
garage_cli() { docker exec "$garage" /garage "$@"; }
for i in {1..30}; do
    if garage_cli status >/dev/null 2>&1; then break; fi
    sleep 1
done
node=$(garage_cli status | awk '/NO ROLE ASSIGNED/{print $1}')
garage_cli layout assign -z test -c 1G "$node" >/dev/null
garage_cli layout apply --version 1 >/dev/null
key=$(garage_cli key create integration)
AWS_ACCESS_KEY_ID=$(awk '/^Key ID:/{print $NF}' <<<"$key")
AWS_SECRET_ACCESS_KEY=$(awk '/^Secret key:/{print $NF}' <<<"$key")
export AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
garage_cli bucket create vf-test >/dev/null
garage_cli bucket allow --read --write vf-test --key integration >/dev/null
export VISIONFLOW_TEST_QUEUE=1 VISIONFLOW_SINGLE_ENCODER=1 VISIONFLOW_BUCKET=vf-test
export VISIONFLOW_REDIS_URL="redis://$(docker port "$redis" 6379)/0"
export AWS_DEFAULT_REGION=garage AWS_ENDPOINT_URL_S3="http://$(docker port "$garage" 3900)"
export VISIONFLOW_QUEUE_USERS="$(python -c 'import secrets,json; print(json.dumps({"ci":secrets.token_hex(32)}))')"
python -m pytest -q tests/test_queue.py
