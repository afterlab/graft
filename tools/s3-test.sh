#!/usr/bin/env bash
# Runs the object-storage tests (crates/graft-publish/tests/docker_s3.rs) against a throwaway SeaweedFS in Docker:
# one container of its own (never another one), on a free port bound to 127.0.0.1, with no volume to keep.
# SeaweedFS is the test server because it is open source and maintained (MinIO's free images stopped in 2025).
#
#   tools/s3-test.sh [extra cargo test arguments]
#
# GRAFT_S3_SERVER=minio runs the same tests against MinIO instead (the image must be on disk; set GRAFT_S3_IMAGE to
# it): a second server, because it refuses a missing bucket where SeaweedFS makes it. GRAFT_S3_IMAGE (default
# chrislusf/seaweedfs:3.97), GRAFT_S3_CONTAINER (default graft-s3-test-<pid>) and GRAFT_S3_PORT (default: a free
# one) change what runs. Only the container this script started is removed, when
# it ends (also on failure or Ctrl-C). The access key and secret below are made up for this container.
set -euo pipefail

kind="${GRAFT_S3_SERVER:-seaweedfs}"
image="${GRAFT_S3_IMAGE:-chrislusf/seaweedfs:3.97}"
name="${GRAFT_S3_CONTAINER:-graft-s3-test-$$}"
access="GRAFTTESTACCESSKEY01"
secret="graft/test/secret+key/0123456789abcdefABCD"

port="${GRAFT_S3_PORT:-}"
if [ -z "$port" ]; then
  for p in $(seq 28333 28400); do
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then port=$p; break; fi
  done
fi
[ -n "$port" ] || { echo "no free port found" >&2; exit 1; }

work="$(mktemp -d)"
started=0
cleanup() {
  if [ "$started" = 1 ]; then docker rm -f "$name" >/dev/null 2>&1 || true; fi
  rm -rf "$work"
}
trap cleanup EXIT INT TERM

if [ "$kind" = minio ]; then
  docker run -d --name "$name" -p "127.0.0.1:$port:9000" -e MINIO_ROOT_USER="$access" -e MINIO_ROOT_PASSWORD="$secret" \
    "$image" server /data >/dev/null
else
  cat > "$work/s3.json" <<JSON
{"identities":[{"name":"graft","credentials":[{"accessKey":"$access","secretKey":"$secret"}],"actions":["Admin","Read","Write","List","Tagging"]}]}
JSON
  chmod 644 "$work/s3.json"
  docker run -d --name "$name" -p "127.0.0.1:$port:8333" -v "$work/s3.json:/etc/seaweedfs/s3.json:ro" \
    "$image" server -dir=/data -s3 -s3.config=/etc/seaweedfs/s3.json -master.volumeSizeLimitMB=1024 -volume.max=64 >/dev/null
fi
started=1

# Ready when the S3 port answers (a request without a signature is refused, which is an answer).
code=""
for _ in $(seq 1 90); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/" || true)"
  if [ "$code" = 403 ] || [ "$code" = 200 ] || [ "$code" = 400 ]; then break; fi
  sleep 1
done
[ "$code" = 403 ] || [ "$code" = 200 ] || [ "$code" = 400 ] || { docker logs "$name" 2>&1 | tail -30 >&2; echo "$kind did not start" >&2; exit 1; }
echo "$kind ($image) as $name on 127.0.0.1:$port"

export GRAFT_S3_TEST_ENDPOINT="http://127.0.0.1:$port"
export GRAFT_S3_TEST_ACCESS="$access"
export GRAFT_S3_TEST_SECRET="$secret"
export GRAFT_S3_TEST_SERVER="$kind"
export GRAFT_S3_TEST_REGION="us-east-1"
export GRAFT_S3_TEST_REQUIRED=1
# The whole workspace, as the other tests of CI: for another choice of packages Cargo builds the dependencies again.
cargo test --locked --workspace --test docker_s3 "$@" -- --nocapture --test-threads=1
