#!/usr/bin/env sh
set -eu

if [ "${1:-}" = "--detect-hardware" ]; then
    exec python -m modelanvil.worker_agent --detect-hardware
fi

if [ "$#" -gt 0 ]; then
    exec python -m modelanvil.worker_agent "$@"
fi

endpoint="${MODELANVIL_ENDPOINT:-${MODELANVIL_URL:-}}"
if [ -z "$endpoint" ]; then
    echo "ERROR: Set MODELANVIL_ENDPOINT (or MODELANVIL_URL) to your control plane URL." >&2
    exit 2
fi

# Normalize bare origin URLs (e.g. https://modelanvil.example.com) to /api/v1/workers/
case "$endpoint" in
    */api/v1/workers/) ;;
    */api/v1/workers) endpoint="${endpoint}/" ;;
    */) endpoint="${endpoint}api/v1/workers/" ;;
    *) endpoint="${endpoint}/api/v1/workers/" ;;
esac

export MODELANVIL_ENDPOINT="$endpoint"
export MODELANVIL_EXECUTOR="${MODELANVIL_EXECUTOR:-modelanvil.runners.training.executor:training_worker_executor}"

echo "ModelAnvil runner starting (pool=${MODELANVIL_POOL:-unset}, worker_id=${MODELANVIL_WORKER_ID:-unset})"
python -m modelanvil.worker_agent --detect-hardware || true

exec python -m modelanvil.worker_agent
