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

if [ -z "${MODELANVIL_EXECUTOR:-}" ]; then
    echo "ERROR: Set MODELANVIL_EXECUTOR to trusted installed Python code (module:callable). No executor is installed by default." >&2
    exit 2
fi
export MODELANVIL_ENDPOINT="$endpoint"
export MODELANVIL_EXECUTOR

echo "ModelAnvil runner starting (pool=${MODELANVIL_POOL:-unset}, worker_id=${MODELANVIL_WORKER_ID:-unset})"
echo "Diagnostic hardware inventory (not schedulable capacity or automatic registration):" >&2
python -m modelanvil.worker_agent --detect-hardware >&2 || true

exec python -m modelanvil.worker_agent
