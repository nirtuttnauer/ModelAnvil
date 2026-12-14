#!/usr/bin/env bash
set -euo pipefail

# Standalone bare-metal installer for a ModelAnvil outbound runner.
# The install directory receives its own runtime copy; the source checkout may
# be removed after installation. Trusted custom executors must be installed in
# the venv separately or copied into the runtime before starting.
# Usage:
#   ./deploy/runner/install.sh [--dir /opt/modelanvil-runner] [--gpu]

INSTALL_DIR="${MODELANVIL_RUNNER_DIR:-$HOME/.local/share/modelanvil-runner}"
INSTALL_GPU=0
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

usage() {
    echo "Usage: $0 [--dir DIRECTORY] [--gpu]"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dir)
            if [ "$#" -lt 2 ] || [ -z "$2" ]; then
                echo "--dir requires a directory" >&2
                exit 2
            fi
            INSTALL_DIR="$2"; shift 2 ;;
        --gpu) INSTALL_GPU=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

echo "Installing ModelAnvil runner into $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR/runtime"
python3 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/python" -m pip install --upgrade pip
"$INSTALL_DIR/.venv/bin/python" -m pip install -r "$REPO_ROOT/requirements.txt"
if [ "$INSTALL_GPU" -eq 1 ]; then
    "$INSTALL_DIR/.venv/bin/python" -m pip install -r "$REPO_ROOT/requirements.gpu.txt"
fi

# Copy only the runtime sources, never symlink back to a transient checkout.
tar -C "$REPO_ROOT" --exclude='__pycache__' --exclude='*.pyc' \
    -cf - modelanvil contracts catalog VERSION LICENSE NOTICE \
    | tar -C "$INSTALL_DIR/runtime" -xf -

{
    printf '%s\n' '#!/usr/bin/env bash' 'set -euo pipefail'
    printf 'export PYTHONPATH=%q${PYTHONPATH:+:$PYTHONPATH}\n' "$INSTALL_DIR/runtime"
    printf 'exec %q -m modelanvil.worker_agent "$@"\n' "$INSTALL_DIR/.venv/bin/python"
} > "$INSTALL_DIR/start-runner.sh"
chmod +x "$INSTALL_DIR/start-runner.sh"

echo "Diagnostic hardware inventory (not schedulable capacity or automatic registration):"
"$INSTALL_DIR/start-runner.sh" --detect-hardware

echo ""
echo "Runner installed with a private runtime copy. Start it with:"
echo "  MODELANVIL_URL=https://your-server MODELANVIL_WORKER_TOKEN=... MODELANVIL_WORKER_ID=1 MODELANVIL_POOL=default MODELANVIL_EXECUTOR=trusted_package.remote:execute $INSTALL_DIR/start-runner.sh"
