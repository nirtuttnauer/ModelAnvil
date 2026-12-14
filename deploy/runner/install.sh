#!/usr/bin/env bash
set -euo pipefail

# Lightweight bare-metal installer for a ModelAnvil outbound runner.
# Usage:
#   ./deploy/runner/install.sh [--dir /opt/modelanvil-runner] [--gpu]

INSTALL_DIR="${MODELANVIL_RUNNER_DIR:-$HOME/.local/share/modelanvil-runner}"
INSTALL_GPU=0
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --dir) INSTALL_DIR="$2"; shift 2 ;;
        --gpu) INSTALL_GPU=1; shift ;;
        *) echo "Unknown option: $1" >&2; exit 2 ;;
    esac
done

echo "Installing ModelAnvil runner into $INSTALL_DIR..."
mkdir -p "$INSTALL_DIR"
python3 -m venv "$INSTALL_DIR/.venv"
"$INSTALL_DIR/.venv/bin/python" -m pip install --upgrade pip
"$INSTALL_DIR/.venv/bin/python" -m pip install -r "$REPO_ROOT/requirements.txt"
if [ "$INSTALL_GPU" -eq 1 ]; then
    "$INSTALL_DIR/.venv/bin/python" -m pip install -r "$REPO_ROOT/requirements.gpu.txt"
fi

cat > "$INSTALL_DIR/start-runner.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$REPO_ROOT\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$INSTALL_DIR/.venv/bin/python" -m modelanvil.worker_agent "\$@"
EOF
chmod +x "$INSTALL_DIR/start-runner.sh"

echo "Detected hardware capabilities:"
PYTHONPATH="$REPO_ROOT" "$INSTALL_DIR/.venv/bin/python" -m modelanvil.worker_agent --detect-hardware

echo ""
echo "Runner installed. Start it with:"
echo "  MODELANVIL_URL=https://your-server MODELANVIL_WORKER_TOKEN=... MODELANVIL_WORKER_ID=1 MODELANVIL_POOL=default $INSTALL_DIR/start-runner.sh"
