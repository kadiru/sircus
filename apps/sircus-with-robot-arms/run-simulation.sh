#!/bin/bash
# Compatibility entry point. Physical operation stays in the existing operator workflow.
set -euo pipefail
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd)
if [ "${1:-}" = "--help" ]; then
    printf 'Usage: %s [PORT]\nRuns the existing offline two-arm viewer with physical control disabled. Default port: 8775.\n' "$0"
    exit 0
fi
PORT=${1:-8775}
if [ "$#" -gt 1 ] || ! [[ "$PORT" =~ ^[0-9]{1,5}$ ]] || [ "$PORT" -lt 1024 ] || [ "$PORT" -gt 65535 ]; then
    printf 'Expected one port number, 1024..65535. No controller options are accepted.\n' >&2
    exit 2
fi
PYTHON=${SIRCUS_PYTHON:-$ROOT/sircus/simulation/.venv/bin/python}
if [ ! -x "$PYTHON" ]; then
    printf 'Set SIRCUS_PYTHON to the existing simulation Python environment, or follow docs/UBUNTU_SETUP.md.\n' >&2
    exit 2
fi
exec "$PYTHON" "$ROOT/sircus/simulation/server.py" --offline --physical-mode disabled --port "$PORT"
