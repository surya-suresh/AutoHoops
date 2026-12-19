#!/usr/bin/env bash
# Starts the simulator.
#   ./launch.sh                3D viewer
#   ./launch.sh mechanism      viewer with the servos on the red launcher
#   ./launch.sh elbow          the same with the two-joint nose (X22T) on the cam
# Options can follow, e.g. ./launch.sh viewer --overlay. Add --help to list them.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
cd "$(dirname "$0")"
PY=.venv/bin/python
[[ -x "$PY" ]] || { echo "run ./setup.sh first"; exit 1; }
cmd="${1:-viewer}"; shift || true
case "$cmd" in
  viewer)    exec "$PY" -m app.viewer "$@" ;;
  mechanism) exec "$PY" -m app.viewer --mechanism "$@" ;;
  elbow)     exec "$PY" -m app.viewer --mechanism --preset 8 --nose X22T "$@" ;;
  *) sed -n '2,6p' "$0"; exit 1 ;;
esac
