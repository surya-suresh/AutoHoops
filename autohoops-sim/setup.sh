#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon). Creates .venv, installs pinned deps
# and runs the test suite. Re-running is safe.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then echo "warning: developed for macOS; continuing anyway"; fi
if [[ "$(uname -m)" != "arm64" ]]; then echo "warning: not arm64 - native Apple Silicon is the tested target"; fi

PY=""
for c in python3.12 python3.13 python3.11 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    case "$v" in 3.11|3.12|3.13) PY="$c"; break;; esac
  fi
done
if [[ -z "$PY" ]]; then
  echo "Python 3.11-3.13 not found. Install one, e.g.:  brew install python@3.12"; exit 1
fi
echo "using $PY ($($PY -c 'import sys,platform; print(sys.version.split()[0], platform.machine())'))"

if [[ ! -x .venv/bin/python ]]; then "$PY" -m venv .venv; fi
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt

echo "== GPU check (WebGPU -> Metal)"
.venv/bin/python - <<'PY'
import simulation.renderer  # enables required GPU features
from pygfx.renderers.wgpu import get_shared
info = get_shared().adapter.info
print("adapter:", info.get("device"), "| backend:", info.get("backend_type"))
PY

echo "== tests"
.venv/bin/python -m pytest -q tests

echo
echo "Setup complete.  Start the viewer with:  ./launch.sh"
