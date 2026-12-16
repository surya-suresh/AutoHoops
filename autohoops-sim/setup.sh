#!/usr/bin/env bash
# One-time setup on macOS (Apple Silicon). Installs sim and vision dependencies
# into a shared .venv and runs simulator, vision and backend tests.
set -euo pipefail
cd "$(dirname "$0")"

if [[ "$(uname -s)" != "Darwin" ]]; then echo "warning: developed for macOS; continuing anyway"; fi
if [[ "$(uname -m)" != "arm64" ]]; then echo "warning: not arm64 - native Apple Silicon is the tested target"; fi

PY="$PWD/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  bootstrap=""
  for candidate in python3.12 python3.13 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      version=$("$candidate" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
      case "$version" in 3.12|3.13) bootstrap="$candidate"; break;; esac
    fi
  done
  if [[ -z "$bootstrap" ]] && command -v uv >/dev/null 2>&1; then
    bootstrap=$(uv python find --system 3.12 2>/dev/null || uv python find --system 3.13 2>/dev/null || true)
  fi
  if [[ -z "$bootstrap" ]]; then
    echo "Install Python 3.12 or 3.13 to set up AutoHoops." >&2
    exit 1
  fi
  "$bootstrap" -m venv .venv
fi
version=$("$PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
case "$version" in
  3.12|3.13) ;;
  *) echo "The existing .venv uses Python $version. Recreate it with Python 3.12 or 3.13." >&2; exit 1 ;;
esac
echo "using $PY ($("$PY" -c 'import sys,platform; print(sys.version.split()[0], platform.machine())'))"
"$PY" -m pip install --upgrade pip >/dev/null
"$PY" -m pip install -r requirements.txt -r ../vision_detection/requirements.txt

echo "== GPU check (WebGPU -> Metal)"
"$PY" - <<'PY'
import simulation.renderer  # enables required GPU features
from pygfx.renderers.wgpu import get_shared
info = get_shared().adapter.info
print("adapter:", info.get("device"), "| backend:", info.get("backend_type"))
PY

echo "== simulator tests"
"$PY" -m pytest -q tests

echo "== vision tests"
(cd ../vision_detection && "$PY" -B -m unittest discover -s tests -v)

echo "== backend tests (mock servos)"
(cd .. && "$PY" -B -m unittest discover -s backend/tests -v)

echo
echo "Setup complete.  Start the viewer with:  ./launch.sh"
