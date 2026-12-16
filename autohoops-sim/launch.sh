#!/usr/bin/env bash
# AutoHoops Sim launcher.
#   ./launch.sh                 interactive viewer (default)
#   ./launch.sh viewer [args]   viewer; e.g. --quality high_fidelity --stream --overlay
#   ./launch.sh mechanism       viewer with the printed servo mechanism fitted to the red launcher
#   ./launch.sh webcam          OpenCV window fed by the simulated webcam (examples/opencv_loop.py)
#   ./launch.sh server          headless shared-memory webcam server (read with examples/live_client.py)
#   ./launch.sh dataset [args]  scripts/generate_dataset.py
#   ./launch.sh evaluate [args] examples/evaluate_detector.py
#   ./launch.sh bench           benchmarks -> outputs/benchmarks
#   ./launch.sh validate        check rendered masks against projected ground truth
#   ./launch.sh assets          export the model as GLB files to assets/models
#   ./launch.sh test            pytest
#   ./launch.sh check-vision    compare fitted webcam tracks with simulator labels
#   ./launch.sh check-shot      check scale, timing and mean force on the ball
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1  # the shared vision folder contains tracked bytecode
cd "$(dirname "$0")"
PY=.venv/bin/python
[[ -x "$PY" ]] || { echo "run ./setup.sh first"; exit 1; }
cmd="${1:-viewer}"; shift || true
case "$cmd" in
  viewer)   exec "$PY" -m app.viewer "$@" ;;
  check-vision) exec "$PY" -m scripts.check_rig_vision "$@" ;;
  check-shot) exec "$PY" -m scripts.check_launch "$@" ;;
  mechanism) exec "$PY" -m app.viewer --mechanism "$@" ;;
  webcam)   exec "$PY" examples/opencv_loop.py "$@" ;;
  server)   exec "$PY" scripts/webcam_server.py "$@" ;;
  dataset)  exec "$PY" scripts/generate_dataset.py "$@" ;;
  evaluate) exec "$PY" examples/evaluate_detector.py "$@" ;;
  bench)    exec "$PY" scripts/benchmark.py "$@" ;;
  validate) exec "$PY" scripts/validate_projection.py "$@" ;;
  test)     exec "$PY" -m pytest -q tests "$@" ;;
  assets)   exec "$PY" scripts/build_assets.py "$@" ;;
  *) sed -n '2,14p' "$0"; exit 1 ;;
esac
