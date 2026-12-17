#!/usr/bin/env bash
# Run from any directory. All actuators are simulated.
set -euo pipefail
cd "$(dirname "$0")"
PY="$PWD/autohoops-sim/.venv/bin/python"
[[ -x "$PY" ]] || { echo "Run autohoops-sim/setup.sh first" >&2; exit 1; }
case "${1:-}" in
  ""|--full) ;;
  *) echo 'Usage: ./verify.sh [--full]' >&2; exit 2 ;;
esac
export MPLBACKEND=Agg
if [[ ${1:-} == --full ]]; then export AUTOHOOPS_SWEEP=1; fi
"$PY" -m unittest discover -s backend/tests -q
(cd vision_detection && "$PY" -m unittest discover -s tests -q)
"$PY" -m unittest discover -s poster -q
for tool in station yaw_pid calibrate_yaw calibrate_press press_marks run benchmark check_replay check_sim; do
  "$PY" -m "backend.$tool" --help >/dev/null
done
if [[ ${1:-} == --full ]]; then
  autohoops-sim/launch.sh test
  autohoops-sim/launch.sh mechanism --vision --help >/dev/null
  "$PY" -m backend.check_sim --moving --video output/vision/backend-moving.mp4
  "$PY" -m backend.check_sim --moving --cancel-at aiming
fi
