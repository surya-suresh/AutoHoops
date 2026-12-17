# AutoHoops

A camera tracks a moving hoop and a spring launcher on an EastPoint tabletop game.
The laptop estimates hoop phase, predicts the arrival bearing and corrects yaw
using visual feedback. A Pico 2 W drives the GP0 yaw servo and GP1 press servo.
The simulator model and textures were generated with Claude using reference images of the game.

## Start here

Run from the repository root on macOS with Python 3.12 or 3.13. Setup creates the
shared environment and runs tests. The synthetic dashboard needs no camera or Pico.

```sh
autohoops-sim/setup.sh
PY=autohoops-sim/.venv/bin/python
"$PY" -m backend.station --demo --auto
```

| Task | Command |
|---|---|
| Interactive simulator with vision | `autohoops-sim/launch.sh mechanism --vision` |
| Rendered moving-hoop feedback test | `"$PY" -m backend.check_sim --moving --video output/vision/backend-moving.mp4` |
| Backend, vision and forecast tests | `./verify.sh` |
| Add simulator tests, a moving shot and cancellation | `./verify.sh --full` |
| Live camera preview with simulated outputs | `"$PY" -m backend.station --auto --source 0` |

The rendered check uses the visual preload controller and mock hardware. The
station demo uses the deployed timed GP1 sequence with synthetic observations.
Use both checks to cover the two control paths. Metal and shared memory are
required for the full simulator suite.

## Physical rig

Use the [camera and marker guide](vision_detection/RIG.md) and
[station setup](backend/README.md) first. Camera intrinsics, servo references
and logs stay local. Verify travel and clearance unloaded. Run one client at a time.
**Arm AUTO can fire without further input.** Space stops PWM. Keep the servo power
disconnect accessible.

```sh
PY=autohoops-sim/.venv/bin/python
ls /dev/cu.usbmodem*
PORT=/dev/cu.usbmodem1101    # match the connected Pico
```

Choose one command. Calibration sends the starting pulse on Arm. The full-range
GP1 example assumes 572 µs is a verified rest on this linkage.

```sh
"$PY" -m backend.calibrate_yaw jog --port "$PORT" --speed 20
"$PY" -m backend.calibrate_press jog --port "$PORT" --full-range --speed 200 --start-us 572
"$PY" -m backend.yaw_pid --port "$PORT" --kp 0.28 --ki 0.65 --kd 0.008
"$PY" -m backend.station --port "$PORT"
"$PY" -m backend.station --port "$PORT" --auto
"$PY" -m backend.station --port "$PORT" --auto --collect --horizon-s 0.466
```

[Station settings](backend/config.json) · [Yaw map](backend/yaw_map.json) ·
[Press map](backend/press_map.json) · [Forecast evaluation](poster/README.md) ·
[Simulator guide](autohoops-sim/README.md)

## Team

Nathan Ou, Timothy Park, Surya Suresh

UC Berkeley — EECS 149/249A, Fall 2026
