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

Use `autohoops-sim/launch.sh mechanism --auto-shoot` to watch the robot
controller drive the simulated mechanism. The interactive mechanism, rendered
check and replay all use the same `Station` and Pico command parser as the robot.
The full simulator suite requires Metal and shared memory.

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
[Press map](backend/press_map.json) · [Forecast evaluation](backend/collection/README.md) ·
[Simulator guide](autohoops-sim/README.md)

## Team

Nathan Ou, Timothy Park, Surya Suresh

UC Berkeley — EECS 149/249A, Fall 2026

## Where to make changes

| Directory or file | Responsibility |
|---|---|
| [backend/station.py](backend/station.py) | Live and preview sessions, ball detection gates, preload and fire decisions |
| [backend/aim/](backend/aim/) | Hoop prediction, yaw filtering, PID and pulse mapping shared by the station and GP0 tool |
| [backend/calibration/](backend/calibration/) | Manual jog window, commands and measurement logging for either servo |
| [backend/usb.py](backend/usb.py) and [backend/pico/](backend/pico/) | USB session and temporary MicroPython programs loaded by the station and calibration tools |
| [backend/replay.py](backend/replay.py) | Virtual Pico, replay clock and CAD mechanism adapter |
| [vision_detection/](vision_detection/) | Camera calibration, tag and ball tracking, printable targets |
| [autohoops-sim/](autohoops-sim/) | Rendered mechanism and physics model |
| [backend/collection/](backend/collection/) | Session logging, flight scoring, conformal evaluation and Matplotlib figures |

Keep recordings and machine-specific calibration in the ignored local `output/` directory.
Run `./verify.sh` for tests and command checks. Add `--full` for the simulator and rendered feedback checks.
