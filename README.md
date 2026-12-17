# AutoHoops

AutoHoops is our final project for EECS 149/249A at UC Berkeley. We're building an automated basketball shooter using the EastPoint Movin' Hoops tabletop basketball game.

The idea is to track a moving basketball hoop, predict where it'll be when the ball arrives, and time the shot accordingly. We're exploring two different ways of tracking the hoop: computer vision and IR break-beam sensors, and comparing how well each approach works.

## How it works

Our setup uses a USB webcam for computer vision, IR break-beam sensors for detecting hoop crossings, and a Raspberry Pi Pico 2 W to control the yaw and press servos.

We're experimenting with different firing strategies, including simple sensor-triggered firing, predicting the hoop's motion, and adjusting shot timing based on previous attempts.

One of the things we're particularly interested in is how camera-based tracking compares to break-beam-based timing in terms of accuracy, latency, and shooting performance. The game also has a random movement mode, which makes predicting the hoop's position more challenging.

## Simulation

We built a 3D simulation of the game so we can develop and test our vision code without always needing the physical setup. The model and textures were generated with Claude using reference images of the actual game.

### Rev3.3 vision and servo control

Run `./launch.sh mechanism --vision` from `autohoops-sim/` for the live
three-marker view. ID 6 anchors the court, 2 follows the backboard and 7
turns with the launcher. The [two-tag camera check](vision_detection/RIG.md#check-the-court-and-backboard)
works before the launcher is installed. See the [camera and marker guide](vision_detection/RIG.md)
and [backend and Pico 2 W guide](backend/README.md).

From this directory, run the moving-hoop feedback test with the simulator
environment and mock servos. It does not connect to hardware.

```sh
autohoops-sim/.venv/bin/python -B -m backend.check_sim --moving --video output/vision/backend-moving.mp4 --raw-video output/vision/backend-raw.avi
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --print-config
```

The video shows the camera, cup occupancy, lever, moving rim, yaw PID and
game states through preload, aiming, confirmed launch and recovery. Tune the
[host settings](backend/config.json), [vision thresholds](vision_detection/config_rig.json)
and [Pico servo calibration](backend/pico/settings.py) separately.
The [verification commands](backend/README.md#performance-and-verification)
cover simulated shots, camera throughput and lost feedback.

## Hardware

Our setup includes:

- EastPoint Movin' Hoops basketball game
- Raspberry Pi Pico 2 W
- USB webcam
- Two positional servos for yaw and lever press
- IR break-beam sensors
- External 5V power supply

## Team

Nathan Ou, Timothy Park, Surya Suresh

UC Berkeley — EECS 149/249A, Fall 2026
