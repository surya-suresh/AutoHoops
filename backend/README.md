# Pico 2 W basketball controller

The laptop runs OpenCV, the three-tag pose fit and a replaceable shot policy.
The Pico runs the yaw and lever servos, checks command freshness and performs
one press and return. USB serial is the initial transport. The default host
uses mock servos and the exact same MicroPython controller as the board.

## Try it without hardware

Run from the project root using the existing simulator environment. The last
two commands need the simulator's renderer. They feed only webcam images and
timestamps into vision, pass the resulting observations through the host and
mock Pico, then drive the simulated mechanism with accepted commands. Ground
truth checks the outcome afterward.

```sh
autohoops-sim/.venv/bin/python -B -m unittest discover -s backend/tests -v
autohoops-sim/.venv/bin/python -B -m backend.check_sim
autohoops-sim/.venv/bin/python -B -m backend.check_sim --moving
```

The static check starts at zero yaw with a +15 mm hoop. The moving check
fits the measured cam cycle. Both use the red-player sign convention. A
positive yaw turns the cup toward the player's left at the rim.

For a live simulator stream, start the viewer with `./launch.sh mechanism --stream`
from `autohoops-sim/`. From the repository root, run either command below.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --source sim:autohoops_cam --policy cam --arm-once
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --states output/vision/three-tags.jsonl --arm-once
```

For the second command, run `mkdir -p output/vision` and then
`autohoops-sim/launch.sh check-vision --states ../output/vision/three-tags.jsonl`
from the repository root. Streams, files and logs are one-way inputs.
A recorded yaw may never line up with a newly requested shot. Only
`check_sim` feeds commands back to the renderer. `--arm-once` is available
only with mock servos.

## Pico setup

1. Install [MicroPython for Pico 2 W](https://micropython.org/download/RPI_PICO2_W/).
   The firmware uses [RP2 USB serial](https://docs.micropython.org/en/latest/rp2/quickref.html),
   [PWM pulse widths](https://docs.micropython.org/en/latest/library/machine.PWM.html)
   and [nonblocking input polling](https://docs.micropython.org/en/latest/library/select.html).
2. Edit [settings.py](pico/settings.py). GP2 for yaw, GP4 for the press
   and 50 Hz are **examples**. Check both servo specifications, select
   compatible signal pins and use the servo-rated external supply with
   a shared ground. Verify direction and travel with unloaded servos before
   attaching the linkage. Enter measured pulse widths in microseconds for
   `YAW_US` at −30°, 0°, +30° and `PRESS_US` at rest and full down.
   Either direction is supported. Both tuples ship unset so the firmware
   refuses to enable PWM until calibrated. Change the rate and travel times
   to the measured values as well.
3. Copy the four files below to the board's filesystem root using
   [mpremote](https://docs.micropython.org/en/latest/reference/mpremote.html).
   Back up any other Pico programs first. These commands replace matching files.
   Close serial monitors before connecting the controller.

```sh
mpremote fs cp backend/pico/controller.py backend/pico/hardware.py backend/pico/settings.py backend/pico/main.py :
mpremote reset
```

4. Follow the [camera calibration guide](../vision_detection/RIG.md).
   Use the existing vision environment with `pyserial` installed. Try the
   camera with mock outputs first. Then replace the example device path
   with the Pico USB serial port for a physical run.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --config vision_detection/config_local.json --source 0 --show --policy cam
autohoops-sim/.venv/bin/python -B -m backend.run --config vision_detection/config_local.json --source 0 --port /dev/cu.usbmodemXXXX --policy cam
```

**A** arms one cycle. Yaw can start moving immediately. **S** cancels
and returns the lever. **Q** quits. The physical CLI requires a live camera,
a local config and manual arming. The old `vision.py --serial` V1 telemetry
is separate and cannot trigger this controller.

## Change the controller

A policy accepts a schema 2 state from `VisionPipeline.process` and returns
`(target_yaw_deg, request_press)`. Returning `None` cancels the cycle.
A custom policy may also hold a position with `(yaw, False)`. Pass a Python
callable to `VisionController` or use `--policy my_module:decide` with a
module on the host import path.

- `RailPolicy` is the default. It converts forecast pixel displacement to
  metres using lens calibration and the local projected rail direction.
  It withholds a press outside the ±44 mm rail envelope.
- `--policy cam` estimates phase from up to 1.8 s of observed board offsets
  and the simulator's measured 2.831 s cam profile. It assumes speed scale 1
  and standard travel. It waits for at least 0.4 s of observations and
  withholds presses on poor or ambiguous fits. Use this for the measured
  moving game.
- `--center-px X --px-per-degree K` selects a linear pixel calibration.
  Measure the zero-yaw impact position and signed slope using the mounted
  camera. Recalibrate if the view changes.

The default horizon of 0.706 s comes from the simulator's command delay
and flight time. Set `--horizon-s` using measured camera, transport, servo
and ball timing for this rig. Abrupt reversals can defeat a constant-velocity
forecast. A simulator pass does not establish physical accuracy.

```python
from backend.host import DryRun, VisionController, CamPolicy

control = VisionController(DryRun(), CamPolicy())
control.arm()  # one explicit request after the operator is ready
# At each frame, now_s and state["t_s"] use the same monotonic clock.
phase = control.update(state, now_s)
# On shutdown or a capture failure
control.stop()
```

Replace `DryRun` with a link implementing `advance(now_s)`,
`send(action, yaw_centidegrees, age_ms)` and `stop()`. On the Pico, a driver
only needs `write(yaw_deg, depth)` and `off()`. Depth runs from 0 to 1.

## USB protocol and cancellation

Each ASCII line ends with LF. The host sends `Q` and receives `Q <ticket>`.
It sends `AH1 <ticket> <action> <yaw_centidegrees> <age_ms>` once and expects
`ACK <ticket> <phase>`. Each ticket is single-use. A new query invalidates
the previous ticket. `STOP` works without a ticket and returns `STOPPED`.
Malformed messages cancel control. Use a dedicated serial connection.

- `ARM` starts tracking, `TRACK` changes yaw, and `PRESS` requests the cycle.
  A moving servo returns `moving` and requires a new observation before
  another attempt. After acceptance, `KEEP` confirms fresh observations
  while the Pico presses, returns and parks. Yaw stays fixed through the
  lever cycle. A stopped downstroke immediately transitions to returning.
- Host checks include all three tags tracked, directly observed rim,
  increasing timestamps, loaded cup and resting lever before a press,
  and measured yaw within 1° of the requested heading. A lost track
  cancels the request. A sudden loss of vision during a press can still
  leave the ball in flight.
- Pico checks include ±30° yaw, 80 ms settling, 150 ms maximum estimated
  observation age including ticket transit, a 300 ms communications
  watchdog and a five-second tracking timeout. Camera exposure and
  buffering before read completion are outside that age estimate.
  The nonblocking loop uses [wrap-safe ticks](https://docs.micropython.org/en/latest/library/time.html).
  At idle both PWM duty cycles are zero.
