# Rev3.3 tabletop basketball controller

The laptop runs OpenCV, estimates the moving rim position, closes the yaw loop
and decides when to request one press. The Pico 2 W runs both positional
servos over USB. On this rig **the yaw servo turns the launcher**. The
backboard slides on its own motor. The second servo presses and returns
the spring lever.

## Hardware setup

Install [MicroPython for Pico 2 W](https://micropython.org/download/RPI_PICO2_W/).
The station expects an idle MicroPython prompt and loads a temporary RAM program.
Leave the Pico at the MicroPython prompt. No persistent servo firmware is needed.

Use the [rig guide](../vision_detection/RIG.md) to calibrate the lens and launcher.
The station and standalone yaw tool default to
`output/vision/rig-verify/centered-yaw.json`. Supply `--config PATH` to all tools
if the profile lives elsewhere. The original aligned references belong in
`output/vision/{yaw,press}/center.json`. Keep them private to the calibrated rig.
Check the mechanical setup again after changing the linkage or camera.

## Combined GP0 and GP1 operator dashboard

Run from the vision checkout. Close the other camera and Pico tools first.
Choose one command. The station uses the same camera pipeline and YawLoop as
`backend.yaw_pid` and sends both channels over one USB connection. It loads
the temporary helper into RAM on the idle MicroPython prompt. No flash step
or second terminal is required.

```sh
PY=autohoops-sim/.venv/bin/python
"$PY" -B -m backend.station --demo
"$PY" -B -m backend.station
"$PY" -B -m backend.station --port /dev/cu.usbmodem1101
```

**Demo** uses synthetic yaw and a moving hoop. **Camera / no output** shows
camera 0 and simulates GP1 timing. In preview the launcher must actually
be aligned in the image for Fire to unlock. **Hardware** starts with PWM off.
Use the same lens profile and servo setup as the recordings. Both original
reference files must match. The Pico cannot read the shaft angles. Verify
the arm position, preload, release and return path empty before loading a
ball. Keep clear of the mechanism and the ball path. A spring may release
when output stops or during an unload.

### Automatic shots

The default station uses manual shots. Add `--auto` for automatic preload
and release after **Arm AUTO**. Test the first command with a synthetic ball,
then check camera detections without USB using the second command.

```sh
"$PY" -B -m backend.station --demo --auto
"$PY" -B -m backend.station --auto --source 0
"$PY" -B -m backend.station --auto --port /dev/cu.usbmodem1101 --horizon-s 0.466
```

**Keep clear before arming.** A ball already in the cup can trigger a shot
without any further input. The camera does not check for hands. Space exits
and cuts PWM. **Return** cancels a preload before Fire.

1. At rest, five positive cup readings in the last eight frames confirm a
   ball. The current frame must be positive. Set `ball.unknown_allowance`
   to zero for consecutive readings or three for the default window.
   If the lever fit is unknown on the single-view rig, **cup outline**
   counts a fresh orange circular match within 0.75 ball radii of the
   projected rest position. **ball only** and **ball (coast)** never
   confirm occupancy. Red plastic with little orange can confirm empty.
   The CSV records the effective reading and source in `auto_cup` and
   `cup_source` alongside the original lever-based `ball_in_cup`.
   Empty readings, lost yaw and camera gaps reset the count. Preload requires a fresh,
   reachable tracking target.
2. Once preload starts, the confirmation is latched because the moving
   lever can obscure the ball. The station may fire even if the ball
   subsequently moves or leaves the cup. It waits for Loaded, fresh tags
   and both yaw errors within 5° for 80 ms. It can fire automatically
   after tracking recovers within the loaded window.
3. After a shot, cancellation or timeout, the parked cup must read empty
   for three consecutive frames before another ball can start a cycle.
   Adjust `ball.present_frames` and `ball.empty_frames` in `backend/config.json`.

In **Predict**, use **−10 ms** and **+10 ms** or the bracket keys at rest
or before arming. The displayed **Arrival** time is the interval from the
Fire command to the ball crossing the rim plane. The separate
`prediction.yaw_lead_s` compensates for servo tracking delay. Changes last
for this run and appear in the station CSV as `horizon_ms`. Set the startup
value with `--horizon-s` or `prediction.horizon_s` in `backend/config.json`.
The 466 ms default is an initial estimate. To calibrate, record multiple
shots and measure command-to-release delay plus release-to-rim time.

In both automatic and manual station modes, GP0 holds the same command while
waiting for a ball. Vision keeps estimating hoop motion. Yaw PID starts after
preload is accepted and holds again after firing or cancellation. The standalone
yaw calibration and tracking tools still work without a ball.

### Manual shots

1. **Arm** commands measured yaw on GP0 and 572 µs on GP1. All three tags
   must be tracked. **Predict** is selected initially. **Aim now** follows the
   current hoop bearing. You can switch modes at rest.
2. **Ball in / Preload** is your confirmation that the ball is seated.
   The cup reading is advisory in this manual workflow. The Pico ramps to
   2052 µs and allows 120 ms to settle. Loaded means the command completed.
3. **Fire once** requires a current hoop tag, current yaw, a reachable aim
   and both measured and filtered yaw within 5° for at least 80 ms.
   The backend checks again on the next processed frame. A missed click is
   discarded. Reacquiring alignment never fires automatically.
4. The Pico ramps to 2500 µs, holds for 80 ms and returns to 572 µs.
   **Return** cancels a preload. A 4.2 s loaded timeout also returns to
   rest. A new preload is needed for each shot. The counter counts accepted
   Fire commands, not confirmed launches or scores.
5. **STOP / Space / Q** exits and cuts both outputs. Losing focus while
   armed also stops a hardware session. The Pico stops both channels when it
   receives no valid update for 150 ms. A lost acknowledgement ends the
   run without retry. Inspect the linkage before restarting.

**Camera delays in the live station.** If the next observation is late,
the station repeats the last acknowledged yaw command every 75 ms while
the control loop remains responsive. It discards stale frames and any
associated Fire or Preload click, including a frame that ages out just
before transmission. An accepted GP1 stroke still runs on the Pico.
After a gap, yaw and prediction must reacquire before Fire can unlock.

After 500 ms without a usable camera frame, or if a USB write would
come too close to the Pico watchdog deadline, the station ends the
armed session. It confirms shutdown and reloads the idle helper while
keeping the dashboard open. Check the linkage and click Arm again once
fresh tags return. A missing acknowledgement or failed shutdown is
still a hard stop. Timing constants are in `backend/station.py`.

The mint underline marks the selected aim mode. Click the filled mint
button to advance. Fire turns amber when available. In camera-only mode
the launcher angle comes from the real tag, so a stationary launcher can
stay outside the alignment window indefinitely. Use `--demo` for a moving
virtual launcher. Camera-only preview cancels the simulated cycle on a yaw
timeout and stays open. Click Arm again when tracking recovers.

[press_map.json](press_map.json) uses the three operator marks from
`jog-20261217-032935-373440.csv`. Arm immediately commands 572 µs.
Fire reaches the configured upper endpoint of 2500 µs. Check clearance
before arming. At the nominal 200°/s ramp rate, preload to fire takes
about 202 ms. Measure actual release timing before
tuning prediction. Use `--press-map` to test a separate file. GP0 uses
[yaw_map.json](yaw_map.json) and the physical profile in [config.json](config.json).
Adjust yaw gains with `--kp`, `--ki`, `--kd`. Set `--horizon-s` to measured
time from the Fire command to the rim, including lever delay (default
0.466 s). Inspect command, timing and measurement logs in
`output/vision/station/`. Use `backend.run` for virtual outputs only.

## Camera yaw PID on GP0

Use this after calibration to test yaw independently of the shot controller.
Keep the cup empty, the path clear and GP1 disconnected. Close other camera
and serial programs. The helper runs in Pico RAM and drives GP0 alone.

Run one command at a time from the repository root. The first uses simulated
feedback and hides both hoop readings for 160 ms on each fast return.
The second uses camera 0 and logs proposed outputs without USB.
The third enables hardware access and waits for **A** before sending PWM.

```sh
PY=autohoops-sim/.venv/bin/python
"$PY" -B -m backend.yaw_pid --demo
"$PY" -B -m backend.yaw_pid
"$PY" -B -m backend.yaw_pid --port /dev/cu.usbmodem1101
```

- **A** starts manual hold at the observed tag angle. This first command
  uses the estimated pulse mapping and may cause some movement.
- **← / →** change the target by 5° left or right. **0** aims straight ahead.
- **H** tracks the live rim bearing. **P** tracks the predicted bearing at
  ball arrival. Switch between them when tags 6, 7 and 2 are visible.
  **P** only aims. It holds position while waiting for a confident phase or
  half a second of stationary readings. It never sends a press command.
- **M** returns to manual hold at the current yaw. An arrow also returns to
  manual control.
- **Space / Q** or leaving the window ends control and stops PWM. Disconnect
  servo power if needed. The press servo and shot state machine stay idle.

Tags 6 and 7 measure launcher yaw in the board frame. Each fresh camera
sample drives one update of the existing `YawPID`. The Pico maintains 50 Hz
PWM between updates. If the linkage crowds the lower edge of tag 6, vision
tries a second set of ArUco threshold windows on the same image. Keep the
white margin clear across the entire yaw sweep. In both the GP0 panel and
combined station, missing launcher yaw freezes steering. While fresh frames
arrive, the controller repeats the last yaw command indefinitely, even
with all tags out of view. Three consecutive valid in-range yaw samples
(`yaw_tracking.reacquire_frames`) restore yaw feedback. Prediction may need
more time to rebuild its hoop history. The station blocks Preload and Fire
during recovery, discards clicks and requires fresh alignment again.
Return remains available and the Pico's loaded timer continues running.
Tracking resumes automatically. Space stops both outputs. The Pico stops
after 150 ms without commands. The standalone GP0 panel also stops after
150 ms without fresh frames. The combined station handles camera delays
as described above.

The panel compares the current rim bearing with the predicted arrival
bearing. **Aim** is the desired launcher yaw now. **Preview** accounts for
the time the yaw servo needs to follow the moving aim point.
The tracker fits the [cam curve](../autohoops-sim/configs/hoop/cycle.csv) to
the last 1.8 seconds of direct tag measurements. If the motor just started,
it can acquire timing from the latest 0.75 seconds. An extended Kalman filter
corrects the timing from measured displacement as the hoop moves. A stationary
hoop, unclear phase or poor fit disables the lead.

`yaw_lead_s` defaults to 0.210 s. The latest GP0 sweep showed about 156 ms
of delay. The additional time allows for smoothing and pulse interpolation.
Increase it if motion lags and decrease it if the launcher turns too soon.
`horizon_s` defaults to 0.466 s for the preloaded press and ball flight.
This is a simulation estimate. Override it in either controller with
`--horizon-s 0.466` once you have measured the actual crossing time.
In **P**, the controller compares camera yaw to the 466 ms prediction and
uses a 676 ms preview to start moving. **H** compares camera yaw to the
current rim and uses a 210 ms preview. Neither mode authorizes a shot.
`hoop_gap_s` defaults to 0.250 s since the last direct tag reading.
During short gaps the controller can follow a fitted cycle. Only fresh tag
measurements can authorize firing.
Set `yaw_lead_s` or `hoop_gap_s` to zero to disable that feature.

Both tracking modes continuously update the GP0 position inside the aiming
tolerance. In `yaw_tracking`, `smoothing_s` (0.060 s) filters the command,
`accel_deg_s2` (950°/s²) limits how quickly it changes speed, and `ramp_ms`
(32 ms) interpolates accepted pulses on the Pico in all three modes.
Set `ramp_ms` to zero for immediate pulse updates. The Pico still checks
each command and stops after 150 ms without a valid one. The full shot
controller retains its original stationary dwell and press checks.

[yaw_map.json](yaw_map.json) holds the initial linear fit for this linkage.
The Dec 16 18:51 sweep gave 0.085968° per µs and −0.654° at 1500 µs using
the raw tag angle. The fit has about 1° RMS error including direction changes
and camera delay. Check the sign and mechanical clearance on any new rig.
Automatic outputs stay inside the recorded 1290–1805 µs interval. The manual
jog tool has separate settings. Refit if the servo horn or tag mount changes.

Tune `pid`, `yaw.rate_deg_s` and `yaw.tolerance_deg` in a local JSON override
passed with `--control-config`. The default 120°/s is a command slew rate.
Inspect `output/vision/yaw/pid-gp0-*.csv` for actual response. It logs target,
measured yaw, error, commanded angle, pulse, PID contributions, camera processing
age and USB acknowledgement time. A blank pulse means no update was issued.
`hoop_deg` is the direct tag bearing. Compare `hoop_now_deg`, `hoop_source`,
`tag_gap_s`, `lead_s` and `cycle_rms_m` against `target_deg` on fast returns.
`aim_deg` is the PID reference, `target_deg` the servo preview and
`arrival_deg` the predicted rim bearing at `horizon_s`. Compare `arrival_deg`
with `hoop_deg` one horizon later. `command_rate_deg_s` is the planned
tracking speed. A USB acknowledgement confirms acceptance of the pulse,
which can take one ramp interval to reach the PWM output.
`yaw_estimate_deg` and `yaw_source` show the filter state. `rim_x_px` and
`rim_y_px` hold the tag-projected rim center when both court and backboard are tracked.

## Keyboard calibration

Use one servo at a time. Power the Pico 2 W by USB and use an external
regulated 5 V supply rated for at least 2 A for one DS3218. Join the supply
negative, servo ground and Pico GND (physical pin 3). Connect servo power
to the external positive terminal. Leave the other servo unplugged. See the
[Pico 2 W pinout](https://datasheets.raspberrypi.com/picow/pico-2-w-pinout.pdf)
and [DS3218 electrical ratings](https://www.dsservo.com/d_file/DS3218%20datasheet.pdf).

| Mode | Signal | Keys | Folder |
|---|---|---|---|
| `backend.calibrate_yaw` | GP0, physical pin 1 | ← left, → right | `output/vision/yaw/` |
| `backend.calibrate_press` | GP1, physical pin 2 | ↓ press, ↑ return toward rest | `output/vision/press/` |

Both tools default to the same hold-to-move profile for `demo` and `jog`.

Set `PY=autohoops-sim/.venv/bin/python` and `PORT=/dev/cu.usbmodem1101` in the
same terminal. Use the actual device path. Smooth travel defaults to 4.5°/s.
GP0 and full-range GP1 accept 1–200°/s. Try `demo` before hardware.

### Yaw only on GP0

```sh
PY=autohoops-sim/.venv/bin/python
"$PY" -B -m backend.calibrate_yaw demo
```

**Start with the launcher at its present center.** The GP0 signal cannot tell
us the actual angle of an unpowered servo. The camera can measure launcher yaw,
but it cannot tell us which pulse will hold that angle. An unknown gear ratio,
overshoot or a loose horn can exceed a software limit. Fit physical travel
limits at or inside ±10° of the original position before driving the linkage.
The camera guard reacts after a frame arrives.

1. With the mechanism still, save its original angle. This step uses camera 0
   and tags 6 and 7 only for yaw. It never opens USB. The center is the median
   of 12 stable frames. It stays fixed across restarts. The default lens and
   marker profile is `output/vision/rig-verify/centered-yaw.json` when present,
   otherwise `vision_detection/config_local.json`. Use the same `--config`
   and `--source` for all three commands.

```sh
"$PY" -B -m backend.calibrate_yaw reference
```

2. Switch off servo power and **mechanically disconnect the yaw servo from
   the launcher**. Only proceed if the bare shaft can rotate freely. The
   detached shaft can turn more than 10° when seeking neutral. If the shaft
   itself must stay within ±10°, stop after the camera reference until its
   current holding pulse is known. Use the Pico's actual USB device below.
   Follow the prompt to apply the [DS3218 neutral pulse](https://www.dsservo.com/d_file/DS3218%20datasheet.pdf#page=2)
   of 1500 µs briefly. Once pulses stop, switch power off. Reattach the
   linkage without shifting the centered shaft or the original launcher position.

```sh
PORT=/dev/cu.usbmodem1101
"$PY" -B -m backend.calibrate_yaw align-detached --port "$PORT"
```

3. Verify alignment, restore yaw power and run the command below for
   continuous control. The following safeguards apply only with `--step`.
   In step mode **A** enables GP0 only when the last 12 measurements are stable
   and within 0.75° of the saved neutral. **Left / Right** move one nominal
   0.5° shaft step, at most once every 350 ms. Left is positive yaw. Start
   with one tap, check the sign and return to center. If needed, restart
   with `--reverse`. **Space / Q** stops pulses and exits without a return
   move. The tool refuses to re-zero at an offset on the next run.

```sh
"$PY" -B -m backend.calibrate_yaw jog --port "$PORT"
```

In `--step` mode both ends cap commands at ±10° nominal shaft travel (1389–1611 µs).
The camera reference `zero_deg` in `output/vision/yaw/center.json` fixes the
original bounds. When a verified 1500 µs hold has a different camera reading,
`neutral_deg` stores that measured tag angle separately. The host and Pico
then reduce the symmetric command range by the offset and the 0.75° arming
tolerance, rounding inward to whole steps. The display shows both offsets.
The CSV reports `relative_deg` from the servo neutral and retains the
original reference as `original_zero_deg`. A new detached alignment clears
the measured hold. Never replace the original reference to clear an arming error.
At 8.5° measured travel from either reference, only steps back toward the
neutral command are accepted.
At 9.5°, missing or stale yaw, or a communication error, it ends the session.
The Pico cuts pulses after 350 ms of silence. Cutting pulses does not remove
servo power. If alignment or direction looks wrong, stop and power down.

Hold each position for a second. Visit both sides and return to center to see
deadband and backlash. The terminal prints stable readings and an estimate of
signed degrees per microsecond. `output/vision/yaw/` contains `center.json`
and timestamped CSV files with camera read times, tag angles, offsets and
acknowledged commands. Compare each command with later frames for delay and
settling. These measurements cover the tested interval only. The tool leaves
the PID, normal ±30° endpoints and press calibration unchanged.

### Calibrate a mounted servo while holding position

Use one axis at a time with its camera reference already recorded. Keep the
cup empty and the other servo disconnected. Use the arrows for positioning.
Keep hands clear and never force the powered shaft. A sends the displayed
pulse immediately. The Pico cannot read the starting shaft angle. Only arm
when that pulse is known to be safe on the mounted linkage. An earlier
alignment command alone cannot establish that the shaft actually moved.

Run either command with the existing alignment, or supply a known safe
integer pulse with `--start-us` for mounted calibration without detached
alignment. Existing alignment defaults to 1500 µs. Use `--reverse` for a
reversed linkage. The existing GP1 range remains 1500–1611 µs or 1389–1500
µs reversed. An arbitrary starting pulse can cause a sudden movement.

```sh
"$PY" -B -m backend.calibrate_yaw jog --port "$PORT"
"$PY" -B -m backend.calibrate_press jog --port "$PORT"
```

In the smooth window, press **A**, then use **← / →** for GP0 or **↓ / ↑**
for GP1. Release to hold. After at least 0.35 s and 12 stable new frames,
press **C** to record yaw center or empty lever rest (0–1°). C leaves PWM
active. Each save updates `output/vision/<axis>/held.json` and appends to
the session CSV. GP1 also saves the rest snapshot unless disabled. Keys
**1 / 2 / 3** remain observational marks. **Space / Q** turns pulses off.

Append `--use-held` to the same jog command to reuse the saved starting
pulse and direction on the next **A**. This leaves the original camera
reference, travel limits, PID and automatic firing settings unchanged.
Run `demo` to rehearse without hardware. Demo never updates held.json.

### Press only on GP1

For **manual full travel** use `backend.calibrate_press demo --full-range`
to preview or run the following command with a known safe starting pulse.

```sh
"$PY" -B -m backend.calibrate_press jog --port "$PORT" --full-range
```

This opt-in mode allows 500–2500 µs (nominal 0–180°) in both directions.
The display shows commanded shaft angle. The mounted linkage may have far
less travel. Keep hands and the launch path clear. Stop before a hard
stop. If it buzzes without moving, press Space and switch off servo power.
Arming commands the displayed pulse immediately (default 1500 µs) after
12 fresh camera frames. The camera must keep streaming. Ball presence and
lever angle are logged only. A seated ball can launch on arming or movement. Release an arrow to hold. After 0.35 s,
C records a visually confirmed rest without inferring lever angle. Use the
same flag with --use-held for a saved pulse outside the normal range.
Normal jog and automatic firing retain their separate limits.

### Standard GP1 jog

Keep the cup empty and the path clear. A spring can release when pulses stop.
Disconnect GP0 with power off. For a keyboard preview without USB or camera,
run `"$PY" -B -m backend.calibrate_press demo`.

1. With the cup empty, the lever at rest and the servo unpowered, record 12
   consecutive frames with visible tags 6 and 7 and a lever reading of 0–1°.

```sh
"$PY" -B -m backend.calibrate_press reference
```

2. With power off, mechanically disconnect the press servo from the lever.
   As for yaw, the free shaft can move more than 10° during alignment. Only
   proceed when this is safe. Restore power to the isolated servo and follow
   the prompt to establish the 1500 µs neutral.

```sh
"$PY" -B -m backend.calibrate_press align-detached --port "$PORT"
```

3. Switch servo power off, reconnect with the lever at rest and the shaft
   still centered, then restore power. Verify the physical travel limits.

```sh
"$PY" -B -m backend.calibrate_press jog --port "$PORT"
```

Press **A** once the screen shows a stable empty cup at rest. Briefly hold
**↓** to press, release to hold position, then hold **↑** to return to rest.
The window shows the measured lever angle and commanded shaft angle separately.
Verify direction
before continuing. If reversed, return to zero and restart with `--reverse`.
The Pico enforces one-sided travel from rest to 111 µs (about 10° nominal
shaft movement). The camera estimates lever travel in 1° increments. At 4° only return commands
are accepted. A reading of 6° or more, an occupied or uncertain cup or
lost feedback ends the session. These conservative initial thresholds are
for manual calibration only. They do not establish a safe preload or fire
position. Use **Space / Q** to stop pulses and exit.

### Mark the three GP1 positions by eye

Try `"$PY" -B -m backend.calibrate_press demo` first. In either the GUI or
terminal, release the arrow and visually check the mechanism before pressing a
number. The number keys only label the last acknowledged pulse. They never
command motion. The demo uses synthetic pulses and observations.

| Key | CSV position | What to observe with the cup empty |
| --- | --- | --- |
| **1** | `rest` | The lever is unloaded and the linkage is clear. Mark again after returning. |
| **2** | `preload` | The mechanism is loaded, can hold without tripping, and can return to rest without firing. |
| **3** | `fire` | The intended end of the stroke after the mechanism trips. Leave this unmarked if unverified or unreachable. |

For hardware, complete the reference and detached alignment above. Use
`"$PY" -B -m backend.calibrate_press jog --port "$PORT"` to
save a local JPEG at each mark. Use `--no-snapshots` for CSV only. No extra
tag on the press servo is needed. Standard jogging still checks the existing
tags, lever and empty cup. The 4° return-only threshold may prevent reaching
the trip point. Never substitute the travel limit for a fire measurement.

First check **1 → 2 → 1**. Repeat with the same approach direction and
compare the values after returning. Only record **1 → 2 → 3 → 1** if the
full stroke can be observed within the existing limits. Each new mark needs
a new command and a subsequent camera frame. The CSV records the pulse,
approach, time since the command, camera timestamp and optional image name.
Review each session independently from the repository root.

```sh
autohoops-sim/.venv/bin/python -B -m backend.press_marks output/vision/press/jog-*.csv
```

Check the count, median, range and signed pulse differences. Overlapping
ranges or inconsistent ordering need another measurement. The pulse span
fraction describes the command only. It cannot establish lever angle,
release timing or actual preload depth. The mark time includes human reaction
time. Measure the actual release delay separately from a synchronized
recording. Marks do not update the station. Review them before editing [press_map.json](press_map.json).

## Recording shots

From the repository root, rehearse with simulated data first.

```sh
autohoops-sim/.venv/bin/python -B -m backend.station --demo --auto --collect
```

The demo provides one synthetic ball. For real recordings use the Pico port.

```sh
autohoops-sim/.venv/bin/python -B -m backend.station --port /dev/cu.usbmodem1101 --auto --collect
```

Each launch of the program creates a new session under
`output/vision/station/collections/live-<timestamp>/`. Keep the camera, horizon,
Predict mode and calibration fixed across calibration and test runs. Check the
camera sees the entire trajectory and moving rim. The saved images contain the
camera field of view. Clear the mechanism before arming. Arm AUTO can fire
without a click. Use Space to stop at any time.

1. Click Arm AUTO. Wait for the parked lever and place a ball. Keep clear.
2. After the shot, press M for make, X for miss, N if Fire did not release the
   ball, or I if uncertain. U reopens the most recent result for correction.
   Wait for the dashboard to acknowledge the label. Check the label before
   loading the next ball.
3. A fresh empty cup is required after labeling. A ball still in the launcher
   can fire on rearming. Stop and power down before clearing jams.
4. After ten fire commands, label the last one, wait for return to rest and
   press Space. Restart for the next block. Check the first folder before
   continuing. Log any placements without a fire command separately, including
   timeouts. A Fire command counts even if the ball never left the cup.

The regular station CSV contains control events and timeouts. Collection saves
`frames.csv` (timestamped observations and live forecasts), `events.csv`
(append-only label history), `shots.csv` (generated on exit), and `images/`
(frame-numbered JPEGs from up to 250 ms before through 1.6 s after Fire).
Capture uses processed camera frames. Images may be skipped under load.
Use frame IDs and time_s for timing. A fixed frame count is unreliable.
If interrupted, recover a summary with backend.collection.summarize(Path(folder))
after the station exits. Check for unlabeled commands.

The forecast label uses image read time plus the selected horizon. send_s is
the host dispatch time in live mode. Direct tag observations bracketing the
target must be at most 75 ms apart. Missing measurements stay blank.

See [collection and analysis](collection/README.md) for yaw log evaluation, shot scoring and figures.

## Simulation and replay

The live station, mechanism viewer in Auto shoot mode, rendered checks and
replay all run [Station](station.py). [Replay](replay.py) uses source time and
passes USB packets to [DualOutput](pico/dual.py) with virtual PWM pins.
Only `backend.station --port ...` connects this combined controller to hardware.
The former AH1 protocol, policy plugins and `fsm` settings were removed.
Use [press_map.json](press_map.json) for GP1 timing and the ball, yaw and
prediction sections of [config.json](config.json) for the remaining gates.

### Run a shot without hardware

Run from the repository root. Use `autohoops-sim/setup.sh` once on a fresh
Mac checkout. The commands below use the shared environment. Only the
rendered checks require a GPU.

```sh
PY=autohoops-sim/.venv/bin/python
"$PY" -B -m backend.check_sim --moving --video output/vision/backend-moving.mp4 --raw-video output/vision/backend-raw.avi
"$PY" -B -m backend.check_sim --moving --cancel-at aiming --video output/vision/backend-cancel.mp4
"$PY" -B -m backend.check_sim --offset-mm 15
"$PY" -B -m backend.check_sim --moving --phase-s 1.91 --seed 51
```

[check_sim.py](check_sim.py) sends rendered images through vision. It checks
one fire command, one observed release, a basket, a parked mechanism and an
empty-cup reset. Cancellation requires the ball to remain seated with zero fires.
The camera sees the real simulated lever, but the station uses timed GP1
acknowledgements to authorize firing. Visual lever evidence is scored separately.

The CAD adapter maps the accepted GP0 target to degrees and the preload command
to 60% of simulated cam travel. CAD contact geometry and speed determine release
timing. Automatic ball replacement waits at least 1.8 s after flight so the
station can observe an empty cup after GP1 returns. These simulation assumptions
still need comparison with real hardware. Simulation uses the cam period in the
model and a 30 ms derivative filter. Physical defaults use 2.93 s and 60 ms.

To watch a live simulator stream, start `autohoops-sim/launch.sh mechanism --stream`
and run the first line below in a second terminal. Video, shared memory and
logs are one-way inputs. Use `check_sim` or `autohoops-sim/launch.sh mechanism --auto-shoot`
for closed-loop control. Recorded motion can disagree with a new request.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --source sim:autohoops_cam --show
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --source output/vision/backend-raw.avi --show --arm-once
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --states output/vision/runs/RUN_ID/frames.jsonl --arm-once
```

Replace `RUN_ID` with a logged run. JSONL replay consumes the recorded vision
observations and recomputes decisions. It ignores recorded operator actions.
`--arm-once` makes one request at the first eligible observation with mock
servos. Without it, use **A** in the preview. **R** requests return and Space or **Q** exits. JSONL has no images to display.
Use `--raw-video` with an AVI or MKV extension for lossless FFV1 camera frames.
MP4 is useful for viewing. Lossy compression can change yaw rate enough to
shift the ready decision by a frame. Use JSONL to replay the original cues.

## Performance and verification

Replay and rendered checks save the effective configuration, `frames.jsonl`
and a summary under `output/vision/runs/`. Use `--log-dir` to change the parent.
Records include the vision observation, station phase, GP0 and GP1 commands,
aim and PID terms. The replay clock excludes processing latency. Run the
benchmark below to measure throughput separately.

```sh
"$PY" -B -m unittest discover -s backend/tests -v
(cd vision_detection && ../autohoops-sim/.venv/bin/python -B -m unittest discover -s tests -q)
autohoops-sim/launch.sh test
autohoops-sim/launch.sh check-vision --log ../output/vision/pid-check.json --states ../output/vision/pid-check.jsonl
"$PY" -B -m backend.benchmark output/vision/backend-raw.avi --fps 30
"$PY" -B -m backend.benchmark output/vision/backend-raw.avi --fps 60
"$PY" -B -m backend.benchmark output/vision/backend-raw.avi --fps 30 --consumer-ms 80 --duration 10
```

The benchmark cycles up to 90 predecoded, unannotated 720p simulator frames
for 60 s after a 5 s warmup. It checks source pacing within 1%, at least
99% of delivered frames processed, p95 read-to-state latency within one
frame interval and some successful three-tag tracking. Inspect
`all_tags_tracked` separately. Camera hardware, decoding, rendering, USB and
preview are excluded. Use `check-vision` for accuracy and the live camera
summary to verify actual throughput. The [feedback tests](tests/test_feedback_validation.py)
exercise mounting bias and lag with a first-order servo model. Run `./verify.sh --full`
to sweep 2,142 combinations of target angle (−10° to +10°), mounting bias
(−2° to +2°) and lag (45–150 ms). The test samples yaw at an assumed spring
trip at 80% travel and checks the configured fire tolerance (5° by default).
