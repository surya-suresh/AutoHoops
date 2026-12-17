# Rev3.3 tabletop basketball controller

The laptop runs OpenCV, estimates the moving rim position, closes the yaw loop
and decides when to request one press. The Pico 2 W runs both positional
servos over USB. On this rig **the yaw servo turns the launcher**. The
backboard slides on its own motor. The second servo presses and returns
the spring lever.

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

### Manual shots

1. **Arm** commands measured yaw on GP0 and 1495 µs on GP1. All three tags
   must be tracked. **Predict** is selected initially. **Aim now** follows the
   current hoop bearing. You can switch modes at rest.
2. **Ball in / Preload** is your confirmation that the ball is seated.
   The cup reading is advisory in this manual workflow. The Pico ramps to
   2392 µs and allows 120 ms to settle. Loaded means the command completed.
3. **Fire once** requires a current hoop tag, current yaw, a reachable aim
   and both measured and filtered yaw within 5° for at least 80 ms.
   The backend checks again on the next processed frame. A missed click is
   discarded. Reacquiring alignment never fires automatically.
4. The Pico ramps to 2500 µs, holds for 80 ms and returns to 1495 µs.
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

The three mark values in [press_map.json](press_map.json) came from
`jog-20261216-222233-287616.csv`. The 200°/s nominal ramp rate and timing
values are tuning assumptions. The fire mark is at the 2500 µs endpoint.
Check for binding. Use `--press-map` to test a separate file. GP0 uses
[yaw_map.json](yaw_map.json) and the physical profile in [config.json](config.json).
Adjust yaw gains with `--kp`, `--ki`, `--kd`. Set `--horizon-s` to measured
time from the Fire command to the rim, including lever delay (default
0.466 s). Inspect command, timing and measurement logs in
`output/vision/station/`. The separate `backend.run` automated controller
retains its visual preload and release requirements.

## Run a shot without hardware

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

[check_sim.py](check_sim.py) feeds **camera images and timestamps** through
the same pipeline, policy, PID, state machine and Pico controller as a real
run. Mock PWM and acknowledged commands drive the simulated mechanism.
Ground truth checks the outcome independently. A successful shot requires all eight
game states, one accepted press, one visually confirmed release, one scored
basket and a completed return with PWM off. Servo tracking must agree
within 0.2° yaw and 4% of lever travel. The stationary check selects the
rail policy. The moving check uses the configured policy. The cancellation
check requires the ball to stay seated through the return with zero presses.

To watch a live simulator stream, start `autohoops-sim/launch.sh mechanism --stream`
and run the first line below in a second terminal. Video, shared memory and
logs are one-way inputs. The simulated game only responds to the backend in
`check_sim`. Recorded motion can disagree with a new request.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --source sim:autohoops_cam --show
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --source output/vision/backend-raw.avi --show --arm-once
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --states output/vision/runs/RUN_ID/frames.jsonl --arm-once
```

Replace `RUN_ID` with a logged run. JSONL replay consumes the recorded vision
observations and recomputes decisions. It ignores recorded operator actions.
`--arm-once` makes one request at the first eligible observation with mock
servos. Without it, use **A** in the preview. JSONL has no images to display.
Use `--raw-video` with an AVI or MKV extension for lossless FFV1 camera frames.
MP4 is useful for viewing. Lossy compression can change yaw rate enough to
shift the ready decision by a frame. Use JSONL to replay the original cues.

## What the operator sees

The dashboard shows the three tags, detected rim and cup, lever state, measured
yaw, target, servo command, error, PID terms, rail position, speed, forecast
and timing. Positive yaw turns the cup toward the red player's left at the rim.
A positive rail offset moves the rim toward that player's right.

The full backend starts in **Predict** by default. It uses the same hoop
phase filter as **P** in the GP0 panel. Wait for a target before pressing
**A**. While the filter acquires the moving cycle, the target stays blank.
For a stationary hoop it waits for at least 0.5 s of stable observations.
The **Predict +466 ms** row shows the expected rail position at ball arrival.
During pursuit the servo previews another 210 ms of motion. Once the yaw
is within tolerance of the arrival angle, it holds the command to settle.
The preview angle is logged as `preview_deg`, the arrival angle as `target_deg`.

**Tag / target** compares the launcher angle from tag 7 to the requested
yaw. The PID and final USB check use that tag angle. Tag 6 supplies the
machine axes. The angle fit allows the center of tag 7 to move freely
and uses no backboard, ball or pivot position. **Rail** measures the lateral
displacement of tag 2 relative to tag 6. The controller checks both
measurements at decision time and again before sending a stroke.
**Tags** counts decoded markers. **Yaw** and **Rail** indicate which
measurements are available. **3-tag model** checks the assumed mount
geometry separately. A model mismatch can leave both aiming inputs valid.

The amber cross marks the rim center projected from the court and
backboard tags. **Red gap** is the distance in pixels to the red rim
tracker when it has a current observation. The `predict`, `cam` and `rail` policies
use the tags for aiming. Set `hoop.enabled` to `false` in the vision JSON
to skip red detection or run this check with mock servos from the repo root.

```bash
autohoops-sim/.venv/bin/python -B -m backend.check_sim --moving --no-red-rim
```

A `partial` model with fresh yaw and rail data can still aim. Loss of either
measurement inhibits a stroke. Older logs with only a combined status still
require `tracked`. A
[single-view reference](../vision_detection/RIG.md#preview-a-centered-launcher)
works with mock servos only.

With mock servos and `--show`, press **K** to toggle a live checkerboard
overlay. The preview marks 40 inner corners on the 9 × 6 iPad pattern or
54 on the 10 × 7 printed pattern. The check only runs in the preview and is
disabled during Pico operation. To capture views and save a lens fit,
use the [camera calibration window](../vision_detection/RIG.md#mount-and-calibrate).

| Game state | Entry and next cue |
| --- | --- |
| `waiting_for_ball` | At startup or after a confirmed shot and recovery, wait for five consecutive observations of a seated ball with the lever resting. |
| `ball_in` | Remember the ball until a confirmed shot. Both servos stay idle. **A** authorizes one cycle with a fresh seated ball, lever at rest, valid yaw and rail measurements and a valid target. Pixel aiming also requires a fresh red rim observation. Recheck before moving. |
| `preloading` | Hold the measured yaw and move the lever toward its intermediate position. Wait for the Pico to report tracking and the camera to see three consecutive in-range observations with the ball seated. |
| `loaded` | Preload is confirmed. Recheck the hold on the next frame before starting yaw control. |
| `aiming` | Hold the preload. The camera measures launcher yaw and the PID follows the forecast target. Require error within 0.7° and speed at or below 4°/s for 80 ms. |
| `ready` | Keep checking alignment. Return to aiming if it drifts. On a subsequent settled sample with the forecast window open, request one final press. |
| `release` | The Pico accepted the press and holds yaw while finishing the stroke. Watch for a lever release timestamp after the command and three consecutive empty-cup observations. |
| `launched` | Both visual cues confirmed departure. Increment the launch count once and enter recovery on the next observation. |
| `recovering` | Wait for a resting lever, idle Pico and 200 ms since confirmed launch. A cancelled preload returns to `ball_in` after the lever parks. |
| `fault` | Stop motion and latch the reason, for example lost tracking, lever overtravel before the press, an unexpected release or a timeout. Resolve the cause before resetting. |

**Cup / lever** reports live observations. **Ball latched** records the
five-frame confirmation. A missed or empty reading cannot erase that
confirmation. Only a confirmed departure clears it. A reset or cancellation
before departure requires a fresh seated-ball observation and a new request.

The game state and Pico phase are separate. The Pico moves through
`idle → preloading → tracking → pressing → returning → parking → idle`. A press ACK
alone never increments the launch count. A launch does not establish a basket.

**S** cancels a preload and requests return to rest. **R** clears a recoverable fault only
when tracking has recovered, the lever is resting and the Pico is idle.
**Q** or Escape exits. After preload confirmation, Predict can keep aiming
through up to 250 ms of missing tag 2 using a rim observation or the fitted
cycle. It requires fresh yaw, lever and ball cues throughout. It resets
settling during the gap and blocks a press until fresh tracking settles again.
Loss of required cues during aiming, a stalled camera or an
unconfirmed departure cancel the cycle. After the Pico accepts `PRESS`,
the ball can leave before a stop or the 300 ms watchdog takes effect.
Interrupting a press latches a fault. A USB fault requires reconnecting.
A request does not carry over to the next ball.

## Tune from simulation to the physical rig

[config.json](config.json) holds the host settings. Edit the common values
or put just the changes in `profiles.sim` or `profiles.physical`. You can also
pass a separate JSON file with `--control-config`. Precedence is common
settings, selected profile, override file, its selected profile, then CLI
options. Unknown host settings and values outside firmware bounds fail early.
Use `--config` for the separate lens and vision calibration.

Both dashboards show the configured **Kp, Ki, Kd** above the changing
**P, I, D** corrections in degrees. Use any of `--kp`, `--ki`, `--kd` for
one run, or save gains in the `pid` section for future runs. Restart the
controller to apply changes. These examples use no physical outputs.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --print-config
autohoops-sim/.venv/bin/python -B -m backend.run --source 0 --config vision_detection/config_local.json --show --kp 0.28 --ki 0.65 --kd 0.008
autohoops-sim/.venv/bin/python -B -m backend.yaw_pid --demo --kp 0.28 --ki 0.65 --kd 0.008
```

| Setting | Default and purpose |
| --- | --- |
| `camera.device / width / height / fps` | 0, 1280 × 720, 30 FPS. Match the calibrated resolution. Check the actual mode printed at startup. |
| `pid.kp / ki / kd` | 0.28, 0.65/s, 0.008 s. Corrections to an absolute target in degrees, using capture intervals. |
| `pid.integral_limit_deg / derivative_tau_s` | 3° integral contribution. The measured yaw rate filter uses 0.06 s on hardware and 0.03 s in simulation. Integration stops when saturation would worsen windup. |
| `yaw.limit_deg / rate_deg_s` | ±30°, 120°/s. Host travel and slew limits. Check physical endpoints and rate separately on the Pico. |
| `yaw.fire_tolerance_deg` | 5° for the combined station's automatic and manual shots. |
| `yaw.tolerance_deg / max_settle_rate_deg_s / settle_ms` | 0.7°, 4°/s, 80 ms. Hold the last command in tolerance and keep checking the moving target and measured speed. |
| `ball.present_frames / empty_frames` | 5 / 3. Count consecutive seated frames at rest and empty frames after the press. At 60 FPS consider increasing these counts if the same time filter is needed. |
| `fsm.preload_frames / preload_timeout_s / max_hold_s` | 3 in-range samples, 0.8 s to verify preload, 4.2 s maximum hold from Pico tracking. |
| `fsm.arm_timeout_s / launch_timeout_s` | 4.8 s total authorization to press, 0.9 s to confirm release and empty cup. |
| `fsm.cooldown_s / recovery_timeout_s` | 0.2 s minimum after confirmation, 1.2 s maximum to recover. |
| `prediction.policy / horizon_s / period_s` | `predict`, 0.466 s from the final press observation to rim crossing in simulation. Cycle duration is 2.831 s in simulation and 2.93 s on the physical profile. |
| `prediction.max_fit_error_m / max_spread_m` | 0.004 m fit RMS and 0.008 m forecast spread. Ambiguous fits keep the press window closed. |
| `prediction.fit_sinusoid` | Disabled. Enables the optional vision model for pixel forecasts. The cam policy uses the recorded motion curve. |
| `communication.baud / ack_timeout_ms / max_age_ms` | 115200, 80 ms per reply, 150 ms observation age. The Pico also checks ticket age. |
| `logging.enabled / directory / preview_fps` | On, `output/vision/runs`, 30 FPS. Preview refresh is independent of vision. |

For example, save this as `output/vision/tuning.json` to request a 60 FPS
camera in both modes and change only the physical timing estimate.

```json
{
  "camera": {"fps": 60},
  "profiles": {"physical": {"prediction": {"horizon_s": 0.50}}}
}
```

```sh
"$PY" -B -m backend.run --sim-rig --control-config output/vision/tuning.json --print-config
"$PY" -B -m backend.run --config vision_detection/config_local.json --control-config output/vision/tuning.json --print-config
"$PY" -B -m backend.check_sim --moving --control-config output/vision/tuning.json
```

1. Calibrate optics, marker mounts and regions using the
   [rig guide](../vision_detection/RIG.md). Check the cup empty and occupied
   across yaw. Adjust `launcher.cup`, `launcher.lever`, `ball` and `hoop` in
   your saved vision file. A loose ball anywhere in the image is insufficient.
2. Calibrate the Pico as described below. Check sign, center and travel
   before tuning feedback. `DryRun` uses the same rate and stroke times as
   [settings.py](pico/settings.py). The rendered simulator has independent
   mechanical timings, so changing these can expose a mismatch.
3. Start with a stationary rim and `--policy rail`. Compare measured yaw to
   the target and command in the log. Tune proportional response first,
   then integral for persistent offset and derivative for overshoot. Check
   measured speed and dwell before tightening the tolerance.
4. Measure the time from a camera observation used for a press to the ball
   crossing the rim. Include camera buffering, processing, USB, lever delay
   and flight. At 60% preload the simulated 400 ms stroke has already run
   for 240 ms. It takes about 107 ms more to trip the cam and 360 ms for the
   ball to reach rim height. Replace that estimate with the measured value
   in `profiles.physical.prediction.horizon_s` or use `--horizon-s`.
   Measure several full backboard cycles before changing `period_s`.
   Verify the timing and tracking at both reversals.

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

- **tag** uses the current board-to-hoop measurement.
- **rim** fills a brief tag 2 gap with a fresh red rim detection. The tracker
  searches near the tag-projected rim and learns rail direction and scale
  from simultaneous tag and rim readings.
- **cycle** advances a confident fit when neither measurement is usable.
- **hold** keeps the previous pulse during a brief gap if motion is evident
  but the phase is ambiguous. It still requires live launcher feedback.
- **missing** holds the last yaw command. Only a new tag 2 measurement
  restarts the gap timer. No fallback can authorize a shot.

The separate launcher Kalman filter uses tag yaw, angular rate and the
calibrated position corresponding to recent GP0 commands. Camera-only preview
omits the command input. The panel and CSV distinguish measured yaw from
the estimate. A predicted yaw alone cannot arm or steer. The PID freezes
integration during prediction and hold.
In `yaw_filter`, the initial command delay (67 ms) and response time (55 ms)
are estimates. Tune these against recordings along with camera noise
(`measurement_deg`) and acceleration uncertainty (`accel_deg_s2`).

Tune the shared tracker in the `prediction` section of
[config.json](config.json) or a local `--control-config` override.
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
`rim_y_px` record the raw color detection when available.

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
Press **A** to arm at 1500 µs. Holding an arrow changes the command by
1 µs per update at a nominal 4.5°/s. Release the arrow to hold position.
Use `--speed 2` for slower travel or `--step` for individual
0.5° steps in the terminal. These are nominal shaft angles. The two
linkages have separate measured motion, references and travel limits.

For faster held arrows use `--speed 10`, `--speed 20` or up to `--speed 200`
on GP0 yaw and GP1 `--full-range`. Limited GP1 jog retains its 4.5°/s cap.
For example, preview GP1 with
`"$PY" -B -m backend.calibrate_press demo --full-range --speed 20`.
Above 4.5°/s the host accumulates fractional microseconds and sends one
bounded increment per roughly 20 ms of held motion. A delayed update can
advance at most 30 ms of travel (up to 67 µs at 200°/s). Releasing the arrow cancels further
increments. The CSV records acknowledged commands, not physical shaft speed.

Each session uses its own camera reference and detached alignment. The Pico
fixes the selected pin for the session. Both tools write `jog-*.csv` files
automatically. A `command` row records the acknowledged pulse in microseconds
and nominal shaft offset. Match later `frame` rows by `time_s` to see the
measured response. `relative_deg` refers to the selected mechanism and
`tag_yaw_deg` and `lever_deg` are the raw camera estimates. The servo
provides no shaft position feedback. `demo-*.csv` files contain simulated data.

### Yaw only on GP0

**Manual yaw is the default for `jog` and `demo`.** Focus the yaw window.
**A** sends 1500 µs. Hold **← / →** to move and release to hold the last
position. **Space / Q** stops the signal and exits. No software angle
limit applies to manual yaw. Monitor the linkage and stop before contact.
The 500–2500 µs electrical range can exceed mechanical travel. Camera
angles are logged when available. Missing tags do not stop manual yaw.
A stalled camera stream or USB watchdog timeout still stops the session.

Use this separate calibration tool before enabling the shot controller.
It loads a temporary [MicroPython helper](pico/servo_calibration.py) into RAM,
leaves the board files in place and never configures GP1. Close the dashboard
and USB monitors. Leave the Pico at an idle MicroPython prompt. Keep the ball
out and disconnect launcher servo power and signal for this test.

From the repository root, try the keyboard with no camera or USB access first.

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
release timing or `PRELOAD_DEPTH`. The mark time includes human reaction
time. Measure the actual release delay separately from a synchronized
recording. The tool leaves `PRESS_US` and `PRELOAD_VERIFIED` unchanged.

## Pico setup

1. Install [MicroPython for Pico 2 W](https://micropython.org/download/RPI_PICO2_W/).
2. Edit [pico/settings.py](pico/settings.py) for the two DS3218 180° positional
   servos. GP0 drives yaw and GP1 drives the press servo, both at 50 Hz.
   The 180° rating describes shaft travel. The ±30° yaw limit describes
   the launcher linkage. Check the servo specifications, use a servo-rated
   external supply with common ground and verify unloaded travel before
   attaching the linkage. Measure `YAW_US` at −30°, center and +30° and
   `PRESS_US` at rest, preload and full down, in microseconds. Each tuple
   must increase or decrease strictly. **Both tuples ship unset and
   `PRELOAD_VERIFIED` defaults to false.** PWM stays disabled until all
   three settings are supplied. Verify that the loaded lever holds and can
   reverse from every point up to preload without releasing the ball before
   setting `PRELOAD_VERIFIED = True`. If it cannot, leave this mode disabled.
   `PRELOAD_DEPTH` sets the fraction of stroke time to reach the measured
   preload pulse. The initial 0.60 is a simulation estimate. Match the
   vision `launcher.lever.preload_min_deg` and `preload_max_deg` to that
   lever position across yaw. The Pico separately limits hold via `MAX_HOLD_MS`.
   Measure `YAW_RATE_DEG_S`, `DOWN_MS` and `UP_MS` (initially 120, 400 and
   200). Choose a confirmation timeout long enough for the measured stroke.
3. Copy all four files to the board together. The new host requires the
   `PRELOAD` firmware command and a matching calibration.
   Back up existing programs first. These commands replace matching files.
   Close serial monitors before starting the host.

```sh
mpremote fs cp backend/pico/controller.py backend/pico/hardware.py backend/pico/settings.py backend/pico/main.py :
mpremote reset
```

4. Try the live camera with mock outputs first. Check the detected positions
   and timing. To operate the calibrated Pico, replace the example USB path
   on the second line. The hardware mode opens the preview automatically
   and requires a calibrated camera, numeric camera index and manual request.

```sh
"$PY" -B -m backend.run --config vision_detection/config_local.json --source 0 --show
"$PY" -B -m backend.run --config vision_detection/config_local.json --source 0 --port /dev/cu.usbmodemXXXX
```

## Performance and verification

Capture, ordered vision processing, control, telemetry writes and the optional
preview run independently. Camera and control mailboxes each keep the latest
item, so delays cannot build a backlog. The tracker timestamps releases even
if USB misses that frame. Camera times start at host read completion. Exposure
and earlier device buffering are outside the reported latency.

Each run saves the effective `config.json`, control observations in
`frames.jsonl` and `summary.json` in a timestamped directory. Use `--log-dir`
to change its parent. Frame records contain source time, vision, state
transitions, operator action, PID terms, latency, USB round trip and drop
counts. Check `capture_drops` (unprocessed camera frames), `control_drops`
(processed updates superseded before control) and `log_drops` separately.
Session latency percentiles cover up to the last 36,000 observations read
by control. JSONL replay bypasses vision. Its latency is zero.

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
check 2,142 combinations of stationary targets (−10° to +10°), mounting
bias (−2° to +2°) and servo lag (45–150 ms). They measure the simulated
mechanism at release and require at most 1° error. USB tests inject
delayed or missing replies.

## Replace a component

[GameController](control.py) owns the game states and PID. Policies in
[host.py](host.py) and [hoop_follow.py](hoop_follow.py) accept a schema 2 observation and return
`(target_yaw_deg, window_open)` or `None` to inhibit motion. An open window
still requires operator authorization, healthy cues and settled yaw.
Use `--policy my_module:decide` to supply your own function.

- `predict` uses the filtered motion cycle and a separate servo preview.
  A moving target must pass the phase and forecast spread checks to permit a press.
- `cam` is the previous policy. It fits up to 1.8 s of board observations to the
  [recorded cam curve](../autohoops-sim/configs/hoop/cycle.csv). It needs
  at least eight samples over 0.4 s.
- `rail` predicts the tag-derived rail displacement using the measured
  velocity. Older logs without `hoop_offset_m` use the pixel forecast and lens geometry.
  It withholds a press outside ±44 mm. A linear forecast can miss reversals.
- `--center-px X --px-per-degree K` selects a signed linear pixel calibration.
  Remeasure after changing camera placement. Keep red detection enabled
  for this policy, red-based shot estimates and custom policies that
  depend on a visible rim.

```python
from backend.config import load_config, make_policy, vision_config
from backend.control import GameController
from backend.transport import DryRun

cfg = load_config("sim")
link = DryRun()
controller = GameController(link, make_policy(cfg, vision_config(cfg, True)), cfg)
# For each schema 2 observation, use the same monotonic clock as state["t_s"].
game = controller.update(state, now_s)
if operator_requested_one_shot:
    accepted = controller.request_launch()
# Call controller.tick(now_s) regularly during gaps and controller.cancel() on exit.
```

The CLI uses [Session](session.py) to coordinate this API. The older
`VisionController` adapter delegates to the same controller. Its `arm()`
requires an eligible `ball_in` observation. A replacement
link implements `advance(now_s)`, `send(action, yaw_centidegrees, age_ms)`,
`status()` and `stop()`. A Pico output driver implements `write(yaw_deg, depth)`
and `off()`, with depth between 0 and 1.

## USB protocol and cancellation

Each ASCII line ends with LF. One host owns the connection. It requests
`Q`, receives `Q <ticket>`, sends `AH1 <ticket> <action> <yaw_centidegrees> <age_ms>`
once and expects `ACK <ticket> <phase>`. A new query supersedes the last
ticket. `STOP` returns `STOPPED` immediately. `STATUS` reports the actual phase
without feeding the watchdog. A return can still be in progress after STOP.

`PRELOAD` starts the partial stroke at the measured yaw. During preloading
`TRACK` must keep that yaw fixed. Once tracking, it adjusts yaw at the held
depth. `PRESS` requests the remaining stroke. The host checks for newer
camera evidence and cancellation after obtaining a ticket for either stroke.
An explicit `moving` response requires new observations and another dwell.
After acceptance, `KEEP` confirms continuing observations during the
stroke. A lost ACK never causes an automatic retry. Malformed commands
cancel motion. Pico limits are ±30°, 80 ms settling, 150 ms estimated
observation age, 300 ms communications watchdog, 4.5 s default hold limit
and 5 s total authorization. Heartbeats cannot extend these last two limits.
At idle both PWM outputs are off. Legacy `vision.py --serial` telemetry
cannot actuate this controller.
