# Rev3.3 tabletop basketball controller

The laptop runs OpenCV, estimates the moving rim position, closes the yaw loop
and decides when to request one press. The Pico 2 W runs both positional
servos over USB. On this rig **the yaw servo turns the launcher**. The
backboard slides on its own motor. The second servo presses and returns
the spring lever.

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

**Tag / target** compares the launcher angle from tag 7 to the requested
yaw. The PID and final USB check use that tag angle. Tag 6 supplies the
machine axes. The angle fit allows the center of tag 7 to move freely
and uses no backboard, ball or pivot position. **Rig fit** is the separate
geometry check used for projecting the cup. A visible tag can give a yaw
reading even when the cup pose is unavailable. Motion still requires a
consistent rig, a known ball and lever state, and authorization.

The amber cross marks the rim center projected from the court and
backboard tags. **Red gap** is the distance in pixels to the red rim
tracker when it has a current observation. The `cam` and `rail` policies
use the tags for aiming. Set `hoop.enabled` to `false` in the vision JSON
to skip red detection or run this check with mock servos from the repo root.

```bash
autohoops-sim/.venv/bin/python -B -m backend.check_sim --moving --no-red-rim
```

A partial rig can still show a rail position and speed. The controller
and the final USB check require a consistent three-tag pose. A
[single-view reference](../vision_detection/RIG.md#preview-a-centered-launcher)
works with mock servos only.

With mock servos and `--show`, press **K** to toggle a live checkerboard
overlay. The preview marks 40 inner corners on the 9 × 6 iPad pattern or
54 on the 10 × 7 printed pattern. The check only runs in the preview and is
disabled during Pico operation. To capture views and save a lens fit,
use the [camera calibration window](../vision_detection/RIG.md#mount-and-calibrate).

| Game state | Entry and next cue |
| --- | --- |
| `waiting_for_ball` | Initial or recovered state. Wait for three consecutive observations of a seated ball with the lever resting. |
| `ball_in` | Both servos stay idle. **A** authorizes one cycle with a fresh seated ball, lever at rest, a consistent three-tag pose and a valid target. Pixel aiming also requires a fresh red rim observation. Recheck before moving. |
| `preloading` | Hold the measured yaw and move the lever toward its intermediate position. Wait for the Pico to report tracking and the camera to see three consecutive in-range observations with the ball seated. |
| `aiming` | Hold the preload. The camera measures launcher yaw and the PID follows the forecast target. Require error within 0.7° and speed at or below 4°/s for 80 ms. |
| `ready` | Keep checking alignment. Return to aiming if it drifts. On a subsequent settled sample with the forecast window open, request one final press. |
| `release` | The Pico accepted the press and holds yaw while finishing the stroke. Watch for a lever release timestamp after the command and three consecutive empty-cup observations. |
| `launched` | Both visual cues confirmed departure. Increment the launch count once and enter recovery on the next observation. |
| `recovering` | Wait for a resting lever, idle Pico and 200 ms since confirmed launch. A cancelled preload also returns through recovery. Recheck occupancy from scratch. |
| `fault` | Stop motion and latch the reason, for example lost tracking, lever overtravel before the press, an unexpected release or a timeout. Resolve the cause before resetting. |

The game state and Pico phase are separate. The Pico moves through
`idle → preloading → tracking → pressing → returning → parking → idle`. A press ACK
alone never increments the launch count. A launch does not establish a basket.

**S** cancels a preload and requests return to rest. **R** clears a recoverable fault only
when tracking has recovered, the lever is resting and the Pico is idle.
**Q** or Escape exits. Lost cues during aiming, a stalled camera or an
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

| Setting | Default and purpose |
| --- | --- |
| `camera.device / width / height / fps` | 0, 1280 × 720, 30 FPS. Match the calibrated resolution. Check the actual mode printed at startup. |
| `pid.kp / ki / kd` | 0.28, 0.65/s, 0.008 s. Corrections to an absolute target in degrees, using capture intervals. |
| `pid.integral_limit_deg / derivative_tau_s` | 3° integral contribution. The measured yaw rate filter uses 0.06 s on hardware and 0.03 s in simulation. Integration stops when saturation would worsen windup. |
| `yaw.limit_deg / rate_deg_s` | ±30°, 120°/s. Host travel and slew limits. Check physical endpoints and rate separately on the Pico. |
| `yaw.tolerance_deg / max_settle_rate_deg_s / settle_ms` | 0.7°, 4°/s, 80 ms. Hold the last command in tolerance and keep checking the moving target and measured speed. |
| `ball.present_frames / empty_frames` | 3 / 3. Count consecutive control observations. At 60 FPS consider increasing these counts if the same time filter is needed. |
| `fsm.preload_frames / preload_timeout_s / max_hold_s` | 3 in-range samples, 0.8 s to verify preload, 4.2 s maximum hold from Pico tracking. |
| `fsm.arm_timeout_s / launch_timeout_s` | 4.8 s total authorization to press, 0.9 s to confirm release and empty cup. |
| `fsm.cooldown_s / recovery_timeout_s` | 0.2 s minimum after confirmation, 1.2 s maximum to recover. |
| `prediction.policy / horizon_s / period_s` | `cam`, 0.466 s from the final press observation to rim crossing in simulation, 2.831 s per measured cycle. |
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

## Pico setup

1. Install [MicroPython for Pico 2 W](https://micropython.org/download/RPI_PICO2_W/).
2. Edit [pico/settings.py](pico/settings.py) for the two DS3218 180° positional
   servos. GP2 for yaw, GP4 for press and 50 Hz are starting settings.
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
[host.py](host.py) accept a schema 2 observation and return
`(target_yaw_deg, window_open)` or `None` to inhibit motion. An open window
still requires operator authorization, healthy cues and settled yaw.
Use `--policy my_module:decide` to supply your own function.

- `cam` fits up to 1.8 s of board observations to the
  [recorded cam curve](../autohoops-sim/configs/hoop/cycle.csv). It needs
  at least eight samples over 0.4 s. Use this for the measured moving mode.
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
