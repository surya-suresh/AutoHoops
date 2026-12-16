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
"$PY" -B -m backend.check_sim --moving --video output/vision/backend-moving.mp4 --raw-video output/vision/backend-raw.mp4
"$PY" -B -m backend.check_sim --offset-mm 15
"$PY" -B -m backend.check_sim --moving --phase-s 1.91 --seed 51
```

[check_sim.py](check_sim.py) feeds **camera images and timestamps** through
the same pipeline, policy, PID, state machine and Pico controller as a real
run. Mock PWM and acknowledged commands drive the simulated mechanism.
Ground truth checks the outcome independently. A pass requires all four
game states, one accepted press, one visually confirmed release, one scored
basket and a completed return with PWM off. Servo tracking must agree
within 0.2° yaw and 4% of lever travel. The stationary check selects the
rail policy. The moving check uses the configured policy.

To watch a live simulator stream, start `autohoops-sim/launch.sh mechanism --stream`
and run the first line below in a second terminal. Video, shared memory and
logs are one-way inputs. The simulated game only responds to the backend in
`check_sim`. Recorded motion can disagree with a new request.

```sh
autohoops-sim/.venv/bin/python -B -m backend.run --source sim:autohoops_cam --show
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --source output/vision/backend-raw.mp4 --show --arm-once
autohoops-sim/.venv/bin/python -B -m backend.run --sim-rig --states output/vision/runs/RUN_ID/frames.jsonl --arm-once
```

Replace `RUN_ID` with a logged run. JSONL replay consumes the recorded vision
observations and recomputes decisions. It ignores recorded operator actions.
`--arm-once` makes one request at the first eligible observation with mock
servos. Without it, use **A** in the preview. JSONL has no images to display.

## What the operator sees

The dashboard shows the three tags, detected rim and cup, lever state, measured
yaw, target, servo command, error, PID terms, rail position, speed, forecast
and timing. Positive yaw turns the cup toward the red player's left at the rim.
A positive rail offset moves the rim toward that player's right.

| Game state | Entry and next cue |
| --- | --- |
| `waiting_for_ball` | Initial or recovered state. Wait for three consecutive observations of a seated ball with the lever resting. |
| `ball_in` | **A** authorizes one cycle with fresh observations of the tags, rim, cup and launcher. Yaw follows the forecast. A short occupancy dropout cannot authorize motion. |
| `loaded` | Yaw has stayed within 0.7° and at or below 4°/s for at least 80 ms, the forecast window is open and the Pico accepted the press. Yaw is held during the stroke. |
| `launched` | A lever release after this press and three empty-cup observations confirm departure. Once the lever rests, the Pico is idle and 200 ms have passed since confirmation, return to waiting. A new ball requires another request. |

The game state and Pico phase are separate. The Pico moves through
`idle → tracking → pressing → returning → parking → idle`. A press ACK
alone never increments the launch count. A launch does not establish a basket.

**S** cancels and returns the lever. **R** clears a recoverable fault only
when tracking has recovered, the lever is resting and the Pico is idle.
**Q** or Escape exits. Lost cues during aiming, a stalled camera or an
unconfirmed departure cancel the cycle. A cancellation during a press
cannot recall a ball that has already left. A USB fault requires reconnecting.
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
| `pid.integral_limit_deg / derivative_tau_s` | 3° integral contribution, 0.06 s filter on measured yaw rate. Integration stops when saturation would worsen windup. |
| `yaw.limit_deg / rate_deg_s` | ±30°, 120°/s. Host travel and slew limits. Check physical endpoints and rate separately on the Pico. |
| `yaw.tolerance_deg / max_settle_rate_deg_s / settle_ms` | 0.7°, 4°/s, 80 ms. Hold the last command in tolerance and keep checking the moving target and measured speed. |
| `ball.present_frames / empty_frames` | 3 / 3. Count consecutive control observations. At 60 FPS consider increasing these counts if the same time filter is needed. |
| `fsm.arm_timeout_s / launch_timeout_s / cooldown_s` | 4.8 s to align, 0.9 s to confirm release and empty cup, 0.2 s minimum after confirmation. |
| `prediction.policy / horizon_s / period_s` | `cam`, 0.706 s from observation to rim crossing, 2.831 s per measured cycle. |
| `prediction.max_fit_error_m / max_spread_m` | 0.004 m fit RMS and 0.008 m forecast spread. Ambiguous fits keep the press window closed. |
| `prediction.fit_sinusoid` | Disabled. Enables the optional vision model for pixel forecasts. The cam policy uses the recorded motion curve. |
| `communication.baud / ack_timeout_ms / max_age_ms` | 115200, 80 ms per reply, 150 ms observation age. The Pico also checks ticket age. |
| `logging.enabled / directory / preview_fps` | On, `output/vision/runs`, 30 FPS. Preview refresh is independent of vision. |

For example, save this as `output/vision/tuning.json` to request a 60 FPS
camera in both modes and change only the physical timing estimate.

```json
{
  "camera": {"fps": 60},
  "profiles": {"physical": {"prediction": {"horizon_s": 0.73}}}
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
   and flight. Set `prediction.horizon_s` or `--horizon-s` accordingly.
   Measure several full backboard cycles before changing `period_s`.
   Verify the timing and tracking at both reversals.

## Pico setup

1. Install [MicroPython for Pico 2 W](https://micropython.org/download/RPI_PICO2_W/).
2. Edit [pico/settings.py](pico/settings.py). GP2 for yaw, GP4 for press
   and 50 Hz are examples. Check the servo specifications, use a servo-rated
   external supply with common ground and verify unloaded travel before
   attaching the linkage. Measure `YAW_US` at −30°, center and +30° and
   `PRESS_US` at rest and full down, in microseconds. Either direction
   works. **Both tuples ship unset and PWM stays disabled until calibrated.**
   Measure `YAW_RATE_DEG_S`, `DOWN_MS` and `UP_MS` (initially 120, 400 and
   200). Choose a confirmation timeout long enough for the measured stroke.
3. Copy all four files to the board, including the updated `STATUS` handler.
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
"$PY" -B -m backend.benchmark output/vision/backend-raw.mp4 --fps 30
"$PY" -B -m backend.benchmark output/vision/backend-raw.mp4 --fps 60
"$PY" -B -m backend.benchmark output/vision/backend-raw.mp4 --fps 30 --consumer-ms 80 --duration 10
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
- `rail` converts forecast pixels to metres using lens and rail geometry.
  It withholds a press outside ±44 mm. A linear forecast can miss reversals.
- `--center-px X --px-per-degree K` selects a signed linear pixel calibration.
  Remeasure after changing camera placement.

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
`VisionController` adapter is retained for existing imports. A replacement
link implements `advance(now_s)`, `send(action, yaw_centidegrees, age_ms)`,
`status()` and `stop()`. A Pico output driver implements `write(yaw_deg, depth)`
and `off()`, with depth between 0 and 1.

## USB protocol and cancellation

Each ASCII line ends with LF. One host owns the connection. It requests
`Q`, receives `Q <ticket>`, sends `AH1 <ticket> <action> <yaw_centidegrees> <age_ms>`
once and expects `ACK <ticket> <phase>`. A new query supersedes the last
ticket. `STOP` returns `STOPPED` immediately. `STATUS` reports the actual phase
without feeding the watchdog. A return can still be in progress after STOP.

`ARM` starts tracking, `TRACK` adjusts yaw and `PRESS` requests the cycle.
An explicit `moving` response requires new observations and another dwell.
After acceptance, `KEEP` confirms continuing observations during the
stroke. A lost ACK never causes an automatic retry. Malformed commands
cancel motion. Pico limits are ±30°, 80 ms settling, 150 ms estimated
observation age, 300 ms communications watchdog and 5 s tracking timeout.
At idle both PWM outputs are off. Legacy `vision.py --serial` telemetry
cannot actuate this controller.
