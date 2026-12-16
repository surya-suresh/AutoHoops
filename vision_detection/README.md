# AutoHoops vision starter

**Using the physical rev3.3 rig?** Start with the [webcam and ArUco setup guide](RIG.md)
for the red rim, launcher pose, cup occupancy and lever phases. The commands
below use the original profiles unless you supply `--rig` or a saved rig config.

Standalone Python/OpenCV perception for EECS 149/249A AutoHoops. Runs on a laptop; the Pico remains responsible for servo PWM, IR timestamps, and the READY/COCK/TRACK/FIRE/SCORE/RELOAD/FAULT state machine. No code in this folder fires a launcher. Surya can replace the optional hoop prediction model without changing the detector.

## 1. Install and run

From `vision_detection/`, use the same Python environment as the simulator.
Run the setup script once to create it and install both sets of dependencies.

```sh
../autohoops-sim/setup.sh
source ../autohoops-sim/.venv/bin/activate
python synthetic.py
python vision.py --source synthetic.mp4 --arm-at 4 --masks --log synthetic_log.jsonl
```

Synthetic video has a sinusoidal hoop (2.4 s period), an occlusion, and one ball crossing at 4.8 s with expected +40 px signed error. It is a software test, NOT a physical simulation. For headless replay:

```sh
python vision.py --source synthetic.mp4 --arm-at 4 --headless --annotated annotated.mp4 --log synthetic_log.jsonl
```

### Live simulator tracking

For the fitted rev3.3 rig, run these commands from the repo root.

```sh
./autohoops-sim/launch.sh mechanism --vision
./autohoops-sim/launch.sh mechanism --practice --masks
./autohoops-sim/launch.sh check-vision
```

Use **L** in the viewer to launch. Practice mode holds the hoop at center.
The fitted viewer selects the simulated rig profile automatically. It
combines the physical rig dimensions with the default simulated camera's
lens, measured zero corners and search regions. Keep the webcam at the
default 1280×720 view. Moving the separate inspection camera is fine.

To read the same feed externally, run `./autohoops-sim/launch.sh mechanism --stream`
or `./autohoops-sim/launch.sh server --mechanism` in one terminal. In another, run

```sh
autohoops-sim/.venv/bin/python vision_detection/vision.py --rig --source sim:autohoops_cam --masks
```

For raw recordings of that simulated webcam, use `--sim-rig --source trial.mp4`.
Capture a few loaded frames before the first release. The tracker fits the seated
ball outline in the projected cup, then subtracts the last loaded orange mask
to separate the flying ball from spare balls and orange rails. During tracking
gaps, check `observed` before treating a position as a measurement. The rig adds
the [schema 2 launcher fields](RIG.md#reading-a-frame). For a physical webcam,
`--rig` starts uncalibrated and `--config config_local.json` loads your own setup.

#### Without the fitted mechanism

From the repo root, open the viewer with tracking in its webcam preview.

```sh
./autohoops-sim/launch.sh viewer --vision
```

The **Vision tracking** checkbox in **Webcam preview** toggles the hoop and
ball detections. Check **Vision masks** to show the binary **Hoop mask** and
**Ball mask** side by side below the feed. From the repo root, use
`./autohoops-sim/launch.sh viewer --masks` to open them automatically.

The default 1280×720 webcam frames the red rim and the balls beside the
launcher. Both live workflows default to `config_sim.json`, with a red-rim search region
and ball color, size, and circularity filters calibrated against the court
print. The tracker follows one visible resting ball in the default scene.

To shoot automatically, run `./autohoops-sim/launch.sh viewer --auto-shoot --masks`.
The viewer loads the red cup and uses the `shooting` settings in
`config_sim.json` to search the flight path. When the periodic fit is unavailable,
it estimates hoop velocity from at least three measurements in the last 0.24 s.
It waits for a ball in the cup
and an aligned hoop forecast, then releases and arms the vision crossing
estimator. The viewer reports a separate geometric make or miss from the
simulation. See [automatic shooting](../autohoops-sim/README.md#automatic-shooting).

For a separate vision window with masks and a log, start the simulator in one
terminal.

```sh
./autohoops-sim/launch.sh viewer --stream
```

In a second terminal at the repo root, start vision.

```sh
autohoops-sim/.venv/bin/python vision_detection/vision.py \
  --source sim:autohoops_cam --masks --log vision_sim.jsonl
```

Keep the webcam preview enabled while the viewer streams. Changing the
webcam's pose, resolution, or lighting can require recalibrating the search
regions, color thresholds, and rim-center offset. For a simulator without the
viewer window, use
`./autohoops-sim/launch.sh server`.

Vision uses the simulator's capture clock and logs `time_basis: "sim_capture"`
and the publisher's `source_frame`. Match that index to ground truth
`frame_index` when evaluating rim tracking. Gaps can occur when the reader
falls behind. A pause holds the last view, and a clock rewind resets tracking.
Press Q in the separate vision window or Ctrl+C in its terminal to stop.

### Replay a simulator recording

In the simulator viewer, expand **Recording, export & streaming**. Click
**Start recording webcam (mp4 + GT jsonl)** and then **Stop recording** when
you have a clip. The MP4 and companion ground-truth JSONL go in
`autohoops-sim/outputs/recordings/`.

From the repo root, replace the example filename with your recording and use
the simulator calibration for MP4 input.

```sh
autohoops-sim/.venv/bin/python vision_detection/vision.py \
  --source autohoops-sim/outputs/recordings/webcam_YYYYMMDD_HHMMSS.mp4 \
  --config vision_detection/config_sim.json --masks \
  --log vision_sim_replay.jsonl --annotated vision_sim_tracked.mp4
```

For replay without windows, use `--headless` in place of `--masks`. Replay
uses the video's time. The companion JSONL retains the simulator's capture
timestamps.

## 2. Hardware and calibration

- Mount a webcam firmly, perpendicular to the plane containing lateral hoop motion and the ball's relevant lateral displacement. A front-facing camera sees lateral miss; a side view may instead see depth miss, depending on geometry. If the hoop and ball differ in depth, perspective makes a single view ambiguous. Use two calibrated cameras or a known motion plane if needed. Keep the full hoop sweep and flight visible. Use bright diffuse lighting, short exposure if supported, 60 FPS if available; verify actual FPS and motion blur. No moving camera.
- Add one distinctive saturated green marker rigidly attached near the hoop, outside the ball's path. Avoid obstructing the rim or moving mechanism. Track the orange ball directly. If ball and background share color, use a dark backdrop and limit the ROI. Marker offsets only approximate a rim reference if geometry is fixed and near planar; verify at both ends of sweep. If it is a rotating/tilting hoop, use multiple markers and a pose model instead.
- Start calibration: `python calibrate.py --source 0`. Camera index may be 1, etc.; on macOS allow camera access for the terminal. Use H to select a tight marker patch, B for a tight ball patch, R/T for the entire search areas (include all expected motion, not just the object), O to select marker center then rim center in one frame, S to save config_local.json. Drag rectangles, press Enter or Space to accept. Q exits. On a saved video, use `--source clip.mp4`; on a live camera, hold ball in view during color selection. For HSV defaults, green marker hue is 40–85 and orange ball 5–27 (OpenCV hue is 0–179). Calibrate colors in actual lighting.
- Run `python vision.py --source 0 --config config_local.json --masks --log hoop_run.jsonl`. Q quits, A arms a single shot-error window. For repeated trials arm just before each launch. This manual arm is a development aid; later connect `pipeline.shot.arm(t)` to a timestamp-aligned launch event. Ball detections may also see a stationary ball before launch; manual arming does not guarantee true flight detection. Remove spare balls from view.
- Use an appropriate physical ruler in the motion plane to measure pixels/mm locally (or a planar calibration/homography). Config offsets and all outputs are pixel units; code intentionally does not invent a world-coordinate scale. For differing depths, use camera intrinsics/extrinsics and a 3D model rather than a single scale.

## 3. Code map

| File | Purpose |
|---|---|
| vision.py | CLI, reusable VisionPipeline, frames, timestamps, overlay, JSONL, optional serial |
| detection.py | HSV mask with hue wrap, morphological cleaning, contour area/circularity, predicted-position gate |
| tracking.py | Alpha-beta position/velocity estimator; optional 1D sinusoidal regression |
| shot.py | One signed lateral image-plane crossing error per armed window; no make/miss claim |
| calibrate.py | Interactive color, search ROI and marker offset calibration |
| config.json | Default green-marker and orange-ball thresholds, tracking, and serial settings |
| config_sim.json | Red rim and orange ball calibration for the default simulator webcam |
| synthetic.py | Generates reproducible test video and truth CSV |
| evaluate.py | Compares logs to synthetic truth and reports coverage, RMSE, latency and shot error |
| tests/test_vision.py | Tests for detection, wrapped hue, loss and reacquisition, prediction, shot crossing, and live sim timing |

## 4. Interface for Surya's simulation

```python
import json
from vision import VisionPipeline
pipeline = VisionPipeline(json.load(open('config_local.json')))
# call once per incoming BGR image; t is monotonically increasing in seconds
state, (hoop_mask, ball_mask) = pipeline.process(frame_bgr, t)
if state['hoop'] and state['hoop']['observed'] and state['hoop']['velocity_ready']:
    h = state['hoop']
    # Feed h['measurement'] or h['x_px'], h['vx_px_s'], and state['t_s']
    # to the simulation/predictor. Convert units and axes before mixing physical quantities.
```

Call `pipeline.reset()` when your source clock restarts or the camera calibration changes.

Every JSONL line is a `vision_state` schema 1. `t_s` uses host-monotonic elapsed time for a physical webcam, the capture clock for a live simulator, or media time (with a nominal FPS fallback) for replay. A camera's read-completion time is not exposure time; OS/camera buffering introduces unknown delay. `hoop`/`ball` are either null or filtered `x_px,y_px,vx_px_s,vy_px_s,observed,age_s,velocity_ready,measurement`. `measurement` contains raw centroid (offset-corrected for hoop) and contour radius, or null on coasting. Only fresh observed samples with ready velocity should be used for scheduling. `velocity_ready` is a warm-up flag, NOT a validated confidence score. `prediction` may be null, or contains `method`, `target_t_s`, `x_px`, `horizon_s`, and when fitted, `period_s`, `fit_rmse_px`. Sinusoid is just a baseline for cyclic horizontal motion; don't assume the real toy is sinusoidal. The constant-velocity fallback is diagnostic only, particularly near reversals. If using raw observations, Surya should not apply the same filter again unnecessarily. Reset/reinitialize the model if camera or geometry changes. `shot` is an event or null. The signed error is ball x minus hoop x when their image y coordinates cross during downward motion. It is not a true 3D miss distance or score; use IR for ground truth.

Coordinate convention: pixel origin top-left, x positive right, y positive down. Simulation may use metres and y up. Align origins and coordinate frames explicitly. Suggested planar conversion: x_m=(x_px-x0_px)*m_per_px; y_m=-(y_px-y0_px)*m_per_px. Validate with physical landmarks. Estimate flight time and launch delay independently from measured tests. For the timing-only control, choose impact time where x_hoop(t_impact) equals calibrated ball impact x, then t_command=t_impact-servo_delay-flight_time. Add processing/communication lead time, only schedule future reachable commands, account for camera frame age; use Pico clock for actual deadline. Do not convert host time to Pico time without synchronization or a measured relative delay protocol. Near reversals, use full model, not error/velocity division. Keep the IR baseline independent.

## 5. Optional Pico serial telemetry (not a firmware implementation)

```sh
python vision.py --source 0 --config config_local.json --serial /dev/cu.usbmodemXXXX
```

Windows example `--serial COM5`; Linux `/dev/ttyACM0`. The port must expose the Pico USB CDC serial interface and must not be open in another program. ASCII newline-delimited packet at configured rate (10 Hz default), bounded fields:

```
V1,seq,host_elapsed_us,valid,x_px,vx_px_s,read_to_send_us\n
```

Valid=1 only when hoop directly observed and velocity initialized. Valid=0 means x/v placeholders must be ignored. `host_elapsed_us` is relative to app start (not Pico epoch). `read_to_send_us` measures host time since read completion and excludes exposure, camera buffering, USB transit and Pico parsing. Packet loss/disconnect is possible; Pico should reject malformed, invalid, out-of-order, or stale packets, reset sequence expectations on reconnection, and use a receive-time watchdog (e.g. 300 ms at 10 Hz). Do not trigger the servo from these packets alone. No Pico code has been modified; agree on parser, clock sync, scheduling message, acknowledgments, interlocks, and manual arming separately. Serial telemetry requires a physical webcam index. The existing repository/firmware has not been inspected or modified.

## 6. Evaluation and next steps

1. Test static marker and ball; use overlay and masks, tune thresholds and ROIs. Measure pixel error against manually labeled reference frames.
2. Record 10–20 seconds of hoop-only motion and fit/compare model to holdout timestamps. Measure prediction error at the actual servo+flight horizon; distinguish training fit residual from held-out forecast error.
3. Record manually launched balls with stationary hoop first; check signed miss direction, latency and coordinate calibration against IR makes. Then test moving hoop. A single image cannot see depth, and occlusion/blur can bias centroids even if observed=true. Require additional validation before using error for adaptation.
4. Integrate state with simulation on laptop, then Pico telemetry and a separately reviewed scheduler. Log command, IR release/score events, and timestamps. Retain random, reactive IR, predictive, and adaptive predictive baselines as in milestone.
5. Report detection coverage, pixel/physical error, prediction error vs horizon, timing jitter, and makes/trials with repeated runs. Use the same launch conditions for all controllers. Compare valid samples and failed tracking separately. `evaluate.py` is only for synthetic truth logs.

Known limitations: no real hardware footage was supplied; default thresholds, assumed marker, offsets, period range, nominal 0.35 s horizon and filter gains are starting values, not measurements. This sequential capture loop can accumulate camera/backend buffers; for tighter timing, switch to a latest-frame capture thread or hardware timestamps, measure latency with IR/LED events and validate exposure. The sinusoidal fit runs every 0.2 s and can cause processing spikes. If the hoop rotates, depth changes, or motion is not sinusoidal, use Surya's dynamics and geometric calibration. Automatic release is available in the simulator viewer. The physical webcam workflow provides perception data to the Pico.

OpenCV references: https://docs.opencv.org/4.x/da/d97/tutorial_threshold_inRange.html and https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html
