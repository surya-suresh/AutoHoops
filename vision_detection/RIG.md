# Rev3.3 webcam tracking

Three unique ArUco tags locate the fixed court, rotating launcher and
sliding backboard in a calibrated webcam view. The lever moves independently
of the launcher tag. OpenCV measures its edge or the ball in its cup and
also tracks the red rim against the white board. A trained model is optional.

## First look

Run these commands from `vision_detection/`. On a fresh checkout, create a
virtual environment with `python3 -m venv .venv` and install the packages with
`.venv/bin/python -m pip install -r requirements.txt`.

```sh
.venv/bin/python -B vision.py --rig --source 0 --masks
```

Use the USB camera index in place of 0 if necessary. With no tag, the rim
can still track. The launcher will say `missing`. With the tag visible and no
calibration, it should say `uncalibrated` and show a cyan outline. Press
**K** to toggle the checkerboard overlay or **Q** to quit. Use
`calibrate.py` below to collect lens calibration views.

## Check the court and backboard

Run from `vision_detection/`. This check uses only IDs 6 and 2. It never
connects to a Pico or commands a servo. A visible ID 7 has no effect.

```sh
.venv/bin/python -B check_rig.py --config config_local.json --source 0 \
  --frames 300 --output ../output/vision/rig-check/live
```

Select the camera that produced the calibration. Keep the resolution, lens,
zoom and focus unchanged. Omit `--frames 300` for continuous viewing. Press
**Q** or Esc to stop. For a new camera without calibration, omit `--config`
to check visibility in pixels. A resolution mismatch disables metric output.
For a recording, replace `0` with the video path. For a standard simulator
recording, use `--sim-rig` in place of `--config config_local.json`.

1. **BOTH VISIBLE** means each ID decoded once with all edges at least 24 px
   long. Arrows point to the printed top edge. Facing the hoop from the
   launcher, the floor arrow points left and the backboard arrow points up.
2. **accepted** means the joint fit meets the configured reprojection and
   travel limits (2 px RMS and ±44 mm by default). The full controller
   still treats a two-tag view as `partial`. When a fit fails, check the
   arrows, measured black edges, lens settings and actual mount centers.
   The independent **Tag spacing** estimate uses the two individual tag
   poses and can still appear when the joint fit fails.
3. With the camera fixed, center the hoop and compare the reported spacing
   with the straight-line distance between tag centers (nominally 215.5 mm).
   Mark the rail at center and 20 mm on either side. Check for approximately
   0, −20 mm on the left and +20 mm on the right. Monitor floor jitter and
   paired visibility across the full sweep. Cover one tag and verify the
   rail reading clears. Recheck after uncovering it. Pixel fit error alone
   cannot establish millimetre accuracy.

Use a fresh output folder per trial. `summary.json` records detection counts,
the longest gap, RMS floor-center jitter and accepted rail range. Each line
in `detections.jsonl` gives the corners and fit for one frame. When available,
`T_court_backboard` maps the printed backboard axes into the printed court
axes independently of the rig model. Accepted fits include `T_camera_base`
and `T_base_rim`. Translation in the matrices is in metres.

For stills taken with a different camera, the photo check always uses pixels
only and saves one annotated preview per input with `--output`.

```sh
.venv/bin/python -B check_rig.py --images ~/Downloads/IMG_103[4-8].JPG \
  --output ../output/vision/rig-check/photos
```

The loader recognizes the original stock ID 9 and 8 mounts in an older
`config_local.json` and substitutes the new references in memory. Camera
calibration and other settings stay intact. Custom mounts are preserved.
Use **S** in `calibrate.py --config config_local.json` to persist the update.

## Mount and calibrate

1. Print the [three markers](../output/pdf/rig-markers.pdf) at actual size.
   Confirm the 100 mm scale bar. Measure across the outside of the black
   border. IDs 6 and 2 are **40 mm** with 8 mm white margins. ID 7 is
   **36 mm** with 9 mm white margins. Mount one of each ID, flat, as described
   below. A duplicate in view invalidates that ID. The dictionary is
   **DICT_4X4_50**. Keep spare prints away from the camera.
2. Fix the webcam above and slightly to one side of the red player's end.
   A starting point to try is 54 cm above the table, 22 cm to the player's
   left and 17 cm behind the near end. Frame the full hoop travel, backboard,
   lever lip and all four marker corners throughout the yaw range. Keep the
   backboard above the basket in the image. Use steady lighting and lock
   focus and zoom if possible. Default capture is 1280 × 720 at 30 fps.
3. Run `.venv/bin/python -B calibrate.py --rig --source 0`. The preview
   automatically checks both boards in portrait or landscape. OpenCV counts
   intersections inside the pattern. The display lists the long side first.

   | Target | Squares | Inner corners | Ready | Optional override |
   | --- | --- | --- | --- | --- |
   | iPad (`IMG_1417.PNG`) | 9 × 6 | 8 × 5 | 40/40 | `--board 8 5` |
   | [Printed PDF, page two](../output/pdf/aruco_DICT_4X4_50_id7_36mm.pdf) | 10 × 7 | 9 × 6 | 54/54 | `--board 9 6` |

   For **20 × 20 mm** squares, check that five squares span 100 mm in both
   directions. The iPad grid alone spans 180 × 120 mm. Preserve the white
   margin, avoid glare and keep the display zoom fixed. For paper, print at
   100% with scaling disabled and keep the sheet flat.

   Wait for **READY** and green dots on all inner corners. Press **C** for each
   of at least ten sharp views, varying distance, position and tilt across
   the frame. The first capture locks the grid size. **X** clears the views
   and restarts automatic selection unless you supplied `--board`.
   Press **I** to fit the lens. A fit over 1 pixel RMS is rejected.
4. Remove the checkerboard. Check that the preview shows 2, 6 and 7
   with `Rig tracked`. It solves the camera pose automatically. **Z** is
   optional for a launcher-only fallback. To use it, center the launcher
   mechanically and press **Z** with ID 7 fully visible. Recapture this
   fallback if the camera or game moves. A change in lens, zoom, focus
   or resolution requires a new lens calibration.
5. Check the green cross on the rim. If needed, use **R** to box the full
   path of the red basket and **O** to box the actual rim opening in one
   frame. **H** samples a tight patch of red plastic, **B** a tight patch
   of orange ball, and **T** sets the search region for the separate ball
   track. Confirm each box with Enter. Press **S** to save `config_local.json`.
   To refine a saved setup, start calibration with `--config config_local.json`.

```sh
.venv/bin/python -B vision.py --source 0 --config config_local.json --masks
```

A saved config overrides `--rig`. The default log is `vision_log.jsonl` and is
replaced each run. Pass a unique `--log` path per trial. For offline review
use a recording from the same fixed camera at the calibrated resolution.

```sh
.venv/bin/python -B vision.py --source trial.mp4 --config config_local.json \
  --headless --annotated review.mp4 --log trial.jsonl
.venv/bin/python -B -m unittest discover -s tests -q
```

## Camera placement and 3D transforms

The origin is on the yaw axis at the base of the raised red lane.
+X points toward the red player, +Y to that player's right, +Z up.
The default centers below are **simulator dimensions** in millimetres
relative to this origin, with the launcher straight and the rail centered.

| ID | Mount | Center (X, Y, Z) mm | Top of the print |
| --- | --- | --- | --- |
| 6 | Fixed playing surface | (−146.1, 0, 22.459) | Player's left, on the 4.2856° slope |
| 2 | Moving backboard | (−268.3, 0, 200) | Toward the arch, flat over the score display |
| 7 | Rotating deck | (70.4, 20, 142.844) | Up the 35° slope |

The board print covers the digits. If it sits somewhere else, record its
actual center when the rail is centered. Measure all three centers, slopes
and the neutral rim center (default −230, 0, 170 mm) before physical use.
Enter **metres** in `config_rig.json` before calibration or edit your saved
config under `launcher` and `references`. Each `size_m` is the black edge.
For the floor, `references.court.rotation_cw_deg` is measured looking down
with the hoop at the top. Zero points toward the hoop, −90 points left
as in the photos and +90 points right. The backboard is upright at zero.
The model assumes pure yaw, a sliding board, and a
level rim whose axes stay parallel to the base. If the paper rotates on
its mount or the board tilts, update the mount geometry too.

A calibrated camera can start at a different angle each session. The court
tag anchors a fresh pose in each frame. Tag 7 supplies the yaw relative to
the centered orientation in the court frame. Tags 6 and 2 supply the
signed rail displacement. Neither measurement uses the other moving part.
The single-view cup projection uses the court pose and tag yaw. A calibrated
launcher can refine the cup projection with the court and launcher pair.

For the optional full transform the tracker also checks whether a single
camera pose explains all three tags after allowing yaw and rail travel.
The RMS pixel error measures how closely projected corners match detected
corners in the current frame. The pair limit is `references.max_error_px`
(2 px). The physical profile uses `references.max_joint_error_px` (3 px)
for the combined model, and the simulator keeps 2 px. A rejected model
withholds the modeled launcher-to-rim transform. The controller can use
fresh tag yaw and rail travel even then. Keep the webcam still during
a run so image velocities, ROIs and timing stay meaningful. Recheck the
rim and cup overlays after moving it. The reference tag alone cannot
measure a missing moving part.

A 4×4 `T_A_B` maps a column point from frame B into A. To obtain the two
moving poses in camera coordinates from a tracked JSON record, use

```python
import numpy as np

rig = state["rig"]
if rig["status"] == "tracked":
    camera_base = np.array(rig["T_camera_base"])
    camera_launcher = camera_base @ rig["T_base_launcher"]
    camera_rim = camera_base @ rig["T_base_rim"]
    launcher_rim = np.array(rig["T_launcher_rim"])
```

The launcher transform tracks the yaw pivot. Use `launcher.lever_deg` and
`launcher.cup_px` for the separate lever and cup. With a saved zero, the
launcher may keep reporting its own observations while the court tag is
lost. The rig transforms still clear. The [Pico controller](../backend/README.md)
requires fresh observations before initiating a cycle.

### Preview a centered launcher

Use a saved full-resolution frame from the calibrated camera with all three
tags visible, the turntable mechanically centered, the lever at rest and
one ball seated. Supply the approximate pixel center of that ball in the
original image. The following example uses a 1280 × 720 frame and a
cup-specific orange HSV range. Replace the path, coordinates and color
bounds for your capture. Omit `--cup-orange` to use the normal ball settings.

```bash
PY=autohoops-sim/.venv/bin/python
"$PY" -B vision_detection/calibrate_launcher.py \
  --config vision_detection/config_local.json --centered-rest-frame centered.png \
  --ball-px 738 562 --cup-orange 8 85 85 24 255 255 \
  --output output/vision/centered.json
"$PY" -B -m backend.run --source 0 --config output/vision/centered.json --show
```

The tool writes a new file and leaves the lens file untouched. It stores
`launcher.yaw_reference_axes` from tags 6 and 7 at mechanical zero. It sets
`launcher.center_m` and the tag rotation matrix `launcher.axes` from the court
and backboard reference. The matrix takes precedence over tilt and in-plane
rotation. The ball outline refines the click within five pixels.
`launcher.lever_offset_m` corrects the ball, lip and cup projections at the
nominal ball depth. `launcher.cup.orange` affects only the cup test.

This reference assumes the CAD pivot and ball depth. One angle cannot
verify either. The visual preload controller (`backend.run`) rejects `--port` with `calibration_mode: single_view`.
The timed station (`backend.station`) checks its own aligned references. Check separate images for a seated ball and resting lever, then verify
empty, press and release states and the pivot at multiple measured yaw
angles before using a hardware profile. A displaced tag needs a fresh check.

## Reading a frame

The rig profile writes schema 2 JSON, one record per captured frame.
Image coordinates increase right and down. Camera coordinates use metres,
with positive Z away from the camera.

| Field | Interpretation |
| --- | --- |
| `rig.status` | `tracked` for a consistent three-tag fit, `partial` for a valid subset, `missing` without the court, `uncalibrated` without usable lens data or `rejected` when no attempted fit passes. Unobservable transforms are null. |
| `rig.corners_px`, `rig.error_px` | Decoded black corners keyed by ID and RMS reprojection error of the last evaluated fit. |
| `rig.fit_rejection` | Failed model check with the measured value and limit in pixels, degrees or metres. Null when no bound failed. |
| `rig.T_camera_base_launcher`, `rig.launcher_yaw_deg` | Court and launcher pair solution before any three-tag refinement. Available independently of tag 2. |
| `rig.hoop_status`, `rig.launcher_status` | Independent availability. An `inconsistent` launcher passed a pair check but disagreed in the combined fit. Inspect `hoop_error_px`, `launcher_error_px` and `joint_error_px` for each RMS residual. |
| `rig.rim_px`, `rig.rim_check_px` | Tag-based rim center (amber cross) and distance to the current red rim observation in pixels. The distance is null if either input is unavailable. Setting `hoop.enabled` to false disables red tracking, pixel prediction and the red-based shot check. |
| `rig.yaw_deg`, `rig.hoop_offset_m` | Rotation about +Z and signed rail displacement along +Y. The relative transform is inverse(`T_base_launcher`) × `T_base_rim`. |
| `rig.hoop_velocity_m_s`, `launcher.yaw_rate_deg_s` | Measured slopes on the camera clock. Each needs at least three samples over a short window and clears after loss. |
| `hoop` | Filtered rim center `x_px`, `y_px` and velocity `vx_px_s`, `vy_px_s`. Wait for `velocity_ready`. During a brief gap `observed` is false and the position coasts. After 150 ms the track expires. |
| `launcher.status` | `missing` for no usable unique tag, `uncalibrated` for corners only, `rejected` for an implausible fit and `tracked` for accepted base pose. |
| `launcher.T_camera_marker`, `marker_camera_m`, `marker_error_px` | Direct pose, center in camera metres and RMS corner error of the launcher paper. These can remain valid when the yaw model fails. The cyan XYZ label uses camera axes (right, down, forward) in mm. |
| `launcher.T_court_marker` | Launcher paper in the printed court tag's own axes from two independent tag poses. No backboard or pivot calibration is needed. |
| `launcher.marker_yaw_deg`, `marker_yaw_rate_deg_s` | Tag angle and rate for PID feedback. Uses the court orientation and tag 7 corners with free translation. Requires both tags, calibrated intrinsics and a known zero orientation. Missing or rejected measurements clear the rate. |
| `launcher.yaw_source` | `refined` uses the one-axis angle from tag corners. If that refinement fails, `heading` uses the relative tag orientation when both tag poses are valid and tilt error is within `launcher.max_heading_tilt_deg` (10°). |
| `launcher.marker_heading_deg`, `marker_tilt_error_deg`, `marker_yaw_error_px` | Initial angle from relative orientation, residual tilt away from pure yaw and RMS corner error after fitting yaw. The reference is `yaw_reference_axes` if present or the nominal mount orientation. |
| `launcher.pivot_camera_m`, `yaw_deg` | Modeled rotation center and the angle used for the cup. With both tags present this is the tag angle. A fixed zero view can provide a display estimate without the floor tag. Older logs without `marker_yaw_deg` use this yaw for replay. |
| `launcher.cup_px`, `ball_in_cup` | Projected cup center and occupancy. True means loaded, false means empty and null means uncertain. The separate `ball` track can follow a loose ball. |
| `launcher.lever_deg`, `lever` | Estimated depression in one-degree steps from 0 to 7, and `rest`, `press`, `release` or `unknown`. A press starts at 3° and the first observed return to 1° or less reports release for one frame. |
| `launcher.preload_observed`, `preload_exceeded` | The first requires a seated ball and a pressed lever within the 3–5° band. The second flags a lever above the band. The backend checks for overtravel before the final stroke. |
| `launcher.last_release_t_s` | Latest observed lever return on the capture clock. This preserves a brief release cue across a delayed USB exchange. |
| `launcher.last_release_t_s` | Capture time of the latest observed return, initially null. The controller accepts only a release after its current press. |
| `prediction`, `shot` | Existing hoop prediction and optional manually armed crossing estimate. A lever release alone cannot confirm a ball left the cup or scored. |

## Tune the observations

Edit [config_rig.json](config_rig.json) before calibration or the corresponding
sections of the saved camera file afterward. The [host settings](../backend/config.json)
control frame rate, occupancy debounce and yaw settling independently.

- `ball.hsv_low/high` control the orange sample inside the projected cup.
  `launcher.cup` sets the red HSV bounds, sample radius and occupancy
  thresholds. Defaults require at least 45% orange and less than 45% red
  for a seated ball. Below 23% orange with at least 55% red indicates an
  empty cup. Ambiguous color or poor edge evidence yields unknown. If the
  departing ball partly covers the cup, the red lip can still give a lever
  return angle. The backend requires separate, explicit empty observations.
- `launcher.lever` controls edge contrast, score separation and independent
  press and release angle thresholds. Keep release below press. Tune
  `preload_min_deg` and `preload_max_deg` in this section from the actual
  held lever angle across yaw. The backend waits for three consecutive
  confirmations by default after the Pico reports tracking.
- `launcher.rate_window_s` and `references.rate_window_s` default to 0.10 s.
  Increase the window for steadier rates at the cost of response time.
  The PID uses its own filtered derivative of measured yaw.
- Tighten `hoop.roi` and `ball.roi` around the full paths to reduce image
  processing cost. Keep the rim visible at both ends. The rig profile
  skips the optional sinusoid fit by default.

## Check the hardware

- Record a slow sweep through center and both yaw extremes. Compare the
  reported sign and angles to measured positions. The rig model assumes
  a 35° deck with marker center at (70.4, 20, 142.844) mm in the zeroed
  turntable frame. If the mount differs, adjust `center_m` and `tilt_deg`
  and set zero again. The shortest visible black side must span at least
  24 pixels. Fits over 3 pixels RMS or beyond ±37° are rejected.
- Watch the cup cross while empty and with a seated orange ball at each angle.
  The model assumes a 25 mm ball and nominal rev3.3 cup and hinge dimensions
  in `launcher.py`. It scores the visible red lip or ball outline at each
  lever angle. A good marker fit can coexist with an occluded cup. Check for
  glare, blockage by the gantry and overlap between red and orange hues.
- Record several complete presses and returns. Count one release per visible
  cycle. Missing observations or a gap over 120 ms reset the press history.
  A motion entirely between frames is invisible. Try a higher capture rate
  if necessary. Verify the green cross stays on the opening at both ends
  of the hoop's travel, and that horizontal velocity changes sign.
- The six supplied phone photos show the red basket without a tag. They
  establish a color and shape baseline. Accurate yaw, cup occupancy and
  release timing still need validation on the assembled rig.
