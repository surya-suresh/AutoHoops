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
calibration, it should say `uncalibrated` and show a cyan outline. Press **Q** to quit.

## Mount and calibrate

1. Print the [three markers](../output/pdf/rig-markers.pdf) at actual size.
   Confirm the 100 mm scale bar and both **36 mm** black edges. Keep the
   9 mm white margin on each side. Mount one of each ID, flat, as described
   below. A duplicate in view invalidates that ID. The dictionary is
   **DICT_4X4_50**. Use page two of the
   [checkerboard PDF](../output/pdf/aruco_DICT_4X4_50_id7_36mm.pdf)
   for lens calibration. Keep spare prints away from the camera.
2. Fix the webcam above and slightly to one side of the red player's end.
   A starting point to try is 54 cm above the table, 22 cm to the player's
   left and 17 cm behind the near end. Frame the full hoop travel, backboard,
   lever lip and all four marker corners throughout the yaw range. Keep the
   backboard above the basket in the image. Use steady lighting and lock
   focus and zoom if possible. Default capture is 1280 × 720 at 30 fps.
3. Run `.venv/bin/python -B calibrate.py --rig --source 0`. Hold page two
   flat in landscape orientation. Press **C** for each of at least ten sharp
   views, varying distance, position and tilt across the frame. The default
   board has 9 × 6 interior corners. Press **I** to fit lens parameters.
   A fit over 1 pixel RMS is rejected. Restart to discard bad views.
4. Remove the checkerboard. Check that the preview shows 7, 8 and 9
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
| 9 | Fixed playing surface | (−146.1, 25, 22.459) | Toward the backboard, on the 4.2856° slope |
| 8 | Moving backboard | (−268.3, 0, 200) | Toward the arch, flat over the score display |
| 7 | Rotating deck | (70.4, 20, 142.844) | Up the 35° slope |

The board print covers the digits. If it sits somewhere else, record its
actual center when the rail is centered. Measure all three centers, slopes
and the neutral rim center (default −230, 0, 170 mm) before physical use.
Enter **metres** in `config_rig.json` before calibration or edit your saved
config under `launcher` and `references`. Keep each paper's right edge
toward +Y at neutral. The model assumes pure yaw, a sliding board, and a
level rim whose axes stay parallel to the base. If the paper rotates on
its mount or the board tilts, update the mount geometry too.

A calibrated camera can start at a different angle each session. The court
tag anchors a fresh pose in each frame. All visible corners refine it
jointly with the launcher yaw and rail displacement. A fit above 2 px RMS
or outside the motion bounds is rejected. Keep the webcam still during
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

## Reading a frame

The rig profile writes schema 2 JSON, one record per captured frame.
Image coordinates increase right and down. Camera coordinates use metres,
with positive Z away from the camera.

| Field | Interpretation |
| --- | --- |
| `rig.status` | `tracked` for all three, `partial` if the court is visible but one or both moving tags are missing, `missing` without the court, `uncalibrated` without usable lens data or `rejected` for a bad fit. Unobservable transforms are null. |
| `rig.corners_px`, `rig.error_px` | Decoded black corners keyed by ID and RMS reprojection error. |
| `rig.yaw_deg`, `rig.hoop_offset_m` | Rotation about +Z and signed rail displacement along +Y. The relative transform is inverse(`T_base_launcher`) × `T_base_rim`. |
| `rig.hoop_velocity_m_s`, `launcher.yaw_rate_deg_s` | Measured slopes on the camera clock. Each needs at least three samples over a short window and clears after loss. |
| `hoop` | Filtered rim center `x_px`, `y_px` and velocity `vx_px_s`, `vy_px_s`. Wait for `velocity_ready`. During a brief gap `observed` is false and the position coasts. After 150 ms the track expires. |
| `launcher.status` | `missing` for no usable unique tag, `uncalibrated` for corners only, `rejected` for an implausible fit and `tracked` for accepted base pose. |
| `launcher.pivot_camera_m`, `marker_camera_m`, `yaw_deg` | Fixed rotation center from the court or zero view, current marker center and signed yaw around the upright axis relative to zero. `error_px` is the RMS corner residual. |
| `launcher.cup_px`, `ball_in_cup` | Projected cup center and occupancy. True means loaded, false means empty and null means uncertain. The separate `ball` track can follow a loose ball. |
| `launcher.lever_deg`, `lever` | Estimated depression in one-degree steps from 0 to 7, and `rest`, `press`, `release` or `unknown`. A press starts at 3° and the first observed return to 1° or less reports release for one frame. |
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
  empty cup. Ambiguous color or poor edge evidence yields unknown.
- `launcher.lever` controls edge contrast, score separation and independent
  press and release angle thresholds. Keep release below press.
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
