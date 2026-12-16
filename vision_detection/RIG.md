# Rev3.3 webcam tracking

The red base and the lever move independently. A fixed webcam reads the tag
on the rotating deck, then looks at the projected cup to measure lever travel.
The red rim is tracked separately against the white backboard. The detector
uses OpenCV and the rig dimensions. It needs no training set or controller.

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

1. [Print the marker and checkerboard](../output/pdf/aruco_DICT_4X4_50_id7_36mm.pdf)
   on separate sheets at actual size. Verify the 100 mm bar and measure both
   black edges at **36 mm**. Keep the 9 mm white margin. Place one flat copy
   on the rotating deck with the arrow toward its high edge. Keep the spare
   out of view. This sheet uses **DICT_4X4_50, ID 7**. If using another print,
   match its dictionary in `config_rig.json` before calibration.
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
4. Remove the board. Set the launcher to its true mechanical center with
   the camera and game in their final locations. With one cyan outline on
   the tag, press **Z**. If the game or camera moves, repeat **Z**. If lens
   settings or resolution change, repeat the lens calibration too.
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

The mounting position above is a starting point. Use any fixed view where the
rim, lever and all four tag corners stay visible and the backboard appears
above the rim. At center, **Z** uses the calibrated lens, 36 mm square and
known deck geometry to locate the launcher pivot and zero orientation in
camera coordinates. Each new yaw rotates about that pivot. The lever still
needs its own visual measurement. Two visible copies of ID 7 are ambiguous
and the current detector rejects them.

The current hoop output is in pixels. To recover a 3D rim pose, choose one
of these extensions.

- **One tag and a measured rail.** Keep ID 7 on the launcher. Measure the
  rim center at both rail endpoints in the zeroed base frame and the rim's
  fixed orientation. Project that line into the camera and fit the lateral
  position to each detected rim center. Choose a view where the endpoints
  are well separated. One physical tag can be moved between known mounts
  during setup if the camera and base stay fixed.
- **Two simultaneous tags.** Keep ID 7 on the launcher and use ID 8 from
  the same dictionary on the moving backboard. Measure the rigid transform
  from each tag to its part, including rotation. With `T_A_B` mapping
  coordinates from B into A, compute `T_camera_rim = T_camera_8 @ T_8_rim`
  and `T_launcher_rim = inverse(T_camera_launcher) @ T_camera_rim`.
  This requires adding a second pose solve to the detector. A stationary
  housing tag alone would miss the carriage motion.

## Reading a frame

The rig profile writes schema 2 JSON, one record per captured frame.
Image coordinates increase right and down. Camera coordinates use metres,
with positive Z away from the camera.

| Field | Interpretation |
| --- | --- |
| `hoop` | Filtered rim center `x_px`, `y_px` and velocity `vx_px_s`, `vy_px_s`. Wait for `velocity_ready`. During a brief gap `observed` is false and the position coasts. After 150 ms the track expires. |
| `launcher.status` | `missing` for no usable unique tag, `uncalibrated` for corners only, `rejected` for an implausible fit and `tracked` for accepted base pose. |
| `launcher.pivot_camera_m`, `marker_camera_m`, `yaw_deg` | Fixed rotation center from the zero view, current marker center and signed yaw around the upright axis relative to zero. `error_px` is the RMS corner residual. |
| `launcher.cup_px`, `ball_in_cup` | Projected cup center and occupancy. True means loaded, false means empty and null means uncertain. The separate `ball` track can follow a loose ball. |
| `launcher.lever_deg`, `lever` | Estimated depression in one-degree steps from 0 to 7, and `rest`, `press`, `release` or `unknown`. A press starts at 3° and the first observed return to 1° or less reports release for one frame. |
| `prediction`, `shot` | Existing hoop prediction and optional manually armed crossing estimate. A lever release alone cannot confirm a ball left the cup or scored. |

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
