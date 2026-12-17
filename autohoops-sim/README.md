# AutoHoops Sim

A simulator of the EastPoint Movin' Hoops tabletop basketball game: two lanes,
a center tower and hoops that slide side to side under motor drive. It renders
the game on a table, simulates a USB webcam looking at it, and gives exact
labels for every frame (where the rim is, how it's moving, what's visible), so
we can build and test hoop detection and tracking without the real hardware.

## Setup

Requires macOS on Apple Silicon and Python 3.12 or 3.13. Run setup from
`autohoops-sim/`.

```bash
./setup.sh
```

This creates a shared environment at `autohoops-sim/.venv`, installs the
simulator and vision dependencies with the simulator's OpenCV 5.1 pin, checks
the GPU, and runs the simulator, vision and backend tests. Use this environment for the
[vision pipeline](../vision_detection/README.md) too.

## Running

```bash
./launch.sh                 # interactive 3D viewer
./launch.sh viewer --practice  # inspect a centered shot, L to launch
./launch.sh check-shot         # report geometry, timing and estimated force
./launch.sh viewer --vision # track the red rim and orange ball in the webcam preview
./launch.sh viewer --masks  # start tracking and open the two detector masks
./launch.sh viewer --auto-shoot --masks  # time red-lane shots from the webcam
./launch.sh viewer --stream # stream webcam frames to a separate vision process
./launch.sh mechanism       # inspect the printed servo rig
./launch.sh mechanism --vision  # track tag, yaw, cup, lever, rim and ball
./launch.sh mechanism --practice --masks  # L to launch with the tracking preview
./launch.sh check-vision    # compare five rendered shots to simulator measurements
./launch.sh mechanism --practice  # launch with the rig and a stationary hoop
./launch.sh check-shot --mechanism  # include the fitted cam delay
./launch.sh webcam          # OpenCV window showing the simulated webcam
./launch.sh server          # headless webcam streamed over shared memory
./launch.sh dataset         # generate a labelled dataset
./launch.sh evaluate        # score the example detector against ground truth
./launch.sh bench           # frame-rate benchmarks
./launch.sh validate        # check rendered masks against projected labels
./launch.sh test            # run the test suite
./launch.sh assets          # export the model as GLB files
```

In **Webcam preview**, use **Vision tracking** to show both tracks and
**Vision masks** to inspect the detector's binary masks. With **GT overlay (G)**
enabled, **GT masks** colors the simulator's labeled hoop regions. See the vision
guide for [live tracking](../vision_detection/README.md#live-simulator-tracking)
and [replaying a webcam recording](../vision_detection/README.md#replay-a-simulator-recording).

### Inspecting a shot

Run `./launch.sh viewer --practice` for the red lane at 0.35× speed. The rim starts
centered and stationary. The removable side panels are hidden as in the measurement
videos. Press **L** to launch and **7** for the flight view. Drag **manual position**
to move the hoop. The panel displays both the 230 mm distance along the lane and
the current horizontal distance from the swivel axis to the rim center. Turning
the launcher moves the ball around the axis, leaving those distances unchanged.

While loaded, change **Yaw**, **Release energy** and **Ball mass (g)**. The
provisional 3 g value lives in [product.yaml](configs/product.yaml) under
`balls.mass_g`. Editing that file persists across restarts. By default the speed
stays fixed when you change mass and the force estimate updates. Select **Keep
force fixed when changing mass** to see the trajectory change instead, within
the slider limits. **Reference shot** restores zero yaw and 1× energy. The
energy setting is a proxy for the unknown effect of extra flex after the stop.

The following commands work without opening the viewer.

```bash
./launch.sh check-shot --plot outputs/launch_calibration/reference.png
./launch.sh check-shot --offset-mm 27.5
./launch.sh check-shot --mass-g 3 --force-n 0.835
./launch.sh check-shot --energy 0.94 --yaw-deg 0 --tab-drop-mm 12.4
./launch.sh check-shot --clip-median
```

The first command compares a centered reference to 30 flight estimates.
The last uses the median velocity components inferred from the recording.
See [measurements and assumptions](outputs/launch_calibration/README.md)
for the dimensions, a video comparison and the limits of the force estimate.

### Automatic shooting

Run `./launch.sh viewer --auto-shoot` or enable **Auto shoot (red lane)**.
Keep **live preview** enabled at the calibrated 1280×720 resolution. The
controller looks for a ball in the cup and a current red-rim observation
with a velocity estimate. It forecasts the hoop at the descending crossing
time computed from the actual shot, about 362 ms for the reference. The
lateral gate uses half the radial clearance. The moving-hoop test scores
at 30 Hz and clips the rim at 10 Hz for the same starting phase. Predictions
can be unreliable near reversals. Space pauses the simulation and reset
starts a fresh score.

Both modes check the moving rim band and a box around the backboard at
intervals of at most 0.5 ms during flight. A clean pass requires the entire
ball to clear the band. A contact ends the attempt. After a clean pass the
simulation guides the ball toward the net outlet and reloads automatically.
Bounces, spin, air drag and net deformation are unmodeled. Without the rig,
the manual press is illustrative and automatic mode releases immediately.
With the rig, both modes wait until the simulated cam releases the lever.

### Viewer controls

| Input | Action |
|---|---|
| Left drag / right drag / scroll | Orbit / pan / zoom |
| W A S D, Q E (Shift = faster) | Fly the view camera |
| 1–9, R, V | Preset views, reset view, jump to the webcam's viewpoint |
| L | Press and launch in manual mode |
| Space, `.` | Pause/resume, single step |
| F, G, H | Toggle webcam frustum, label overlay, GUI |

The side panel controls hoop motion, the webcam (resolution, field of view,
distortion, pose, sensor settings), lighting and environment randomisation,
recording and streaming. Useful flags: `--quality high_fidelity`, `--stream`,
`--overlay`, `--camera <yaml>`.

## Using the simulated webcam

`SimulatedCamera` follows the `cv2.VideoCapture` interface, so code written
against it should work with a real webcam by swapping in `cv2.VideoCapture(0)`.

```python
from simulation.camera import SimulatedCamera

cam = SimulatedCamera(config="configs/camera.yaml")
ok, frame = cam.read()                  # BGR uint8 image, like VideoCapture.read()
gt = cam.ground_truth                   # labels for that frame
u, v = gt["hoop"]["rim_center_image"]   # projected rim center in pixels
K, dist = cam.K, cam.dist_coeffs
cam.release()
```

- **Modes**:
  - `deterministic` (default): frame *k* is taken at *t = k / fps*, and the same seed gives identical output.
  - `realtime`: paced by the wall clock, and drops frames if you fall behind.
  - `external`: another component drives the clock.
- **Settings**: `cam.get` / `cam.set` accept the usual `cv2.CAP_PROP_*` values. `cam.configure({...})` takes any part of `camera.yaml`. `set_pose`, `set_resolution` and `reset(seed=...)` are shortcuts.
- **Output**: `start_recording(path)` writes an MP4 plus a `.jsonl` of labels. `export_sequence(dir, n)` writes frames, masks, depth and labels.
- **Another process**: run `./launch.sh server`, then read from it:

  ```python
  from simulation.live import LiveCamera
  cap = LiveCamera()
  ok, frame = cap.read()
  ```

The image goes through a simple webcam model: lens distortion, vignetting,
exposure, white balance, noise, tone curve, sharpening, JPEG compression and
optional motion blur (`simulation/sensor.py`).

## Ground truth

Each frame's labels are kept separate from the image. Per hoop they include:

- **Rim position and shape**: rim center in world, camera and image coordinates; rim normal and diameters; projected rim outline and ellipse.
- **Keypoints**: 13 keypoints with visibility.
- **Boxes**: visible and amodal bounding boxes. Note that the projected rim center is not the same point as the bbox center.
- **Masks and occlusion**: semantic mask, depth map, occlusion fraction and a visibility state.
- **Motion**: velocity and acceleration in world, camera and image space.
- **Camera and time**: camera intrinsics, distortion and extrinsics, plus timestamps.

`simulation.ground_truth.draw_overlay(img, gt)` draws the labels on a frame.

**Coordinates:**
- **World frame**: metres, +Z up, origin on the table top at the center of the tower, +X toward the red launcher.
- **Camera frame**: OpenCV convention (x right, y down, z forward).
- **Pixels**: the center of the top-left pixel is (0, 0).

## Configuration

All settings are YAML files in `configs/`:

| File | Contents |
|---|---|
| `product.yaml` | Product dimensions, colours and materials. The 3D model is built from this at start-up. |
| `environment.yaml` | Table, room, lighting, clutter, occluders |
| `camera.yaml` | Webcam resolution, fps, lens, distortion, pose, sensor model |
| `hoop_motion.yaml` | Hoop motion mode and parameters |
| `render.yaml` | Quality levels (`interactive`, `high_fidelity`) |
| `presets/*.yaml` | Randomisation ranges: `baseline`, `realistic`, `stress` |

## Hoop motion

The default `cam_strokes` loop starts on the red player's right at +34 mm.
It sweeps left to −27 mm, snaps back past its resting point to +38 mm,
settles, then makes a shorter sweep to +3 mm and back. The pair takes
**2.831 seconds** at speed scale 1. The blue side mirrors this motion in
its own lane frame. Only the red side was measured.

For a frame-by-frame comparison, play one recording's measured lateral
offsets from its original starting phase. The last sample holds until **Reset**.

```sh
./launch.sh mechanism --vision --preset 2 --hoop-replay 1032
./launch.sh mechanism --vision --preset 2 --hoop-replay 1033
```

The [motion data](configs/hoop/) contains only timestamps and lateral
positions in metres. For each 30 fps frame, the white backboard and display
were located relative to the fixed EastPoint lettering, correcting for camera
roll using the tower top and for scale using the modeled 84 mm board width.
The side net obscured the board edge in frames 121, 122 and 376 of IMG_1033
(zero-based), so those use the display center. These are video estimates.

`cycle.csv` fits the 16 long returns across both clips with a single
shape-preserving cubic curve. The time offsets below align the two different
recording starts to the repeating curve. No per-cycle timing correction is
applied. The motor varies slightly, so the largest differences occur during
the fast return. Use the replays for the individual cycles.

| Clip | Frames | Loop time offset | Mean absolute error | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| IMG_1032 | 550 | −0.544 s | 0.99 mm | 3.14 mm | 15.03 mm |
| IMG_1033 | 877 | +0.085 s | 1.01 mm | 3.17 mm | 11.69 mm |

Run `./launch.sh test -k motion` to check all samples. In
`configs/hoop_motion.yaml`, `travel_m` controls the full envelope including
rebound. Supplying an explicit `strokes` list selects the original ramp
model. Other modes include `random_strokes`, `sinusoidal`, `triangle`,
`constant_speed_bounce`, `keyframes` and `manual`. Motion uses elapsed
simulation time and is independent of the viewer frame rate.

## Servo launcher drive

Run `./launch.sh mechanism --practice` for a stationary red hoop, or
`./launch.sh mechanism` for the moving hoop. Press **L** for one shot.
Use **2** for the front, **7** for flight, **8** for the drive and **9**
for a close side view. **H** hides the interface. The servo panel lets
you inspect the cam, nose and mount. Disable **Manual shots** to cycle
the mechanism by itself. The rig is optional, so `./launch.sh viewer --practice`
still gives the hand-pressed reference without risers.

| Model quantity | Hand-pressed reference | Fitted red rig |
|---|---:|---:|
| Swivel to rim along lane | 230 mm | 230 mm |
| Rim above table | 170 mm | 215 mm |
| Ball center at release above table | 64.7 mm | 106.3 mm |
| Release to descending rim height | 361.9 ms | 359.6 ms |
| Estimated mean force on a 3 g ball | 0.835 N | 0.937 N |

The fitted assembly lifts the game by 45 mm. The measured court, tower,
rim and swivel positions are shared. The fitted deck, pod, lever and tab
heights come from the CAD export in `assets/mechanism/mechanism.json` so
the surfaces match the cam tables. This puts the ball center about 3.4 mm
lower relative to the rim than in the hand-pressed reference. The default
S12 cam travels from −59° to release at −7° at 150°/s. The resulting
346.7 ms delay plus 359.6 ms in flight gives **706.2 ms from command
to rim height** from rest. The [backend](../backend/README.md) can pause
the cam at 60% of the 400 ms stroke and aim with the ball still seated.
From there the simulated final press takes 106.7 ms to release, giving a
466 ms prediction horizon. Cancelling before the final press reverses
the cam from its current position. The yaw at separation sets the flight direction.

The same release velocity is assumed for both configurations. The fitted
force estimate uses the modeled 11.0 mm tab travel and 7.87 mm ball path.
The cam tables describe rigid motion. They cannot establish how flex or
servo torque changes velocity. Neither timing nor force has been measured
on the physical rig.

```python
from simulation.sim import Simulation

sim = Simulation(with_renderer=False, overrides={"product": {"mechanism": {"enabled": True}}})
sim.set_manual_position(0)
sim.set_shooting(True)
sim.shot.release(sim.t)
sim.step(1)
print(sim.shot.last_result, sim.launchers["red"].state.shots)
```

The printed mount settings in `configs/product.yaml` select fitted sides,
nose, servo rates, slot positions and spacer thickness. The cam tables
sample the horizontal and vertical slots on a 1 mm grid. Settings with
excess travel or no release block a simulated ball launch. Run
`.venv/bin/python scripts/check_mechanism.py` to check the configured
setup, CAD nominal pose, nose variants and slot extremes. The script
reports unusable settings separately from interference in usable ones.

### Three-marker rig and webcam placement

Run `./launch.sh mechanism --vision` for the red rig. All three
[printable tags](../vision_detection/printables/rig-markers.pdf) use DICT_4X4_50. ID 6 sits
at the center of the inclined court with its printed top facing the player's
left. ID 2 slides upright with the backboard over the score display. Each
has a 40 mm black square and an 8 mm white margin. ID 7 turns with the
launcher deck and has a 36 mm black square and a 9 mm white margin.
The court and backboard mounts are configured in
`configs/product.yaml` under `mechanism.reference_markers`. The deck uses
the exported CAD pose in `assets/mechanism/mechanism.json`.
Use the [two-tag check](../vision_detection/RIG.md#check-the-court-and-backboard)
to test a rendered recording. Recordings of the previous ID 9/8 layout
need the matching older profile.

The semantic labels are `aruco_marker` (30), `aruco_quiet` (31),
`aruco_board` (32) and `aruco_court` (33). When enabled, the renderer's
ground truth includes `markers` keyed by node with world and camera
transforms and projected black corners, including occluded corners.
The vision pipeline sees only the rendered image and timestamp.

The elevated `mechanism_pose` in `configs/camera.yaml` keeps the cup visible
throughout the ±30° sweep. [config_sim.json](../vision_detection/config_sim.json)
holds its lens calibration, regions of interest and an optional launcher-only
zero. The inspection camera can move freely. See the
[webcam guide](../vision_detection/RIG.md) for physical calibration and
the base, launcher and rim transforms.

The viewer shows measured tag coordinates in camera space, signed yaw,
occupancy, lever phase and rim motion. A cyan cross marks the cup.
Press **L** for one cycle or use `./launch.sh mechanism --auto-shoot` to
run the robot station with a virtual Pico. It holds yaw while waiting for
the ball, preloads GP1, follows the predicted aim with GP0, and fires after
alignment. The station uses the configured command-to-rim horizon.
The standalone viewer without a servo mechanism retains its simple timing demo. A moving hoop can reverse during the
forecast, so a release can still miss.

Run `./launch.sh check-vision --video /tmp/rig.mp4 --log /tmp/rig.json --states /tmp/rig.jsonl`
to measure five cycles from −30° to +30° with moving hoops. The check feeds
only images and timestamps to vision, then scores the results against the
simulated positions, lever motion, release times and ball flight. An observed
release is the first frame of lever return. Hidden objects can coast briefly
and those frames do not count as detections. The optional `--states` file
contains only vision observations for the [backend](../backend/README.md).
For a closed-loop test, run `autohoops-sim/.venv/bin/python -B -m backend.check_sim --moving`
from the repository root.

| Script | What it does | Output |
|---|---|---|
| `scripts/camera_study.py` | study, marker size/tilt comparison, annotated views | `outputs/camera_study/` |
| `scripts/camera_overview.py` | where the camera sits | `outputs/camera_study/placement_overview.png` |
| `scripts/marker_yaw_check.py` | compares three marker-based yaw estimates with ground truth | `outputs/marker_yaw/` |
| `scripts/make_marker_pdf.py` | printable marker | `../fabrication/marker/` |

## Datasets and evaluation

```bash
./launch.sh dataset --preset realistic --scenes 50 --frames-per-scene 10 --depth
```

The output folder contains:
- JPEG frames and PNG masks, with optional 16-bit depth;
- `labels.jsonl` with the full labels for every frame;
- `scenes.jsonl` with the randomisation sampled for each scene;
- `coco_rim.json` (COCO format);
- a contact sheet.

Randomisation varies lighting, background, table, clutter, occluders, camera
pose and lens, sensor settings and hoop speed. The product itself is never
randomised.

`examples/evaluate_detector.py` scores any `detect(frame)` function. It reports
detection rate, center error (px and mm), bbox IoU, tracking error and
velocity/prediction error. `examples/simple_hoop_detector.py` is a basic
colour-threshold baseline to start from.

## Performance

Measured on an Apple M5 at 1280×720 with the interactive quality level:

| Labels per frame | Frame rate |
|---|---|
| Image only | ~53 fps |
| Geometric labels | ~50 fps |
| Full labels (masks, depth, occlusion) | ~25 fps |

Run `./launch.sh bench` to measure your own machine.

## Layout

```text
app/            interactive viewer
simulation/     product model, environment, renderer, camera, sensor, labels, motion
configs/        YAML settings
scripts/        dataset generator, webcam server, benchmarks, validation, GLB export
examples/       OpenCV loop, example detector, evaluation, shared-memory client
tests/          pytest suite
```

Generated files (textures, exported models, renders, datasets, recordings) go
to `assets/` and `outputs/`, which are not tracked.
