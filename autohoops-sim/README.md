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
the GPU, and runs both test suites. Use this environment for the
[vision pipeline](../vision_detection/README.md) too.

## Running

```bash
./launch.sh                 # interactive 3D viewer
<<<<<<< ours
./launch.sh viewer --vision # track the red rim and orange ball in the webcam preview
./launch.sh viewer --masks  # start tracking and open the two detector masks
./launch.sh viewer --stream # stream webcam frames to a separate vision process
=======
./launch.sh mechanism       # viewer with the printed servo launcher drive fitted
>>>>>>> theirs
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

### Viewer controls

| Input | Action |
|---|---|
| Left drag / right drag / scroll | Orbit / pan / zoom |
| W A S D, Q E (Shift = faster) | Fly the view camera |
| 1–8, R, V | Preset views, reset view, jump to the webcam's viewpoint |
| Space, `.` | Pause/resume, single step |
| F, G, H | Toggle webcam frustum, label overlay, GUI |
| L | Fire the launcher (mechanism fitted) |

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

The default `cam_strokes` mode reproduces the motion measured from video of a
real unit:
- a 2.4 s cycle of alternating long and short strokes;
- each stroke has a slow outbound move and a fast return;
- the two hoops move as mirror images.

Other modes:
- `random_strokes`
- `sinusoidal`
- `triangle`
- `constant_speed_bounce`
- `keyframes` (replay from a CSV)
- `manual`

Motion is a function of time, so it doesn't depend on frame rate.

## Servo launcher drive

The launcher and base follow photos of the real unit (`../fabrication/dimensions.md`).
`mechanism.enabled` in `product.yaml`, or `./launch.sh mechanism`, adds the printed
parts and both servos from `../fabrication` to the launchers listed in `mechanism.sides`.

It is **off by default** because the drive raises the game 45 mm: the hoops, every camera
view and every label move with it. Turn it on for training data once the real game is raised.

```python
sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}}})
launcher = sim.launchers["red"]
launcher.aim(12)        # degrees, limited to +-30
launcher.fire()         # press, release, turn back
sim.step(1 / 60)        # both servos move independently
launcher.set_adjust({"fz": -2, "fx": 1}, nose="L18")   # move the firing servo on its slots, swap the nose
```

The printed mount is adjustable, and so is the model. `mechanism.adjust` in `product.yaml`
(and the viewer's "Mount adjusters" sliders) sets the firing servo position `fx`/`fy`/`fz`,
the yaw servo position `yx`/`yy` and the yaw beam spacer, in mm, within the printed slot
ranges. `mechanism.nose` picks S12, M15 or L18. The cam tables cover every nose and every
`fx`/`fz` on a 1 mm grid. A setting that never releases the modelled lever, or presses past
its travel, is reported as not usable.

The motion is quasi-static: the lever follows the cam profile and springs back at once.
Spring force, servo torque and ball flight are not simulated.

`.venv/bin/python scripts/check_mechanism.py` measures overlaps between the drive and the
launcher over yaw, firing and return, for every nose and both ends of every adjuster.
After changing a part, run `fabrication/cad/export_sim.py` to refresh `assets/mechanism`.

### Yaw marker and webcam placement

The drive carries an ArUco marker (`DICT_4X4_50`, id 7, 40 mm with a 7 mm quiet zone) on a deck
bolted to the firing gantry, tilted 35° toward the player. It turns with the launcher, so the
webcam can measure yaw. In the semantic render it is `aruco_marker` (30) and its quiet zone is
`aruco_quiet` (31). Its pose in the launcher frame is in `assets/mechanism/mechanism.json` → `marker`.

The default webcam pose in `configs/camera.yaml` came out of `scripts/camera_study.py`. Every
combination below was rendered and checked for occlusion, pixel size and viewing angle:

- 13 candidate poses;
- 3 hoop positions;
- 7 yaw angles;
- 4 cam states;
- ball in the cup or not.

The chosen pose is 0.40 m above the table behind the red end, at (0.66, 0, 0.40) m. It sees the
rim and the marker together in 100 % of the cases; the old low pose managed 52 %. With the
mechanism off it still frames the hoop.

| Script | What it does | Output |
|---|---|---|
| `scripts/camera_study.py` | study, marker size/tilt comparison, annotated views | `outputs/camera_study/` |
| `scripts/camera_overview.py` | where the camera sits | `outputs/camera_study/placement_overview.png` |
| `scripts/marker_yaw_check.py` | recovers yaw from the detected marker by two methods; shows that raw image rotation is not yaw | `outputs/marker_yaw/` |
| `scripts/make_marker_pdf.py` | printable marker | `../fabrication/marker/` |

Method details and results are in `../fabrication/DESIGN_REVIEW.md`, section 9.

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
