# AutoHoops Sim

A simulator of the EastPoint Movin' Hoops tabletop basketball game. It draws the
game on a table, moves the hoops like the real toy does, and simulates a USB
webcam looking at it. Every webcam frame comes with exact labels, such as where
the rim is and how fast it is moving. It also models our printed servo launcher
and the flight of the ball, so the vision and robot code can be tried without
the real hardware.

## Setup

You need a Mac with Apple Silicon and Python 3.12 or 3.13.

```bash
./setup.sh
```

This creates `autohoops-sim/.venv`, which the vision and backend code use too,
installs the packages and runs the vision and backend tests.

## Running

```bash
./launch.sh                          # 3D viewer
./launch.sh mechanism                # viewer with the servos on the red launcher
./launch.sh elbow                    # the same, with the two-joint nose on the cam
./launch.sh viewer --practice        # slow motion with the hoop standing still
./launch.sh mechanism --vision       # track the markers, rim and ball in the webcam image
./launch.sh mechanism --auto-shoot   # let the robot code aim and shoot
./launch.sh mechanism --hoop-replay 1032   # move the hoop exactly as in one of our videos
./launch.sh viewer --stream          # share the webcam with another program
```

Add `--help` to see all options, such as `--quality high_fidelity` or `--overlay`.
`--vision` and `--auto-shoot` use the code in `../vision_detection` and `../backend`.

### Viewer controls

| Input | Action |
|---|---|
| Left drag, right drag, scroll | Orbit, pan, zoom |
| W A S D, Q E (Shift = faster) | Fly around |
| 1–9, R, V | Preset views, reset the view, see what the webcam sees |
| L | Shoot (in practice mode or with the servos) |
| Space, `.` | Pause or resume, advance one step |
| F, G, H | Show or hide the webcam frustum, the labels, the side panel |

The side panel has the settings for hoop motion, shooting, the webcam, lighting,
randomisation, recording and streaming.

## Using the simulated webcam

`SimulatedCamera` is used like `cv2.VideoCapture`, so the same code can later
run with a real webcam.

```python
from simulation.camera import SimulatedCamera

cam = SimulatedCamera(config="configs/camera.yaml")
ok, frame = cam.read()                  # BGR image, like VideoCapture.read()
gt = cam.ground_truth                   # labels for that frame
u, v = gt["hoop"]["rim_center_image"]   # rim centre in pixels
K, dist = cam.K, cam.dist_coeffs        # camera matrix and lens distortion
cam.release()
```

The `mode` argument sets how time passes:

- `deterministic` (default): frames are exactly 1 / fps apart, and the same seed gives the same images.
- `realtime`: runs in real time and drops frames if your code is too slow.
- `external`: your own code advances the simulation.

`cam.configure({...})` changes any setting from `camera.yaml`.
`cam.start_recording(path)` records a video with labels, and
`cam.export_sequence(folder, n)` saves separate images.

To read the webcam from another program, start `./launch.sh viewer --stream` and then:

```python
from simulation.live import LiveCamera

cap = LiveCamera()
ok, frame = cap.read()
```

## Labels

For each hoop, the labels contain:

- the rim centre in the world, in the camera frame and in the image
- the outline of the rim and 13 keypoints
- boxes around the rim, net and backboard, both for the whole object and for the part that can be seen
- how much of the rim is hidden
- the speed and acceleration of the hoop

Each frame also has the camera matrix and pose, the time, a mask image that says
which object each pixel shows, and a depth image.
`simulation.ground_truth.draw_overlay(frame, gt)` draws the labels on a frame.

Because of perspective, the rim centre is usually not the centre of its box.

**Coordinates**

- World: metres, with the origin on the table under the centre of the tower, +Z up and +X toward the red launcher.
- Camera: x right, y down, z forward, as in OpenCV.
- Image: the centre of the top-left pixel is (0, 0).

## Settings

| File in `configs/` | Contents |
|---|---|
| `product.yaml` | Dimensions and colours of the game, and the servo launcher |
| `environment.yaml` | Table, room and lighting |
| `camera.yaml` | Webcam resolution, lens, position and image quality |
| `hoop_motion.yaml` | How the hoops move |
| `render.yaml` | Rendering quality |
| `presets/*.yaml` | How much the scene may vary when it is randomised |

The default hoop motion follows a 2.831 s cycle filmed on the real toy
(`configs/hoop/cycle.csv`). `IMG_1032.csv` and `IMG_1033.csv` are the hoop positions
in the two videos it was made from.

## Servo launcher

With `./launch.sh mechanism`, or `mechanism.enabled` in `product.yaml`, the red
launcher gets our printed parts and two servos. One servo turns the launcher to
aim. The other turns a cam that presses the lever down until it slips off and
shoots. This is off by default because the parts raise the game by 45 mm, which
changes every camera view and label.

```python
from simulation.sim import Simulation

sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}}})
sim.set_shooting(True)            # put a ball in the cup
launcher = sim.launchers["red"]
launcher.aim(5)                   # degrees, limited to +-30
sim.step(0.5)                     # give it time to turn
launcher.fire()
sim.step(1.5)
print(sim.shot.last_result)       # "make" or "miss"
```

`launcher.preload(0.6)` presses the lever part of the way and waits, so that the shot
leaves sooner after `fire()`. `launcher.set_adjust({"fz": -2}, nose="M15")` moves the
servos in their slots and swaps the nose of the cam, as on the printed parts. The
positions are explained in `simulation/mechanism.py`.

The ball always leaves the cup at the speed set in `product.yaml`, which came from
videos of the real game. It flies without air drag, spin or bounces. How the spring
and servos behave under load is not simulated.

Three ArUco markers (`DICT_4X4_50`) let a webcam measure the game: id 6 on the court,
id 2 on the backboard and id 7 on the launcher. See the
[camera and marker guide](../vision_detection/RIG.md).

## Folders

```text
app/            3D viewer
simulation/     the game, room, camera, labels and motion
configs/        settings
assets/         the servo launcher's parts, which the simulator loads at start
```

Textures are drawn at every start, and recordings go to `outputs/`. Neither is in git.
