# ArUco vision

Run from the repository root after `autohoops-sim/setup.sh`. The camera
tools here never send servo commands.

~~~sh
PY=autohoops-sim/.venv/bin/python
"$PY" vision_detection/vision.py --source 0 --config output/vision/rig-verify/centered-yaw.json --masks
~~~

See [rig calibration](RIG.md) for first setup, the two-tag check and output
fields. The default profile is `config_rig.json`. The simulator applies the
overrides in `config_sim.json`. Tag 6 anchors the court, 2 measures the
backboard and 7 measures launcher yaw. The masks show decoded tag polygons
and ball color. Color and edges still locate the untagged ball and lever.

## Live simulator tracking

~~~sh
autohoops-sim/launch.sh mechanism --vision --masks
autohoops-sim/launch.sh mechanism --auto-shoot
autohoops-sim/launch.sh check-vision
~~~

Run each separately. For a second vision process start
`autohoops-sim/launch.sh mechanism --stream` and run
`"$PY" vision_detection/vision.py --source sim:autohoops_cam --masks`
in another terminal with `PY` set as above.

## Replay a simulator recording

~~~sh
"$PY" -m backend.check_sim --moving --raw-video /tmp/rig.avi
"$PY" vision_detection/vision.py --sim-rig --source /tmp/rig.avi --log /tmp/rig.jsonl --headless
~~~

Use raw frames without overlays. The standalone cyan cross extrapolates
image velocity. The [station](../backend/README.md) predicts from the measured
motion cycle and tag displacement. During tag loss the station can briefly
advance the fitted phase while the vision measurement is absent.
