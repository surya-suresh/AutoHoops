# Offline evaluation

Run from the repository root with `PY=autohoops-sim/.venv/bin/python`.
The generated reports, camera images and original recordings stay outside Git.

* `"$PY" -m poster.evaluate --cal run1.csv run2.csv --test run3.csv --horizon-s 0.466`
  replays independent GP0 yaw logs through the hoop tracker. Use earlier runs for
  calibration. It writes the forecast plot, metrics and CSV under `output/poster/`.
  Omitting the paths selects the three original pilot logs in `output/vision/yaw/`.
* `"$PY" -m poster.flights` reproduces the original 102-command study using
  `frames.csv`, `events.csv` and `shots.csv` in
  `output/vision/station/collections/live-20261217-021807-880380/`.
  Use `--input` for a relocated copy of that recording. Commands 1–20 are
  development, 21–50 calibration, 51–100 test and 101–102 extra. The reviewed
  empty cups (80, 85, 100) apply only to that recording. Keep its 466 ms horizon
  and original operator labels. Results go to `output/flight-study/`.
* `"$PY" -m poster.mpl_figures` renders the 11 poster figures and both PDF collections.
  It uses the original Matplotlib bundle's frozen `data/` folder under
  `output/matplotlib/data/` and the station's current GP1 map. For the
  standalone version, put the script and style next to the extracted `data/`
  directory. The two pilot plots remain separate from the flight study.
  Running another evaluation does not replace the frozen study.

The label is a future tag measurement. Only interpolate between samples at most
75 ms apart. Longer display bridges do not enter the metrics. Calibration uses
the finite-sample 90% rank on absolute residuals. Coverage on adjacent frames
is empirical. It does not establish independence or measure ball trajectory.
