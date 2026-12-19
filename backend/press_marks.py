"""Review operator-labelled GP1 commands without opening the camera or Pico."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median


MARKS = {ord("1"): "rest", ord("2"): "preload", ord("3"): "fire"}


class Snapshots:
    """Write the matching camera frame off the USB/watchdog loop."""

    def __init__(self, log):
        self.log = log
        self.writer = ThreadPoolExecutor(max_workers=1)
        self.pending = {}

    def __call__(self, label, pulse, frame):
        import cv2
        if frame is None:
            raise RuntimeError("No camera image for the requested snapshot")
        name = f"{self.log.stem}-{len(self.pending)+1:03d}-{label}-{pulse}us.jpg"
        self.pending[name] = self.writer.submit(cv2.imwrite, str(self.log.with_name(name)), frame.copy())
        return name

    def close(self):
        self.writer.shutdown()
        for name, job in self.pending.items():
            if job.exception() or not job.result():
                print(f"Could not save {name}. The mark is in the CSV.")


def review(path):
    """Compare repeated observations in one session, including reverse-mounted servos."""
    samples = {label: [] for label in MARKS.values()}
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["event"] == "mark":
                samples[row["position"]].append(int(row["pulse_us"]))
    lines = [f"{path.name}   /   manually labelled GP1 commands (µs)"]
    for label, values in samples.items():
        if values:
            lines.append(f"{label:8}  n={len(values)}   median {median(values):g}   "
                         f"range {min(values)} to {max(values)}")
        else:
            lines.append(f"{label:8}  unmarked")
    if not all(samples.values()):
        lines.append("Incomplete set. Record all three positions to compare travel.")
    else:
        rest, load, fire = samples.values()
        if (max(rest) < min(load) and max(load) < min(fire)
                or min(rest) > max(load) and min(load) > max(fire)):
            a, b, c = map(median, (rest, load, fire))
            lines.append(f"Rest to preload {b-a:+g} µs   /   preload to fire {c-b:+g} µs")
            lines.append(f"Preload at {(b-a)/(c-a):.1%} of the commanded pulse span.")
        else:
            lines.append("Ranges overlap or positions are out of order. Recheck the marks.")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+", help="GP1 jog or demo CSV files")
    for path in parser.parse_args().logs:
        print(review(path))
