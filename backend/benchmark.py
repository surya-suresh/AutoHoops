"""Benchmark live 720p vision using a paced, preloaded simulator recording.

Run from the project root with unannotated PNGs or a raw simulator video.
    python -m backend.benchmark output/vision/raw.mp4
    python -m backend.benchmark output/frames --pattern 'rig*.png' --fps 60
    python -m backend.benchmark output/frames --consumer-ms 80

Defaults are 30 fps, 5 s warmup, 60 s measured, no consumer delay and up to
90 decoded frames cycled from memory. Measures the real capture and vision
threads, including handoff latency. Excludes camera hardware, rendering,
video decoding, visualization and USB. A slow consumer simulates blocking
USB requests. Overwritten control updates are counted independently.
"""
import argparse
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np

from .config import load_config, vision_config, vision_module
from .stream import LiveVision


def preload(path, pattern, limit):
    if path.is_dir():
        def order(p):
            return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", p.name)]

        frames = [cv2.imread(str(p)) for p in sorted(path.glob(pattern), key=order)[:limit]]
    elif path.is_file():
        capture = cv2.VideoCapture(str(path))
        frames = []
        try:
            for _ in range(limit):
                ok, image = capture.read()
                if not ok:
                    break
                frames.append(image)
        finally:
            capture.release()
    else:
        raise ValueError(f"Missing input {path}")
    if not frames or any(frame is None or frame.shape != (720, 1280, 3) for frame in frames):
        raise ValueError("Use unannotated 1280 x 720 simulator frames")
    return frames


class PacedCamera:
    """Skip missed deadlines instead of bursting frames to catch up."""

    def __init__(self, frames, fps, warmup, duration):
        self.frames = frames
        self.fps = fps
        self.warmup = round(warmup * fps)
        self.expected = round(duration * fps)
        self.deliveries = []
        self.start = None
        self.slot = 0

    def read(self):
        if self.start is None:
            self.start = time.monotonic()
        delay = self.start + self.slot / self.fps - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        now = time.monotonic()
        slot = max(self.slot, int((now - self.start) * self.fps))
        if slot >= self.warmup + self.expected:
            return False, None
        self.slot = slot + 1
        self.deliveries.append((slot, now))
        return True, self.frames[slot % len(self.frames)]

    def release(self):
        pass


def report(camera, published, consumed):
    # match by capture ID so a slow worker cannot move warmup frames into the trial.
    measured = {i: t for i, (slot, t) in enumerate(camera.deliveries, 1)
                if slot >= camera.warmup}
    times = list(measured.values())
    delivered = len(times)
    rate = (delivered - 1) / (times[-1] - times[0]) if delivered > 1 else 0.
    completed = [(i, ms, tracked) for i, ms, tracked in published if i in measured]
    if not completed:
        raise RuntimeError("No measured vision observations")
    ids, latency, tracked = zip(*completed)
    if list(ids) != sorted(set(ids)):
        raise RuntimeError("Vision emitted duplicate or out-of-order frames")
    seen = len(set(consumed).intersection(measured))
    p50, p95, p99 = np.percentile(latency, [50, 95, 99]).tolist()
    fraction = len(ids) / delivered
    source_ok = (delivered >= .99 * camera.expected and abs(rate / camera.fps - 1) <= .01)
    return dict(target_fps=camera.fps, duration_s=camera.expected / camera.fps,
                warmup_s=camera.warmup / camera.fps, preloaded_frames=len(camera.frames),
                expected=camera.expected, captured=delivered, capture_fps=round(rate, 3),
                source_drops=camera.expected - delivered, source_ok=source_ok,
                processed=len(ids), processed_percent=round(100 * fraction, 3),
                raw_drops=delivered - len(ids), control_drops=len(ids) - seen,
                all_tags_tracked=sum(tracked), frame_budget_ms=round(1000 / camera.fps, 3),
                read_to_vision_ms=dict(p50=round(p50, 3), p95=round(p95, 3), p99=round(p99, 3)),
                passed=source_ok and fraction >= .99 and p95 <= 1000 / camera.fps and any(tracked))


def benchmark(frames, fps, warmup, duration, consumer_ms):
    cfg = load_config("sim")
    cfg["camera"]["fps"] = fps
    pipeline = vision_module().VisionPipeline(vision_config(cfg, True), masks=False)
    camera = PacedCamera(frames, fps, warmup, duration)
    published, consumed = [], []

    def record(item):
        published.append((item.index, item.latency_ms, item.state["rig"]["status"] == "tracked"))

    with LiveVision(camera, pipeline, on_frame=record) as stream:
        while (item := stream.observations.take()) is not None:
            consumed.append(item.index)
            if consumer_ms:
                time.sleep(consumer_ms / 1000)
        if stream.error:
            raise stream.error
    if stream.captured != len(camera.deliveries):
        raise RuntimeError("Capture count disagrees with delivered frames")
    return dict(report(camera, published, consumed), consumer_ms=consumer_ms)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("--pattern", default="*.png")
    parser.add_argument("--limit", type=int, default=90)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--warmup", type=float, default=5.)
    parser.add_argument("--duration", type=float, default=60.)
    parser.add_argument("--consumer-ms", type=float, default=0.)
    args = parser.parse_args()
    if args.limit < 1 or args.fps <= 0 or args.duration < 1 or args.warmup < 0 or args.consumer_ms < 0:
        parser.error("Use positive fps and limit, duration >= 1 s and nonnegative delays")
    frames = preload(args.source, args.pattern, args.limit)
    result = benchmark(frames, args.fps, args.warmup, args.duration, args.consumer_ms)
    print(json.dumps(result, allow_nan=False, indent=2))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
