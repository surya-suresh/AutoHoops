"""Replay recorded hoop motion against two simulated yaw responses without hardware."""
import argparse
from collections import Counter, deque
import csv
import json
import math
from pathlib import Path
import sys

from .config import load_config
from .replay import Replay
from .stream import Observation
from .station import CameraPause


def run(rows, cfg, model):
    # Same recorded rail measurements, with synthetic launcher, spring and cup.
    # No red rim input, camera/USB processing lag or yaw noise.
    session = Replay(cfg)
    station = session.station
    yaw = session.port.device.yaw
    commands = deque()
    w = 1 / cfg["yaw_filter"]["response_s"]
    delay = cfg["yaw_filter"]["command_delay_s"]
    angle = velocity = command = 0.
    prev = rows[0]["t_s"]
    previous = station.phase
    for i, row in enumerate(rows):
        t = row["t_s"]
        if model == "configured":
            # Critically damped response to the delayed Pico output, at 5 ms steps.
            while prev < t:
                dt = min(.005, t - prev)
                session.port.device.tick(round(prev * 1000))
                if yaw.applied is not None:
                    target = station.yaw.mapping.angle(yaw.applied)
                    commands.append((prev + delay, target))
                while commands and commands[0][0] <= prev:
                    _, command = commands.popleft()
                x = angle - command
                decay = math.exp(-w * dt)
                angle = command + decay * ((1 + w*dt)*x + dt*velocity)
                velocity = decay * (-w*w*dt*x + (1 - w*dt)*velocity)
                prev += dt
        else:
            # Sensitivity check with a first-order 100 ms response at frame rate.
            session.port.device.tick(round(t * 1000))
            if yaw.applied is not None:
                target = station.yaw.mapping.angle(yaw.applied)
                angle += (target - angle) * (1 - math.exp(-(t - prev) / .1))
            prev = t

        launcher = dict(status="tracked", marker_yaw_deg=angle, ball_in_cup=not station.shots)
        item = Observation(i, t, t, None, dict(t_s=t, rig=row["rig"] or {}, launcher=launcher))
        previous = station.phase
        try:
            session.sample(item, "a" if i >= 30 and not station.yaw.armed else None)
        except (CameraPause, RuntimeError) as exc:
            outcome = str(exc)
            break
        if station.shots and station.phase == "rest" and not station.need_empty:
            outcome = "completed"
            break
    else:
        outcome = "incomplete"
    session.close()
    return outcome, previous, (row["rig"] or {}).get("hoop_status"), round(t - rows[0]["t_s"], 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control-config", type=Path)
    parser.add_argument("files", nargs="+", type=Path, help="JSONL recordings with t_s and rig per frame")
    args = parser.parse_args()
    cfg = load_config("physical", args.control_config)
    print("Overlapping 210-frame trials every 15 frames. First request after 30 frames.", file=sys.stderr)
    writer = csv.writer(sys.stdout)
    writer.writerow(["model", "recording", "start_frame", "outcome", "previous_state", "hoop_status", "elapsed_s"])
    for model in ("configured", "first_order_100ms"):
        counts = Counter()
        for file in args.files:
            with file.open() as src:
                data = [r.get("vision", r) for r in map(json.loads, src)]
            if len(data) < 210 or any(a["t_s"] >= b["t_s"] for a,b in zip(data, data[1:])):
                raise ValueError(f"Need at least 210 timestamp-ordered rig samples in {file}")
            for start in range(0, len(data)-209, 15):
                result = run(data[start:start+210], cfg, model)
                writer.writerow([model, file.name, start, *result])
                counts[result[0]] += 1
        print(model, dict(counts), file=sys.stderr)
