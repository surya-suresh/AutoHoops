"""Replay recorded hoop motion against two simulated yaw responses without hardware."""
import argparse
from collections import Counter, deque
import csv
import json
import math
from pathlib import Path
import sys

from .config import load_config, make_policy
from .ah1.game import GameController
from .ah1.transport import DryRun


def run(rows, cfg, model):
    # Same recorded rail measurements, with synthetic launcher, spring and cup.
    # No red rim input, camera/USB processing lag, shaft limits or yaw noise.
    link = DryRun()
    game = GameController(link, make_policy(cfg, {}), cfg)
    commands = deque()
    w = 1 / cfg["yaw_filter"]["response_s"]
    delay = cfg["yaw_filter"]["command_delay_s"]
    angle = velocity = command = depth = 0.
    prev = rows[0]["t_s"]
    armed = tripped = False
    for i, row in enumerate(rows):
        t = row["t_s"]
        if model == "configured":
            # Critically damped response to the delayed Pico output, at 5 ms steps.
            while prev < t:
                dt = min(.005, t - prev)
                link.advance(prev)
                if link.driver.enabled:
                    target, depth = link.driver.samples[-1]
                    commands.append((prev + delay, target))
                while commands and commands[0][0] <= prev:
                    _, command = commands.popleft()
                x = angle - command
                decay = math.exp(-w * dt)
                angle = command + decay * ((1 + w*dt)*x + dt*velocity)
                velocity = decay * (-w*w*dt*x + (1 - w*dt)*velocity)
                prev += dt
            link.advance(t)
        else:
            # Sensitivity check with a first-order 100 ms response at frame rate.
            link.advance(t)
            if link.driver.enabled:
                target, depth = link.driver.samples[-1]
                angle += (target - angle) * (1 - math.exp(-(t - prev) / .1))
            prev = t

        release = depth >= .8 and not tripped
        tripped |= release
        lever = "release" if release else ("press" if depth > .25 and not tripped else "rest")
        launcher = dict(status="tracked", marker_yaw_deg=angle, ball_in_cup=not tripped,
                        lever=lever, lever_deg=7*depth if lever == "press" else 0.,
                        preload_observed=lever == "press" and 3 <= 7*depth <= 5)
        previous = game.game_state
        game.update(dict(schema=2, t_s=t, rig=row["rig"], launcher=launcher), t)
        if i >= 30 and not armed:
            armed = game.request_launch()
        if game.fault or (game.launches and game.game_state == "waiting_for_ball"):
            break
    outcome = game.fault or ("completed" if game.launches and game.phase == "idle" else "incomplete")
    return outcome, previous, row["rig"]["hoop_status"], round(t - rows[0]["t_s"], 3)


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
                data = [json.loads(line) for line in src]
            if len(data) <= 210 or any(a["t_s"] >= b["t_s"] for a,b in zip(data, data[1:])):
                raise ValueError(f"Need more than 210 timestamp-ordered rig samples in {file}")
            for start in range(0, len(data)-210, 15):
                result = run(data[start:start+210], cfg, model)
                writer.writerow([model, file.name, start, *result])
                counts[result[0]] += 1
        print(model, dict(counts), file=sys.stderr)
