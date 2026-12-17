"""Common control path and asynchronous telemetry for simulation and hardware."""
from datetime import datetime
import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread
from collections import deque

from .config import ROOT
from .control import GameController


def forecast_mm(policy, state):
    offset = getattr(policy, "predicted_offset_m", None)
    return None if offset is None or state["target_deg"] is None else round(1000 * offset, 2)


class RunLog:
    """A bounded writer. Disk stalls must never hold up the servo watchdog."""

    def __init__(self, effective, directory=None):
        opts = effective["control"]["logging"]
        self.path = None
        self.error = None
        self.drops = 0
        if directory is None and not opts["enabled"]:
            return
        root = Path(directory) if directory is not None else ROOT / opts["directory"]
        self.path = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        self.path.mkdir(parents=True)
        (self.path / "config.json").write_text(json.dumps(effective, indent=2, allow_nan=False) + "\n")
        self.queue = Queue(maxsize=512)
        self.writer = Thread(target=self._write, name="telemetry", daemon=True)
        self.writer.start()

    def _write(self):
        try:
            with (self.path / "frames.jsonl").open("w") as file:
                while (record := self.queue.get()) is not None:
                    file.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
                    if record["transition"]:
                        file.flush()
        except Exception as exc:
            self.error = exc

    def append(self, record):
        if self.path is not None:
            try:
                self.queue.put_nowait(record)
            except Full:
                self.drops += 1

    def close(self, summary):
        if self.path is None:
            return
        while self.writer.is_alive():
            try:
                self.queue.put(None, timeout=.1)
                break
            except Full:
                continue
        self.writer.join()
        if self.error:
            raise self.error
        result = dict(summary, log_drops=self.drops)
        (self.path / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


class Session:
    """Exactly one thread calls into the controller and the USB link."""

    def __init__(self, link, policy, cfg, log, hardware=False, arm_once=False):
        self.controller = GameController(link, policy, cfg)
        self.link, self.policy, self.log = link, policy, log
        self.hardware = hardware
        if hardware and arm_once:
            raise ValueError("Hardware requires a manual request")
        self.auto_request = arm_once
        self.last = self.controller.get_state()
        self.frames = self.presses = 0
        self.latencies = deque(maxlen=36000)
        self.display = None

    def tick(self, now):
        """Keep the watchdog and fault display current during a camera stall."""
        game = self.controller.tick(now)
        if self.display:
            item, _, metrics = self.display
            age = 1000 * (now - item.t_s)
            stale = age > self.controller.max_age_ms
            if game != self.last or stale != metrics.get("stale", False):
                self.display = item, game, dict(metrics, age_ms=age, stale=stale)
        self.last = game

    def sample(self, item, now, stats=None, action=None):
        if action == "stop":
            self.auto_request = False
            # The simulated Pico last ran on the preceding camera sample.
            # Cancel at the operator's current time, without backdating motion.
            if not self.hardware:
                self.controller.tick(now)
            self.controller.cancel()
        self.link.round_trip_ms = None
        game = self.controller.update(item.state, now)
        if action == "reset" and self.controller.reset_fault():
            game = self.controller.get_state()
        if (action == "launch" or self.auto_request) and self.controller.request_launch():
            self.auto_request = False
            game = self.controller.get_state()
        return self.publish(item, game, now, stats, action)

    def publish(self, item, game, now, stats, action):
        self.frames += 1
        if self.last["phase"] != "pressing" and game["phase"] == "pressing":
            self.presses += 1
        transition = any(self.last[k] != game[k] for k in ("game_state", "phase", "fault", "authorized"))
        if transition:
            print(f"{item.t_s:.3f}s  {game['game_state']}  {game['phase']}  "
                  f"armed={game['authorized']}  fault={game['fault']}", flush=True)
        self.last = game
        self.latencies.append(item.latency_ms)
        metrics = dict(stats or {}, latency_ms=round(item.latency_ms, 3),
                       age_ms=round((now - item.t_s)*1000, 3),
                       usb_ms=self.link.round_trip_ms if self.hardware else None,
                       forecast_mm=forecast_mm(self.policy, game),
                       link="PICO USB" if self.hardware else "MOCK SERVOS")
        self.log.append(dict(index=item.index, read_s=item.read_s, ready_s=item.ready_s,
                             transition=transition, operator=action, vision=item.state,
                             game=game, metrics=metrics))
        self.display = (item, game, metrics)
        return game

    def summary(self):
        import numpy as np
        percentiles = np.percentile(self.latencies, [50, 95, 99]) if self.latencies else [0.]*3
        return dict(frames=self.frames, presses=self.presses, launches=self.last["launches"],
                    fault=self.last["fault"], last_phase=self.last["phase"],
                    latency_ms=dict(zip(["p50", "p95", "p99"], map(float, percentiles))))
