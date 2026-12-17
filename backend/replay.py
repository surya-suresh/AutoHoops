"""Run the robot station and Pico firmware against a source-time clock."""
from collections import deque
from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
from queue import Full, Queue
from threading import Thread

from .config import ROOT
from .live import MAP
from .pico.dual import DualOutput
from .pico.yaw_pid import Output
from .aim.yaw import Mapping
from .station import PRESS_MAP, Station, load_stroke
from .station_panel import dashboard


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


class VirtualPort:
    """In-process serial loopback. Only the pins and clock are simulated."""
    Pin = int

    class PWM:
        def __init__(self, pin, *, freq, duty_ns):
            self.duty_ns(duty_ns)

        def duty_ns(self, value):
            self.value = value

    def __init__(self, mapping, stroke, ramp):
        self.now = 0
        self.device = DualOutput(Output(self, mapping.min_us, mapping.max_us, ramp), stroke)
        self.reply = b""

    def write(self, data):
        for char in data.decode("ascii"):
            reply = self.device.tick(self.now, char)
            if reply:
                self.reply = (reply + "\n").encode("ascii")

    def read_until(self, end, size):
        reply, self.reply = self.reply, b""
        return reply[:size]


class Replay:
    """One automatically sequenced shot per arm, using source observations only."""

    def __init__(self, cfg, log=None):
        mapping = Mapping(**json.loads(MAP.read_text()))
        stroke, _ = load_stroke(PRESS_MAP)
        self.port = VirtualPort(mapping, stroke, cfg["yaw_tracking"]["ramp_ms"])
        self.time = None
        self.station = Station(cfg, mapping, stroke, True, auto=True, clock=lambda: self.time)
        self.log = log
        self.history = deque(maxlen=600)
        self.frames = 0
        self.phases = set()

    def sample(self, item, key=None):
        t = item.t_s
        if self.time is not None and t <= self.time:
            raise ValueError("Expected increasing observation timestamps")
        self.time = t
        self.port.now = round(t * 1000)
        self.port.device.tick(self.port.now)
        s = self.station
        before = s.phase
        # Camera and firmware share one virtual clock, independent of render speed.
        s.update(replace(item, read_s=t), t, key, self.port)
        self.frames += 1
        self.phases.add(s.phase)
        self.history.append((t, s.yaw.measured, s.yaw.reference))
        if self.log:
            y = s.yaw
            self.log.append(dict(t_s=t, vision=item.state, transition=before != s.phase,
                                 phase=s.phase, action=s.action, reason=s.reason, key=key,
                                 yaw_us=s.confirmed, press_us=s.press_us, target_deg=y.reference,
                                 measured_deg=y.measured, pid=[y.pid.p, y.pid.i, y.pid.d]))
        return s

    def render(self, item, draw):
        return dashboard("Preview", replace(item, read_s=self.time), self.station, self.history, self.time, draw)

    def summary(self):
        return dict(frames=self.frames, presses=self.station.shots, last_phase=self.station.phase,
                    phases=sorted(self.phases))

    def close(self):
        self.port.device.stop()


class Mechanism(Replay):
    """Bridge acknowledged virtual servo targets into the red CAD mechanism."""

    def __init__(self, sim, cfg, log=None):
        super().__init__(cfg, log)
        self.sim = sim
        self.drive = sim.launchers["red"]
        # Allow the GP1 return and empty-cup debounce before another ball arrives.
        self.reload_s = sim.shot.reload_s
        sim.shot.reload_s = max(self.reload_s, 1.8)

    def step(self, item, cancel=False):
        key = "r" if cancel else ("a" if not self.station.yaw.armed else None)
        s = self.sample(item, key)
        drive = self.drive
        goal = self.port.device.yaw.goal
        if goal is not None:
            drive.aim(s.yaw.mapping.angle(goal))
        # Pulse endpoints identify poses. CAD cam travel and trip timing
        # come from the contact model, not the GP1 shaft angle.
        if s.action == "L":
            if not drive.preload(.60):
                raise RuntimeError("CAD preload outside contact-to-release interval")
        elif s.action == "F":
            if drive.state.phase != "preloaded" or not self.sim.shot.release(item.t_s):
                raise RuntimeError("Fire before simulated preload")
        elif s.phase == "returning":
            drive.unload()
        return s

    def close(self):
        super().close()
        self.drive.unload()
        if self.sim.shot:
            self.sim.shot.reload_s = self.reload_s
