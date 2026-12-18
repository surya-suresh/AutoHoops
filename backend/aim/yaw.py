"""Convert camera observations into bounded yaw commands."""
from dataclasses import dataclass
import math

from ..pico import yaw_pid as firmware
from ..stream import Observation
from .pid import YawPID
from .filter import YawFilter
from .hoop import HoopFollow


@dataclass(frozen=True)
class Mapping:
    tag_deg_at_1500_us: float
    tag_deg_per_us: float
    min_us: int
    max_us: int
    arrow_step_deg: float

    def __post_init__(self):
        if (type(self.min_us) is not int or type(self.max_us) is not int
                or not 500 <= self.min_us < 1500 < self.max_us <= 2500
                or not math.isfinite(self.tag_deg_at_1500_us)
                or not .001 <= abs(self.tag_deg_per_us) <= 1
                or not 0 < self.arrow_step_deg <= 30):
            raise ValueError("Invalid yaw mapping")

    def angle(self, pulse):
        return self.tag_deg_at_1500_us + (pulse - 1500) * self.tag_deg_per_us

    def pulse(self, angle):
        us = round(1500 + (angle - self.tag_deg_at_1500_us) / self.tag_deg_per_us)
        return min(self.max_us, max(self.min_us, us))


class YawLoop:
    def __init__(self, cfg, mapping, *, driven=True):
        self.pid = YawPID(cfg["pid"], cfg["yaw"], cfg["yaw_tracking"])
        self.follow = HoopFollow(cfg["prediction"])
        self.last_frame = None
        self.mapping = mapping
        low, high = sorted([mapping.angle(mapping.min_us), mapping.angle(mapping.max_us)])
        self.low, self.high = max(low, -self.pid.limit), min(high, self.pid.limit)
        if not self.low < 0 < self.high:
            raise ValueError("Calibrated range must include straight ahead")
        self.max_age = min(cfg["communication"]["max_age_ms"], firmware.WATCHDOG_MS) / 1000
        self.filter = YawFilter(cfg["yaw_filter"], self.max_age)
        # interpolating the position over one frame delays its midpoint.
        self.filter.delay += cfg["yaw_tracking"]["ramp_ms"] / 2000
        self.driven = driven
        self.estimate = None
        self.interrupted = False
        self.required = cfg["yaw_tracking"]["reacquire_frames"]
        self.waiting_yaw = False
        self.reacquired = 0
        self.armed = self.tracking = self.predictive = False
        self.reference = None
        self.last_good = self.target = self.measured = self.hoop = self.pulse = None
        self.status = "Waiting for tags 6 and 7"

    def expired(self, now):
        return self.armed and now - self.last_good >= self.max_age

    def check_time(self, now):
        if self.expired(now):
            raise RuntimeError(f"No fresh camera frame for {self.max_age * 1000:.0f} ms. GP0 stopped.")

    def _hold(self, t, status):
        """Only a fresh frame can refresh USB at the unchanged yaw command."""
        self.interrupted = True
        self.last_good = t
        self.pid.hold(self.estimate, t)
        self.status = status
        return self.pulse

    def update(self, item, now, key=None, *, hold_position=False):
        self.check_time(now)
        state = item.state
        launcher = state.get("launcher") or {}
        self.measured = launcher.get("marker_yaw_deg")
        self.hoop = self.estimate = self.reference = None
        self.follow.clear_frame()
        if (not 0 <= now - item.read_s < self.max_age
                or (self.last_frame is not None and item.read_s <= self.last_frame)):
            self.measured = None
            self.reacquired = 0
            self.interrupted = True
            self.status = "Stale camera frame"
            return None
        self.last_frame = item.read_s
        valid = (launcher.get("status") == "tracked"
                 and type(self.measured) in (float, int) and math.isfinite(self.measured))
        if not valid:
            self.measured = None
            self.reacquired = 0
            self.waiting_yaw = self.armed
        elif not self.low <= self.measured <= self.high:
            if self.armed:
                raise RuntimeError(f"Yaw {self.measured:+.2f}° outside the recorded sweep "
                                   f"({self.low:+.2f}° to {self.high:+.2f}°). GP0 stopped.")
            self.status = "Outside the recorded sweep"
            return None
        self.estimate = self.filter.update(item.read_s, self.measured)
        if not valid and not self.armed:
            self.interrupted = True
            self.status = "Launcher yaw unavailable (tags 6 and 7)"
            return None
        aim = self.follow.update(state, item.read_s)
        self.hoop = self.follow.tag
        if self.waiting_yaw:
            self.reacquired += int(valid)
            if self.reacquired < self.required:
                return self._hold(item.read_s, f"Waiting for tags 6+7 {self.reacquired}/{self.required}")
            self.waiting_yaw = False
            self.reacquired = 0
        if not self.armed:
            self.status = "Ready     A to arm at current yaw"
            if key != "a":
                return None
            self.target = self.measured
            self.armed = True
        if key in ("h", "p") and self.hoop is not None:
            if not self.tracking or self.predictive != (key == "p"):
                self.pid.i = 0.
            self.tracking = True
            self.predictive = key == "p"
        if key in ("m", "left", "right", "0"):
            if self.tracking or key == "m":
                self.target = self.measured
                self.pid.reset()
            self.tracking = self.predictive = False
            if key == "0":
                self.target = 0.
            if key in ("left", "right"):
                self.target += self.mapping.arrow_step_deg * (1 if key == "left" else -1)
        if self.tracking:
            if self.predictive and aim is not None:
                aim = self.follow.intercept
                if aim is None:
                    self.follow.source = "hold"
            if aim is None:
                if self.follow.source == "hold":
                    return self._hold(item.read_s, "Holding for prediction" if self.predictive else "Holding for hoop")
                return self._hold(item.read_s, "Waiting for hoop tag 2")
            self.target = aim
        if hold_position:
            # never remap camera jitter into motion. Reuse the exact PWM
            # setpoint for heartbeats and restart the next shot without windup.
            if self.pulse is None:
                self.pulse = self.mapping.pulse(self.measured)
            self.target = self.mapping.angle(self.pulse)
            self.pid.reset()
            self.pid.command = self.target
            self.pid.hold(self.estimate, item.read_s)
            self.last_good = item.read_s
            self.interrupted = False
            self.status = "Yaw held"
            if self.driven:
                self.filter.command(item.read_s, self.target)
            return self.pulse
        self.reference = self.target
        if self.tracking:
            self.reference = self.follow.arrival if self.predictive else self.follow.current
        self.target = min(self.high, max(self.low, self.target))
        self.reference = min(self.high, max(self.low, self.reference))
        self.last_good = item.read_s
        # always arm at the actual camera angle. A prediction alone never
        # enters this branch or refreshes the independent yaw timeout.
        feedback = self.measured if self.pid.command is None else self.estimate
        integrate = not self.interrupted and (not self.tracking or self.follow.source != "cycle")
        stationary = (self.tracking and self.follow.source == "tag"
                      and self.follow.phase is None and self.follow.arrival is not None)
        command = self.pid.step(self.reference, feedback, item.read_s, integrate=integrate,
                                stationary=stationary,
                                preview=self.target if self.tracking else None)
        self.interrupted = False
        self.pulse = self.mapping.pulse(command)
        if self.tracking and self.pulse in (self.mapping.min_us, self.mapping.max_us):
            self.pid.command = self.mapping.angle(self.pulse)
            self.pid.command_rate = 0.
        if self.driven:
            self.filter.command(item.read_s, self.mapping.angle(self.pulse))
        self.status = "Settled" if self.pid.settled else "Correcting yaw"
        if key in ("h", "p") and not self.tracking:
            self.status = "Hoop unavailable     Manual hold"
        elif self.tracking:
            self.status = "Tracking" if self.follow.phase is not None else "Direct measurement"
        return self.pulse

    @property
    def mode(self):
        return "intercept" if self.predictive else "hoop" if self.tracking else "manual"


def simulated_frame(t, index, angle, *, cycle=None, elapsed=0.):
    offset = .03 * math.sin(2.2 * t) if cycle is None else float(cycle.offset(elapsed))
    rig = dict(hoop_offset_m=offset, hoop_status="tracked",
               T_base_rim=[[-1, 0, 0, -.23], [0, -1, 0, 0], [0, 0, 1, .17], [0, 0, 0, 1]])
    # reproduce the fast return with no tag or rim for about five frames.
    if cycle is not None and 1.14 <= elapsed % cycle.times[-1] < 1.30:
        rig = dict(hoop_status="missing")
    state = dict(launcher=dict(marker_yaw_deg=angle, status="tracked"), rig=rig)
    return Observation(index, t, t, None, state, t)
