"""GP0 yaw control with manual, live hoop and predicted arrival modes."""

import argparse
from contextlib import nullcontext
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from time import monotonic, sleep

from .config import (add_pid_options, apply_pid_options, load_config, pid_label,
                     vision_config, vision_module)
from .control import YawPID
from .hoop_follow import HoopFollow, hoop_target
from .pico import yaw_pid as firmware
from .servo_calibration import CALIBRATION, OUTPUT
from .servo_link import ram_program
from .stream import LiveVision, Observation
from .yaw_filter import YawFilter

MAP = Path(__file__).with_name("yaw_map.json")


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


def send_position(port, pulse):
    # Each line is a complete absolute position and its complement. A partial
    # command cannot change PWM or refresh the Pico's independent watchdog.
    port.write(f"{pulse:04d}{4000-pulse:04d}\n".encode("ascii"))
    reply = port.read_until(b"\n", 20)
    if not reply.endswith(b"\n") or reply.strip() != str(pulse).encode("ascii"):
        raise RuntimeError("GP0 position acknowledgement failed")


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
        # Interpolating the position over one frame delays its midpoint.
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

    def update(self, item, now, key=None):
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
        self.reference = self.target
        if self.tracking:
            self.reference = self.follow.arrival if self.predictive else self.follow.current
        self.target = min(self.high, max(self.low, self.target))
        self.reference = min(self.high, max(self.low, self.reference))
        self.last_good = item.read_s
        # Always arm at the actual camera angle. A prediction alone never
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


class Panel:
    def __init__(self, source, step, gains):
        import tkinter as tk

        self.root = root = tk.Tk()
        root.title("AutoHoops  /  Camera yaw PID")
        root.configure(bg="#102333", padx=24, pady=20)
        root.resizable(False, False)
        self.key = None
        self.quit = False

        def label(text, size=14, color="#d7e4eb"):
            field = tk.Label(root, text=text, bg="#102333", fg=color,
                             font=("Helvetica", size), anchor="w")
            field.pack(fill="x", pady=4)
            return field

        label("YAW PID     /     " + source, 14, "#79ebc6")
        self.mode = label("Manual", 19)
        self.readings = label("Waiting for camera", 22, "#ffffff")
        self.detail = label("")
        self.source = label("", color="#79ebc6")
        label(gains)
        self.info = label("")
        self.buttons = tk.Frame(root, bg="#102333")
        self.buttons.pack(fill="x", pady=8)
        for text, key in [("A   Arm", "a"), ("M   Manual", "m"), ("H   Live", "h"),
                          ("P   Predict", "p"), ("Stop", "space")]:
            tk.Button(self.buttons, text=text, command=lambda k=key: self.input(k)).pack(
                side="left", expand=True, fill="x", padx=2)
        label(f"← / →    Change target by {step:g}°      0    Straight ahead      Space / Q    Stop")
        label("GP0 only     •     Switching away from this window stops control", 13, "#f3ca85")
        root.bind("<KeyPress>", lambda e: self.input(e.keysym.lower()))
        root.bind("<FocusOut>", lambda e: self.input("space") if e.widget == root else None)
        root.protocol("WM_DELETE_WINDOW", lambda: self.input("space"))
        root.update()
        root.focus_set()

    def input(self, key):
        if key in ("space", "escape", "q"):
            self.quit = True
        elif key in ("a", "left", "right", "m", "h", "p", "0"):
            self.key = key

    def render(self, loop):
        def fmt(value):
            return "—" if value is None else f"{value:+.2f}°"
        mode = {"manual": "Manual", "hoop": "Live hoop", "intercept": "Predicted arrival"}[loop.mode]
        self.mode.config(text=f"{mode}    /    {loop.status}")
        self.readings.config(text=f"Aim {fmt(loop.reference)}     Measured {fmt(loop.measured)}")
        f = loop.follow
        lead = f.lead if loop.tracking and f.leading else 0.
        gap = f"     Tag gap {f.gap*1000:.0f} ms" if f.gap else ""
        self.source.config(text=f"Now {fmt(f.current)} ({f.source}){gap}     "
                                f"Arrival +{f.horizon*1000:.0f} ms  {fmt(f.arrival)}")
        self.detail.config(text=f"Yaw estimate {fmt(loop.estimate)}     Error {fmt(loop.pid.error)}     "
                                f"Pulse {str(loop.pulse) + ' µs' if loop.pulse else 'off'}")
        self.info.config(text=f"Servo lead {lead*1000:.0f} ms     Preview {fmt(loop.target)}     "
                              f"P {loop.pid.p:+.2f}     I {loop.pid.i:+.2f}     D {loop.pid.d:+.2f}")


def simulated_frame(t, index, angle, *, cycle=None, elapsed=0.):
    offset = .03 * math.sin(2.2 * t) if cycle is None else float(cycle.offset(elapsed))
    rig = dict(hoop_offset_m=offset, hoop_status="tracked",
               T_base_rim=[[-1, 0, 0, -.23], [0, -1, 0, 0], [0, 0, 1, .17], [0, 0, 0, 1]])
    # Reproduce the fast return with no tag or rim for about five frames.
    if cycle is not None and 1.14 <= elapsed % cycle.times[-1] < 1.30:
        rig = dict(hoop_status="missing")
    state = dict(launcher=dict(marker_yaw_deg=angle, status="tracked"), rig=rig)
    return Observation(index, t, t, None, state, t)


def run(panel, loop, stream, port, writer):
    start = monotonic()
    last_demo, index, angle = start - 1, 0, 0.
    writer.writerow(["frame", "time_s", "mode", "target_deg", "tag_yaw_deg", "hoop_deg",
                     "error_deg", "command_deg", "pulse_us", "p", "i", "d", "age_ms", "ack_ms", "status",
                     "hoop_source", "hoop_now_deg", "tag_gap_s", "lead_s", "cycle_rms_m",
                     "yaw_estimate_deg", "yaw_source", "rim_x_px", "rim_y_px",
                     "aim_deg", "arrival_deg", "horizon_s", "command_rate_deg_s", "kp", "ki", "kd"])
    while True:
        panel.root.update()
        if panel.quit:
            return
        loop.check_time(monotonic())
        if stream is None:
            sleep(.004)
            t = monotonic()
            if t - last_demo < 1 / 30:
                continue
            last_demo, index = t, index + 1
            if loop.pulse:
                angle += .45 * (loop.mapping.angle(loop.pulse) - angle)
            item = simulated_frame(t, index, angle, cycle=loop.follow.cycle, elapsed=t-start)
        else:
            item = stream.observations.take(.005)
            if item is None:
                if stream.observations.closed:
                    raise RuntimeError(f"Camera stopped. {stream.error or ''}")
                continue
        pulse = loop.update(item, monotonic(), panel.key)
        panel.key = None
        now = monotonic()
        loop.check_time(now)
        ack = None
        if pulse is not None and port is not None:
            send_position(port, pulse)
            ack = (monotonic() - now) * 1000
        pid = loop.pid
        f = loop.follow
        rim = (item.state.get("hoop") or {}).get("measurement") or {}
        source = "tag" if loop.measured is not None else "predicted" if loop.estimate is not None else "missing"
        writer.writerow([item.index, item.read_s - start, loop.mode,
                         loop.target, loop.measured, loop.hoop, pid.error, pid.command, pulse,
                         pid.p, pid.i, pid.d, (now - item.read_s) * 1000, ack, loop.status,
                         f.source, f.current, f.gap, f.lead if loop.tracking and f.leading else 0., f.rms,
                         loop.estimate, source, rim.get("x_px"), rim.get("y_px"),
                         loop.reference, f.arrival, f.horizon, pid.command_rate, pid.kp, pid.ki, pid.kd])
        panel.render(loop)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="Synthetic feedback, no camera or USB")
    group.add_argument("--port", help="Pico USB port. Without this option, no PWM is sent.")
    ap.add_argument("--source", type=int, default=0)
    ap.add_argument("--config", type=Path, default=CALIBRATION)
    ap.add_argument("--control-config", type=Path)
    add_pid_options(ap)
    ap.add_argument("--horizon-s", type=float, help="Time from press observation to rim crossing")
    ap.add_argument("--mapping", type=Path, default=MAP)
    args = ap.parse_args()
    if args.source < 0:
        ap.error("Use a physical camera index")
    cfg = load_config("physical", args.control_config)
    apply_pid_options(cfg, args)
    gains = pid_label(cfg["pid"])
    print(gains)
    mapping = Mapping(**json.loads(args.mapping.read_text()))
    loop = YawLoop(cfg, mapping, driven=bool(args.port or args.demo))
    if args.horizon_s is not None:
        if not 0 < args.horizon_s <= 1:
            ap.error("Use a horizon above zero and at most one second")
        loop.follow.horizon = args.horizon_s
    kind = "demo" if args.demo else ("gp0" if args.port else "preview")
    folder = OUTPUT / "yaw"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / f"pid-{kind}-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    camera = usb = nullcontext()
    if not args.demo:
        v = vision_module()
        profile = vision_config(cfg, False, args.config)
        if args.port:
            ref = json.loads((folder / "center.json").read_text())
            digest = hashlib.sha256(json.dumps([args.source, profile], sort_keys=True).encode()).hexdigest()
            if ref.get("aligned_us") != 1500 or ref["profile"] != digest:
                ap.error("Use the same aligned yaw servo and calibrated camera as the recording")
            start = f"\nrun({mapping.min_us}, {mapping.max_us}, {cfg['yaw_tracking']['ramp_ms']})\n"
            usb = ram_program(args.port, Path(firmware.__file__).read_bytes() + start.encode("ascii"), "pid")
        pipe = v.VisionPipeline(profile)
        capture, _ = v.open_source(str(args.source), profile)
        camera = LiveVision(capture, pipe)
    with camera as stream, log.open("x", buffering=1) as f:
        panel = Panel({"demo": "SIMULATED", "gp0": "GP0   •   LIVE", "preview": "CAMERA   •   NO OUTPUT"}[kind],
                      mapping.arrow_step_deg, gains)
        try:
            with usb as port:
                run(panel, loop, stream, port, csv.writer(f))
        finally:
            panel.root.destroy()
            print(f"PID recording   {log}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or "Stopped")
