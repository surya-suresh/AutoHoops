"""Predictive yaw with manual shots or opt-in automatic ball detection and firing."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import copy
import csv
from datetime import datetime
import json
from pathlib import Path
from time import monotonic, sleep

from .collection import Collection
from .config import vision_module
from .hoop_follow import tag_observed
from .pico import dual, yaw_pid as firmware
from .live import OUTPUT, camera_profile, live_options
from .servo_link import ram_program
from .stream import Latest, LiveVision
from .yaw_pid import Mapping, YawLoop, simulated_frame

PRESS_MAP = Path(__file__).with_name("press_map.json")
HEARTBEAT_S = .075
CAMERA_HOLD_S = .5
USB_MARGIN_S = .025


class CameraPause(Exception):
    """End this armed session, leaving the dashboard and camera running."""

PHASES = ("parking", "rest", "preloading", "settling", "loaded", "firing", "fired", "returning")


def load_stroke(path):
    settings = json.loads(path.read_text())
    recording = settings.pop("recording")
    return dual.Stroke(**settings), recording


def program(mapping, ramp, s):
    # Run one RAM program and own the serial port only once.
    params = (s.rest, s.preload, s.fire, s.speed, s.settle, s.hold, s.limit)
    start = (f"\nimport machine\nyaw = Output(machine, {mapping.min_us}, {mapping.max_us}, {ramp})\n"
             f"serve(DualOutput(yaw, Stroke{params}), 'DUAL')\n")
    return (Path(firmware.__file__).read_bytes() + b"\n" +
            Path(dual.__file__).read_bytes() + start.encode("ascii"))


def exchange(port, pulse, action, stroke):
    port.write(f"{action}{action}{pulse:04d}{4000-pulse:04d}\n".encode("ascii"))
    reply = port.read_until(b"\n", 48)
    parts = reply.decode("ascii", errors="replace").split()
    if (not reply.endswith(b"\n") or len(parts) != 4 or parts[:2] != [action, str(pulse)]
            or parts[2] not in PHASES or not parts[3].isdigit()
            or not min(stroke.rest, stroke.fire) <= int(parts[3]) <= max(stroke.rest, stroke.fire)
            or (action == "F" and parts[2] != "firing")
            or (action == "L" and parts[2] != "preloading")
            or (parts[2] == "loaded" and int(parts[3]) != stroke.preload)):
        raise RuntimeError(f"Dual acknowledgement failed {reply!r}. Stopped without retry.")
    return parts[2], int(parts[3])


class Station:
    def __init__(self, cfg, mapping, stroke, driven, *, auto=False):
        self.cfg = cfg
        self.auto = auto
        self.collection = None
        self.record_status = ""
        self.cup_history = ()
        self.present = self.empty = 0
        self.cup = None
        self.cup_source = "unknown"
        self.need_empty = False
        self._idle_stroke = copy(stroke)
        self.notice = ""
        self.yaw = YawLoop(cfg, mapping, driven=driven)
        self.stroke = stroke
        self.phase = "off"
        self.mode = "p"
        self.aligned_at = self.loaded_at = self.press_us = self.usb_ms = None
        self.ready = self.can_load = self.can_arm = False
        self.reason = "Arm to wait for ball"
        self.shots = 0
        self.load_expired = False
        self.action = None
        self.last_frame = None
        self.confirmed = self.sent_at = self.capture_at = None
        self.camera_wait = False

    def snapshot(self):
        """Freeze the mutable fields used by the Tk renderer."""
        result = copy(self)
        if self.collection:
            result.record_status = self.collection.status()
        result.stroke = copy(self.stroke)
        result.yaw = copy(self.yaw)
        result.yaw.follow = copy(self.yaw.follow)
        result.yaw.pid = copy(self.yaw.pid)
        return result

    def reset_preview(self, reason):
        if self.yaw.driven:
            raise RuntimeError("Cannot reset driven outputs in preview")
        self.reset_session(reason)

    def reset_session(self, reason):
        mode, shots, collection = self.mode, self.shots, self.collection
        need_empty = self.need_empty
        self.__init__(self.cfg, self.yaw.mapping, self._idle_stroke, self.yaw.driven, auto=self.auto)
        self.mode, self.shots, self.collection = mode, shots, collection
        if collection:
            self.need_empty = need_empty
        self.notice = reason
        self.reason = reason

    def check_link(self, now):
        # A stopped Pico cannot accept another command. Never try a late packet.
        if self.sent_at is not None and now - self.sent_at >= firmware.WATCHDOG_MS / 1000 - USB_MARGIN_S:
            raise CameraPause("USB update window missed")

    def wait_for_camera(self, port, now, key=None):
        self.cup_history = ()
        self.present = self.empty = 0
        self.cup, self.cup_source = None, "unknown"
        self.ready = self.can_load = self.can_arm = False
        self.aligned_at = self.last_frame = None
        self.action = self.usb_ms = None
        self.reason = "Camera delayed / yaw held"
        if self.confirmed is None:
            # Even Arm may have gone stale before the first write.
            self.reset_session("Waiting for fresh camera. Arm again.")
            return
        self.check_link(now)
        if now - self.capture_at >= CAMERA_HOLD_S:
            raise CameraPause("Camera timeout")
        # Discard the entire unissued PID step, including its filter input.
        self.camera_wait = True
        y = self.yaw
        y.interrupted = True
        y.pulse = self.confirmed
        y.reference = y.measured = y.estimate = None
        y.follow.clear_frame()
        cancel = key == "r" and self.phase in ("preloading", "settling", "loaded")
        if cancel or now - self.sent_at >= HEARTBEAT_S:
            self._send(port, now, self.confirmed, "R" if cancel else "H", False, False, self.reason)
            self.reason = "Camera delayed / yaw held"

    def resume_camera(self, item):
        # Start from the last ACK, never from the discarded camera sample.
        self.yaw = y = YawLoop(self.cfg, self.yaw.mapping, driven=True)
        y.armed = y.interrupted = y.waiting_yaw = y.tracking = True
        y.predictive = self.mode == "p"
        y.pulse = self.confirmed
        y.target = y.pid.command = y.mapping.angle(self.confirmed)
        y.last_good = item.read_s
        self.camera_wait = False

    def alignment(self, item, now, pulse):
        y = self.yaw
        if not y.armed:
            if y.measured is None or not y.low <= y.measured <= y.high:
                return y.status
            return "Arm to wait for ball" if self.can_arm else "Need fresh hoop tag 2"
        if pulse is None or y.interrupted or y.measured is None or y.last_good != item.read_s:
            return y.status
        if y.follow.source != "tag" or y.hoop is None:
            return "Need fresh hoop tag 2"
        if not y.tracking or y.predictive != (self.mode == "p"):
            return "Waiting for tracking mode"
        target = y.follow.arrival if y.predictive else y.follow.current
        if target is None or not y.low <= target <= y.high:
            return "No reachable forecast"
        if not 0 <= now - item.read_s < y.max_age:
            return "Stale frame"
        error = max(abs(target - y.measured), abs(target - y.estimate))
        tolerance = self.cfg["yaw"]["fire_tolerance_deg"]
        if error > tolerance:
            return f"Aim error {error:.2f} deg / limit {tolerance:g} deg"
        return ""

    def observe_cup(self, item, continuous):
        # The moving lever can hide a previously confirmed ball. Only the
        # parked cup can establish either a new ball or an empty reset.
        y = self.yaw
        launcher = item.state.get("launcher") or {}
        ball = launcher.get("ball_in_cup")
        source = "lever"
        if ball is None:
            ball = launcher.get("rest_cup")
            source = "outline" if ball is True else "red cup"
        tracked = (y.measured is not None and not y.waiting_yaw
                   and launcher.get("status") == "tracked" and y.last_frame == item.read_s)
        if self.phase not in ("off", "rest") or not tracked:
            ball = None
        self.cup = ball
        self.cup_source = source if ball is not None else "unknown"
        if not continuous or not tracked or self.phase != "rest":
            self.cup_history = ()
            self.present = self.empty = 0
        if self.phase != "rest" or not tracked:
            return False
        if self.collection and self.collection.pending:
            self.cup_history = ()
            self.present = self.empty = 0
            return False
        if self.need_empty:
            self.empty = self.empty + 1 if ball is False else 0
            if self.empty >= self.cfg["ball"]["empty_frames"]:
                self.need_empty = False
                self.load_expired = False
            return False
        required = self.cfg["ball"]["present_frames"]
        window = required + self.cfg["ball"]["unknown_allowance"]
        # Unknown frames age out old hits but cannot authorize a preload.
        if ball is False:
            self.cup_history = ()
        else:
            self.cup_history = (self.cup_history + (ball is True,))[-window:]
        self.present = min(required, sum(self.cup_history))
        return ball is True and self.present >= required

    def update(self, item, now, key=None, port=None):
        if port is not None:
            self.check_link(now)
            if (not 0 <= now - item.read_s < self.yaw.max_age or
                    (self.yaw.last_frame is not None and item.read_s <= self.yaw.last_frame)):
                return self.wait_for_camera(port, now, key)
            if self.confirmed is not None and (self.camera_wait or self.yaw.expired(now)):
                if now - self.capture_at >= CAMERA_HOLD_S:
                    raise CameraPause("Camera timeout")
                self.resume_camera(item)
                if key != "r":
                    key = None
        y = self.yaw
        was_ready, could_load = self.ready, self.can_load
        self.ready = self.can_load = False
        if key in ("[", "]") and self.phase in ("rest", "off"):
            ms = round(y.follow.horizon * 1000) + (10 if key == "]" else -10)
            y.follow.horizon = min(1000, max(1, ms)) / 1000
            self.cfg["prediction"]["horizon_s"] = y.follow.horizon
            self.aligned_at = None
            self.cup_history = ()
            self.present = 0
            could_load = False
        if key in ("h", "p") and self.phase in ("rest", "off"):
            self.mode = key
            self.aligned_at = None
        # Arm at measured yaw, then enter the requested tracking mode.
        yaw_key = self.mode if y.armed else None
        if key == "a" and not y.armed and tag_observed(item.state):
            yaw_key = "a"
            self.notice = ""
        # Continue estimating hoop motion while parked. Start PID on the first
        # frame after GP1 acknowledges preload, including in manual mode.
        hold_yaw = self.phase in ("off", "parking", "rest", "fired", "returning") or key == "r"
        pulse = y.update(item, now, yaw_key, hold_position=hold_yaw)
        self.can_arm = (not y.armed and y.measured is not None and y.low <= y.measured <= y.high
                        and y.hoop is not None)
        self.action = self.usb_ms = None
        reason = self.alignment(item, now, pulse)
        continuous = self.last_frame is not None and 0 < item.read_s - self.last_frame < y.max_age
        if reason or self.phase != "loaded" or not continuous:
            self.aligned_at = None
        seated = self.auto and self.observe_cup(item, continuous)
        self.last_frame = item.read_s
        if pulse is None:
            self.reason = reason
            if key == "r" and self.phase in ("preloading", "settling", "loaded"):
                if not y.driven and port is None:
                    self.reset_preview("Preview cancelled on lost yaw")
                    return
                raise RuntimeError("Cannot return with lost yaw feedback. Both outputs stopped.")
            return

        aligned = False
        if not reason and self.phase == "loaded":
            if self.aligned_at is None:
                self.aligned_at = item.read_s
            aligned = item.read_s - self.aligned_at >= y.pid.dwell
        target = y.follow.arrival if y.predictive else y.follow.current
        valid = (not y.interrupted and y.tracking and y.hoop is not None
                 and y.follow.source == "tag" and y.predictive == (self.mode == "p")
                 and target is not None and y.low <= target <= y.high)
        action = "H"
        if key == "r" and self.phase in ("preloading", "settling", "loaded"):
            action = "R"
        elif (seated if self.auto else key == "l") and could_load and self.phase == "rest" and valid:
            action = "L"
        elif (self.auto or (key == "f" and was_ready)) and aligned and valid:
            action = "F"
        if port is not None:
            start = monotonic()
            self.check_link(start)
            if not 0 <= start - item.read_s < y.max_age:
                return self.wait_for_camera(port, start, key)
            self.capture_at = item.read_s
            now = start
        if action == "F" and (now - self.loaded_at) * 1000 >= self.stroke.limit - 150:
            action = "H"
        self._send(port, now, pulse, action, aligned, valid, reason)

    def _send(self, port, now, pulse, action, aligned, valid, reason):
        if port is not None:
            phase, press = exchange(port, pulse, action, self.stroke)
            self.usb_ms = (monotonic() - now) * 1000
            self.confirmed, self.sent_at = pulse, now
        else:
            self.stroke.command(round(now * 1000), action)
            phase, press = self.stroke.phase, self.stroke.pulse
        if phase == "loaded" and self.phase != "loaded":
            self.loaded_at = now
        if action == "L":
            self.load_expired = False
            self.need_empty = self.auto
            self.cup_history = ()
            self.present = self.empty = 0
        elif self.phase == "loaded" and phase == "returning" and action == "H":
            self.load_expired = True
        self.phase, self.press_us, self.action = phase, press, action
        self.shots += int(action == "F")
        self.ready = (phase == "loaded" and aligned and
                      (now - self.loaded_at) * 1000 < self.stroke.limit - 150)
        self.can_load = phase == "rest" and valid
        if self.collection and self.collection.pending and self.phase == "rest":
            self.can_load = False
            self.reason = "Label last shot before reloading"
        elif self.auto and self.phase == "rest" and self.need_empty:
            self.reason = "Timed out / clear cup" if self.load_expired else "Waiting for empty cup"
        elif self.auto and self.can_load:
            self.reason = f"Ball detected {self.present}/{self.cfg['ball']['present_frames']} frames"
        elif self.ready:
            self.reason = "Aligned · Fire available"
        elif phase == "loaded":
            self.reason = reason or "Checking alignment"
        elif self.load_expired and (phase == "returning" or self.can_load):
            self.reason = "Preload timed out / no shot"
        elif self.can_load:
            self.reason = "Confirm ball seated before preload"
        elif phase == "rest":
            self.reason = reason or "Waiting for tracking"
        else:
            self.reason = "GP1 " + phase


def run(panel, station, stream, connect, log, draw):
    # Tk must stay on the main thread. Never put full-frame rendering in
    # the camera-to-Pico loop or queue old frames behind a slow repaint.
    frames = Latest()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="station") as worker:
        job = worker.submit(_sessions, panel, station, stream, connect, log, frames)
        try:
            while not job.done():
                panel.root.update()
                panel.ui_time = monotonic()
                if panel.quit:
                    break
                snapshot = frames.take(.005)
                if snapshot is not None:
                    item, view, now = snapshot
                    panel.render(item, view, draw, now)
        finally:
            panel.quit = True
        job.result()


def _sessions(panel, station, stream, connect, log, frames):
    start = monotonic()
    log.writerow("time_s frame input mode status source measured_deg estimate_deg target_deg error_deg "
                 "yaw_us action phase press_us fire_enabled shots camera_age_ms ack_ms ball_in_cup "
                 "auto horizon_ms present_frames need_empty auto_cup cup_source".split())
    while not panel.quit:
        try:
            with (connect() if connect else nullcontext()) as port:
                panel.take(monotonic())
                _control(panel, station, stream, port, log, frames, start)
            return
        except CameraPause as exc:
            # ram_program has confirmed shutdown. Never retry a failed ACK.
            station.reset_session(f"{exc}. Outputs off. Check linkage and Arm again.")
            now = monotonic()
            log.writerow([now-start, "", "", station.mode, station.notice] + [""]*7 +
                         ["off", "", False, station.shots, "", "", "", station.auto,
                          round(station.yaw.follow.horizon * 1000), 0, False, None, "unknown"])
            if stream.latest is not None:
                frames.put((stream.latest, station.snapshot(), now))


def _control(panel, station, stream, port, log, frames, start=None):
    start = monotonic() if start is None else start
    last, index, angle = start - 1, 0, 0.
    preview = stream is not None and port is None
    previous = None
    while not panel.quit:
        now = monotonic()
        y = station.yaw
        if port is not None and y.armed and now - panel.ui_time > .3:
            raise RuntimeError("Dashboard stopped responding. Both outputs stopped.")
        if preview and y.expired(now):
            station.reset_preview("Tracking timed out. Arm again.")
            panel.take(now)
            frames.put((previous, station.snapshot(), now))
        elif port is None:
            y.check_time(now)
        if stream is None:
            sleep(.003)
            if now - last < 1 / 30:
                continue
            last, index = now, index + 1
            if y.pulse is not None:
                angle += .45 * (y.mapping.angle(y.pulse) - angle)
            item = simulated_frame(now, index, angle, cycle=y.follow.cycle, elapsed=now-start)
            if station.auto:
                item.state["launcher"]["ball_in_cup"] = station.shots == 0
        else:
            item = stream.observations.take(.005)
            if item is None:
                if stream.observations.closed:
                    raise RuntimeError(f"Camera stopped. {stream.error or ''}")
                now = monotonic()
                if (panel.quit or port is None or station.sent_at is None
                        or (now - station.sent_at < HEARTBEAT_S and
                            now - station.capture_at < CAMERA_HOLD_S)):
                    continue
                item = previous
                key = panel.take(now)
                station.wait_for_camera(port, now, key)
                log_frame(log, start, now, item, key, station, frames)
                continue
        now = monotonic()
        if panel.quit:
            return
        previous = item
        key = panel.take(now)
        y = station.yaw
        if preview and y.armed:
            measured = (item.state.get("launcher") or {}).get("marker_yaw_deg")
            if y.expired(now) or (
                    measured is not None and not y.low <= measured <= y.high):
                station.reset_preview("Tracking interrupted. Arm again.")
                key = None
        if isinstance(key, tuple) and station.collection:
            station.collection.label(*key, now-start)
            key = None
        station.update(item, now, key, port)
        log_frame(log, start, monotonic() if station.camera_wait else now, item, key, station, frames)


def log_frame(log, start, now, item, key, station, frames):
    y = station.yaw
    if station.collection:
        station.collection.record(station, item, start)
    log.writerow([now-start, item.index, key, station.mode, station.reason, y.follow.source,
                  y.measured, y.estimate, y.reference, y.pid.error, y.pulse, station.action,
                  station.phase, station.press_us, station.ready, station.shots,
                  (now-item.read_s)*1000, station.usb_ms, (item.state.get("launcher") or {}).get("ball_in_cup"),
                  station.auto, round(y.follow.horizon * 1000), station.present, station.need_empty,
                  station.cup, station.cup_source])
    frames.put((item, station.snapshot(), now))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Log forecasts and shot images, require an outcome after each AUTO fire")
    parser.add_argument("--auto", action="store_true",
                        help="After Arm, automatically preload a detected ball and fire on alignment")
    parser.add_argument("--press-map", type=Path, default=PRESS_MAP)
    args, cfg = live_options(parser)
    if args.collect and not args.auto:
        parser.error("--collect requires --auto")
    mapping = Mapping(**json.loads(args.mapping.read_text()))
    stroke, recording = load_stroke(args.press_map)
    station = Station(cfg, mapping, stroke, bool(args.demo or args.port), auto=args.auto)
    if args.auto:
        print("AUTO mode. Arm enables automatic preload and firing. Space stops control.")
    print(f"GP1 from {recording}   {stroke.rest} / {stroke.preload} / {stroke.fire} us")
    folder = OUTPUT / "station"
    folder.mkdir(parents=True, exist_ok=True)
    kind = "Demo" if args.demo else "Live" if args.port else "Preview"
    log = folder / f"{kind.lower()}-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    connect = None
    camera = nullcontext()
    draw = None
    from .station_panel import Panel
    if not args.demo:
        vision = vision_module()
        profile = camera_profile(args, cfg, ("yaw", "press"))
        if args.port:
            source = program(mapping, cfg["yaw_tracking"]["ramp_ms"], stroke)
            def connect():
                return ram_program(args.port, source, "dual")
        pipe = vision.VisionPipeline(profile)
        camera = LiveVision(vision.open_source(str(args.source), profile)[0], pipe, retry_reads=True)
        draw = vision.draw
    if args.collect:
        station.collection = Collection(folder / "collections" / log.stem)
        print(f"Recording in {station.collection.folder}")
    with station.collection or nullcontext(), camera as stream, log.open("x", buffering=1) as f:
        panel = Panel(kind, station)
        try:
            run(panel, station, stream, connect, csv.writer(f), draw)
        finally:
            panel.root.destroy()
            print(f"Station log   {log}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
        raise SystemExit(str(exc) or "Stopped")
