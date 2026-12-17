"""Record and manually calibrate one disconnected or mounted servo at a time."""

import argparse
from collections import deque
from contextlib import nullcontext
import csv
import curses
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import monotonic, sleep

from .config import ROOT, load_config, vision_config, vision_module
from .pico.servo_calibration import (CENTER_US, MAX_STEPS, NEGATIVE, POSITIVE,
                                     initial_steps, pulse_us, step_limit)
from .press_marks import MARKS, Snapshots, review
from .stream import LiveVision
from .servo_link import pico


OUTPUT = ROOT / "output/vision"
CALIBRATION = ROOT / "output/vision/rig-verify/centered-yaw.json"
MAX_AGE = .15
STEP_INTERVAL = .35
SMOOTH_DEG_PER_US = 180 / 2000
INWARD_ONLY = 8.5
CUTOFF = 9.5
ARM_TOLERANCE = .75


class Feedback:
    """Use only current camera measurements. Standard GP1 jog also needs a visibly empty cup."""

    def __init__(self, zero=None, axis="yaw", neutral=None, manual=False, full_range=False):
        # Preserve the original physical limits even when the 1500 us hold
        # after reattaching the horn has a different measured angle.
        self.original = zero
        self.zero = zero if neutral is None else neutral
        self.full_range = full_range and axis == "press"
        self.manual = (manual and axis == "yaw") or self.full_range
        self.fresh_frames = 0
        self.max_steps = MAX_STEPS
        if neutral is not None:
            if axis != "yaw" or not math.isfinite(neutral):
                raise ValueError("Invalid measured yaw neutral")
            reserve = 0 if self.manual else abs(neutral - zero) + ARM_TOLERANCE
            self.max_steps = MAX_STEPS - math.ceil(2 * reserve)
            if self.max_steps < 1:
                raise ValueError("Neutral is too close to the original physical limit to jog.")
        self.axis = axis
        self.press = axis == "press"
        self.history = deque(maxlen=12)
        self.last = None
        self.yaw = self.lever = self.ball = self.angle = None

    def observe(self, read_s, yaw, now, lever=None, ball=None):
        if self.last is not None and (read_s <= self.last or read_s - self.last > MAX_AGE):
            self.history.clear()
            self.fresh_frames = 0
        self.fresh_frames = (self.fresh_frames + 1 if 0 <= now - read_s <= MAX_AGE else 0)
        self.last = read_s
        self.yaw, self.lever, self.ball = yaw, lever, ball
        self.angle = lever if self.press else yaw
        if (yaw is None or not math.isfinite(yaw) or not 0 <= now - read_s <= MAX_AGE
                or self.press and ((not self.full_range and ball is not False)
                                   or lever is None or not 0 <= lever <= 7)):
            self.history.clear()
            self.angle = None
        else:
            self.history.append(self.angle)

    def stable(self):
        h = self.history
        if len(h) != h.maxlen:
            return False
        return max(h) <= 1 if self.press else max(h) - min(h) <= .8

    def relative(self, now):
        if self.angle is None or not 0 <= now - self.last <= MAX_AGE:
            return None
        return self.angle - self.zero

    def can_arm(self, now):
        if self.manual:
            return (self.last is not None and 0 <= now - self.last <= MAX_AGE
                    and (not self.full_range or self.fresh_frames >= self.history.maxlen))
        return (self.relative(now) is not None and self.stable()
                and all(abs(y - self.zero) <= (1 if self.press else ARM_TOLERANCE) for y in self.history))

    def travel(self, delta):
        return max(abs(delta), abs(self.angle - self.original))

    def check(self, now):
        delta = self.relative(now)
        if self.manual:
            if self.last is None or not 0 <= now - self.last <= MAX_AGE:
                raise RuntimeError("Camera stream stopped.")
            return delta
        if self.press:
            if delta is None:
                raise RuntimeError("Press disabled. Need fresh tags, lever and a visibly empty cup.")
            if self.lever >= 6:
                raise RuntimeError("Lever reached the 6 deg protective cutoff.")
            return delta
        if delta is None:
            raise RuntimeError("Lost fresh tag 6/7 yaw. Check camera visibility.")
        if self.travel(delta) >= CUTOFF:
            raise RuntimeError("Measured yaw reached the cutoff from neutral or the original center.")
        return delta


def read_frame(stream, feedback, timeout):
    item = stream.observations.take(timeout)
    if item is not None:
        launcher = item.state["launcher"]
        feedback.observe(item.read_s, launcher["marker_yaw_deg"], monotonic(),
                         launcher.get("lever_deg"), launcher.get("ball_in_cup"))
    elif stream.observations.closed:
        raise RuntimeError(f"Camera stopped. {stream.error or ''}")
    return item


def reference_status(item, feedback, now):
    if item is None or not 0 <= now - item.read_s <= MAX_AGE:
        return "Waiting for fresh camera frames."
    tags = (item.state.get("rig") or {}).get("corners_px", {})
    missing = [key for key in ("6", "7") if key not in tags]
    if missing:
        return "Missing tag(s) " + ", ".join(missing) + "."
    if feedback.yaw is None or not math.isfinite(feedback.yaw):
        return "Tags 6 and 7 visible, yaw unresolved."
    if feedback.press:
        if feedback.ball is True:
            return "Tags 6 and 7 visible. Remove the ball from the launcher cup."
        if feedback.ball is not False or feedback.angle is None:
            return "Tags 6 and 7 visible. Can't verify empty cup and lever. Keep the whole red lip in view."
        if feedback.angle > 1:
            return f"Empty cup. Lever reads {feedback.angle:.1f} deg, need 0-1 deg at rest."
        count = 0
        for angle in reversed(feedback.history):
            if angle > 1:
                break
            count += 1
        return f"Empty cup at rest for {count}/{feedback.history.maxlen} consecutive frames."
    return f"Yaw {feedback.yaw:+.2f} deg. Hold still for {feedback.history.maxlen} frames."


def record_center(stream, path, fingerprint, axis="yaw"):
    feedback = Feedback(axis=axis)
    start = monotonic()
    deadline, next_report = start + 30, start + 2
    latest = None
    print("Leave the launcher still, cup empty and lever at rest. Looking for tags 6 and 7...", flush=True)
    while monotonic() < deadline:
        item = read_frame(stream, feedback, .1)
        if item is not None:
            latest = item
        if item is not None and feedback.stable():
            zero = median(feedback.history)
            with path.open("x") as f:
                json.dump(dict(zero_deg=zero, profile=fingerprint, axis=axis), f, indent=2)
            print(f"Saved {axis} reference ({zero:+.2f} deg) in {path}")
            return
        now = monotonic()
        if now >= next_report:
            print(reference_status(latest, feedback, now), flush=True)
            next_report = now + 2
    raise RuntimeError(f"No stable {axis} reference in 30 seconds. {reference_status(latest, feedback, monotonic())}")


def align_detached(port, path, reference):
    axis = reference.get("axis", "yaw")
    pin, unused = ("GP1", "GP0") if axis == "press" else ("GP0", "GP1")
    print(f"Power down and disconnect the {axis} linkage on {pin}. Leave {unused} disconnected.")
    print("The free shaft may turn more than 10 degrees. Never run this with the launcher attached.")
    if input("Once the bare shaft is free and its power is restored, type DETACHED to center it > ") != "DETACHED":
        raise RuntimeError("Alignment cancelled before opening USB.")
    with pico(port, detached=True, axis=axis) as link:
        link.request("A")
        start = monotonic()
        while monotonic() - start < 1.3:
            sleep(.06)
            link.request("?")
    reference["aligned_us"] = CENTER_US
    reference.pop("neutral_deg", None)
    path.write_text(json.dumps(reference, indent=2))
    print(f"{pin} pulses off. Power down. Reconnect without shifting the shaft or the recorded position.")


def step_allowed(steps, direction, delta, limit=MAX_STEPS):
    target = steps + direction
    if abs(target) > limit:
        return False
    # Near the measured limit only allow a smaller command magnitude.
    return abs(delta) < INWARD_ONLY or abs(target) < abs(steps)


def summarize(path, axis="yaw"):
    """Estimate the local linkage gain from stable holds, excluding transitions."""
    holds = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            t = float(row["time_s"])
            if row["event"] == "command":
                holds.append((int(row["pulse_us"]), t, deque(maxlen=8)))
            elif row["event"] == "frame" and holds and row["relative_deg"] and t - holds[-1][1] >= .3:
                holds[-1][2].append(float(row["relative_deg"]))
    samples = [(us, median(values)) for us, _, values in holds
               if len(values) >= 5 and max(values) - min(values) <= .5]
    if not samples:
        return
    print(f"Stable holds ({axis} pulse us, measured change in deg)")
    for us, angle in samples:
        print(f"  {us:4}    {angle:+6.2f}")
    low, high = min(samples)[0], max(samples)[0]
    if axis == "yaw" and low < CENTER_US < high:
        span = (median(y for u, y in samples if u == high) -
                median(y for u, y in samples if u == low))
        if abs(span) >= 1:
            print(f"Local yaw response {span / (high - low):+.4f} deg/us over {low} to {high} us")


def draw(screen, demo, feedback, steps, sign, now, note, smooth=False, start_us=CENTER_US):
    delta = feedback.relative(now)
    ready = feedback.can_arm(now)
    if feedback.press:
        header, pins = "PRESS", "GP1 only   |   GP0 unused"
        waiting = "need tags 6/7, empty cup and lever at rest"
        measured = "check tags, lever and cup" if delta is None else f"{feedback.lever:.1f} deg   change {delta:+.1f} deg"
        keys = "Down press / Up return"
        bounds = "Shaft 0 to 10 deg    |    lever return only at 4    |    signal off at 6"
        confirm = "Before A confirm empty cup, linkage at rest and GP0 isolated."
    else:
        header, pins = "YAW", "GP0 only   |   GP1 unused"
        waiting = "waiting for 12 stable frames near neutral"
        if delta is not None and abs(delta) > ARM_TOLERANCE:
            waiting = f"{delta:+.2f} deg from neutral, must be within +/-{ARM_TOLERANCE} deg"
        measured = ("waiting for tags 6 and 7" if delta is None else
                    f"{delta:+.2f} deg from neutral   {feedback.angle-feedback.original:+.2f} from original")
        keys = "Left / Right"
        bounds = f"Command +/-{feedback.max_steps/2:g} deg    |    inward only at 8.5    |    signal off at 9.5"
        confirm = "Before A confirm linkage aligned, physical limits fitted and GP1 isolated."
    status = "OFF   A to arm" if ready else "OFF   " + waiting
    if smooth:
        original = None if delta is None else feedback.angle - feedback.original
        pulse = None if steps is None else pulse_us(steps, True)
        if feedback.full_range:
            status = f"OFF   A sends {start_us} µs" if ready else "OFF   Need 12 fresh camera frames"
            if steps is not None:
                status = "Armed   /   Full GP1 travel"
        elif feedback.press:
            status = f"OFF   A sends {start_us} µs" if ready else "OFF   Need empty cup, tags and rest"
            if steps is not None:
                status = "Armed   /   Return only" if feedback.lever >= 4 else "Armed   /   GP1 only"
        else:
            status = f"OFF   A sends {start_us} µs" if ready else "OFF   Waiting for camera"
            if steps is not None:
                status = "Armed   /   GP0 only"
        limit = step_limit(feedback.max_steps, True, feedback.axis, feedback.full_range)
        screen.draw(status, feedback.lever if feedback.press and delta is not None else delta,
                    original, pulse, sign * (steps or 0) * SMOOTH_DEG_PER_US,
                    limit * SMOOTH_DEG_PER_US, note)
        return
    if steps is not None:
        status = f"ON    {pulse_us(steps)} us     nominal {sign * steps / 2:+.1f} deg"
    lines = [
        header + " CALIBRATION   |   " + ("DEMO - no hardware" if demo else pins),
        "",
        f"Reference           {feedback.zero:+.2f} deg",
        f"Measured {feedback.axis:10} {measured}",
        f"Servo               {status}",
        "",
        keys + "    0.5 deg per step    |    Space / Q stop and exit",
        bounds,
        ("Record only   1 unloaded   2 loaded   3 fire position" if feedback.press else
         "Hold each position for 1 s to log a stable sample."),
        confirm if not demo else "",
        note,
    ]
    screen.erase()
    height, width = screen.getmaxyx()
    for i, line in enumerate(lines[:height]):
        screen.addnstr(i, 0, line, max(0, width - 1))
    screen.refresh()


def read_key(screen):
    """Collapse pending repeats into one action and give stop priority."""
    action = -1
    while True:
        key = screen.getch()
        if key == -1:
            return action
        if key in (ord("q"), ord("Q"), ord(" ")):
            return key
        action = key


class HeldRamp:
    """Integrate held time at 50 Hz without accumulating moves during stalls."""

    def __init__(self, speed):
        self.rate = speed / SMOOTH_DEG_PER_US
        self.previous = None
        self.direction = 0
        self.fraction = 0.

    def advance(self, now, direction):
        if direction != self.direction or self.previous is None:
            self.direction = direction
            self.previous = now
            self.fraction = 0.
            return 1  # Start a new hold with a fine nudge.
        dt = now - self.previous
        if dt < .020 - 1e-9:
            return 0
        self.previous = now
        distance = self.fraction + self.rate * min(dt, .030)
        whole = int(distance)
        self.fraction = distance - whole
        return min(whole, len(POSITIVE))


def keyboard(screen, stream, feedback, args, log, snapshot=None):
    smooth = getattr(args, "smooth", False)
    if not smooth:
        screen.keypad(True)
        screen.nodelay(True)
        if hasattr(curses, "set_escdelay"):
            curses.set_escdelay(40)
    unit = SMOOTH_DEG_PER_US if smooth else .5
    interval = max(.020, unit / args.speed) if smooth else STEP_INTERVAL
    ramp = HeldRamp(args.speed) if smooth and args.speed > 4.5 else None
    limit = step_limit(feedback.max_steps, smooth, feedback.axis, feedback.full_range)
    demo = stream is None
    sign = -1 if args.reverse else 1
    start_us = getattr(args, "start_us", None)
    custom = {} if start_us is None else {"start_us": start_us}
    if start_us is None:
        start_us = CENTER_US
    if feedback.full_range:
        custom["full_range"] = True
    initial = initial_steps(start_us, feedback.axis, sign, smooth, full_range=feedback.full_range)
    increase, decrease = ((curses.KEY_DOWN, curses.KEY_UP) if feedback.press else
                          (curses.KEY_LEFT, curses.KEY_RIGHT))
    steps = None
    armed_at = None
    note = ""
    last_marked = last_image = None
    approach = "arm"
    extra = [None] * 5 if feedback.press else []
    last_cmd = last_draw = last_frame = -math.inf
    start = monotonic()
    with nullcontext() if demo else pico(args.port, axis=feedback.axis, sign=sign,
                                         max_steps=feedback.max_steps, smooth=smooth, **custom) as link:
        last_usb = monotonic()
        if not smooth:
            curses.flushinp()
        while True:
            key = screen.read() if smooth else read_key(screen)
            if ramp and key not in (increase, decrease):
                ramp.previous = None
            if key in (ord("q"), ord("Q"), ord(" ")):
                break
            if demo:
                sleep(.002 if smooth else .01)
                now = monotonic()
                if now - last_frame >= 1 / 30:
                    if feedback.press:
                        feedback.observe(now, 0., now, abs(steps or 0) * unit / 2, False)
                    else:
                        feedback.observe(now, (steps or 0) * unit, now)
            else:
                item = read_frame(stream, feedback, .002 if smooth else .01)
                if snapshot and item is not None:
                    last_image = item.image
            now = monotonic()
            if feedback.last is not None and feedback.last != last_frame:
                last_frame = feedback.last
                log.writerow(["frame", last_frame - start, feedback.zero, feedback.yaw,
                              feedback.relative(now), None, None, feedback.lever, feedback.ball,
                              feedback.original, *extra])
            if steps is not None:
                delta = feedback.check(now)
                if smooth and last_frame <= last_cmd:
                    feedback.history.clear()
                # Do not evaluate a return using a frame captured before the
                # command. Keep the absolute measured limits live throughout.
                settling = last_cmd != armed_at or feedback.press
                if (not feedback.manual and steps == 0 and abs(delta) > 1.5
                        and (not settling or last_frame - last_cmd > .35)):
                    raise RuntimeError("Neutral moved away from the saved reference. Check the linkage.")
            cmd = None
            if smooth and key == ord("c"):
                if steps is None:
                    note = "Arm before saving a held position."
                elif feedback.full_range and last_frame - last_cmd < STEP_INTERVAL:
                    note = "Release arrows for 0.35 s and visually verify rest before saving."
                elif not feedback.full_range and (delta is None or not feedback.stable()
                                                   or last_frame - last_cmd < STEP_INTERVAL):
                    note = "Release arrows. Wait for 12 stable frames at rest and press C again."
                else:
                    pulse = pulse_us(steps, True)
                    measured = None if feedback.full_range else median(feedback.history)
                    label = "rest" if feedback.press else "center"
                    image = snapshot(label, pulse, last_image) if snapshot else ""
                    details = [label, approach, now - last_cmd, last_frame - start, image] if feedback.press else []
                    log.writerow(["mark" if feedback.press else "center", now - start, feedback.zero,
                                  feedback.yaw, feedback.relative(now), pulse, sign * steps * unit,
                                  feedback.lever, feedback.ball, feedback.original, *details])
                    if not demo:
                        path = OUTPUT / feedback.axis / "held.json"
                        data = dict(axis=feedback.axis, profile=args.profile, pulse_us=pulse,
                                    measured_deg=measured, reverse=args.reverse)
                        tmp = path.with_suffix(".tmp")
                        tmp.write_text(json.dumps(data, indent=2))
                        tmp.replace(path)
                    last_marked = last_cmd
                    detail = "visual mark" if measured is None else f"{measured:+.2f}°"
                    note = f"Recorded {label} at {pulse} µs ({detail}). Still holding."
            elif feedback.press and key in MARKS:
                if steps is None:
                    note = "Arm before recording a position."
                elif last_marked == last_cmd:
                    note = "This command is already marked."
                elif last_frame < last_cmd:
                    note = "Wait for a new frame after motion, then mark again."
                else:
                    label = MARKS[key]
                    pulse = pulse_us(steps, smooth)
                    image = snapshot(label, pulse, last_image) if snapshot else ""
                    log.writerow(["mark", now - start, feedback.zero, feedback.yaw,
                                  feedback.relative(now), pulse, sign * steps * unit,
                                  feedback.lever, feedback.ball, feedback.original,
                                  label, approach, now - last_cmd, last_frame - start, image])
                    last_marked = last_cmd
                    note = f"Recorded {label} at {pulse} µs ({approach})."
            elif key in (ord("a"), ord("A")) and steps is None:
                if feedback.can_arm(now):
                    cmd, target = "A", initial
                else:
                    note = "Wait for stable tracking at the saved reference."
            elif key in (increase, decrease) and steps is not None:
                direction = sign if key == increase else -sign
                due = (now - last_cmd >= (.014 if ramp else interval) and last_frame - armed_at >= STEP_INTERVAL
                       if smooth else last_frame - last_cmd >= STEP_INTERVAL)
                if due:
                    amount = ramp.advance(now, direction) if ramp else 1
                    if ramp:
                        amount = min(amount, limit - direction * steps)
                    target = steps + direction * amount
                    if feedback.press and not feedback.full_range:
                        allowed = (0 <= sign * target <= limit
                                   and (key == decrease or feedback.lever < 4))
                    elif smooth:
                        allowed = abs(target) <= limit
                    else:
                        allowed = step_allowed(steps, direction, feedback.travel(delta), limit)
                    if allowed and amount:
                        cmd = (POSITIVE if direction > 0 else NEGATIVE)[amount - 1]
                    elif not allowed or direction * steps == limit:
                        note = "At a limit. Use the opposite arrow."
            if cmd:
                if link:
                    link.request(cmd)
                steps = target
                if smooth:
                    # A held calibration must use only frames after this command.
                    feedback.history.clear()
                last_usb = last_cmd = monotonic()
                if cmd == "A":
                    armed_at = last_cmd
                else:
                    approach = "down" if key == increase else "up"
                log.writerow(["command", last_cmd - start, feedback.zero, None, None,
                              pulse_us(steps, smooth), sign * steps * unit, None, None, feedback.original, *extra])
                note = ("Release arrows to hold. C saves the held position. Space stops output."
                        if smooth else "Recording. Use the arrows to return to neutral before quitting.")
            elif link and now - last_usb >= .075:
                link.request("?")
                last_usb = monotonic()
            if now - last_draw >= .05:
                draw(screen, demo, feedback, steps, sign, now, note, smooth, start_us)
                last_draw = now


def jog(args, stream, zero, neutral=None):
    if not args.smooth and (not sys.stdin.isatty() or not sys.stdout.isatty()):
        raise RuntimeError("Run the keyboard tool in a terminal.")
    name = "demo" if stream is None else "jog"
    path = OUTPUT / args.axis / f"{name}-{datetime.now():%Y%m%d-%H%M%S-%f}.csv"
    with path.open("x", newline="", buffering=1) as f:
        log = csv.writer(f)
        columns = ["event", "time_s", "zero_deg", "tag_yaw_deg", "relative_deg", "pulse_us",
                   "nominal_deg", "lever_deg", "ball_in_cup", "original_zero_deg"]
        if args.axis == "press":
            columns.extend(["position", "approach", "hold_s", "frame_s", "snapshot"])
        log.writerow(columns)
        snapshot = Snapshots(path) if getattr(args, "snapshots", False) else None
        try:
            feedback = Feedback(zero, args.axis, neutral, manual=args.smooth,
                                full_range=getattr(args, "full_range", False))
            if args.smooth:
                from .yaw_window import JogWindow
                try:
                    window = JogWindow(stream is None, args.speed, args.axis, feedback.full_range)
                except ImportError as exc:
                    raise RuntimeError("Held motion needs Tk. Install Tk or use --step for the terminal.") from exc
                try:
                    keyboard(window, stream, feedback, args, log, snapshot)
                finally:
                    window.close()
            else:
                curses.wrapper(keyboard, stream, feedback, args, log, snapshot)
        finally:
            if snapshot:
                snapshot.close()
            print(f"{args.axis.title()} recording   {path}")
    summarize(path, args.axis)
    if args.axis == "press":
        print(review(path))


def main(axis="yaw"):
    parser = argparse.ArgumentParser(description=f"Single-servo calibration for {axis}.")
    parser.add_argument("mode", choices=["reference", "align-detached", "jog", "demo"],
                        nargs="?", default="reference")
    parser.add_argument("--port", help="Pico 2 W USB serial device with an idle MicroPython prompt")
    parser.add_argument("--config", type=Path, default=CALIBRATION if CALIBRATION.exists()
                        else ROOT / "vision_detection/config_local.json")
    parser.add_argument("--source", type=int, default=0, help="Physical camera index")
    parser.add_argument("--reverse", action="store_true", help="Reverse pulse direction for this linkage")
    parser.add_argument("--start-us", type=int,
                        help="Mounted smooth jog only. A immediately sends this known safe pulse.")
    parser.add_argument("--use-held", action="store_true",
                        help="Arm smooth jog at the last C mark, including its direction")
    if axis == "press":
        parser.add_argument("--full-range", action="store_true",
                            help="Manual bidirectional GP1 jog, 500–2500 us. No ball or lever cutoff.")
        parser.add_argument("--snapshots", action=argparse.BooleanOptionalAction,
                            help="Save a local image at each GP1 mark (default for live jog)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--step", action="store_true", help="Use half-degree steps in the terminal")
    modes.add_argument("--speed", type=float, default=4.5,
                       help="Nominal degrees/s, 1–200 for yaw or full-range press, 1–4.5 for limited press")
    args = parser.parse_args()
    args.axis = axis
    if axis == "press":
        if args.full_range and (args.step or args.mode not in ("demo", "jog")):
            parser.error("--full-range requires smooth GP1 jog or demo")
        if args.full_range:
            print("Full GP1 range. No ball or lever cutoff. Arming can launch a ball. Keep the path clear.")
        if args.snapshots and args.mode != "jog":
            parser.error("--snapshots requires a live jog session")
        if args.snapshots is None:
            args.snapshots = args.mode == "jog"
    args.smooth = not args.step
    if args.use_held or args.start_us is not None:
        if args.mode != "jog" or not args.smooth:
            parser.error("Mounted calibration requires smooth jog")
        if args.use_held and (args.start_us is not None or args.reverse):
            parser.error("--use-held restores both pulse and direction. Omit --start-us and --reverse.")
    max_speed = 200 if axis == "yaw" or args.full_range else 4.5
    if args.smooth and not 1 <= args.speed <= max_speed:
        parser.error(f"Speed must be between 1 and {max_speed} degrees/s for this mode")
    if args.source < 0:
        parser.error("Use a nonnegative physical camera index")
    if args.mode in ("align-detached", "jog") and not args.port:
        parser.error("Specify --port for the Pico")
    folder = OUTPUT / axis
    folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "demo":
        return jog(args, None, 0.)
    path = folder / "center.json"
    if args.mode == "reference" and path.exists():
        raise RuntimeError(f"Original reference already saved at {path}. Keeping that center.")
    if args.mode != "reference" and not path.is_file():
        raise RuntimeError(f"Run reference at the original position before connecting the {axis} drive.")
    cfg = vision_config(load_config("physical"), False, args.config)
    fingerprint = hashlib.sha256(json.dumps([args.source, cfg], sort_keys=True).encode()).hexdigest()
    args.profile = fingerprint
    if args.mode != "reference":
        ref = json.loads(path.read_text())
        # The first GP0 recordings predate the axis field.
        if ref.get("axis", "yaw") != axis or ref["profile"] != fingerprint or not math.isfinite(ref["zero_deg"]):
            raise RuntimeError("Use the camera and calibration from the original reference.")
        if args.mode == "align-detached":
            return align_detached(args.port, path, ref)
        if args.use_held:
            held = json.loads((folder / "held.json").read_text())
            if (held.get("axis") != axis or held.get("profile") != fingerprint
                    or type(held.get("reverse")) is not bool or type(held.get("pulse_us")) is not int):
                raise RuntimeError("Held position doesn't match this servo or camera profile.")
            args.start_us, args.reverse = held["pulse_us"], held["reverse"]
        if args.start_us is not None:
            initial_steps(args.start_us, axis, -1 if args.reverse else 1, args.smooth,
                          full_range=getattr(args, "full_range", False))
            print(f"Arming immediately commands {args.start_us} µs. Only arm if safe for this linkage.")
        elif ref.get("aligned_us") != CENTER_US:
            raise RuntimeError("Establish servo neutral with align-detached before jogging.")
    v = vision_module()
    pipeline = v.VisionPipeline(cfg)
    camera, _ = v.open_source(str(args.source), cfg)
    with LiveVision(camera, pipeline) as stream:
        if args.mode == "reference":
            return record_center(stream, path, fingerprint, axis)
        jog(args, stream, ref["zero_deg"], ref.get("neutral_deg"))


def cli(axis):
    try:
        main(axis)
    except KeyboardInterrupt:
        sys.exit("Cancelled.")
    except (OSError, RuntimeError, ValueError, curses.error) as error:
        sys.exit(str(error))
