"""Operator display for the combined station. Reads snapshots and emits single clicks."""
import math
from collections import deque
from threading import Lock
from .collection import LABELS
from time import monotonic

import cv2
import numpy as np

BG = (30, 21, 14)
CARD = (47, 35, 24)
INK = (245, 242, 232)
SOFT = (188, 166, 142)
MINT = (176, 227, 93)
GOLD = (89, 191, 255)
RED = (105, 105, 255)
W, H = 1120, 702


def controls(s):
    # x interval, label, event, enabled
    mode = s.phase in ("off", "rest")
    arm = "Armed" if s.yaw.armed else "Arm AUTO" if s.auto else "Arm"
    middle = ([(393, 558, "-10 ms", "[", mode), (570, 735, "+10 ms", "]", mode)]
              if s.auto else [(393, 590, "Ball in / Preload", "l", s.can_load),
                              (602, 735, "Fire once", "f", s.ready)])
    return [(20, 137, arm, "a", s.can_arm),
            (149, 251, "Aim now", "h", mode), (257, 375, "Predict", "p", mode),
            *middle,
            (747, 887, "Return", "r", s.phase in ("preloading", "settling", "loaded")),
            (907, 1100, "STOP   [Space]", "stop", True)]


def number(v, suffix="", digits=1):
    return "--" if v is None else f"{v:.{digits}f}{suffix}"


def guidance(kind, s):
    if s.notice:
        return s.notice if kind == "Live" else s.notice + "   Camera only. No servo commands."
    if s.camera_wait:
        return "Camera delayed. Last yaw command held. Fire and Preload locked. Space stops both servos."
    if not s.yaw.armed:
        if s.auto:
            return "Arm AUTO enables automatic preload and firing. Keep clear. Adjust prediction with [ and ] before loading."
        return "Choose Aim now (current hoop) or Predict (arrival). Click Arm when all tags are visible."
    if s.yaw.waiting_yaw:
        return "Yaw held. Keep tags 6 and 7 visible to resume. Preload and Fire are locked. Space stops both servos."
    if s.yaw.interrupted:
        return "Yaw held. Waiting for fresh tracking before resuming. Preload and Fire are locked. Space stops both servos."
    if s.auto:
        if s.reason == "Label last shot before reloading":
            return "Record the result, then wait for an empty cup before placing the next ball. Space stops both servos."
        if s.phase == "rest":
            if s.need_empty:
                return "Waiting for a clear view of the empty cup before accepting another ball."
            return "Yaw held until ball confirmation. Auto fires on alignment. Space stops both servos."
        if s.phase in ("preloading", "settling", "loaded"):
            return "Ball confirmed. Fires automatically on alignment. Return cancels this shot. Space stops both servos."
        return "Wait for the lever to return to rest. Space stops both servos."
    if s.phase == "rest":
        return (f"Yaw held until Ball in / Preload. "
                f"The lever waits up to {s.stroke.limit/1000:g} s after loading.")
    if s.phase == "loaded":
        if s.ready:
            return "Click Fire once now or Return to unload. A missed shot window never queues a shot."
        if kind == "Preview":
            return "Camera only. The launcher stays still. Use --demo to simulate yaw movement and practice firing."
        return "Waiting for alignment. Return cancels the preload. Fire once requires a fresh click."
    if s.phase in ("preloading", "settling"):
        return "Moving to preload. Return cancels. Fire once unlocks after loading and alignment."
    return "Wait for the lever to return to rest before preloading again."


def dashboard(kind, item, s, history, now, draw):
    out = np.full((H, W, 3), BG, np.uint8)
    y, stroke = s.yaw, s.stroke
    f = y.follow

    def box(x, top, right, bottom, color=CARD):
        cv2.rectangle(out, (x, top), (right, bottom), color, -1)

    def text(value, x, baseline, scale=.5, color=INK, bold=1):
        cv2.putText(out, str(value), (x, baseline), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, bold, cv2.LINE_AA)

    def rule(x, top, right, bottom, color=SOFT, width=1):
        cv2.line(out, (x, top), (right, bottom), color, width, cv2.LINE_AA)

    text("AUTOHOOPS", 20, 37, .8, INK, 2)
    text("AUTO FIRE" if s.auto else "SHOT CONTROL", 207, 36, .53, GOLD if s.auto else SOFT)
    source = {"Demo": "DEMO   /   SYNTHETIC", "Preview": "CAMERA ONLY   /   NO SERVO OUTPUT",
              "Live": "HARDWARE   /   GP0 + GP1"}[kind]
    text(source, 445, 36, .52, RED if kind == "Live" else MINT)
    text("FIRE COMMANDS    " + str(s.shots), 897, 36, .48, SOFT)
    box(20, 60, 723, 455)
    if item.image is not None:
        frame = draw(item.image.copy(), item.state, show_diagnostics=False)
        out[60:456, 20:724] = cv2.resize(frame, (704, 396), interpolation=cv2.INTER_AREA)
        if s.camera_wait or now - item.read_s >= y.max_age:
            box(20, 60, 723, 99, BG)
            text("STALE IMAGE   /   Waiting for fresh camera", 40, 87, .62, GOLD, 2)
    else:
        # top view of the simulated angular targets and launcher.
        text("SIMULATED AIM   /   ANGLES MAGNIFIED", 45, 95, .48, SOFT)
        for i in range(-15, 16, 5):
            x = 372 - i * 18
            rule(x, 129, x, 353, (70, 55, 42))
            text(str(i), x-10, 380, .45, SOFT)
        for value, color, radius in [(f.current, GOLD, 24), (f.arrival, MINT, 14)]:
            if value is not None:
                cv2.circle(out, (372-round(value*18), 167), radius, color, 3, cv2.LINE_AA)
        if y.measured is not None:
            rule(372, 330, 372-round(y.measured*18), 167, INK, 2)
        cv2.circle(out, (372, 330), 12, INK, -1)
        text("Hoop now", 72, 427, .51, GOLD)
        text("Predicted arrival", 249, 427, .51, MINT)
        text("Measured yaw", 505, 427)
    box(740, 60, 1100, 455)
    text("GP0    /    YAW PID", 760, 91, .48, MINT)
    text(number(y.measured, " deg", 2), 760, 133, .95, INK, 2)
    text(number(y.pulse, " us", 0) if y.armed else "OFF", 978, 130, .57, GOLD)
    for i, (label, value) in enumerate([
            ("Aim   /   error", number(y.reference, "", 2) + "  /  " + number(y.pid.error, " deg", 2)),
            ("Hoop   /   source", number(f.current, " deg") + "  /  " + f.source),
            (f"Arrival +{f.horizon*1000:.0f} ms", number(f.arrival, " deg", 2)),
            ("Kp    Ki    Kd", f"{y.pid.kp:g}    {y.pid.ki:g}    {y.pid.kd:g}")]):
        text(label, 760, 165+i*26, .45, SOFT)
        text(value, 912, 165+i*26, .46)
    rule(760, 262, 1080, 262, (80, 68, 52))
    text("GP1    /    " + ("LEVER COMMAND" if kind == "Live" else "SIMULATED LEVER"), 760, 291, .47, MINT)
    text(s.phase.upper(), 760, 327, .68, INK, 2)
    text(number(s.press_us, " us", 0), 984, 325, .52, GOLD)
    rule(765, 353, 1074, 353, SOFT, 3)
    def position(us):
        return 765 + round(309 * (us-stroke.rest) / (stroke.fire-stroke.rest))
    for value in (stroke.rest, stroke.preload, stroke.fire):
        x = position(value)
        rule(x, 346, x, 360, INK, 2)
    if s.press_us is not None:
        cv2.circle(out, (position(s.press_us), 353), 7, MINT, -1)
    for i, (label, value) in enumerate([("Rest", stroke.rest), ("Preload", stroke.preload), ("Fire", stroke.fire)]):
        text(label, 761+i*120, 389, .46, SOFT)
        text(value, 761+i*120, 419, .62)
    if s.phase == "loaded":
        text(f"Auto-return in {max(0, stroke.limit/1000 - now+s.loaded_at):.1f} s", 760, 444, .44, GOLD)

    box(20, 470, 723, 600)
    text("YAW    /    5 s", 40, 495, .44, SOFT)
    text("Measured", 456, 495, .44)
    text("Aim", 571, 495, .44, MINT)
    text("+/-30 deg", 626, 495, .42, SOFT)
    rule(42, 548, 701, 548, (84, 66, 50))
    for index, color in [(1, INK), (2, MINT)]:
        last = None
        for sample in history:
            value = sample[index]
            if value is None or now - sample[0] > 5:
                last = None
                continue
            point = (701-round((now-sample[0])*131), 548-round(max(-30, min(30, value))*1.4))
            if last:
                rule(*last, *point, color, 2)
            last = point
    box(740, 470, 1100, 600)
    tags = (item.state.get("rig") or {}).get("corners_px", {})
    ball = (item.state.get("launcher") or {}).get("ball_in_cup")
    cup = {None: "unknown", True: "ball", False: "empty"}[ball]
    if s.auto:
        cup = {None: "unknown", True: "ball", False: "empty"}[s.cup]
        if s.cup is not None:
            cup += " / " + s.cup_source
        elif s.phase in ("preloading", "settling", "loaded"):
            cup = "confirmed at rest"
    text("Tags   " + ("sim" if kind == "Demo" else " ".join(sorted(tags)) or "--") +
         "      Cup   " + cup, 758, 498, .46)
    text(f"Frame {(now-item.read_s)*1000:.0f} ms     USB " + number(s.usb_ms, " ms"), 758, 525, .47, SOFT)
    status = "FIRE ENABLED" if s.ready else "FIRE LOCKED"
    if s.auto:
        status = "AUTO ARMED" if y.armed else "AUTO DISARMED"
        if s.phase == "loaded":
            status = "AUTO / WAITING FOR AIM"
    text(status, 758, 554, .46, MINT if s.ready else GOLD, 2)
    text(s.reason.replace("·", "/")[:40], 758, 582, .43)
    for left, right, label, key, enabled in controls(s):
        active = enabled and key in ("a", "l", "f")
        color = RED if key == "stop" else GOLD if key == "f" and enabled else MINT if active else CARD
        box(left, 616, right, 664, color)
        if key == s.mode:
            box(left, 661, right, 664, MINT)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .53, 1)[0][0]
        text(label, (left+right-width)//2, 646, .53, BG if color != CARD else INK if enabled else SOFT)
    if s.record_status:
        box(20, 470, 723, 508, CARD)
        text(s.record_status, 32, 496, .44, GOLD)
    text(guidance(kind, s), 22, 689, .45, SOFT)
    return out


class Panel:
    def __init__(self, kind, station):
        import tkinter as tk
        self.tk = tk
        self.kind = kind
        self.root = root = tk.Tk()
        root.title("AutoHoops   /   " + kind + ("   /   AUTO FIRE" if station.auto else ""))
        root.resizable(False, False)
        self.label = tk.Label(root, bd=0, highlightthickness=0)
        self.label.pack()
        self.pending = None
        self.lock = Lock()
        self.ui_time = monotonic()
        self.quit = False
        self.history = deque(maxlen=600)
        self.buttons = []
        self.last = -math.inf
        self.label.bind("<Button-1>", self.click)
        for key in ("bracketleft", "bracketright"):
            root.bind("<" + key + ">", self.adjust)
        for key in ("space", "Escape", "q"):
            root.bind("<" + key + ">", self.stop)
        self.displayed_shot = 0
        if station.collection:
            for key in [*LABELS, "u"]:
                for letter in (key, key.upper()):
                    root.bind("<KeyPress-" + letter + ">", self.label_shot)
        if kind == "Live":
            root.bind("<FocusOut>", lambda e: self.stop() if e.widget == root and station.yaw.armed else None)
        root.protocol("WM_DELETE_WINDOW", self.stop)
        root.update()

    def stop(self, event=None):
        self.quit = True

    def label_shot(self, event):
        # bind to the displayed command so a delayed key cannot label another shot.
        with self.lock:
            if self.displayed_shot and self.pending is None:
                self.pending = ((self.displayed_shot, event.keysym.lower()), monotonic())

    def adjust(self, event):
        with self.lock:
            if self.pending is None:
                self.pending = ("[" if event.keysym == "bracketleft" else "]", monotonic())

    def click(self, event):
        if 616 <= event.y <= 664:
            for left, right, _, key, enabled in self.buttons:
                if left <= event.x <= right and enabled:
                    if key == "stop":
                        self.stop()
                    else:
                        with self.lock:
                            if self.pending is None:
                                self.pending = (key, monotonic())

    def take(self, now):
        with self.lock:
            if self.pending and self.pending[1] > now:
                return None
            pending, self.pending = self.pending, None
        if pending and now - pending[1] < .1:
            return pending[0]
        return None

    def render(self, item, station, draw, now):
        self.history.append((now, station.yaw.measured, station.yaw.reference))
        if now - self.last < .05 and station.ready == getattr(self, "ready", False):
            return
        self.last, self.ready = now, station.ready
        self.displayed_shot = station.shots
        self.buttons = controls(station)
        image = dashboard(self.kind, item, station, self.history, now, draw)
        data = cv2.imencode(".ppm", image)[1].tobytes()
        photo = self.tk.PhotoImage(data=data, format="PPM")
        self.label.configure(image=photo)
        self.photo = photo
