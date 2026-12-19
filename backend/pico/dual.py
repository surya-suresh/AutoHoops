"""GP1 motion and joint USB frames. Loaded in RAM with the GP0 helper."""


class Stroke:
    """Timed commands only. No inferred shaft position or ball confirmation."""

    def __init__(self, rest_us, preload_us, fire_us, speed_deg_s, settle_ms, fire_hold_ms, max_hold_ms):
        if (not all(type(v) is int for v in (rest_us, preload_us, fire_us, speed_deg_s,
                                             settle_ms, fire_hold_ms, max_hold_ms))
                or not (500 <= rest_us < preload_us < fire_us <= 2500 or
                        500 <= fire_us < preload_us < rest_us <= 2500)
                or not 1 <= speed_deg_s <= 200 or not 20 <= settle_ms <= 1000
                or not 20 <= fire_hold_ms <= 500 or not 100 <= max_hold_ms <= 4500):
            raise ValueError("Invalid press map")
        self.rest, self.preload, self.fire = rest_us, preload_us, fire_us
        self.speed = speed_deg_s
        self.settle, self.hold, self.limit = settle_ms, fire_hold_ms, max_hold_ms
        self.phase = "off"
        self.pulse = None
        self.since = 0

    def _start(self, phase, now, target):
        self.phase, self.since = phase, now
        self.origin, self.target = self.pulse, target

    def advance(self, now):
        if self.phase in ("off", "rest"):
            return
        elapsed = now - self.since
        distance = self.target - self.origin
        # 2000 us per 180 degrees. Compute from absolute elapsed time.
        travel = min(abs(distance), elapsed * self.speed // 90)
        self.pulse = self.origin + (travel if distance >= 0 else -travel)
        if self.pulse != self.target:
            return
        if self.phase == "preloading":
            self._start("settling", now, self.preload)
        elif self.phase == "settling" and elapsed >= self.settle:
            self._start("loaded", now, self.preload)
        elif self.phase == "loaded" and elapsed >= self.limit:
            self._start("returning", now, self.rest)
        elif self.phase == "firing":
            self._start("fired", now, self.fire)
        elif self.phase == "fired" and elapsed >= self.hold:
            self._start("returning", now, self.rest)
        elif self.phase == "returning":
            self._start("parking", now, self.rest)
        elif self.phase == "parking" and elapsed >= self.settle:
            self._start("rest", now, self.rest)

    def command(self, now, action):
        self.advance(now)
        if action == "H":
            if self.phase == "off":
                self.pulse = self.rest
                self._start("parking", now, self.rest)
        elif action == "L" and self.phase == "rest":
            self._start("preloading", now, self.preload)
        elif action == "F" and self.phase == "loaded":
            self._start("firing", now, self.fire)
        elif action == "R" and self.phase in ("preloading", "settling", "loaded", "returning", "parking", "rest"):
            if self.phase in ("preloading", "settling", "loaded"):
                self._start("returning", now, self.rest)
        else:
            raise ValueError("Invalid press transition")


class DualOutput:
    """One complete checked packet updates both channels and refreshes the watchdog."""

    def __init__(self, yaw, stroke):
        self.yaw, self.stroke = yaw, stroke
        self.line = ""
        self.pwm = self.applied = None
        self.stopped = False

    def stop(self):
        self.stopped = True
        try:
            self.yaw.stop()
        finally:
            if self.pwm is not None:
                self.pwm.duty_ns(0)

    def tick(self, now, char=None):
        if self.stopped:
            return
        self.yaw.tick(now)
        if self.yaw.stopped or char == "X":
            self.stop()
            return
        s = self.stroke
        reply = None
        if char != "\n":
            s.advance(now)
        if char == "\n":
            line, self.line = self.line, ""
            if (len(line) != 10 or line[0] not in "HLFR" or line[0] != line[1]
                    or not line[2:].isdigit() or int(line[2:6]) + int(line[6:]) != 4000):
                self.stop()
                return
            try:
                s.command(now, line[0])
            except ValueError:
                self.stop()
                return
            for c in line[2:] + "\n":
                pulse = self.yaw.tick(now, c)
            if pulse is None or self.yaw.stopped:
                self.stop()
                return
            reply = "%s %d %s %d" % (line[0], pulse, s.phase, s.pulse)
        elif char is not None:
            if len(self.line) >= 10 or char not in "HLFR0123456789":
                self.stop()
                return
            self.line += char
        if s.pulse != self.applied:
            if self.pwm is None:
                m = self.yaw.machine
                self.pwm = m.PWM(m.Pin(1), freq=50, duty_ns=0)
            self.pwm.duty_ns(s.pulse * 1000)
            self.applied = s.pulse
        return reply
