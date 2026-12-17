"""Pico 2 W basketball game controller. Shared unchanged by the host dry run."""

MAX_YAW_DEG = 30
MAX_AGE_MS = 150
WATCHDOG_MS = 300
ARM_LIMIT_MS = 5000
HOLD_LIMIT_MS = 4500
SETTLE_MS = 80
MAX_LINE = 64


class Controller:
    """Call tick regularly with elapsed milliseconds from a monotonic clock."""

    def __init__(self, driver, yaw_rate=120, down_ms=400, up_ms=200,
                 preload_depth=.60, max_hold_ms=HOLD_LIMIT_MS):
        if not (0 < yaw_rate <= 360 and 50 <= down_ms <= 2000 and 50 <= up_ms <= 2000):
            raise ValueError("Check yaw rate and servo travel times")
        if (not 0 < preload_depth < 1 or not 0 < max_hold_ms <= HOLD_LIMIT_MS or
                getattr(driver, "preload_depth", preload_depth) != preload_depth):
            raise ValueError("Check preload depth, calibration and maximum hold time")
        self.driver = driver
        self.rate = yaw_rate / 1000
        self.down_ms, self.up_ms = down_ms, up_ms
        self.preload_depth, self.max_hold_ms = preload_depth, max_hold_ms
        self.phase = "idle"
        self.yaw = self.target = self.depth = 0.0
        self.last_tick = self.last_frame = self.armed_at = self.hold_at = self.settled_at = 0
        self.driver.off()

    def stop(self, now):
        # Never continue the downstroke after a stop or lost stream.
        self.target = self.yaw
        if self.phase in ("preloading", "tracking", "pressing"):
            if self.depth > 0:
                self.phase = "returning"
                self.last_tick = now
            else:
                self.phase = "idle"
                self.driver.off()

    def _advance_press(self, goal, dt):
        # Clamp exactly at each calibrated endpoint, including after long ticks.
        # Rounding at a boundary must not add an extra servo update interval.
        change = dt / (self.down_ms if goal > self.depth else self.up_ms)
        if abs(goal - self.depth) <= change + 1e-6:
            self.depth = goal
        elif goal > self.depth:
            self.depth += change
        else:
            self.depth -= change
        self.driver.write(self.yaw, self.depth)

    def tick(self, now):
        dt = now - self.last_tick
        if dt < 0:
            raise ValueError("Clock moved backwards")
        self.last_tick = now
        # TRACK refreshes the stream only. Neither the hold nor the overall
        # preload-to-press deadline can be renewed by a new command.
        if ((self.phase in ("preloading", "tracking", "pressing")
             and now - self.last_frame >= WATCHDOG_MS)
                or (self.phase in ("preloading", "tracking")
                    and now - self.armed_at >= ARM_LIMIT_MS)
                or (self.phase == "tracking" and now - self.hold_at >= self.max_hold_ms)):
            self.stop(now)
            return
        if self.phase == "preloading":
            self._advance_press(self.preload_depth, dt)
            if self.depth == self.preload_depth:
                self.phase = "tracking"
                self.hold_at = self.settled_at = now
        elif self.phase == "tracking":
            if self.target != self.yaw:
                step = self.rate * dt
                error = self.target - self.yaw
                if abs(error) <= step:
                    self.yaw = self.target
                    self.settled_at = now
                else:
                    self.yaw += step if error > 0 else -step
                self.driver.write(self.yaw, self.depth)
        elif self.phase == "pressing":
            self._advance_press(1, dt)
            if self.depth == 1:
                self.phase = "returning"
        elif self.phase == "returning":
            self._advance_press(0, dt)
            if self.depth == 0:
                self.phase = "parking"
                self.settled_at = now
        elif self.phase == "parking" and now - self.settled_at >= SETTLE_MS:
            self.phase = "idle"
            self.driver.off()

    def command(self, action, yaw_cd, age_ms, now):
        """Return the resulting phase or reject the command and cancel."""
        if not (0 <= age_ms <= MAX_AGE_MS and abs(yaw_cd) <= MAX_YAW_DEG * 100):
            self.stop(now)
            return "rejected"
        self.tick(now)
        yaw = yaw_cd / 100
        if action == "PRELOAD" and self.phase == "idle":
            # The host reports the visually measured starting angle. Hold this
            # position until preload completes, even if an early TRACK differs.
            self.armed_at = now
            self.yaw = self.target = yaw
            self.phase = "preloading"
            self.driver.write(self.yaw, 0)
        elif action == "TRACK" and self.phase in ("preloading", "tracking"):
            if self.phase == "tracking":
                self.target = yaw
        elif action == "PRESS" and self.phase == "tracking":
            if (self.yaw != self.target or abs(self.yaw - yaw) > 1
                    or now - self.settled_at < SETTLE_MS):
                # Unsettled requests expire here. Never queue a press.
                self.last_frame = now
                return "moving"
            self.phase = "pressing"
        elif action == "KEEP" and self.phase in ("pressing", "returning", "parking", "idle"):
            pass
        else:
            self.stop(now)
            return "rejected"
        self.last_frame = now
        return self.phase


class Protocol:
    """Fresh, single-use Pico tickets bound queue age without clock sync."""

    def __init__(self, controller, seed):
        self.controller = controller
        self.counter = seed
        self.ticket = None
        self.issued = 0

    def accept(self, line, now):
        if line == "STATUS":
            # Readback never renews the watchdog or authorizes motion.
            return "STATUS " + self.controller.phase
        ticket, self.ticket = self.ticket, None
        if line == "STOP":
            self.controller.stop(now)
            return "STOPPED"
        if line == "Q":
            self.counter = (self.counter + 1) % 1000000000
            self.ticket = str(self.counter)
            self.issued = now
            return "Q " + self.ticket
        fields = line.split(" ")
        if (ticket is not None and len(line) <= MAX_LINE and len(fields) == 5
                and fields[0] == "AH1" and fields[1] == ticket):
            try:
                yaw_cd, age = int(fields[3]), int(fields[4])
            except ValueError:
                pass
            else:
                if age >= 0 and now >= self.issued:
                    phase = self.controller.command(fields[2], yaw_cd, age + now - self.issued, now)
                    return "ACK " + ticket + " " + phase
        self.controller.stop(now)
        return "ERR"
