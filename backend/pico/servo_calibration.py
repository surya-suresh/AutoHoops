"""Temporary MicroPython program. The selected output is fixed for the whole session."""

CENTER_US = 1500
MIN_US = 500
MAX_US = 2500
MAX_STEPS = 20  # 0.5 degrees per step on the 180 degree DS3218
MIN_STEP_MS = 250
WATCHDOG_MS = 350

# keep the original single-byte commands. Larger increments use a direction
# prefix and two digits, with one acknowledgement for the entire command.
# 200 deg/s * 30 ms / 0.09 deg per us, rounded up.
MAX_INCREMENT = 67
POSITIVE = tuple("+abcdefghijklmnopqrs") + tuple(">" + str(i) for i in range(21, MAX_INCREMENT + 1))
NEGATIVE = tuple("-BCDEFGHIJKLMNOPQRST") + tuple("<" + str(i) for i in range(21, MAX_INCREMENT + 1))


class CommandReader:
    """Assemble extended moves without blocking the watchdog on a partial write."""

    def __init__(self):
        self.pending = ""

    def feed(self, char):
        if self.pending:
            if not char or char not in "0123456789":
                self.pending = ""
                return "X"
            self.pending += char
            if len(self.pending) == 3:
                key, self.pending = self.pending, ""
                return key
            return None
        if char in ("<", ">"):
            self.pending = char
            return None
        return char


def movement(key, smooth, axis, full_range):
    if key in POSITIVE:
        delta = POSITIVE.index(key) + 1
    elif key in NEGATIVE:
        delta = -NEGATIVE.index(key) - 1
    else:
        return 0
    if abs(delta) > 1 and (not smooth or (axis == "press" and not full_range)):
        return 0
    return delta


def _half_steps_us(steps):
    # always round toward the center, including on negative steps.
    return abs(steps) * 2000 // 360


def step_limit(max_steps, smooth, axis="yaw", full_range=False):
    """Return travel in half-degree steps or, for held movement, microseconds."""
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("Invalid calibration travel")
    if full_range and (axis != "press" or not smooth):
        raise ValueError("Full range requires smooth GP1 calibration")
    if not smooth:
        return max_steps
    if axis == "press" and not full_range:
        # match the last allowed pulse in step mode, including rounding.
        return _half_steps_us(max_steps)
    return min(CENTER_US - MIN_US, MAX_US - CENTER_US)


def pulse_us(steps, smooth=False):
    if type(steps) is not int or abs(steps) > step_limit(MAX_STEPS, smooth):
        raise ValueError("Outside servo calibration range")
    if smooth:
        return CENTER_US + steps
    delta = _half_steps_us(steps)
    return CENTER_US + (delta if steps >= 0 else -delta)


def initial_steps(start_us, axis, sign, smooth, detached=False, full_range=False):
    if type(start_us) is not int:
        raise ValueError("Expected an integer starting pulse")
    steps = start_us - CENTER_US
    if steps and (not smooth or detached):
        raise ValueError("Custom starting pulse requires smooth mounted jog")
    if abs(steps) > step_limit(MAX_STEPS, smooth, axis, full_range) or (
            axis == "press" and not full_range and sign * steps < 0):
        raise ValueError("Starting pulse outside calibration travel. Check direction and --reverse.")
    return steps


class Servo:
    def __init__(self, machine, detached, axis="yaw", sign=1, max_steps=MAX_STEPS, smooth=False,
                 start_us=CENTER_US, full_range=False):
        if axis not in ("yaw", "press") or sign not in (-1, 1):
            raise ValueError("Invalid servo selection")
        if smooth and detached:
            raise ValueError("Detached alignment only supports centering")
        self.smooth = smooth
        self.axis = axis
        self.full_range = full_range
        self.max_steps = step_limit(max_steps, smooth, axis, full_range)
        self.pin = 0 if axis == "yaw" else 1
        self.sign = sign
        self.machine = machine
        self.detached = detached
        self.pwm = None
        self.steps = initial_steps(start_us, axis, sign, smooth, detached, full_range)
        self.last_step = self.last_rx = 0
        self.stopped = False

    def stop(self):
        self.stopped = True
        if self.pwm is not None:
            self.pwm.duty_ns(0)
            self.pwm = None

    def tick(self, now, key=None):
        """One move per request. Silence, unexpected input or a second arm ends the session."""
        if self.stopped or now - self.last_rx >= WATCHDOG_MS or (
                self.detached and self.pwm is not None and now - self.last_step >= 2000):
            self.stop()
            return
        if key is None:
            return
        self.last_rx = now
        delta = movement(key, self.smooth, self.axis, self.full_range)
        if key == "A" and self.pwm is None:
            self.pwm = self.machine.PWM(self.machine.Pin(self.pin), freq=50, duty_ns=0)
            self.pwm.duty_ns(pulse_us(self.steps, self.smooth) * 1000)
            self.last_step = now
        elif delta and self.pwm is not None and not self.detached:
            target = self.steps + delta
            # standard GP1 jog stays on the configured side of neutral.
            allowed = abs(target) <= self.max_steps and (self.pin == 0 or self.full_range or self.sign * target >= 0)
            # one bounded increment per received request. Heartbeats and silence
            # can never advance the motor, even if the host stalls mid-move.
            if allowed and now - self.last_step >= (12 if self.smooth else MIN_STEP_MS):
                self.pwm.duty_ns(pulse_us(target, self.smooth) * 1000)
                self.steps, self.last_step = target, now
        elif key != "?":
            self.stop()


def run(detached, axis, sign, max_steps, smooth=False, start_us=CENTER_US, full_range=False):
    import machine
    import select
    import sys
    import time

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)
    servo = Servo(machine, detached, axis, sign, max_steps, smooth, start_us, full_range)
    reader = CommandReader()
    now, last = 0, time.ticks_ms()
    try:
        print(axis.upper() + " READY")
        while not servo.stopped:
            events = poll.poll(5)
            if events and events[0][1] & (select.POLLERR | select.POLLHUP):
                break
            key = reader.feed(sys.stdin.read(1)) if events else None
            tick = time.ticks_ms()
            now += time.ticks_diff(tick, last)
            last = tick
            servo.tick(now, key)
            if key is not None and not servo.stopped:
                print(servo.steps if servo.pwm is not None else "OFF")
    finally:
        servo.stop()
    print(axis.upper() + " STOPPED")
