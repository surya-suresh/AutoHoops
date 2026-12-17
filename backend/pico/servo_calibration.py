"""Temporary MicroPython program. The selected output is fixed for the whole session."""

CENTER_US = 1500
MIN_US = 500
MAX_US = 2500
MAX_STEPS = 20  # 0.5 degrees per step on the 180 degree DS3218
MIN_STEP_MS = 250
WATCHDOG_MS = 350


def _half_steps_us(steps):
    # Always round toward the center, including on negative steps.
    return abs(steps) * 2000 // 360


def step_limit(max_steps, smooth, axis="yaw"):
    """Return travel in half-degree steps or, for held movement, microseconds."""
    if type(max_steps) is not int or not 1 <= max_steps <= MAX_STEPS:
        raise ValueError("Invalid calibration travel")
    if not smooth:
        return max_steps
    if axis == "press":
        # Match the last allowed pulse in step mode, including rounding.
        return _half_steps_us(max_steps)
    return min(CENTER_US - MIN_US, MAX_US - CENTER_US)


def pulse_us(steps, smooth=False):
    if type(steps) is not int or abs(steps) > step_limit(MAX_STEPS, smooth):
        raise ValueError("Outside servo calibration range")
    if smooth:
        return CENTER_US + steps
    delta = _half_steps_us(steps)
    return CENTER_US + (delta if steps >= 0 else -delta)


class Servo:
    def __init__(self, machine, detached, axis="yaw", sign=1, max_steps=MAX_STEPS, smooth=False):
        if axis not in ("yaw", "press") or sign not in (-1, 1):
            raise ValueError("Invalid servo selection")
        if smooth and detached:
            raise ValueError("Detached alignment only supports centering")
        self.smooth = smooth
        self.max_steps = step_limit(max_steps, smooth, axis)
        self.pin = 0 if axis == "yaw" else 1
        self.sign = sign
        self.machine = machine
        self.detached = detached
        self.pwm = None
        self.steps = 0
        self.last_step = self.last_rx = 0
        self.stopped = False

    def stop(self):
        self.stopped = True
        if self.pwm is not None:
            self.pwm.duty_ns(0)
            self.pwm = None

    def tick(self, now, key=None):
        """One byte per request. Silence, unexpected input or a second arm ends the session."""
        if self.stopped or now - self.last_rx >= WATCHDOG_MS or (
                self.detached and self.pwm is not None and now - self.last_step >= 2000):
            self.stop()
            return
        if key is None:
            return
        self.last_rx = now
        if key == "A" and self.pwm is None:
            self.pwm = self.machine.PWM(self.machine.Pin(self.pin), freq=50, duty_ns=0)
            self.pwm.duty_ns(CENTER_US * 1000)
            self.last_step = now
        elif key in ("+", "-") and self.pwm is not None and not self.detached:
            target = self.steps + (1 if key == "+" else -1)
            # GP1 can only move from aligned rest into the configured press direction.
            allowed = abs(target) <= self.max_steps and (self.pin == 0 or self.sign * target >= 0)
            # One bounded increment per received request. Heartbeats and silence
            # can never advance the motor, even if the host stalls mid-move.
            if allowed and now - self.last_step >= (12 if self.smooth else MIN_STEP_MS):
                self.pwm.duty_ns(pulse_us(target, self.smooth) * 1000)
                self.steps, self.last_step = target, now
        elif key != "?":
            self.stop()


def run(detached, axis, sign, max_steps, smooth=False):
    import machine
    import select
    import sys
    import time

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)
    servo = Servo(machine, detached, axis, sign, max_steps, smooth)
    now, last = 0, time.ticks_ms()
    try:
        print(axis.upper() + " READY")
        while not servo.stopped:
            events = poll.poll(5)
            if events and events[0][1] & (select.POLLERR | select.POLLHUP):
                break
            key = sys.stdin.read(1) if events else None
            tick = time.ticks_ms()
            now += time.ticks_diff(tick, last)
            last = tick
            servo.tick(now, key)
            if key is not None and not servo.stopped:
                print(servo.steps if servo.pwm is not None else "OFF")
    finally:
        servo.stop()
    print(axis.upper() + " STOPPED")
