"""MicroPython GP0-only position commands. This helper never configures GP1."""

WATCHDOG_MS = 150


class Output:
    def __init__(self, machine, low, high, ramp_ms=32):
        if type(ramp_ms) is not int or not 0 <= ramp_ms <= 60:
            raise ValueError("Invalid ramp duration")
        self.ramp_ms = ramp_ms
        self.origin = self.goal = self.applied = None
        if not 500 <= low < 1500 < high <= 2500:
            raise ValueError("Invalid pulse range")
        self.low, self.high = low, high
        self.machine = machine
        self.pwm = None
        self.last = None
        self.line = ""
        self.stopped = False

    def stop(self):
        self.stopped = True
        if self.pwm is not None:
            self.pwm.duty_ns(0)
            self.pwm = None

    def tick(self, now, char=None):
        if self.stopped or self.last is not None and now - self.last >= WATCHDOG_MS:
            self.stop()
            return
        # Interpolate only between accepted positions, never past the last
        # one. A ramp tick cannot refresh the independent USB watchdog.
        if self.pwm is not None and self.applied != self.goal:
            elapsed = min(self.ramp_ms, now - self.last)
            value = self.origin + (self.goal - self.origin) * elapsed // self.ramp_ms
            if value != self.applied:
                self.pwm.duty_ns(value * 1000)
                self.applied = value
        if char is None:
            return
        if char == "\n" and len(self.line) == 8:
            pulse, check = int(self.line[:4]), int(self.line[4:])
            self.line = ""
            if pulse + check != 4000 or not self.low <= pulse <= self.high:
                self.stop()
                return
            if self.pwm is None:
                self.pwm = self.machine.PWM(self.machine.Pin(0), freq=50, duty_ns=0)
            if self.applied is None or not self.ramp_ms:
                self.pwm.duty_ns(pulse * 1000)
                self.applied = pulse
            self.origin, self.goal = self.applied, pulse
            self.last = now
            return pulse
        if len(self.line) >= 8 or not ("0" <= char <= "9"):
            self.stop()
            return
        self.line += char


def run(low, high, ramp_ms=32):
    import machine
    serve(Output(machine, low, high, ramp_ms), "PID")


def serve(output, banner):
    import select
    import sys
    import time

    poll = select.poll()
    poll.register(sys.stdin, select.POLLIN)
    last, now = time.ticks_ms(), 0
    try:
        print(banner + " READY")
        while not output.stopped:
            events = poll.poll(3)
            if events and events[0][1] & (select.POLLERR | select.POLLHUP):
                break
            char = sys.stdin.read(1) if events else None
            tick = time.ticks_ms()
            now += time.ticks_diff(tick, last)
            last = tick
            pulse = output.tick(now, char)
            if pulse is not None:
                print(pulse)
    finally:
        output.stop()
    print(banner + " STOPPED")
