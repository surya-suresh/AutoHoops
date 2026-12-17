"""Calibrated positional servo PWM, with reversible yaw and press linkages."""


def _monotonic(pulses):
    return (len(pulses) == 3 and
            (pulses[0] < pulses[1] < pulses[2] or pulses[0] > pulses[1] > pulses[2]))


class PWMServos:
    @classmethod
    def from_settings(cls, machine, settings, limit):
        # An older two-point setup cannot establish a safe hold or unload path.
        if getattr(settings, "PRELOAD_VERIFIED", False) is not True:
            raise ValueError("Verify physical preload and unloading before enabling PWM")
        return cls(machine, settings.YAW_PIN, settings.PRESS_PIN, settings.YAW_US,
                   settings.PRESS_US, limit, settings.PWM_HZ, settings.PRELOAD_DEPTH)

    def __init__(self, machine, yaw_pin, press_pin, yaw_us, press_us, limit, hz=50,
                 preload_depth=.60):
        if yaw_us is None or press_us is None:
            raise ValueError("Set measured YAW_US and PRESS_US in settings.py before enabling PWM")
        if (yaw_pin == press_pin or hz <= 0 or limit <= 0 or not 0 < preload_depth < 1
                or not _monotonic(yaw_us) or not _monotonic(press_us)):
            raise ValueError("Invalid servo configuration")
        for pulse in tuple(yaw_us) + tuple(press_us):
            if not (0 < pulse < 1000000 / hz):
                raise ValueError("Invalid PWM pulse")
        self.limit = limit
        self.preload_depth = preload_depth
        self.yaw_us, self.press_us = yaw_us, press_us
        self.yaw = machine.PWM(machine.Pin(yaw_pin), freq=hz, duty_ns=0)
        self.press = machine.PWM(machine.Pin(press_pin), freq=hz, duty_ns=0)

    def write(self, yaw_deg, depth):
        if not (-self.limit <= yaw_deg <= self.limit and 0 <= depth <= 1):
            self.off()
            raise ValueError("Out of calibrated range")
        negative, center, positive = self.yaw_us
        end = negative if yaw_deg < 0 else positive
        # Preserve the measured intermediate pulse even for nonlinear linkages.
        rest, preload, down = self.press_us
        if depth <= self.preload_depth:
            pulse = rest + (preload - rest) * (depth / self.preload_depth)
        else:
            fraction = (depth - self.preload_depth) / (1 - self.preload_depth)
            pulse = preload + (down - preload) * fraction
        self.yaw.duty_ns(round(1000 * (center + (end - center) * abs(yaw_deg) / self.limit)))
        self.press.duty_ns(round(1000 * pulse))

    def off(self):
        self.yaw.duty_ns(0)
        self.press.duty_ns(0)
