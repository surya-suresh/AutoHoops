"""Pico PWM driver for two positional servos, with configurable directions."""


class PWMServos:
    def __init__(self, machine, yaw_pin, press_pin, yaw_us, press_us, limit, hz=50):
        if yaw_us is None or press_us is None:
            raise ValueError("Set measured YAW_US and PRESS_US in settings.py before enabling PWM")
        if (yaw_pin == press_pin or hz <= 0 or limit <= 0 or len(yaw_us) != 3
                or len(press_us) != 2 or press_us[0] == press_us[1]
                or not (yaw_us[0] < yaw_us[1] < yaw_us[2] or yaw_us[0] > yaw_us[1] > yaw_us[2])):
            raise ValueError("Invalid servo configuration")
        for pulse in tuple(yaw_us) + tuple(press_us):
            if not (0 < pulse < 1000000 / hz):
                raise ValueError("Invalid PWM pulse")
        self.limit = limit
        self.yaw_us, self.press_us = yaw_us, press_us
        self.yaw = machine.PWM(machine.Pin(yaw_pin), freq=hz, duty_ns=0)
        self.press = machine.PWM(machine.Pin(press_pin), freq=hz, duty_ns=0)

    def write(self, yaw_deg, depth):
        if not (-self.limit <= yaw_deg <= self.limit and 0 <= depth <= 1):
            self.off()
            raise ValueError("Out of calibrated range")
        negative, center, positive = self.yaw_us
        end = negative if yaw_deg < 0 else positive
        rest, down = self.press_us
        self.yaw.duty_ns(round(1000 * (center + (end - center) * abs(yaw_deg) / self.limit)))
        self.press.duty_ns(round(1000 * (rest + (down - rest) * depth)))

    def off(self):
        self.yaw.duty_ns(0)
        self.press.duty_ns(0)
