"""Camera yaw and yaw rate with a delayed, calibrated position input."""
from collections import deque
import math

import numpy as np


class YawFilter:
    def __init__(self, tuning, max_age):
        self.delay = tuning["command_delay_s"]
        self.tau = tuning["response_s"]
        self.noise = tuning["measurement_deg"] ** 2
        self.acceleration = tuning["accel_deg_s2"]
        self.max_age = max_age
        self.commands = deque(maxlen=64)
        self.last_seen = self.time = None

    def command(self, t, angle):
        self.commands.append((t, angle))

    def update(self, t, measurement):
        if self.last_seen is None or t - self.last_seen >= self.max_age:
            self.commands.clear()
            if measurement is None:
                return None
            self.x = np.array([measurement, 0.], float)
            self.P = np.diag([self.noise, 60.**2])
        else:
            dt = t - self.time
            # A critically damped position response about the delayed setpoint.
            # Without a command (camera preview), use constant velocity.
            while len(self.commands) > 1 and self.commands[1][0] <= t - self.delay:
                self.commands.popleft()
            driven = self.commands and self.commands[0][0] <= t - self.delay
            u = self.commands[0][1] if driven else 0.
            w = 1. / self.tau if driven else 0.
            F = math.exp(-w * dt) * np.array([[1 + w*dt, dt], [-w*w*dt, 1 - w*dt]])
            self.x = F @ (self.x - [u, 0.]) + [u, 0.]
            disturbance = self.acceleration * np.array([dt**2 / 2, dt])
            self.P = F @ self.P @ F.T + np.outer(disturbance, disturbance)
            if measurement is not None:
                gain = self.P[:, 0] / (self.P[0, 0] + self.noise)
                self.x += gain * (measurement - self.x[0])
                self.P -= np.outer(gain, self.P[0])
        self.time = t
        if measurement is not None:
            self.last_seen = t
        return float(self.x[0])
