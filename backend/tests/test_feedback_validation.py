"""Measure the simulated servo at spring trip under mounting bias and lag."""
from itertools import product
import math
import os
import unittest

from backend.config import load_config
from backend.replay import Replay
from backend.station import simulated_frame


class FeedbackValidation(unittest.TestCase):
    def test_release_accuracy_across_servo_offsets_and_lag(self):
        cfg = load_config("sim")
        cases = product((-10, 0, 10), (-2, 0, 2), (45, 150))
        if os.getenv("AUTOHOOPS_SWEEP"):
            cases = product(range(-10, 11), [x/4 for x in range(-8, 9)], (45, 65, 85, 105, 125, 150))
        for target, bias, lag in cases:
            with self.subTest(target=target, bias=bias, lag_ms=lag):
                session = Replay(cfg)
                try:
                    angle = self.trip_angle(session, target, bias, lag)
                    self.assertAlmostEqual(angle, target, delta=cfg["yaw"]["fire_tolerance_deg"])
                finally:
                    session.close()

    def trip_angle(self, session, target, bias, lag):
        s = session.station
        device = session.port.device
        ms = 0
        angle = bias
        for i in range(180):
            stop = ms + (26, 33, 41, 36, 30)[i % 5]
            while ms < stop:
                dt = min(5, stop - ms)
                ms += dt
                device.tick(ms)
                if device.yaw.applied is None:
                    continue
                cmd = s.yaw.mapping.angle(device.yaw.applied)
                angle += (cmd + bias - angle) * (1 - math.exp(-dt / lag))
                depth = (device.applied - s.stroke.rest) / (s.stroke.fire - s.stroke.rest)
                if depth >= .8:
                    self.assertEqual(s.shots, 1)
                    return angle
            item = simulated_frame(ms / 1000, i, angle + .06 * math.sin(i * 1.5))
            item.state["rig"]["hoop_offset_m"] = -.23 * math.tan(math.radians(target))
            item.state["launcher"]["ball_in_cup"] = True
            session.sample(item, "a" if not i else None)
        self.fail("No spring trip")
