"""Yaw control and dwell behavior."""
import unittest

from backend.config import load_config
from backend.aim.pid import YawPID


class PIDTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config("physical")
        self.pid = YawPID(cfg["pid"], cfg["yaw"])

    def test_sim_rate_filter(self):
        cfg = load_config("sim")
        pid = YawPID(cfg["pid"], cfg["yaw"])
        pid.step(4, 0, 0)
        pid.step(4, 1, .1)
        self.assertAlmostEqual(pid.d, -.008 / (.1 + .03))

    def test_variable_dt_ratelimit_and_antiwindup(self):
        p = self.pid
        self.assertEqual(p.step(30, 0, 0), 0)
        self.assertAlmostEqual(p.step(30, 0, .01), 1.2)
        self.assertAlmostEqual(p.step(30, 0, .06), 7.2)
        for i in range(1, 31):
            self.assertLessEqual(p.step(30, 0, .06 + i / 30), 30)
        self.assertEqual(p.i, 0)
        self.assertAlmostEqual(p.step(-30, 0, 1.11), 24)
        self.assertEqual(p.d, 0)  # no derivative kick on a new reference
        with self.assertRaises(ValueError):
            p.step(0, 0, 1.11)

    def test_absolute_setpoint_with_pid_correction(self):
        p = self.pid
        p.step(4, 0, 0)
        out = p.step(4, 1, .1)
        self.assertAlmostEqual(p.p, 3 * .28)
        self.assertAlmostEqual(p.i, 3 * .1 * .65)
        self.assertAlmostEqual(p.d, -.008 / (.1 + .06))
        self.assertAlmostEqual(out, 4 + p.p + p.i + p.d)
        for i in range(2, 30):
            p.step(4, 1, i / 10)
        self.assertEqual(p.i, 3)
        p.reset()
        self.assertIsNone(p.command)
        self.assertEqual((p.i, p.d), (0, 0))

    def test_dwell_holds_command_but_rechecks_reference(self):
        p = self.pid
        for t, measured in [(0, 0), (.03, .2), (.07, -.25), (.09, .1)]:
            self.assertEqual(p.step(0, measured, t), 0)
        self.assertTrue(p.settled)
        p.step(4, .1, .11)
        self.assertFalse(p.settled)

    def test_traversing_tolerance_does_not_count_as_settled(self):
        p = self.pid
        for t, measured in [(0, 2), (.1, 7.1), (.15, 8), (.2, 8.8)]:
            p.step(8, measured, t)
            self.assertFalse(p.settled)
        for i in range(1, 11):
            p.step(8, 8, .2 + i / 30)
        self.assertTrue(p.settled)
