"""Exercise manual yaw without hardware."""
import curses
import unittest
from unittest.mock import Mock
from backend.pico.servo_calibration import Servo
from backend.calibration.jog import Feedback
from backend.calibration.window import HeldKeys


class ManualTests(unittest.TestCase):
    def test_release_focus_and_opposing_arrows(self):
        keys = HeldKeys()
        keys.press("left")
        for _ in range(100):
            self.assertEqual(keys.read(), curses.KEY_LEFT)
        keys.release("left")
        self.assertEqual(keys.read(), -1)
        keys.press("right")
        self.assertEqual(keys.read(), curses.KEY_RIGHT)
        keys.blur()
        self.assertEqual(keys.read(), -1)
        keys.press("left")
        keys.press("right")
        self.assertEqual(keys.read(), -1)
        keys.press("space")
        self.assertEqual(keys.read(), ord("q"))

    def test_fine_ramp_across_old_limits_hold_reverse_watchdog(self):
        machine = Mock()
        s = Servo(machine, False, smooth=True)
        s.tick(0, "A")
        for i in range(1, 1021):
            s.tick(20 * i, "+")
        self.assertEqual(s.steps, 1000)
        s.tick(20460, "?")
        self.assertEqual(s.steps, 1000)
        for i in range(1, 2021):
            s.tick(20460 + i * 20, "-")
        self.assertEqual(s.steps, -1000)
        calls = [item.args[0] for item in machine.PWM.return_value.duty_ns.call_args_list]
        self.assertEqual((min(calls), max(calls)), (500000, 2500000))
        self.assertTrue(all(abs(a-b) == 1000 for a,b in zip(calls,calls[1:])))
        s.tick(61300)
        machine.PWM.return_value.duty_ns.assert_called_with(0)
        machine.Pin.assert_called_once_with(0)
        for axis in ("yaw", "press"):
            with self.assertRaises(ValueError):
                Servo(machine, True, axis, smooth=True)

    def test_manual_angles_telemetry_only(self):
        feedback = Feedback(-3.36, "yaw", 1.85, manual=True)
        feedback.observe(.1, 25., .11)
        self.assertTrue(feedback.can_arm(.11))
        self.assertAlmostEqual(feedback.check(.11), 23.15)
        feedback.observe(.15, None, .16)
        self.assertIsNone(feedback.check(.16))
        with self.assertRaises(RuntimeError):
            feedback.check(.4)
