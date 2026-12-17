"""Unpowered checks for the GP0-only keyboard calibration tool."""
import csv
from contextlib import nullcontext, redirect_stdout
import curses
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from backend import servo_calibration as cal
from backend.pico import servo_calibration as device
from backend.stream import Observation
from backend.servo_link import JogLink, pico


class PicoYawTests(unittest.TestCase):
    def setUp(self):
        self.machine = Mock()
        self.yaw = device.Servo(self.machine, False)
        self.out = self.machine.PWM.return_value.duty_ns

    def test_only_gp0_and_bounded_even_with_runaway_host(self):
        self.yaw.tick(1, "?")
        self.machine.Pin.assert_not_called()
        self.yaw.tick(2, "A")
        self.machine.Pin.assert_called_once_with(0)
        self.machine.PWM.assert_called_once_with(self.machine.Pin.return_value, freq=50, duty_ns=0)
        self.out.assert_called_once_with(1500000)
        for i, key in enumerate("+" * 100 + "-" * 100, start=1):
            self.yaw.tick(i * 300, key)
        pulses = [c.args[0] for c in self.out.call_args_list]
        self.assertEqual((min(pulses), max(pulses)), (1389000, 1611000))
        self.assertLessEqual(max(abs(p - 1500000) for p in pulses) * .18 / 2000, 10)
        self.assertEqual(len(pulses), 61)
        self.assertEqual(self.yaw.steps, -20)
        self.machine.Pin.assert_called_once_with(0)
        self.yaw.tick(60001, "X")
        self.out.assert_called_with(0)
        with self.assertRaises(ValueError):
            device.pulse_us(-21)

    def test_no_pwm_before_arm_no_rearm_and_watchdog_cannot_be_revived(self):
        self.yaw.tick(0, "+")
        self.yaw.tick(1, "A")
        self.machine.Pin.assert_not_called()
        for command in ("A", "X", "P", "!", "", None):
            yaw = device.Servo(self.machine, False)
            yaw.tick(0, "A")
            yaw.tick(50, "+")
            self.assertEqual(yaw.steps, 0)
            yaw.tick(300, "-")
            self.assertEqual(yaw.steps, -1)
            yaw.tick(650 if command is None else 301, command)
            yaw.tick(651, "A")
            self.assertTrue(yaw.stopped)
            self.out.assert_called_with(0)

    def test_alignment_never_accepts_steps_and_times_out_even_with_heartbeats(self):
        for keys in ("+", "-", "?" * 10):
            yaw = device.Servo(self.machine, True)
            self.out.reset_mock()
            yaw.tick(0, "A")
            for i, key in enumerate(keys, start=1):
                yaw.tick(i * 200, key)
            self.assertTrue(yaw.stopped)
            self.assertEqual(self.out.call_args_list, [call(1500000), call(0)])

    def test_idle_repl_upload_and_stop_even_on_error(self):
        with patch("serial.Serial") as factory, patch("backend.servo_link.time.sleep"):
            port = factory.return_value.__enter__.return_value
            port.read.return_value = b"OK"
            port.read_until.side_effect = [b"raw REPL; CTRL-B to exit\r\n>", b"YAW READY\r\n",
                                           b"0\r\n", b"1\r\n", b"", b"YAW STOPPED\r\n\x04\x04>"]
            with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                with pico("dummy") as link:
                    link.request("A")
                    link.request("+")
                    link.request("?")
            data = b"".join(c.args[0] for c in port.write.call_args_list)
            self.assertTrue(data.startswith(b"\x01"))
            self.assertTrue(data.endswith(b"run(False, 'yaw', 1, 20, False)\n\x04A+?X\x02"))
            self.assertNotIn(b"\x03", data)

    def test_busy_board_receives_no_code_and_bad_ack_is_rejected(self):
        with patch("serial.Serial") as factory:
            port = factory.return_value.__enter__.return_value
            port.read_until.return_value = b"AH1"
            with self.assertRaisesRegex(RuntimeError, "idle"):
                with pico("dummy"):
                    self.fail("should never handshake")
            port.write.assert_called_once_with(b"\x01")
        port = Mock()
        port.read_until.return_value = b"20\n"
        link = JogLink(port)
        with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
            link.request("A")
        self.assertIsNone(link.steps)


class CameraYawTests(unittest.TestCase):
    def test_measured_neutral_preserves_original_limits(self):
        f = cal.Feedback(-3.36, "yaw", 1.85)
        for i in range(12):
            f.observe(i / 30, 1.52, i / 30)
        self.assertTrue(f.can_arm(.4))
        self.assertAlmostEqual(f.check(.4), -.33)
        self.assertEqual(f.max_steps, 8)
        self.assertFalse(cal.step_allowed(8, 1, 2, f.max_steps))
        servo = device.Servo(Mock(), False, max_steps=f.max_steps)
        servo.tick(0, "A")
        for n in range(1, 18):
            servo.tick(n * 300, "+")
        self.assertEqual(servo.steps, 8)
        f.observe(.42, 5.5, .42)
        self.assertFalse(cal.step_allowed(5, 1, f.travel(f.check(.42)), f.max_steps))
        for angle in [6.2, -8]:
            f.observe(.5, angle, .5)
            with self.assertRaisesRegex(RuntimeError, "cutoff"):
                f.check(.5)
        with self.assertRaises(ValueError):
            cal.Feedback(-3.36, "yaw", 6.)
        with self.assertRaises(ValueError):
            device.Servo(Mock(), False, max_steps=21)

    def test_original_center_stability_freshness_and_trips(self):
        f = cal.Feedback(-3.36)
        for i in range(12):
            f.observe(i / 30, -3.36 + .05 * (i % 2), i / 30)
        self.assertTrue(f.can_arm(.37))
        self.assertAlmostEqual(f.check(.37), .05)
        self.assertFalse(f.can_arm(.55))
        with self.assertRaisesRegex(RuntimeError, "fresh"):
            f.check(.55)
        for bad in [None, float("nan"), float("inf"), -3.36 + 9.6, -3.36 - 9.6]:
            f.observe(.6, bad, .61)
            with self.assertRaises(RuntimeError):
                f.check(.61)
        for i in range(12):
            f.observe(1 + i / 30, -2., 1 + i / 30)
        self.assertFalse(f.can_arm(1.37))
        self.assertEqual(f.zero, -3.36)

    def test_no_bypass_around_bounds_in_either_direction(self):
        for d in (-1, 1):
            self.assertFalse(cal.step_allowed(d * 20, d, 0))
            self.assertFalse(cal.step_allowed(d * 16, d, -8.5))
            self.assertTrue(cal.step_allowed(d * 16, -d, 8.5))
            self.assertTrue(cal.step_allowed(d * 19, d, 8.4))

    def test_reference_requires_live_marker_yaw_and_cannot_be_overwritten(self):
        stream = Mock()
        def frame(yaw):
            return Observation(1, 0, cal.monotonic(), None,
                               dict(launcher=dict(marker_yaw_deg=yaw, yaw_deg=44)))
        readings = iter([None] + [-3.36] * 12 + [5] * 12)
        stream.observations.take.side_effect = lambda timeout: frame(next(readings))
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            path = Path(tmp) / "center.json"
            cal.record_center(stream, path, "abc")
            with self.assertRaises(FileExistsError):
                cal.record_center(stream, path, "abc")
            self.assertEqual(json.loads(path.read_text()), dict(zero_deg=-3.36, profile="abc", axis="yaw"))

    def test_user_must_confirm_detachment_and_alignment_before_usb(self):
        with TemporaryDirectory() as tmp, patch.object(cal, "pico") as open_port, \
                patch.object(cal, "OUTPUT", Path(tmp)), patch("builtins.input", return_value=""), \
                redirect_stdout(io.StringIO()):
            path = Path(tmp) / "center.json"
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                cal.align_detached("dummy", path, {})
            with patch("sys.argv", ["tool", "jog", "--port", "dummy"]):
                with self.assertRaisesRegex(RuntimeError, "reference"):
                    cal.main()
            open_port.assert_not_called()

    def test_key_repeat_and_emergency_stop_priority(self):
        screen = Mock()
        screen.getch.side_effect = [curses.KEY_LEFT] * 50 + [-1, curses.KEY_RIGHT, ord(" "), -1]
        self.assertEqual(cal.read_key(screen), curses.KEY_LEFT)
        self.assertEqual(cal.read_key(screen), ord(" "))

    def test_keyboard_reversed_idle_step_rate_and_missing_tag(self):
        screen = Mock()
        screen.getmaxyx.return_value = (24, 80)
        screen.getch.side_effect = ([-1] * 12 + [ord("a"), -1] + [-1] * 12 +
                                   [curses.KEY_LEFT, -1, curses.KEY_LEFT, -1, -1])
        link = Mock()
        stream = Mock()
        times = iter(i / 30 for i in range(100))
        def advance(stream, feedback, timeout):
            t = next(times)
            feedback.observe(t, -3.36 if t < .9 else None, t)
        f = cal.Feedback(-3.36)
        args = SimpleNamespace(port="dummy", reverse=True)
        with patch.object(cal, "pico", return_value=nullcontext(link)), \
                patch.object(cal, "read_frame", side_effect=advance), \
                patch.object(cal, "monotonic", side_effect=lambda: f.last or 0), \
                patch("curses.flushinp"), patch("curses.set_escdelay", create=True):
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                cal.keyboard(screen, stream, f, args, csv.writer(io.StringIO()))
        commands = [c.args[0] for c in link.request.call_args_list if c.args[0] != "?"]
        self.assertEqual(commands, ["A", "-"])


if __name__ == "__main__":
    unittest.main()
