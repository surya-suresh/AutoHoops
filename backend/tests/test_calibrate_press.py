"""Unpowered tests of the GP1 press calibration session and the shared jog link."""

from contextlib import nullcontext
import csv
import curses
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from backend import servo_calibration as cal
from backend.pico.servo_calibration import Servo
from backend.servo_link import JogLink, pico
from backend.yaw_window import HeldKeys


class PressTests(unittest.TestCase):
    def test_reference_reports_the_blocking_condition(self):
        tags = {"6": [], "7": []}
        item = SimpleNamespace(read_s=1., state={"rig": {"corners_px": tags}})
        feedback = cal.Feedback(axis="press")
        for yaw, lever, ball, reason in [
                (None, None, None, "yaw unresolved"),
                (0., None, None, "Can't verify empty cup"),
                (0., 0., True, "Remove the ball"),
                (0., 3., False, "need 0-1 deg"),
                (0., 1., False, "1/12")]:
            feedback.observe(1., yaw, 1.01, lever, ball)
            self.assertIn(reason, cal.reference_status(item, feedback, 1.01))
            self.assertFalse(feedback.stable())
        del tags["7"]
        self.assertIn("Missing tag(s) 7", cal.reference_status(item, feedback, 1.01))
        self.assertIn("fresh camera", cal.reference_status(item, feedback, 1.2))

    def test_held_keys_are_axis_specific_and_release_to_hold(self):
        keys = HeldKeys("press")
        keys.press("left")
        self.assertEqual(keys.read(), -1)
        keys.press("down")
        for _ in range(20):
            self.assertEqual(keys.read(), curses.KEY_DOWN)
        keys.release("down")
        self.assertEqual(keys.read(), -1)
        keys.press("up")
        self.assertEqual(keys.read(), curses.KEY_UP)
        keys.press("down")
        keys.release("up")
        self.assertEqual(keys.read(), -1)
        keys.blur()
        self.assertEqual(keys.read(), -1)
        keys.press("space")
        self.assertEqual(keys.read(), ord("q"))

    def test_held_motion_matches_yaw_increments_with_one_sided_press_limits(self):
        for sign in (1, -1):
            machine = Mock()
            servo = Servo(machine, False, "press", sign, smooth=True)
            servo.tick(0, "A")
            down, up = ("+", "-") if sign == 1 else ("-", "+")
            for i, key in enumerate(up + down * 130 + "?" * 10 + up * 130, 1):
                servo.tick(i * 20, key)
                if key == "?":
                    self.assertEqual(servo.steps, sign * 111)
            machine.Pin.assert_called_once_with(1)
            pulses = [c.args[0] for c in machine.PWM.return_value.duty_ns.call_args_list]
            self.assertEqual(pulses, [(1500 + sign * n) * 1000 for n in
                                      [*range(112), *range(110, -1, -1)]])
            servo.tick(i * 20 + 350)
            machine.PWM.return_value.duty_ns.assert_called_with(0)

    def test_held_link_uses_matching_pico_profile_and_blocks_extra_travel(self):
        port = Mock()
        with patch("backend.servo_link.ram_program", return_value=nullcontext(port)) as program:
            with pico("dummy", axis="press", sign=-1, smooth=True) as link:
                self.assertTrue(program.call_args.args[1].endswith(b"run(False, 'press', -1, 20, True)\n"))
                port.read_until.side_effect = [f"{-i}\n".encode() for i in range(112)]
                link.request("A")
                with self.assertRaises(ValueError):
                    link.request("+")
                for _ in range(111):
                    link.request("-")
                with self.assertRaises(ValueError):
                    link.request("-")
                self.assertEqual(port.write.call_count, 112)

    def test_held_motion_stops_pressing_at_four_and_returns_before_feedback_loss(self):
        f = cal.Feedback(0., "press", manual=True)
        screen, link = Mock(), Mock()
        args = SimpleNamespace(reverse=False, port="dummy", speed=4.5, smooth=True)
        frames = iter(range(45))

        def feed(stream, feedback, timeout):
            i = next(frames)
            feedback.observe(i / 30, 0., i / 30, 4 if i >= 28 else 0, False if i < 35 else None)

        screen.read.side_effect = ([-1] * 12 + [ord("a")] + [curses.KEY_DOWN] * 19
                                   + [curses.KEY_UP] * 4)
        log = io.StringIO()
        with patch.object(cal, "pico", return_value=nullcontext(link)), \
                patch.object(cal, "read_frame", side_effect=feed), \
                patch.object(cal, "monotonic", side_effect=lambda: f.last or 0), \
                self.assertRaisesRegex(RuntimeError, "empty cup"):
            cal.keyboard(screen, Mock(), f, args, csv.writer(log))
        rows = list(csv.reader(io.StringIO(log.getvalue())))
        pulses = [int(r[5]) for r in rows if r[0] == "command"]
        self.assertEqual(pulses, [1500, 1501, 1502, 1503, 1504, 1505, 1504, 1503, 1502])

    def test_press_defaults_to_held_mode_and_supports_step_fallback(self):
        with TemporaryDirectory() as tmp, patch.object(cal, "OUTPUT", Path(tmp)), \
                patch.object(cal, "jog") as jog:
            for flags, smooth, speed in [([], True, 4.5), (["--speed", "2"], True, 2),
                                         (["--step"], False, 4.5)]:
                with patch("sys.argv", ["tool", "demo", *flags]):
                    cal.main("press")
                args = jog.call_args.args[0]
                self.assertEqual((args.smooth, args.speed), (smooth, speed))

    def test_one_sided_limit_in_both_mounting_directions(self):
        for sign in (-1, 1):
            machine = Mock()
            servo = Servo(machine, False, "press", sign)
            servo.tick(0, "A")
            machine.Pin.assert_called_once_with(1)
            down, up = ("+", "-") if sign == 1 else ("-", "+")
            for i, key in enumerate(up * 10 + down * 35 + up * 40, 1):
                servo.tick(i * 300, key)
                self.assertTrue(0 <= servo.steps * sign <= 20)
            self.assertEqual(servo.steps, 0)
            pulses = [c.args[0] for c in machine.PWM.return_value.duty_ns.call_args_list]
            self.assertEqual(len(pulses), 41)
            self.assertEqual(pulses[20], (1500 + 111 * sign) * 1000)
            self.assertEqual(pulses[-1], 1500000)
            self.assertTrue(all(0 <= (p - 1500000) * sign <= 111000 for p in pulses))
            servo.tick(i * 300 + 350)
            machine.PWM.return_value.duty_ns.assert_called_with(0)

    def test_reject_travel_past_rest_before_usb_write(self):
        port = Mock()
        port.read_until.return_value = b"0\n"
        link = JogLink(port, "press")
        link.request("A")
        with self.assertRaises(ValueError):
            link.request("-")
        port.write.assert_called_once_with(b"A")

    def test_no_mixing_the_saved_yaw_and_press_profiles(self):
        with TemporaryDirectory() as tmp, patch.object(cal, "OUTPUT", Path(tmp)), \
                patch.object(cal, "vision_config", return_value={}), patch.object(cal, "pico") as link, \
                patch("sys.argv", ["tool", "jog", "--port", "dummy"]):
            press = Path(tmp) / "press"
            press.mkdir()
            fingerprint = cal.hashlib.sha256(b"[0, {}]").hexdigest()
            legacy = dict(profile=fingerprint, aligned_us=1500, zero_deg=0)
            (press / "center.json").write_text(json.dumps(legacy))
            with self.assertRaisesRegex(RuntimeError, "original reference"):
                cal.main("press")
            link.assert_not_called()

    def test_live_empty_feedback_required(self):
        f = cal.Feedback(0., "press")
        for i in range(12):
            f.observe(i / 30, -3.36, i / 30, i % 2, False)
        self.assertTrue(f.can_arm(.37))
        self.assertEqual(f.check(.37), 1)
        for yaw, lever, ball in [(None, 0, False), (0, 1, True), (0, 0, None),
                                 (0, None, False), (0, 6, False)]:
            f.observe(.4, yaw, .41, lever, ball)
            with self.assertRaises(RuntimeError):
                f.check(.41)
            self.assertFalse(f.can_arm(.41))

    def test_only_up_down_and_measured_limit(self):
        f = cal.Feedback(0., "press")
        screen, link = Mock(), Mock()
        screen.getmaxyx.return_value = (24, 80)
        args = SimpleNamespace(reverse=True, port="dummy")
        frames = iter(i / 30 for i in range(100))
        def feed(stream, feedback, timeout):
            t = next(frames)
            feedback.observe(t, -3.36, t, 4 if .95 <= t < 1.9 else 0, False)
        keys = {12: ord("a"), 24: curses.KEY_RIGHT, 25: curses.KEY_DOWN,
                40: curses.KEY_DOWN, 52: curses.KEY_UP}
        log = io.StringIO()
        with patch.object(cal, "pico", return_value=nullcontext(link)) as port, \
                patch.object(cal, "read_key", side_effect=[keys.get(i, -1) for i in range(65)] + [ord("q")]), \
                patch.object(cal, "read_frame", side_effect=feed), \
                patch.object(cal, "monotonic", side_effect=lambda: f.last or 0), \
                patch("curses.flushinp"), patch("curses.set_escdelay", create=True):
            cal.keyboard(screen, Mock(), f, args, csv.writer(log))
        port.assert_called_once_with("dummy", axis="press", sign=-1, max_steps=20, smooth=False)
        self.assertEqual([c.args[0] for c in link.request.call_args_list if c.args[0] != "?"],
                         ["A", "-", "+"])
        rows = list(csv.reader(io.StringIO(log.getvalue())))
        self.assertEqual([r[5] for r in rows if r[0] == "command"], ["1500", "1495", "1500"])
        self.assertTrue(any(r[7:9] == ["4", "False"] for r in rows))
