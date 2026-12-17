"""Mounted calibration without USB, camera or a GUI."""
from contextlib import nullcontext
import csv
import curses
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from backend.calibration import jog as cal
from backend.pico.servo_calibration import Servo
from backend.calibration.link import JogLink
from backend.calibration.window import HeldKeys


class HeldCalibrationTests(unittest.TestCase):
    def test_full_press_range_both_directions_and_watchdog(self):
        machine, port = Mock(), Mock()
        servo = Servo(machine, False, "press", smooth=True, full_range=True)
        link = JogLink(port, "press", smooth=True, full_range=True)
        now = 0
        for sequence, endpoint in [("A" + "-" * 1000, 500), ("+" * 2000, 2500)]:
            for key in sequence:
                now += 20
                servo.tick(now, key)
                port.read_until.return_value = f"{servo.steps}\n".encode()
                link.request(key)
            with self.assertRaises(ValueError):
                link.request(sequence[-1])
            now += 20
            servo.tick(now, sequence[-1])
            self.assertEqual(servo.steps, endpoint - 1500)
            machine.PWM.return_value.duty_ns.assert_called_with(endpoint * 1000)
        machine.Pin.assert_called_once_with(1)
        servo.tick(now + 350)
        machine.PWM.return_value.duty_ns.assert_called_with(0)
        for axis, smooth in [("press", False), ("yaw", True)]:
            with self.assertRaises(ValueError):
                Servo(Mock(), False, axis, smooth=smooth, full_range=True)

    def test_full_press_allows_loaded_cup_but_requires_fresh_frames(self):
        feedback = cal.Feedback(0, "press", full_range=True)
        for i in range(12):
            self.assertFalse(feedback.can_arm(i / 30))
            feedback.observe(i / 30, 0, i / 30, 3, True)
        self.assertTrue(feedback.can_arm(.4))
        feedback.observe(.4, 0, .4, 7, True)
        self.assertEqual(feedback.check(.4), 7)
        feedback.observe(.45, None, .45)
        self.assertIsNone(feedback.check(.45))
        with self.assertRaisesRegex(RuntimeError, "Camera"):
            feedback.check(.65)
        feedback.observe(.7, 0, .7, 0, True)
        self.assertEqual(feedback.check(.7), 0)
        self.assertFalse(feedback.can_arm(.7))  # gap resets the fresh frame count
        standard = cal.Feedback(0, "press")
        for i in range(12):
            standard.observe(i / 30, 0, i / 30, 0, True)
        self.assertFalse(standard.can_arm(.4))
        with self.assertRaisesRegex(RuntimeError, "empty cup"):
            standard.check(.4)

    def test_hold_until_watchdog_and_acknowledge_absolute_offset(self):
        for axis, sign, start in [("press", -1, 1493), ("press", 1, 1507), ("yaw", 1, 1460)]:
            machine, port = Mock(), Mock()
            servo = Servo(machine, False, axis, sign, smooth=True, start_us=start)
            link = JogLink(port, axis, sign, smooth=True, start_us=start)
            for i, key in enumerate(["A", "+" if sign > 0 else "-"] + ["?"] * 40):
                servo.tick(i * 75, key)
                port.read_until.return_value = f"{servo.steps}\n".encode()
                link.request(key)
            pwm = machine.PWM.return_value.duty_ns
            self.assertEqual([c.args[0] for c in pwm.call_args_list],
                             [1000 * start, 1000 * (start + sign)])
            servo.tick(i * 75 + 350)
            pwm.assert_called_with(0)

    def test_reject_unsafe_start_before_output(self):
        for axis, start in [("press", 1499), ("press", 1612), ("yaw", 2501), ("yaw", 499)]:
            with self.assertRaises(ValueError):
                Servo(Mock(), False, axis, smooth=True, start_us=start)
            with self.assertRaises(ValueError):
                JogLink(Mock(), axis, smooth=True, start_us=start)

    def test_save_while_holding_and_restore(self):
        for axis, arrow in [("press", curses.KEY_DOWN), ("yaw", curses.KEY_LEFT)]:
            keys = HeldKeys(axis)
            keys.press("c")
            self.assertEqual(keys.read(), ord("c"))
            self.assertEqual(keys.read(), -1)
            screen, link = Mock(), Mock()
            args = SimpleNamespace(smooth=True, speed=4.5, reverse=True, port="mock",
                                   start_us=1499, profile=hashlib.sha256(b"[0, {}]").hexdigest())
            events = {0: ord("c"), 14: ord("a"), 30: arrow, 34: ord("c"), 48: ord("c")}
            screen.read.side_effect = [events.get(i, -1) for i in range(50)] + [ord("q")]
            clock = [0.]

            def read(stream, feedback, timeout):
                clock[0] += 1/30
                feedback.observe(clock[0], 2., clock[0], 0., False)

            with tempfile.TemporaryDirectory() as tmp, patch.object(cal, "OUTPUT", Path(tmp)), \
                    patch.object(cal, "read_frame", side_effect=read), \
                    patch.object(cal, "monotonic", side_effect=lambda: clock[0]), \
                    patch.object(cal, "pico", return_value=nullcontext(link)):
                folder = Path(tmp) / axis
                folder.mkdir()
                log = io.StringIO()
                cal.keyboard(screen, Mock(), cal.Feedback(0., axis, manual=True), args, csv.writer(log))
                self.assertEqual([c.args[0] for c in link.request.call_args_list if c.args[0] != "?"],
                                 ["A", "-"])
                marks = [r for r in csv.reader(io.StringIO(log.getvalue())) if r[0] in ("mark", "center")]
                self.assertEqual([r[5] for r in marks], ["1498"])
                held = json.loads((folder / "held.json").read_text())
                self.assertEqual(held["measured_deg"], 0 if axis == "press" else 2)
                ref = dict(axis=axis, profile=args.profile, zero_deg=0.)
                (folder / "center.json").write_text(json.dumps(ref))
                with patch("sys.argv", ["tool", "jog", "--port", "mock", "--use-held"]), \
                        patch.object(cal, "vision_config", return_value={}), \
                        patch.object(cal, "vision_module") as vision, patch.object(cal, "LiveVision"), \
                        patch.object(cal, "jog") as jog:
                    vision.return_value.open_source.return_value = (Mock(), None)
                    cal.main(axis)
                    restored = jog.call_args.args[0]
                    self.assertEqual((restored.start_us, restored.reverse), (1498, True))
                    self.assertEqual(json.loads((folder / "center.json").read_text()), ref)
