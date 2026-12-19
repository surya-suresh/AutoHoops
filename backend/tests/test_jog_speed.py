"""Exercise fast held arrows and the same command codec used over USB."""
import csv
import curses
import io
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

from backend.calibration import jog as cal
from backend.pico.servo_calibration import CommandReader, Servo, movement
from backend.calibration.link import JogLink


class SpeedTests(unittest.TestCase):
    def test_held_motion_in_both_directions(self):
        for axis in ("yaw", "press"):
            for speed in (10, 20, 45, 60, 100, 200):
                ramp = cal.HeldRamp(speed)
                options = dict(axis=axis, smooth=True, full_range=axis == "press")
                machine, port = Mock(), Mock()
                servo = Servo(machine, False, **options)
                link = JogLink(port, **options)
                now = 0
                reader = CommandReader()

                def send(key):
                    for char in key[:-1]:
                        self.assertIsNone(reader.feed(char))
                    servo.tick(now, reader.feed(key[-1]))
                    port.read_until.return_value = f"{servo.steps}\n".encode()
                    link.request(key)
                    self.assertEqual(servo.steps, link.steps)

                send("A")
                for direction, alphabet in [(1, cal.POSITIVE), (-1, cal.NEGATIVE)]:
                    start = servo.steps
                    for i in range(13):
                        now += 20
                        amount = ramp.advance(now / 1000, direction)
                        self.assertGreater(amount, 0)
                        send(alphabet[amount - 1])
                    travel = (servo.steps - start) * cal.SMOOTH_DEG_PER_US
                    self.assertAlmostEqual(travel, direction * speed * .24, delta=.1)
                    before = servo.steps
                    now += 75
                    send("?")
                    self.assertEqual(servo.steps, before)
                self.assertLessEqual(abs(servo.steps), 1)
                servo.tick(now + 350)
                machine.PWM.return_value.duty_ns.assert_called_with(0)

    def test_keyboard_to_csv_with_loaded_cup(self):
        for speed in (10, 20, 60, 100, 200):
            now = 0
            screen, link = Mock(), Mock()
            args = SimpleNamespace(speed=speed, reverse=False, smooth=True, port="mock")
            output = io.StringIO()

            def read(stream, feedback, timeout):
                nonlocal now
                now += 2
                if now % 32 == 0:
                    feedback.observe(now / 1000, 0, now / 1000, None, True)

            hold_ms = 400 if speed > 60 else 1000

            def key():
                if now == 500:
                    return ord("a")
                if 1000 <= now < 1000 + hold_ms:
                    return curses.KEY_DOWN
                if 2500 <= now < 2500 + hold_ms:
                    return curses.KEY_UP
                return ord("q") if now >= 4000 else -1

            screen.read.side_effect = key
            with patch.object(cal, "pico", return_value=nullcontext(link)), \
                    patch.object(cal, "read_frame", side_effect=read), \
                    patch.object(cal, "monotonic", side_effect=lambda: now / 1000):
                cal.keyboard(screen, Mock(), cal.Feedback(0, "press", full_range=True),
                             args, csv.writer(output))
            pulses = [int(r[5]) for r in csv.reader(io.StringIO(output.getvalue())) if r[0] == "command"]
            self.assertAlmostEqual((max(pulses) - 1500) * .09, speed * hold_ms / 1000, delta=speed * .025)
            self.assertAlmostEqual(pulses[-1], 1500, delta=1)

    def test_extended_commands_and_partial_write_watchdog(self):
        reader = CommandReader()
        for sign, alphabet in [(1, cal.POSITIVE), (-1, cal.NEGATIVE)]:
            for amount, command in enumerate(alphabet, 1):
                replies = [reader.feed(c) for c in command]
                self.assertTrue(all(r is None for r in replies[:-1]))
                self.assertEqual(movement(replies[-1], True, "press", True), sign * amount)
        self.assertEqual(movement(">68", True, "press", True), 0)
        machine = Mock()
        servo = Servo(machine, False, "press", smooth=True, full_range=True)
        servo.tick(0, "A")
        servo.tick(50, reader.feed(">"))
        servo.tick(100, reader.feed("6"))
        servo.tick(350)
        self.assertEqual(servo.steps, 0)
        machine.PWM.return_value.duty_ns.assert_called_with(0)
        self.assertEqual(reader.feed("X"), "X")

    def test_speed_ceiling(self):
        for axis, flags in [("press", ["--full-range"]), ("yaw", [])]:
            with patch("sys.argv", ["jog", "demo", *flags, "--speed", "200"]), patch.object(cal, "jog") as jog:
                cal.main(axis)
                self.assertEqual(jog.call_args.args[0].speed, 200)
            with patch("sys.argv", ["jog", "demo", *flags, "--speed", "201"]), \
                    patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                cal.main(axis)

    def test_no_burst_on_stall_release_or_reversal(self):
        ramp = cal.HeldRamp(60)
        self.assertEqual(ramp.advance(0, 1), 1)
        self.assertEqual(ramp.advance(.01, 1), 0)
        self.assertLessEqual(ramp.advance(.3, 1), 20)
        self.assertEqual(ramp.advance(.32, -1), 1)
        ramp.previous = None
        self.assertEqual(ramp.advance(10, -1), 1)

    def test_reserved_keys_limits_and_limited_press(self):
        for key in "AX?":
            self.assertEqual(movement(key, True, "press", True), 0)
        for key in (cal.POSITIVE[-1], cal.NEGATIVE[-1]):
            self.assertEqual(movement(key, True, "press", False), 0)
            self.assertEqual(movement(key, False, "yaw", False), 0)
        port = Mock()
        link = JogLink(port, "press", smooth=True, start_us=2495, full_range=True)
        port.read_until.return_value = b"995\n"
        link.request("A")
        with self.assertRaises(ValueError):
            link.request(cal.POSITIVE[-1])
        port.write.assert_called_once_with(b"A")
