"""GP1 operator marks label the acknowledged command without moving the servo."""
from contextlib import nullcontext, redirect_stdout
import csv
import curses
import io
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from backend.calibration import jog as cal
from backend.press_marks import review
from backend.calibration.window import HeldKeys


class MarkTests(unittest.TestCase):
    def test_live_jog_saves_images_by_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cal, "OUTPUT", Path(tmp)), \
                patch.object(cal, "jog") as jog, patch.object(cal, "vision_config", return_value={}), \
                patch.object(cal, "vision_module") as vision, patch.object(cal, "LiveVision"):
            import hashlib
            import json
            folder = Path(tmp) / "press"
            folder.mkdir()
            profile = hashlib.sha256(b"[0, {}]").hexdigest()
            (folder / "center.json").write_text(json.dumps(dict(
                axis="press", profile=profile, zero_deg=0., aligned_us=1500)))
            vision.return_value.open_source.return_value = (Mock(), None)
            for flags, expected in [([], True), (["--no-snapshots"], False)]:
                with patch("sys.argv", ["tool", "jog", "--port", "dummy", *flags]):
                    cal.main("press")
                self.assertIs(jog.call_args.args[0].snapshots, expected)

    def test_marks_are_press_only_one_shot_and_stop_has_priority(self):
        yaw = HeldKeys()
        yaw.press("1")
        self.assertEqual(yaw.read(), -1)
        keys = HeldKeys("press")
        keys.press("1")
        self.assertEqual(keys.read(), ord("1"))
        keys.press("1")
        self.assertEqual(keys.read(), -1)
        keys.release("1")
        keys.press("down")
        keys.press("2")
        self.assertEqual(keys.read(), -1)
        keys.blur()
        keys.press("3")
        keys.press("space")
        self.assertEqual(keys.read(), ord("q"))

    def test_capture_reverse_marks_and_images_without_extra_usb_commands(self):
        args = SimpleNamespace(axis="press", smooth=True, reverse=True, speed=4.5,
                               port="mock", snapshots=True)
        screen, link = Mock(), Mock()
        keys = {1: ord("1"), 12: ord("a"), 16: ord("1"), 17: ord("1"),
                25: curses.KEY_DOWN, 30: ord("2"), 35: curses.KEY_DOWN,
                39: ord("3"), 43: curses.KEY_UP, 44: curses.KEY_UP, 50: ord("1")}
        screen.read.side_effect = [keys.get(i, -1) for i in range(55)] + [ord("q")]
        clock = [0.]
        frame = np.zeros((16, 16, 3), dtype=np.uint8)

        def read(stream, feedback, timeout):
            t = clock[0]
            frame[:] = round(30 * t)
            feedback.observe(t, 0., t, 0., False)
            clock[0] += 1/30
            return SimpleNamespace(image=frame)

        with tempfile.TemporaryDirectory() as tmp, patch.object(cal, "OUTPUT", Path(tmp)), \
                patch.object(cal, "pico", return_value=nullcontext(link)), \
                patch("backend.calibration.window.JogWindow", return_value=screen), \
                patch.object(cal, "read_frame", side_effect=read), \
                patch.object(cal, "monotonic", side_effect=lambda: clock[0]), redirect_stdout(io.StringIO()):
            folder = Path(tmp) / "press"
            folder.mkdir()
            cal.jog(args, Mock(), 0.)
            path, = folder.glob("*.csv")
            with path.open() as file:
                marks = [r for r in csv.DictReader(file) if r["event"] == "mark"]
            self.assertEqual([(r["position"], r["pulse_us"], r["approach"]) for r in marks],
                             [("rest", "1500", "arm"), ("preload", "1499", "down"),
                              ("fire", "1498", "down"), ("rest", "1500", "up")])
            for row, index in zip(marks, [16, 30, 39, 50]):
                self.assertAlmostEqual(float(row["frame_s"]), index / 30)
                self.assertGreater(float(row["hold_s"]), 0)
                self.assertEqual(cv2.imread(str(folder / row["snapshot"])).mean(), index)
            self.assertIn("50.0%", review(path))
            self.assertIn("preload to fire -1 µs", review(path))
            self.assertEqual([c.args[0] for c in link.request.call_args_list if c.args[0] != "?"],
                             ["A", "-", "-", "+", "+"])

    def test_review_flags_missing_and_overlapping_ranges(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "demo.csv"
            partial = "event,position,pulse_us\nmark,rest,1500\nmark,preload,1510\n"
            path.write_text(partial)
            self.assertIn("Incomplete", review(path))
            path.write_text(partial + "mark,fire,1520\nmark,preload,1521\n")
            self.assertIn("overlap", review(path))
            self.assertNotIn("%", review(path))
