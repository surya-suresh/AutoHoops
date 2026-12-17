"""Exercise the preload and cancellation paths without any hardware access."""
from types import SimpleNamespace
import unittest

from backend.ah1.pico.controller import ARM_LIMIT_MS, HOLD_LIMIT_MS, MAX_AGE_MS, SETTLE_MS
from backend.ah1.pico.hardware import PWMServos
from backend.ah1.transport import DryRun


class PreloadTests(unittest.TestCase):
    def test_no_press_without_preload_or_before_settle(self):
        link = DryRun()
        link.advance(0)
        self.assertEqual(link.send("PRESS", 0, 0), "rejected")
        self.assertFalse(link.driver.enabled)
        ticket = link.wire.accept("Q", 0).split()[1]
        self.assertEqual(link.wire.accept(f"AH1 {ticket} ARM 0 0", 0),
                         f"ACK {ticket} rejected")
        self.assertFalse(link.driver.enabled)
        link.send("PRELOAD", 0, 0)
        link.advance(.24)
        self.assertEqual(link.send("TRACK", 0, 0), "tracking")
        link.advance((240 + SETTLE_MS - 1) / 1000)
        self.assertEqual(link.send("PRESS", 0, 0), "moving")
        link.advance(.45)
        self.assertEqual(link.status(), "tracking")
        self.assertEqual(link.game.depth, .6)
        self.assertEqual(link.send("PRESS", 0, 0), "pressing")
        link.advance(.61)
        self.assertEqual(link.status(), "returning")
        link.advance(.9)
        self.assertEqual(link.status(), "idle")
        self.assertEqual(sum(d == 1 for _, d in link.driver.samples), 1)

    def test_preload_preserves_measured_yaw_and_reverses_on_cancel(self):
        for ms in (5, 80, 180, 240, 270):
            with self.subTest(ms=ms):
                link = DryRun()
                link.advance(0)
                link.send("PRELOAD", -765, 0)
                link.advance(ms / 1000)
                before = link.game.depth
                self.assertAlmostEqual(before, min(ms / 400, .60))
                link.stop()
                link.advance(.6)
                self.assertEqual(link.status(), "idle")
                self.assertFalse(link.driver.enabled)
                self.assertEqual(link.game.depth, 0)
                self.assertEqual(max(d for _, d in link.driver.samples), before)
                self.assertTrue(all(y == -7.65 for y, _ in link.driver.samples))

    def test_no_downstroke_after_early_press_stale_command_or_stream_loss(self):
        for cause in ("early", "stale", "watchdog"):
            with self.subTest(cause=cause):
                link = DryRun(down_ms=1000)
                link.advance(0)
                link.send("PRELOAD", 0, 0)
                link.advance(.15)
                if cause == "early":
                    self.assertEqual(link.send("PRESS", 0, 0), "rejected")
                elif cause == "stale":
                    self.assertEqual(link.send("TRACK", 0, MAX_AGE_MS + 1), "rejected")
                link.advance(.8)
                self.assertEqual(link.status(), "idle")
                self.assertLess(max(d for _, d in link.driver.samples), .6)
                self.assertFalse(link.driver.enabled)

    def test_frequent_track_cannot_extend_either_deadline(self):
        for down, hold, expiry in [(400, 500, 740), (1500, HOLD_LIMIT_MS, ARM_LIMIT_MS)]:
            with self.subTest(expiry=expiry):
                link = DryRun(down_ms=down, max_hold_ms=hold)
                link.advance(0)
                link.send("PRELOAD", 0, 0)
                for t in range(100, expiry, 100):
                    link.advance(t / 1000)
                    self.assertIn(link.send("TRACK", 0, 0), ("preloading", "tracking"))
                link.advance((expiry - 1) / 1000)
                self.assertEqual(link.status(), "tracking")
                link.advance(expiry / 1000)
                self.assertEqual(link.status(), "returning")
                self.assertEqual(link.send("PRESS", 0, 0), "rejected")
                link.advance(expiry / 1000 + .5)
                self.assertFalse(link.driver.enabled)
                self.assertEqual(max(d for _, d in link.driver.samples), .6)

    def test_invalid_settings_block_preload(self):
        for depth in (0, 1, -1, float("nan")):
            with self.assertRaises(ValueError):
                DryRun(preload_depth=depth)
        for limit in (0, -1, HOLD_LIMIT_MS + 1):
            with self.assertRaises(ValueError):
                DryRun(max_hold_ms=limit)


class FakeBoard:
    Pin = int

    class PWM:
        def __init__(self, pin, freq, duty_ns):
            self.value = duty_ns

        def duty_ns(self, value):
            self.value = value


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(YAW_PIN=2, PRESS_PIN=4, PWM_HZ=50,
                                   YAW_US=(1750, 1500, 1200), PRESS_US=(1000, 1450, 2000),
                                   PRELOAD_DEPTH=.60, PRELOAD_VERIFIED=True)

    def test_requires_verification_and_calibrated_interior_point(self):
        self.cfg.PRELOAD_VERIFIED = False
        with self.assertRaises(ValueError):
            PWMServos.from_settings(FakeBoard, self.cfg, 30)
        self.cfg.PRELOAD_VERIFIED = True
        for pulses in (None, (1200, 1500), (1200, 1200, 1500), (1200, 1700, 1500)):
            self.cfg.PRESS_US = pulses
            with self.assertRaises(ValueError):
                PWMServos.from_settings(FakeBoard, self.cfg, 30)

    def test_independent_piecewise_calibration_and_reverse(self):
        for pulses in ((1000, 1450, 2000), (1700, 1400, 1200)):
            self.cfg.PRESS_US = pulses
            rest, hold, down = pulses
            driver = PWMServos.from_settings(FakeBoard, self.cfg, 30)
            for depth, expected in [(0, rest), (.3, (rest + hold) / 2), (.6, hold),
                                    (.8, (hold + down) / 2), (1, down)]:
                driver.write(0, depth)
                self.assertEqual(driver.press.value, expected * 1000)
            driver.off()
            self.assertEqual(driver.yaw.value, 0)
            self.assertEqual(driver.press.value, 0)
