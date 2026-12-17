"""Independent camera feedback tests driven by mock servo outputs."""
import math
from itertools import product
import unittest

from backend.config import load_config
from backend.ah1.game import GameController
from backend.ah1.transport import DryRun


class Tabletop:
    """First-order positional servo with a mounting offset the controller cannot see."""

    def __init__(self, bias_deg, lag_ms):
        self.link = DryRun()
        self.yaw = self.bias = bias_deg
        self.lag_ms = lag_ms
        self.ms = 0
        self.release_yaw = None

    def frame(self, index):
        # Integrate the actual output, never the host target or its PID estimate.
        # Camera intervals vary around 30 fps, independently of servo ticks.
        stop = self.ms + (26, 33, 41, 36, 30)[index % 5]
        lever = "rest"
        depth = 0.
        while self.ms < stop:
            dt = min(5, stop - self.ms)
            self.ms += dt
            self.link.advance(self.ms / 1000)
            if not self.link.driver.enabled:
                continue
            cmd, depth = self.link.driver.samples[-1]
            self.yaw += (cmd + self.bias - self.yaw) * (1 - math.exp(-dt / self.lag_ms))
            # A spring trip occurs only after crossing 80% of the stroke.
            if self.release_yaw is None:
                if depth >= .8:
                    self.release_yaw = self.yaw
                    lever = "release"
                elif depth > .25:
                    lever = "press"

        angle = 7 * depth if lever == "press" else 0.
        return dict(schema=2, t_s=self.ms / 1000, rig=dict(status="tracked"),
                    hoop=dict(observed=True), launcher=dict(
                        status="tracked", yaw_deg=self.yaw + .06 * math.sin(index * 1.5),
                        lever_deg=angle, preload_observed=3 <= angle <= 5,
                        ball_in_cup=self.release_yaw is None, lever=lever))


class FeedbackValidation(unittest.TestCase):
    def test_release_accuracy_across_servo_offsets_and_lag(self):
        # Small initial errors can look aligned before the actuator has responded.
        # Measure the independent plant at spring trip, not the last camera sample.
        cfg = load_config("sim")
        biases = [step / 4 for step in range(-8, 9)]
        lags = (45, 65, 85, 105, 125, 150)
        for target, bias, lag in product(range(-10, 11), biases, lags):
            with self.subTest(target=target, bias=bias, lag_ms=lag):
                rig = Tabletop(bias, lag)
                game = GameController(rig.link, lambda _, yaw=target: (yaw, True), cfg)
                for i in range(180):
                    frame = rig.frame(i)
                    out = game.update(frame, frame["t_s"])
                    if i == game.ball["present_frames"] - 1:
                        self.assertTrue(game.request_launch())
                    if out["fault"] or (out["launches"] and out["game_state"] == "waiting_for_ball"):
                        break
                self.assertIsNone(out["fault"])
                self.assertEqual((out["launches"], out["phase"]), (1, "idle"))
                self.assertIsNotNone(rig.release_yaw)
                self.assertAlmostEqual(rig.release_yaw, target, delta=1.)

    def test_biased_servo_settles_and_holds_through_release(self):
        # Small corrections near the deadband are as important as full sweeps.
        for target, bias, lag in [(8., 2, 150), (-8., -2, 150), (8., 2, 85), (-8., -2, 85),
                                  (-3., -2, 85), (-3., -2, 125), (-1., -1, 85)]:
            with self.subTest(target=target, bias=bias, lag_ms=lag):
                rig = Tabletop(bias, lag)
                game = GameController(rig.link, lambda _: (target, True), load_config("sim"))
                states = []
                aligned_at = held = None
                for i in range(180):
                    frame = rig.frame(i)
                    if abs(target - frame["launcher"]["yaw_deg"]) > 1.:
                        aligned_at = None
                    elif aligned_at is None:
                        aligned_at = rig.ms
                    out = game.update(frame, frame["t_s"])
                    self.assertIsNone(out["fault"])
                    if i == game.ball["present_frames"] - 1:
                        self.assertTrue(game.request_launch())
                        self.assertFalse(game.request_launch())
                    if not states or states[-1] != out["game_state"]:
                        states.append(out["game_state"])
                    if out["phase"] == "pressing" and held is None:
                        self.assertIsNotNone(aligned_at)
                        self.assertGreaterEqual(rig.ms - aligned_at, 80)
                        self.assertAlmostEqual(rig.yaw, target, delta=1.)
                        self.assertEqual(out["launches"], 0)
                        held = rig.link.driver.samples[-1][0]
                    if held is not None:
                        self.assertEqual(rig.link.driver.samples[-1][0], held)
                    if rig.release_yaw is None:
                        self.assertEqual(out["launches"], 0)
                self.assertEqual(states, ["waiting_for_ball", "ball_in", "preloading", "loaded", "aiming",
                                          "ready", "release", "launched", "recovering", "waiting_for_ball"])
                self.assertIsNotNone(rig.release_yaw)
                self.assertAlmostEqual(rig.release_yaw, target, delta=1.)
                # An open-loop command equal to target leaves the full bias.
                self.assertAlmostEqual(held + bias, target, delta=1.)
                self.assertEqual((out["launches"], out["phase"]), (1, "idle"))
                depths = [d for _, d in rig.link.driver.samples]
                self.assertEqual(depths.count(1.), 1)
                self.assertEqual(depths[-1], 0.)
                self.assertFalse(rig.link.driver.enabled)

    def test_observed_yaw_must_follow_the_command(self):
        rig = Tabletop(0., 85)
        game = GameController(rig.link, lambda _: (8., True), load_config("sim"))
        for i in range(180):
            frame = rig.frame(i)
            frame["launcher"]["yaw_deg"] = 0.  # jammed axis despite changing PWM
            out = game.update(frame, frame["t_s"])
            if i == game.ball["present_frames"] - 1:
                self.assertTrue(game.request_launch())
        self.assertTrue(any(yaw > 0 for yaw, _ in rig.link.driver.samples))
        self.assertEqual(max(depth for _, depth in rig.link.driver.samples), rig.link.game.preload_depth)
        self.assertEqual(out["fault"], "hold_timeout")
        self.assertEqual(out["game_state"], "fault")
        self.assertFalse(game.request_launch())
        self.assertFalse(rig.link.driver.enabled)

    def test_invalid_cue_mid_press_returns_before_trip_and_never_retries(self):
        for loss in ("board", "cup", "duplicate"):
            with self.subTest(loss=loss):
                rig = Tabletop(0., 85)
                game = GameController(rig.link, lambda _: (0., True), load_config("sim"))
                interrupted = False
                previous = None
                for i in range(70):
                    frame = rig.frame(i)
                    if rig.link.game.phase == "pressing" and not interrupted:
                        interrupted = True
                        if loss == "board":
                            frame["rig"]["status"] = "partial"
                        elif loss == "cup":
                            frame["launcher"]["ball_in_cup"] = None
                        else:
                            frame["t_s"] = previous
                    previous = frame["t_s"]
                    out = game.update(frame, rig.ms / 1000)
                    if i == game.ball["present_frames"] - 1:
                        self.assertTrue(game.request_launch())
                    if interrupted:
                        self.assertIsNotNone(out["fault"])
                        self.assertFalse(game.request_launch())
                self.assertTrue(interrupted)
                self.assertIsNone(rig.release_yaw)
                self.assertEqual((out["phase"], out["launches"]), ("idle", 0))
                self.assertEqual(rig.link.driver.samples[-1][1], 0.)
                self.assertFalse(rig.link.driver.enabled)
