"""Camera-driven game transitions and the real Pico logic on mock PWM."""
import unittest
from unittest.mock import patch

from backend.config import load_config
from backend.control import GameController, YawPID
from backend.transport import DryRun


class PIDTests(unittest.TestCase):
    def setUp(self):
        cfg = load_config()
        self.pid = YawPID(cfg["pid"], cfg["yaw"])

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


class GameTests(unittest.TestCase):
    def setUp(self):
        self.link = DryRun()
        self.cfg = load_config()
        self.plan = (0., True)
        self.host = GameController(self.link, lambda state: self.plan, self.cfg)
        self.frame = 0

    def sample(self, ball=True, lever="rest", yaw=0, tracked=True, release=None):
        self.frame += 1
        t = self.frame / 30
        state = dict(schema=2, t_s=t, hoop=dict(observed=tracked),
                     rig=dict(status="tracked" if tracked else "partial"),
                     launcher=dict(status="tracked", ball_in_cup=ball, lever=lever,
                                   last_release_t_s=release, yaw_deg=yaw))
        return self.host.update(state, t)

    def authorize(self):
        for _ in range(3):
            self.sample()
        self.assertTrue(self.host.request_launch())
        self.assertFalse(self.host.request_launch())

    def press(self):
        self.authorize()
        for _ in range(4):
            state = self.sample()
        self.assertEqual((state["game_state"], state["phase"]), ("loaded", "pressing"))
        self.assertFalse(state["authorized"])
        self.assertEqual(state["launches"], 0)
        for _ in range(9):
            self.sample(True, "press")

    def test_unarmed_debounce_and_transient_unknown(self):
        for ball in [None, True, True, None, True, True]:
            self.assertEqual(self.sample(ball)["game_state"], "waiting_for_ball")
            self.assertFalse(self.host.request_launch())
        self.assertEqual(self.sample()["game_state"], "ball_in")
        for ball in [None, False, False]:
            self.assertEqual(self.sample(ball)["game_state"], "ball_in")
            self.assertFalse(self.host.request_launch())
        self.assertEqual(self.sample(False)["game_state"], "waiting_for_ball")
        self.assertFalse(self.link.driver.samples)

    def test_latched_release_empty_cup_and_fast_reload(self):
        self.press()
        # The camera saw the release while the consumer awaited USB.
        self.frame += 1
        event = self.frame / 30
        for i in range(3):
            out = self.sample(False, tracked=False, release=event)
            self.assertEqual(out["launches"], int(i == 2))
        self.assertEqual(out["game_state"], "launched")
        self.assertFalse(self.host.request_launch())
        for _ in range(20):
            out = self.sample(release=event)
        self.assertEqual((out["game_state"], out["phase"], out["launches"]), ("ball_in", "idle", 1))
        self.assertIsNone(out["fault"])
        self.assertFalse(self.link.driver.enabled)
        self.assertTrue(self.host.request_launch())

    def test_stale_release_does_not_confirm_empty_cup(self):
        self.press()
        for _ in range(30):
            out = self.sample(False, release=.01)  # before this press
        self.assertEqual(out["launches"], 0)
        self.assertEqual(out["fault"], "launch_unconfirmed")
        self.assertFalse(self.host.request_launch())
        self.assertTrue(self.host.reset_fault())
        self.assertFalse(self.host.request_launch())

    def test_release_without_departure_never_repeats(self):
        self.press()
        self.sample(True, "release")
        for _ in range(50):
            out = self.sample()
        self.assertEqual(out["launches"], 0)
        self.assertEqual(out["fault"], "launch_unconfirmed")
        self.assertFalse(self.host.request_launch())
        self.assertEqual(sum(depth == 1 for _, depth in self.link.driver.samples), 1)

    def test_deferred_forecast_and_lost_alignment(self):
        self.plan = (0., False)
        self.authorize()
        for _ in range(8):
            out = self.sample()
        self.assertTrue(out["settled"])
        self.assertEqual(out["phase"], "tracking")
        self.plan = (4., True)
        out = self.sample()
        self.assertFalse(out["settled"])
        self.assertEqual(out["phase"], "tracking")
        self.host.cancel()
        self.assertIsNone(self.host.get_state()["command_deg"])
        self.assertFalse(self.link.driver.enabled)

    def test_lost_ack_after_accepted_press_never_retries(self):
        self.authorize()
        sent = []
        send = self.link.send

        def lost(action, *args):
            sent.append(action)
            result = send(action, *args)
            if action == "PRESS":
                raise TimeoutError("ACK lost")
            return result

        with patch.object(self.link, "send", lost):
            for _ in range(30):
                out = self.sample()
        self.assertEqual(sent.count("PRESS"), 1)
        self.assertEqual(out["fault"], "communication")
        self.assertFalse(self.host.request_launch())
        self.assertFalse(self.link.driver.enabled)

    def test_stopped_camera_and_arming_deadline(self):
        self.authorize()
        self.sample()
        out = self.host.tick(self.frame / 30 + .16)
        self.assertEqual(out["fault"], "camera_timeout")
        self.assertFalse(self.host.reset_fault())
        self.frame += 5
        self.sample()
        self.assertTrue(self.host.reset_fault())
        self.cfg["fsm"]["arm_timeout_s"] = .2
        self.plan = (0., False)
        self.authorize()
        for _ in range(8):
            out = self.sample()
        self.assertEqual(out["fault"], "arm_timeout")
        self.assertFalse(self.link.driver.enabled)
