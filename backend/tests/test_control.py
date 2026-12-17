"""Camera-driven game transitions and the real Pico logic on mock PWM."""
import unittest
from unittest.mock import patch

from backend.config import load_config
from backend.aim.pid import YawPID
from backend.ah1.game import GameController, preload_confirmed
from backend.ah1.transport import DryRun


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


class GameTests(unittest.TestCase):
    def setUp(self):
        self.link = DryRun()
        self.cfg = load_config()
        self.plan = (0., True)
        self.host = GameController(self.link, lambda state: self.plan, self.cfg)
        self.frame = 0
        self.states = []

    def sample(self, ball=True, lever="rest", yaw=0, tracked=True, release=None,
               preload=False, angle=0, exceeded=False):
        self.frame += 1
        t = self.frame / 30
        state = dict(schema=2, t_s=t, hoop=dict(observed=tracked),
                     rig=dict(status="tracked" if tracked else "partial"),
                     launcher=dict(status="tracked", ball_in_cup=ball, lever=lever,
                                   preload_observed=preload, lever_deg=angle, preload_exceeded=exceeded,
                                   last_release_t_s=release, yaw_deg=yaw))
        out = self.host.update(state, t)
        if not self.states or self.states[-1] != out["game_state"]:
            self.states.append(out["game_state"])
        return out

    def held(self, **kwargs):
        return self.sample(**dict({"lever": "press", "preload": True, "angle": 4.}, **kwargs))

    def authorize(self, yaw=0):
        for _ in range(self.cfg["ball"]["present_frames"]):
            self.sample(yaw=yaw)
        self.assertTrue(self.host.request_launch())
        self.assertFalse(self.host.request_launch())
        out = self.sample(yaw=yaw)
        self.assertEqual((out["game_state"], out["phase"]), ("preloading", "preloading"))

    def ready(self):
        self.authorize()
        for _ in range(20):
            out = self.held()
            if out["game_state"] == "ready":
                break
        self.assertEqual((out["game_state"], out["phase"]), ("ready", "tracking"))
        self.assertTrue(out["settled"])
        self.assertEqual(out["preload_count"], 3)
        self.assertEqual(self.link.game.depth, self.link.game.preload_depth)

    def press(self):
        self.ready()
        out = self.held()
        self.assertEqual((out["game_state"], out["phase"]), ("release", "pressing"))
        self.assertFalse(out["authorized"])
        self.assertEqual(out["launches"], 0)
        for _ in range(3):
            self.sample(True, "press")

    def test_five_consecutive_frames_then_latched_until_shot(self):
        for ball in [True] * 4 + [None] + [True] * 4 + [False] + [True] * 4:
            self.assertEqual(self.sample(ball)["game_state"], "waiting_for_ball")
            self.assertFalse(self.host.request_launch())
        out = self.sample(tracked=False)
        self.assertEqual((out["game_state"], out["present_count"]), ("ball_in", 5))
        self.assertFalse(self.host.request_launch())
        for ball in [None] * 10 + [False] * 10:
            out = self.sample(ball)
            self.assertEqual(out["game_state"], "ball_in")
            self.assertTrue(out["ball_loaded"])
            self.assertFalse(self.host.request_launch())
        self.sample()
        self.frame += 10
        self.assertEqual(self.host.tick(self.frame / 30)["game_state"], "ball_in")
        self.assertFalse(self.host.request_launch())
        self.sample()
        self.assertTrue(self.host.request_launch())
        self.assertEqual(self.host.cancel()["game_state"], "ball_in")
        self.assertFalse(self.link.driver.samples)

    def test_no_preload_without_healthy_current_frame(self):
        for _ in range(self.cfg["ball"]["present_frames"]):
            self.sample()
        self.assertTrue(self.host.request_launch())
        out = self.sample(tracked=False)
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "cue_lost"))
        self.assertFalse(self.link.driver.samples)

    def test_hold_initial_yaw_until_consecutive_confirmations(self):
        self.plan = (-8., True)
        self.authorize(yaw=3.)
        for _ in range(7):
            self.assertEqual(self.held(yaw=2.)["preload_count"], 0)
        self.assertEqual(self.held()["preload_count"], 1)
        self.assertEqual(self.held(preload=False)["preload_count"], 0)
        self.assertEqual(self.held()["preload_count"], 1)
        self.assertEqual(self.held()["preload_count"], 2)
        self.assertEqual(self.held()["game_state"], "loaded")
        self.assertTrue(all(yaw == 3. for yaw, _ in self.link.driver.samples))
        self.assertEqual(self.link.game.target, 3.)
        self.assertEqual(self.held(yaw=2.)["game_state"], "aiming")
        self.assertEqual(self.link.game.target, 2.)

    def test_press_alone_cannot_confirm_preload(self):
        self.authorize()
        for overrides in ([dict(preload=False), dict(preload=1), dict(angle=float("nan")),
                           dict(lever="rest"), dict(angle=None)] * 6):
            out = self.held(**overrides)
            self.assertEqual(out["preload_count"], 0)
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "preload_timeout"))
        self.assertLessEqual(max(d for _, d in self.link.driver.samples), self.link.game.preload_depth)
        self.assertFalse(self.host.request_launch())
        self.assertFalse(self.host.reset_fault())

    def test_overshoot_faults_without_waiting_for_preload_deadline(self):
        self.authorize()
        out = self.held(angle=6., preload=False, exceeded=True)
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "preload_exceeded"))
        self.assertEqual(out["phase"], "returning")
        self.assertFalse(preload_confirmed(dict(lever="press", lever_deg=6., preload_observed=True,
                                                preload_exceeded=True)))
        self.assertFalse(self.host.request_launch())

    def test_measured_yaw_outside_linkage_limit_cancels_held_ball(self):
        self.ready()
        out = self.held(yaw=self.host.pid.limit + .1)
        self.assertEqual((out["fault"], out["phase"]), ("yaw_out_of_range", "returning"))
        self.assertLessEqual(max(d for _, d in self.link.driver.samples), self.link.game.preload_depth)

    def test_latched_unexpected_release_vetoes_press(self):
        self.ready()
        out = self.held(release=self.frame / 30)
        self.assertEqual(out["fault"], "unexpected_release")
        self.assertEqual(out["launches"], 0)
        self.assertLessEqual(max(d for _, d in self.link.driver.samples), self.link.game.preload_depth)

    def test_ticket_wait_cannot_supply_a_release_observation(self):
        self.ready()
        send = self.link.send

        def delayed_write(*args):
            result = send(*args)
            self.link.last_press_sent_s = (self.frame + 1.5) / 30
            return result

        with patch.object(self.link, "send", delayed_write):
            self.assertEqual(self.held()["phase"], "pressing")
        self.sample(False, "release")  # from the camera buffer before the USB write
        for _ in range(35):
            out = self.sample(False)
        self.assertEqual((out["fault"], out["launches"]), ("launch_unconfirmed", 0))

    def test_camera_loss_during_cancel_preserves_unwind_and_fault(self):
        self.ready()
        self.assertEqual(self.host.cancel()["phase"], "returning")
        out = self.sample(ball=None)
        self.assertEqual((out["game_state"], out["phase"]), ("fault", "returning"))
        self.assertFalse(self.host.reset_fault())
        for _ in range(10):
            out = self.sample(False, tracked=False)
        self.assertEqual((out["phase"], out["launches"]), ("idle", 0))
        self.assertFalse(self.host.reset_fault())
        self.sample(False)
        self.assertTrue(self.host.reset_fault())
        self.assertFalse(self.link.driver.enabled)

    def test_latched_release_empty_cup_and_fast_reload(self):
        self.press()
        # The camera saw the release while the consumer awaited USB.
        self.frame += 1
        event = self.frame / 30
        for i in range(3):
            out = self.sample(False, tracked=False, release=event)
            self.assertEqual(out["launches"], int(i == 2))
            self.assertEqual(out["ball_loaded"], i < 2)
        self.assertEqual(out["game_state"], "launched")
        self.assertFalse(self.host.request_launch())
        for _ in range(20):
            out = self.sample(release=event)
        self.assertEqual((out["game_state"], out["phase"], out["launches"]), ("ball_in", "idle", 1))
        self.assertEqual(self.states, ["waiting_for_ball", "ball_in", "preloading", "loaded", "aiming", "ready",
                                       "release", "launched", "recovering", "waiting_for_ball", "ball_in"])
        self.assertIsNone(out["fault"])
        self.assertFalse(self.link.driver.enabled)
        self.assertTrue(self.host.request_launch())

    def test_partial_cup_occlusion_at_return_needs_three_subsequent_empty_frames(self):
        self.press()
        out = self.sample(None, "release", angle=1.)
        self.assertEqual((out["game_state"], out["launches"]), ("release", 0))
        for expected in (0, 0, 1):
            self.assertEqual(self.sample(False)["launches"], expected)

    def test_unknown_cup_without_observed_return_still_faults(self):
        self.press()
        out = self.sample(None, "press", angle=6.)
        self.assertEqual((out["fault"], out["launches"]), ("launcher_unknown", 0))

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
        self.ready()
        for _ in range(5):
            self.assertEqual(self.held()["game_state"], "ready")
        self.plan = (4., True)
        out = self.held()
        self.assertFalse(out["settled"])
        self.assertEqual((out["game_state"], out["phase"]), ("aiming", "tracking"))
        out = self.host.cancel()
        self.assertEqual((out["game_state"], out["phase"]), ("recovering", "returning"))
        self.assertIsNone(out["command_deg"])
        for _ in range(15):
            out = self.sample()
            self.assertNotEqual(out["game_state"], "waiting_for_ball")
        self.assertEqual((out["game_state"], out["launches"]), ("ball_in", 0))
        self.assertFalse(out["authorized"])
        self.assertFalse(self.link.driver.enabled)

    def test_lost_preload_at_ready_vetoes_press(self):
        self.ready()
        out = self.held(preload=False)
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "preload_lost"))
        self.assertFalse(self.host.reset_fault())
        self.assertLessEqual(max(d for _, d in self.link.driver.samples), self.link.game.preload_depth)
        for _ in range(10):
            out = self.sample()
        self.assertEqual(out["game_state"], "fault")
        self.assertFalse(self.host.request_launch())
        self.assertTrue(self.host.reset_fault())
        self.assertEqual(self.host.get_state()["game_state"], "ball_in")
        self.assertFalse(self.host.request_launch())

    def test_explicit_moving_response_requires_fresh_alignment(self):
        self.ready()
        with patch.object(self.link, "send", return_value="moving"):
            out = self.held()
        self.assertEqual((out["game_state"], out["phase"]), ("aiming", "tracking"))
        self.assertFalse(out["settled"])
        for _ in range(3):
            self.assertEqual(self.held()["game_state"], "aiming")
        self.assertEqual(self.held()["game_state"], "ready")
        self.assertEqual(self.held()["game_state"], "release")

    def test_lost_ack_after_accepted_press_never_retries(self):
        self.ready()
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
                out = self.held()
        self.assertEqual(sent.count("PRESS"), 1)
        self.assertEqual(out["fault"], "communication")
        self.assertFalse(self.host.request_launch())
        self.assertFalse(self.link.driver.enabled)

    def test_stopped_camera_and_arming_deadline(self):
        self.authorize()
        out = self.host.tick(self.frame / 30 + .16)
        self.assertEqual(out["fault"], "camera_timeout")
        self.assertFalse(self.host.reset_fault())
        self.frame += 5
        for _ in range(7):
            self.sample()
        self.assertTrue(self.host.reset_fault())
        self.cfg["fsm"]["arm_timeout_s"] = .2
        self.plan = (0., False)
        self.authorize()
        for _ in range(15):
            out = self.sample()
        self.assertEqual(out["fault"], "arm_timeout")
        self.assertFalse(self.link.driver.enabled)

    def test_hold_and_recovery_deadlines(self):
        self.plan = (0., False)
        self.cfg["fsm"]["max_hold_s"] = .3
        self.ready()
        for _ in range(10):
            out = self.held()
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "hold_timeout"))
        self.assertFalse(out["authorized"])
        for _ in range(10):
            self.sample()
        self.assertTrue(self.host.reset_fault())
        self.plan = (0., True)
        self.press()
        self.sample(False, "release")
        for _ in range(45):
            out = self.sample(False, "press")
        self.assertEqual((out["game_state"], out["fault"]), ("fault", "recovery_timeout"))
        self.assertEqual(out["launches"], 1)
