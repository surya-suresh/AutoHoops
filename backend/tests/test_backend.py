import contextlib
import io
import math
import unittest

from backend.config import load_config
from backend.ah1.game import GameController
from backend.ah1.policies import CamPolicy, PixelPolicy, RailPolicy
from backend.ah1.transport import DryRun, SerialLink
from backend.ah1.pico.controller import MAX_AGE_MS, WATCHDOG_MS
from backend.ah1.pico.hardware import PWMServos
from backend.run import options


def state(t, yaw=0, x=500):
    return dict(type="vision_state", schema=2, t_s=t, rig=dict(status="tracked"),
                launcher=dict(status="tracked", yaw_deg=yaw, lever="rest", ball_in_cup=True),
                hoop=dict(observed=True, velocity_ready=True, x_px=500),
                prediction=dict(x_px=x, target_t_s=t + .466))


class FakePort:
    """Run the real framing code at both ends of an in-memory serial cable."""
    now = 0

    def __init__(self, wire):
        self.wire = wire

    def reset_input_buffer(self):
        self.reply = b""

    def write(self, data):
        reply = self.wire.accept(data.decode().strip(), self.now)
        self.reply = (reply + "\r\n").encode()

    def read_until(self, delim, size):
        return self.reply


class BackendTests(unittest.TestCase):
    def setUp(self):
        self.link = DryRun()
        self.host = GameController(self.link, PixelPolicy(500, -5), load_config("physical"))
        self.driver = self.link.driver

    def authorize(self, host):
        self.assertFalse(host.request_launch())
        for t in (0., .005, .01, .015, .02):
            self.assertEqual(host.update(state(t), t)["phase"], "idle")
        self.assertEqual(host.link.driver.samples, [])
        self.assertTrue(host.request_launch())
        self.assertFalse(host.request_launch())

    def advance(self, host, *, x=500, yaw=None, until="pressing"):
        """Feedback fixture with no mechanical lag. Stop on the requested ACK."""
        for i in range(1, 61):
            t = i / 30
            host.link.advance(t)
            frame = state(t, host.link.game.yaw if yaw is None else yaw, x)
            if host.link.game.depth == host.link.game.preload_depth:
                frame["launcher"].update(lever="press", lever_deg=4., preload_observed=True)
            if host.update(frame, t)["phase"] == until:
                return i
        self.fail(f"Did not reach {until}: {host.get_state()}")

    def test_one_cycle_with_feedback(self):
        self.authorize(self.host)
        start = self.advance(self.host, x=475)
        for i in range(1, 30):
            t = (start + i) / 30
            frame = state(t, self.link.game.yaw, 475)
            frame["launcher"].update(lever="press" if i < 4 else "release" if i == 4 else "rest",
                                     ball_in_cup=i < 4)
            self.host.update(frame, t)
        self.assertEqual(self.host.phase, "idle")
        self.assertEqual(self.host.launches, 1)
        self.assertFalse(self.driver.enabled)
        depth = [s[1] for s in self.driver.samples]
        self.assertEqual(depth.count(1), 1)
        self.assertEqual(depth[0], 0)
        self.assertEqual(depth[-1], 0)
        held = self.driver.samples[-1][0]
        self.assertAlmostEqual(held, 5, delta=.7)
        self.assertTrue(all(y == held for y, d in self.driver.samples if d > self.link.game.preload_depth))

    def test_tracking_does_not_queue_press(self):
        self.authorize(self.host)
        for i in range(1, 31):
            frame = state(i / 30, 0, 450)
            if i >= 10:
                frame["launcher"].update(lever="press", lever_deg=4., preload_observed=True)
            self.host.update(frame, i / 30)
        self.assertEqual(self.host.phase, "tracking")
        self.assertGreater(self.link.game.yaw, 0)
        self.assertEqual(self.link.game.depth, self.link.game.preload_depth)
        self.host.cancel()
        self.assertEqual(self.link.game.phase, "returning")
        self.link.advance(1.5)
        self.assertEqual(self.link.game.phase, "idle")
        self.assertLess(max(d for _, d in self.driver.samples), 1)

    def test_unusable_frames_cancel(self):
        for key, value in [("schema", 1), ("hoop", None), ("hoop", {"observed": False}),
                           ("rig", {"status": "partial"}), ("rig", None), ("prediction", None),
                           ("prediction", {"x_px": 500, "target_t_s": 7}),
                           ("launcher", None), ("launcher", {"status": "missing"}),
                           ("launcher", dict(state(0)["launcher"], lever="release")),
                           ("launcher", dict(state(0)["launcher"], ball_in_cup=None)),
                           ("launcher", dict(state(0)["launcher"], yaw_deg=math.nan))]:
            with self.subTest(key=key, value=value):
                host = GameController(DryRun(), self.host.policy, load_config("physical"))
                self.authorize(host)
                frame = state(.1)
                frame[key] = value
                self.assertEqual(host.update(frame, .1)["phase"], "idle")
                self.assertFalse(host.link.driver.enabled)

    def test_missing_rig_stops_custom_policy_and_downstroke(self):
        for pressing in (False, True):
            host = GameController(DryRun(), lambda s: (0., pressing), load_config("physical"))
            self.authorize(host)
            i = self.advance(host, until="pressing" if pressing else "tracking")
            t = (i+1)/30
            frame = state(t)
            del frame["rig"]
            self.assertEqual(host.update(frame, t)["phase"], "returning")
            self.assertEqual(host.game_state, "fault")
            host.link.advance(t+.5)
            self.assertFalse(host.link.driver.enabled)
            self.assertLess(max(d for _, d in host.link.driver.samples), 1)

    def test_cam_policy_fits_phase_independent_of_camera_clock(self):
        import numpy as np
        policy = CamPolicy()
        rim = np.eye(4)
        rim[0, 3] = -.23
        for i in range(31):
            frame = state(100 + i / 30)
            offset = np.interp(.4 + i / 30, policy.times, policy.offsets)
            frame["rig"].update(T_base_rim=rim, hoop_offset_m=offset)
            yaw, press = policy(frame)
            if i < 12:
                self.assertFalse(press)
        self.assertTrue(press)
        expected = np.interp(1.4 + .466, policy.times, policy.offsets)
        self.assertAlmostEqual(yaw, math.degrees(math.atan2(-expected, .23)), delta=.5)

    def test_stale_duplicate_future_and_out_of_bounds(self):
        for t, now, x in [(.02, .1, 500), (.03, .19, 500), (1, .1, 500),
                          (.1, .1, 910), (.1, .1, math.nan)]:
            with self.subTest(t=t, now=now, x=x):
                host = GameController(DryRun(), self.host.policy, load_config("physical"))
                self.authorize(host)
                self.assertEqual(host.update(state(t, x=x), now)["phase"], "idle")
                self.assertFalse(host.link.driver.enabled)

    def test_lost_link_during_press(self):
        self.authorize(self.host)
        i = self.advance(self.host)
        # Lose the stream immediately after the PRESS acknowledgement.
        self.link.advance(i/30 + WATCHDOG_MS / 1000)
        self.assertEqual(self.link.game.phase, "returning")
        self.link.advance(i/30 + 1)
        self.assertEqual(self.link.game.phase, "idle")
        self.assertFalse(self.driver.enabled)
        # After PRESS, the remaining stroke may finish before the watchdog.
        self.assertEqual(max(d for _, d in self.driver.samples), 1)

    def test_replaceable_policy_and_arm_timeout(self):
        host = GameController(self.link, lambda s: (-6, False), load_config("physical"))
        self.authorize(host)
        for i in range(1, 65):
            frame = state(i / 10, -6)
            if i >= 4 and host.phase == "tracking":
                frame["launcher"].update(lever="press", lever_deg=4., preload_observed=True)
            host.update(frame, i / 10)
        self.assertEqual(self.link.game.yaw, -6)
        self.assertEqual(host.phase, "idle")
        self.assertEqual(max(d for _, d in self.driver.samples), self.link.game.preload_depth)
        self.assertEqual(host.fault, "hold_timeout")

    def test_pose_policy_sign_and_lens_scale(self):
        import numpy as np
        policy = RailPolicy({"matrix": [[900, 0, 500], [0, 900, 360], [0, 0, 1]],
                             "distortion": [0.] * 5})
        frame = state(1, x=509)
        base = np.eye(4)
        base[:3, :3] = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
        base[2, 3] = .77
        rim = np.eye(4)
        rim[:3, 3] = [-.23, .01, .17]
        frame["rig"] = dict(T_camera_base=base, T_base_rim=rim, status="tracked")
        yaw, press = policy(frame)
        self.assertTrue(press)
        self.assertAlmostEqual(yaw, math.degrees(math.atan2(-.02, .23)))
        base[:3, :3] = np.eye(3)
        self.assertIsNone(policy(frame))

    def test_ticket_age_duplicates_and_telemetry(self):
        wire = self.link.wire
        self.assertEqual(wire.accept("V1,1,0,1,0,0,0", 0), "ERR")
        ticket = wire.accept("Q", 1).split()[1]
        msg = f"AH1 {ticket} PRELOAD 100 0"
        self.assertTrue(wire.accept(msg, 2).endswith("preloading"))
        self.assertEqual(wire.accept(msg, 3), "ERR")
        self.assertFalse(self.driver.enabled)
        for packet in ("PRELOAD 3100 0", "PRELOAD 5 -1", "PRELOAD 0 0", "PRELOAD nan 0", "PRESS 0 0"):
            ticket = wire.accept("Q", 10).split()[1]
            reply = wire.accept(f"AH1 {ticket} {packet}", 11 + MAX_AGE_MS)
            self.assertTrue(reply == "ERR" or reply.endswith("rejected"))
            self.assertFalse(self.driver.enabled)

    def test_serial_roundtrip(self):
        port = FakePort(self.link.wire)
        link = SerialLink(port)
        self.assertEqual(link.send("PRELOAD", 0, 0), "preloading")
        port.now = 240
        self.assertEqual(link.send("TRACK", 0, 0), "tracking")
        self.assertEqual(link.send("PRESS", 0, 0), "moving")
        port.now = 340
        self.assertEqual(link.send("PRESS", 0, 0), "pressing")
        link.stop()
        self.assertEqual(self.link.game.phase, "returning")

    def test_pwm_calibration_and_reverse(self):
        class Machine:
            Pin = int

            class PWM:
                def __init__(self, pin, freq, duty_ns):
                    self.value = duty_ns

                def duty_ns(self, value):
                    self.value = value

        with self.assertRaises(ValueError):
            PWMServos(Machine, 2, 4, None, None, 30)
        driver = PWMServos(Machine, 2, 4, (1750, 1500, 1200), (1600, 1420, 1300), 30)
        self.assertEqual(driver.yaw.value, 0)
        driver.write(15, .25)
        self.assertEqual((driver.yaw.value, driver.press.value), (1350000, 1525000))
        driver.write(-30, 1)
        self.assertEqual((driver.yaw.value, driver.press.value), (1750000, 1300000))
        with self.assertRaises(ValueError):
            driver.write(31, 0)
        self.assertEqual((driver.yaw.value, driver.press.value), (0, 0))

    def test_cli_never_actuates_from_replay(self):
        for flags in [["--sim-rig"], ["--config", "camera.json", "--states", "log.jsonl"],
                      ["--config", "camera.json", "--source", "clip.mp4"],
                      ["--config", "camera.json", "--arm-once"]]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                options(["--port", "test"] + flags)


if __name__ == "__main__":
    unittest.main()
