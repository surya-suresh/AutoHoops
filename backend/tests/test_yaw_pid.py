"""Exercise camera PID independently of the shot state machine."""
import json
import math
import unittest
from unittest.mock import Mock

from backend.live import MAP
from backend.config import load_config
from backend.aim.hoop import hoop_target
from backend.aim.yaw import Mapping, YawLoop, simulated_frame
from backend.pico import yaw_pid as firmware
from backend.usb import send_position


class CameraPidTests(unittest.TestCase):
    def setUp(self):
        self.mapping = Mapping(**json.loads(MAP.read_text()))
        self.loop = YawLoop(load_config("physical"), self.mapping)

    def frame(self, t, angle=0.):
        return simulated_frame(t, round(30*t), angle)

    def cycle_frame(self, t, *, tag=True, rim=True):
        frame = self.frame(t)
        offset = float(self.loop.follow.cycle.offset(t))
        if tag:
            frame.state["rig"]["hoop_offset_m"] = offset
        else:
            frame.state["rig"] = {"hoop_status": "missing"}
        frame.state["hoop"] = dict(observed=rim, measurement=dict(
            x_px=750. + 1600 * offset, y_px=150. - 200 * offset))
        return frame

    def acquire(self):
        for i in range(35):
            t = i / 30
            self.loop.update(self.cycle_frame(t), t + .01, {0: "a", 1: "h"}.get(i))
        self.assertTrue(self.loop.follow.leading)

    def test_intercept_aim_and_servo_preview_use_distinct_horizons(self):
        self.acquire()
        f = self.loop.follow
        f.horizon = .388
        integral = self.loop.pid.i
        for i in range(35, 100):
            t = i / 30
            gap = 36 <= i <= 39
            item = self.cycle_frame(t, tag=not gap, rim=not gap)
            self.assertIsNotNone(self.loop.update(item, t+.01, "p" if i == 35 else None))
            self.assertEqual(self.loop.mode, "intercept")
            def expected(lead):
                return math.degrees(math.atan2(-f.cycle.offset(t + lead), .23))
            self.assertAlmostEqual(self.loop.reference, expected(f.horizon), delta=.45)
            self.assertAlmostEqual(self.loop.target, expected(f.horizon + f.lead), delta=.45)
            if gap:
                self.assertEqual(self.loop.pid.i, integral)
            integral = self.loop.pid.i
        self.loop.update(self.cycle_frame(3.34), 3.35, "h")
        self.assertEqual(self.loop.mode, "hoop")
        self.assertEqual(self.loop.reference, self.loop.hoop)
        self.loop.update(self.cycle_frame(3.37), 3.38, "m")
        self.assertEqual(self.loop.mode, "manual")

    def test_intercept_waits_for_phase_and_accepts_stationary_target(self):
        for i in range(22):
            t = i / 30
            frame = self.frame(t)
            frame.state["rig"]["hoop_offset_m"] = -.02
            pulse = self.loop.update(frame, t+.01, {0: "a", 1: "p"}.get(i))
            if i == 0:
                start = pulse
            elif i < 15:
                self.assertEqual(pulse, start)
                self.assertIsNone(self.loop.reference)
                self.assertEqual(self.loop.follow.source, "hold")
        self.assertEqual(self.loop.reference, self.loop.hoop)
        self.assertGreater(pulse, start)
        self.assertEqual(self.loop.mode, "intercept")

    def test_tracking_moves_inside_tolerance_and_limits_acceleration(self):
        self.loop.update(self.frame(0), .01, "a")
        rate = 0.
        for i in range(1, 40):
            t = i / 30
            frame = self.frame(t)
            frame.state["rig"]["hoop_offset_m"] = -.002 if i <= 4 else (.026 if i < 12 else -.029)
            self.loop.update(frame, t+.01, "h" if i == 1 else None)
            pid = self.loop.pid
            if i == 1:
                self.assertLess(abs(pid.error), pid.tolerance)
                self.assertGreater(pid.command, 0.)
            self.assertLessEqual(abs(pid.command_rate-rate), pid.tracking["accel_deg_s2"]/30 + 1e-6)
            self.assertLessEqual(abs(pid.command_rate), pid.rate)
            self.assertFalse(pid.settled)
            rate = pid.command_rate

    def test_fast_return_without_either_hoop_measurement_then_relock(self):
        self.acquire()
        f = self.loop.follow
        for i in range(35, 40):
            t = i / 30
            frame = self.cycle_frame(t, tag=False, rim=False)
            self.assertIsNotNone(self.loop.update(frame, t+.01))
            self.assertIsNone(self.loop.hoop)
            self.assertEqual(f.source, "cycle")
            expected = math.degrees(math.atan2(-f.cycle.offset(t + f.lead), .23))
            self.assertAlmostEqual(self.loop.target, expected, delta=.4)
        self.loop.update(self.cycle_frame(1.34), 1.35)
        self.assertEqual(f.source, "tag")
        self.assertEqual(f.gap, 0.)

    def test_legacy_rim_ignored_and_expires_without_tag(self):
        self.acquire()
        f = self.loop.follow
        for i in range(35, 42):
            t = i / 30
            frame = self.cycle_frame(t, tag=False)
            offset = f.cycle.offset(t-.015)
            frame.state["hoop"]["measurement"] = dict(x_px=750.+1600*float(offset),
                                                        y_px=150.-200*float(offset))
            self.assertIsNotNone(self.loop.update(frame, t+.01))
            self.assertEqual(f.source, "cycle")
            self.assertAlmostEqual(f.current, math.degrees(math.atan2(-f.cycle.offset(t), .23)), delta=.4)
        held = self.loop.pulse
        self.assertEqual(self.loop.update(self.cycle_frame(1.4, tag=False), 1.41), held)
        self.assertEqual(f.source, "missing")
        self.loop.check_time(1.53)

    def test_reject_off_rail_rim_and_hold_launcher_command(self):
        self.acquire()
        frame = self.cycle_frame(1.16, tag=False)
        frame.state["hoop"]["measurement"]["y_px"] += 100
        self.loop.update(frame, 1.17)
        self.assertEqual(self.loop.follow.source, "cycle")
        self.assertIsNone(self.loop.update(frame, 1.18))  # duplicate timestamp
        held = self.loop.pulse
        for i in range(3):
            t = 1.2 + i / 30
            frame = self.cycle_frame(t, tag=False)
            frame.state["launcher"]["status"] = "missing"
            self.assertEqual(self.loop.update(frame, t+.01), held)
        self.loop.check_time(1.32)
        with self.assertRaisesRegex(RuntimeError, "No fresh camera frame"):
            self.loop.check_time(1.43)

    def test_stationary_hoop_never_coasts(self):
        for i in range(60):
            t = i / 30
            frame = self.cycle_frame(t)
            frame.state["rig"]["hoop_offset_m"] = .034
            self.loop.update(frame, t+.01, {0: "a", 1: "h"}.get(i))
            self.assertFalse(self.loop.follow.leading)
        held = self.loop.pulse
        self.assertEqual(self.loop.update(self.cycle_frame(2., tag=False), 2.01), held)
        self.assertTrue(self.loop.interrupted)

    def test_start_after_long_idle_then_lose_first_fast_return(self):
        # the first return used to include a long stationary plateau in the fit.
        # include a large red distractor that does not move with the tag.
        for i in range(-90, 41):
            t = i / 30
            f = self.cycle_frame(max(0., t), tag=not 35 <= i <= 39)
            f.read_s = t + 10
            f.state["hoop"]["measurement"] = dict(x_px=849., y_px=663.)
            if i >= 0 and i < 35:
                f.state["rig"]["hoop_offset_m"] -= .0015
            pulse = self.loop.update(f, f.read_s+.012, {-90:"a", -89:"h"}.get(i))
            self.assertIsNotNone(pulse)
            if i == 34:
                integral = self.loop.pid.i
            if 35 <= i <= 39:
                self.assertEqual(self.loop.follow.source, "cycle")
                self.assertEqual(self.loop.pid.i, integral)
        self.assertEqual(self.loop.follow.source, "tag")

    def test_ambiguous_motion_holds_after_prediction_expires(self):
        for i in range(12):
            t = i/30
            f = self.cycle_frame(t, rim=False)
            f.state["rig"]["hoop_offset_m"] = .020 if i % 2 else -.020
            pulse = self.loop.update(f, t+.01, {0:"a", 1:"h"}.get(i))
        for i in range(12, 19):
            t = i/30
            gap = self.cycle_frame(t, rim=False, tag=False)
            self.assertEqual(self.loop.update(gap, t+.01), pulse)
            self.assertEqual(self.loop.follow.source, "hold")
        self.assertEqual(self.loop.update(self.cycle_frame(.64, tag=False, rim=False), .65), pulse)
        self.loop.check_time(.76)

    def test_delayed_servo_input_predicts_but_cannot_steer_during_yaw_gap(self):
        self.loop.update(self.frame(0.), .01, "a")
        for i in range(1, 4):
            self.loop.update(self.frame(i/30), i/30+.01, "left" if i == 1 else None)
        integral = self.loop.pid.i
        held = self.loop.pulse
        for t in (.133, .167, .2):
            frame = self.frame(t)
            frame.state["launcher"] = {}
            self.assertEqual(self.loop.update(frame, t+.01), held)
            self.assertIsNone(self.loop.measured)
            self.assertEqual(self.loop.pid.i, integral)
        self.assertGreater(self.loop.estimate, 1.)
        self.assertIsNotNone(self.loop.update(self.frame(.23, 4.), .24))
        self.assertAlmostEqual(self.loop.estimate, 4., delta=.2)
        self.assertEqual(self.loop.pid.i, integral)
        frame = self.frame(.26)
        frame.state["launcher"] = {}
        self.assertEqual(self.loop.update(frame, .27), held)
        self.assertEqual(self.loop.reacquired, 0)
        with self.assertRaisesRegex(RuntimeError, "No fresh camera frame"):
            self.loop.check_time(.42)

    def test_flickering_yaw_waits_indefinitely_for_consecutive_readings(self):
        held = self.loop.update(self.frame(0.), .01, "a")
        for i in range(1, 302):
            frame = self.frame(i / 30)
            if i % 3 == 1:
                frame.state["launcher"] = {}
            self.assertEqual(self.loop.update(frame, i / 30 + .01, "left"), held)
            self.assertTrue(self.loop.interrupted)
        for i in range(302, 305):
            self.loop.update(self.frame(i / 30), i / 30 + .01)
        self.assertFalse(self.loop.interrupted)
        self.assertEqual(self.loop.target, 0.)

    def test_demo_cycles_with_dropouts_and_slew_limit(self):
        cycle = self.loop.follow.cycle
        previous = angle = 0.
        bridged = 0
        for i in range(270):
            t = i / 30
            item = simulated_frame(t+100, i, angle, cycle=cycle, elapsed=t)
            pulse = self.loop.update(item, t+100.01, {0: "a", 1: "h"}.get(i))
            self.assertIsNotNone(pulse)
            self.assertLessEqual(abs(previous-self.loop.pid.command), 4.0001)
            previous = self.loop.pid.command
            angle += .45 * (self.mapping.angle(pulse) - angle)
            bridged += self.loop.follow.source == "cycle"
        self.assertGreaterEqual(bridged, 12)

    def test_disable_lead_and_bridging(self):
        cfg = load_config("physical")
        cfg["prediction"].update(yaw_lead_s=0., hoop_gap_s=0.)
        self.loop = YawLoop(cfg, self.mapping)
        for i in range(35):
            t = i/30
            self.loop.update(self.cycle_frame(t), t+.01, {0: "a", 1: "h"}.get(i))
        self.assertEqual(self.loop.target, self.loop.hoop)
        held = self.loop.pulse
        self.assertEqual(self.loop.update(self.cycle_frame(1.16, tag=False), 1.17), held)
        self.assertTrue(self.loop.interrupted)

    def test_arming_manual_steps_and_live_switch(self):
        f = self.frame
        run = self.loop.update
        self.assertIsNone(run(f(.01, 8.), .02, "left"))
        first = run(f(.04, 8.), .05, "a")
        self.assertEqual(first, self.mapping.pulse(8.))
        second = run(f(.08, 8.), .09, "left")
        self.assertEqual(self.loop.target, 13.)
        self.assertGreater(second-first, 30)
        self.assertLessEqual(abs(self.loop.pid.command-8.), .04*120 + .001)
        live = f(.11, 8.)
        run(live, .12, "h")
        self.assertTrue(self.loop.tracking)
        self.assertAlmostEqual(self.loop.target, math.degrees(math.atan2(-.03*math.sin(.11*2.2), .23)))
        run(f(.14, 5.), .15, "m")
        self.assertFalse(self.loop.tracking)
        self.assertEqual(self.loop.target, 5.)
        run(f(.17, 5.), .18, "0")
        self.assertEqual(self.loop.target, 0.)

    def test_tracking_loss_requires_fresh_frames_for_yaw_hold(self):
        for field in ("launcher", "rig"):
            control = YawLoop(load_config("physical"), self.mapping)
            control.update(self.frame(0), .01, "a")
            held = control.update(self.frame(.03), .04, "h")
            missing = self.frame(.06)
            missing.state[field] = {}
            self.assertEqual(control.update(missing, .07), held)
            with self.assertRaises(RuntimeError):
                control.update(self.frame(.21), .22)

    def test_no_joystick_or_fallback_yaw_can_arm_without_tags(self):
        f = self.frame(0.)
        f.state["launcher"] = dict(yaw_deg=0., status="tracked")
        self.assertIsNone(self.loop.update(f, .01, "a"))
        self.assertIsNone(self.loop.update(self.frame(.05), .25, "a"))
        self.assertFalse(self.loop.armed)
        f = self.frame(.31)
        f.state["rig"] = {}
        self.assertIsNone(hoop_target(f.state))
        self.assertIsNotNone(self.loop.update(f, .32, "a"))
        self.assertIsNotNone(self.loop.update(self.frame(.35), .36, "left"))
        self.assertFalse(self.loop.tracking)

    def test_absolute_mapping_and_moving_hoop(self):
        self.assertEqual(self.mapping.pulse(self.mapping.angle(1500)), 1500)
        self.assertEqual(self.mapping.pulse(-50), self.mapping.min_us)
        self.assertEqual(self.mapping.pulse(50), self.mapping.max_us)
        angle = 1.
        errors = []
        for i in range(240):
            t = i/30
            key = {0: "a", 1: "h"}.get(i)
            pulse = self.loop.update(self.frame(t, angle), t+.015, key)
            self.assertTrue(1290 <= pulse <= 1805)
            angle += .45 * (self.mapping.angle(pulse) - angle)
            if i > 30:
                errors.append(abs(self.loop.pid.error))
        self.assertLess(sum(errors)/len(errors), 1.5)


class PicoAbsoluteTests(unittest.TestCase):
    def test_ramp_interpolates_retargets_and_does_not_refresh_watchdog(self):
        machine = Mock()
        drive = firmware.Output(machine, 1290, 1805, ramp_ms=32)
        def send(t, pulse):
            for c in f"{pulse:04d}{4000-pulse:04d}\n":
                ack = drive.tick(t, c)
            self.assertEqual(ack, pulse)
        send(0, 1500)
        send(10, 1600)
        drive.tick(26)
        pwm = machine.PWM.return_value
        pwm.duty_ns.assert_called_with(1550000)
        send(26, 1450)
        drive.tick(42)
        pwm.duty_ns.assert_called_with(1500000)
        drive.tick(60)
        pwm.duty_ns.assert_called_with(1450000)
        drive.tick(176)
        self.assertTrue(drive.stopped)
        pwm.duty_ns.assert_called_with(0)

    def test_only_complete_matching_setpoints_drive_gp0(self):
        machine = Mock()
        drive = firmware.Output(machine, 1290, 1805)
        for c in "15112489":
            self.assertIsNone(drive.tick(0, c))
        machine.Pin.assert_not_called()
        self.assertEqual(drive.tick(1, "\n"), 1511)
        machine.Pin.assert_called_once_with(0)
        pwm = machine.PWM.return_value
        pwm.duty_ns.assert_called_once_with(1511000)
        for c in "15112489":
            drive.tick(140, c)
        self.assertIsNone(drive.tick(151, "\n"))
        self.assertTrue(drive.stopped)
        pwm.duty_ns.assert_called_with(0)

    def test_corruption_stop_and_out_of_range(self):
        for invalid in ["X", "15112490\n", "18502150\n", "123\n", "111111111", "\r"]:
            m = Mock()
            drive = firmware.Output(m, 1290, 1805)
            for c in "15002500\n" + invalid + "15002500\n":
                drive.tick(1, c)
            self.assertTrue(drive.stopped)
            m.PWM.return_value.duty_ns.assert_called_with(0)
            self.assertEqual(m.PWM.return_value.duty_ns.call_count, 2)

    def test_usb_reply_must_match_requested_position(self):
        port = Mock()
        port.read_until.return_value = b"1500\r\n"
        send_position(port, 1500)
        port.write.assert_called_once_with(b"15002500\n")
        with self.assertRaises(RuntimeError):
            send_position(port, 1501)
