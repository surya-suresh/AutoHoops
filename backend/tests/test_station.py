"""Operator station through the Pico packet parser, with no physical I/O."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import io
from contextlib import contextmanager
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from backend import station
from backend.config import load_config
from backend.live import MAP
from backend.station_panel import controls, dashboard, guidance
from backend.stream import Latest
from backend.pico.dual import DualOutput, Stroke
from backend.pico.yaw_pid import Output


class Port:
    def __init__(self):
        self.now = 0
        self.messages = []
        self.channels = {0: Mock(), 1: Mock()}
        machine = Mock()
        machine.Pin.side_effect = int
        machine.PWM.side_effect = lambda pin, **kw: self.channels[pin]
        self.drive = DualOutput(Output(machine, 1290, 1805), station.load_stroke(station.PRESS_MAP)[0])

    def write(self, message):
        self.messages.append(message)
        reply = None
        for char in message.decode():
            reply = self.drive.tick(self.now, char)
        self.reply = (reply + "\n").encode() if reply else b""

    def read_until(self, *args):
        return self.reply


class StationTests(unittest.TestCase):
    def setUp(self):
        mapping = station.Mapping(**json.loads(MAP.read_text()))
        stroke, _ = station.load_stroke(station.PRESS_MAP)
        self.s = station.Station(load_config("physical"), mapping, stroke, True)
        self.port = Port()
        self.index = 0
        self.angle = 0.

    def frame(self, key=None, *, missing=False, moving=False, angle=None, lost_yaw=False,
              ball=None, rest_cup=None):
        s = self.s
        self.index += 1
        t = self.index / 30
        self.port.now = round(t * 1000)
        if moving and s.yaw.pulse:
            self.angle += .45 * (s.yaw.mapping.angle(s.yaw.pulse) - self.angle)
        item = station.simulated_frame(t, self.index, self.angle if angle is None else angle,
                                       cycle=s.yaw.follow.cycle if moving else None, elapsed=t)
        item.state["launcher"]["ball_in_cup"] = ball
        item.state["launcher"]["rest_cup"] = rest_cup
        if not moving:
            item.state["rig"]["hoop_offset_m"] = 0.
        if missing:
            item.state["rig"] = {"hoop_status": "missing"}
        if lost_yaw:
            item.state["launcher"]["status"] = "missing"
        with patch.object(station, "monotonic", return_value=t):
            s.update(item, t, key, self.port)
        return item

    def loaded(self):
        self.frame("a")
        for _ in range(70):
            self.frame("l" if self.s.can_load else None)
            if self.s.ready:
                return
        self.fail(self.s.reason)

    def test_auto_parked_outline_and_red_cup_reset_without_lever_fit(self):
        s = self.s
        s.auto = True
        self.frame("a")
        for _ in range(30):
            self.frame(ball=False, rest_cup=True)
        self.assertEqual(s.phase, "rest")
        for _ in range(4):
            self.frame(rest_cup=True)
        self.assertEqual(s.present, 4)
        self.frame(lost_yaw=True, rest_cup=True)
        self.assertEqual(s.present, 0)
        for _ in range(12):
            self.frame()
        for _ in range(5):
            self.frame(rest_cup=True)
        self.assertEqual((s.action, s.cup_source), ("L", "outline"))
        for _ in range(75):
            self.frame()
        self.assertEqual(s.shots, 1)
        self.assertTrue(s.need_empty)
        for _ in range(3):
            self.frame(rest_cup=False)
        self.assertFalse(s.need_empty)
        self.assertEqual(s.cup_source, "red cup")

    def test_auto_holds_yaw_until_confirmed_and_after_shot(self):
        s = self.s
        s.auto = True
        with patch.object(s.yaw.pid, "step", wraps=s.yaw.pid.step) as step:
            self.frame("a", moving=True, ball=False)
            held = s.yaw.pulse
            forecasts = []
            for i in range(120):
                self.frame(moving=True, angle=(-1)**i * .15, ball=False)
                self.assertEqual(s.confirmed, held)
                if s.yaw.follow.arrival is not None:
                    forecasts.append(s.yaw.follow.arrival)
            self.assertGreater(max(forecasts)-min(forecasts), 5)
            for _ in range(s.cfg["ball"]["present_frames"]-1):
                self.frame(moving=True, ball=True)
                self.assertEqual(s.phase, "rest")
                self.assertEqual(s.confirmed, held)
            self.frame(moving=True, ball=True, missing=True)
            self.assertEqual(s.phase, "rest")
            for _ in range(30):
                self.frame(moving=True, ball=True)
                self.assertEqual(s.confirmed, held)
                if s.action == "L":
                    break
            self.assertEqual(s.action, "L")
            step.assert_not_called()
            pulses = set()
            for _ in range(150):
                self.frame(moving=True, ball=True)
                pulses.add(s.confirmed)
                if s.phase == "rest":
                    break
            self.assertGreater(len(pulses), 1)
            self.assertEqual((s.shots, s.phase), (1, "rest"))
            step.reset_mock()
            parked = s.confirmed
            for i in range(90):
                self.frame(moving=True, ball=i<30)
                self.assertEqual(s.confirmed, parked)
            step.assert_not_called()
            self.assertFalse(s.need_empty)

    def test_manual_holds_until_preload_and_on_cancel(self):
        self.frame("a", moving=True)
        held = self.s.confirmed
        for i in range(60):
            self.frame("h" if i == 10 else None, moving=True)
            self.assertEqual(self.s.confirmed, held)
        self.frame("l", moving=True)
        self.assertEqual(self.s.action, "L")
        for _ in range(12):
            self.frame(moving=True)
        parked = self.s.confirmed
        self.assertNotEqual(held, parked)
        self.frame("r", moving=True)
        for _ in range(60):
            self.frame(moving=True)
            self.assertEqual(self.s.confirmed, parked)
        self.assertEqual(self.s.phase, "rest")

    def test_auto_moving_hoop_one_shot_until_verified_empty_then_next_ball(self):
        self.s.auto = True
        for i in range(180):
            self.frame("a" if not i else None, moving=True, ball=True)
        self.assertEqual(self.s.shots, 1)
        self.assertEqual(self.s.phase, "rest")
        for ball in (False, False, None, True, True, True, True, True):
            self.frame(moving=True, ball=ball)
        self.assertTrue(self.s.need_empty)
        for _ in range(3):
            self.frame(moving=True, ball=False)
        self.assertFalse(self.s.need_empty)
        for _ in range(150):
            self.frame(moving=True, ball=True)
        self.assertEqual(self.s.shots, 2)
        self.assertEqual(sum(m.startswith(b"LL") for m in self.port.messages), 2)
        self.assertEqual(sum(m.startswith(b"FF") for m in self.port.messages), 2)

    def test_auto_tolerates_unknown_cup_frames_and_requires_fresh_aim(self):
        s = self.s
        s.auto = True
        for _ in range(20):
            self.frame(ball=True)
        self.assertFalse(self.port.messages)
        self.frame("a")
        for _ in range(30):
            self.frame("l", ball=None)
        for ball in [True]*4 + [False] + [True, None, True, None, True, True, None]:
            self.frame(ball=ball)
        self.assertEqual(s.phase, "rest")
        self.assertEqual(s.present, 4)
        self.frame(ball=True)
        self.assertEqual(s.action, "L")
        for _ in range(45):
            self.frame(missing=True)
        self.assertEqual((s.phase, s.shots), ("loaded", 0))
        for _ in range(25):
            self.frame(ball=None)
        self.assertEqual(s.shots, 1)

    def test_collection_links_results_blocks_repeat_and_handles_undo(self):
        from backend.collection import Collection
        import numpy as np
        self.s.auto = True
        with TemporaryDirectory() as d:
            folder = Path(d)/"trial"
            with Collection(folder) as rec:
                self.s.collection = rec

                def tick(ball, key=None):
                    item = self.frame(key, moving=True, ball=ball)
                    item.image = np.zeros((20,20,3), dtype=np.uint8)
                    rec.record(self.s, item, 0.)
                    rec.record(self.s, item, 0.)  # duplicate camera heartbeat

                tick(False, "a")
                for _ in range(150):
                    tick(True)
                self.assertEqual(rec.pending, 1)
                self.assertIn("M make", self.s.snapshot().record_status)
                for _ in range(10):
                    tick(False)
                for _ in range(60):
                    tick(True)
                self.assertEqual(self.s.shots, 1)
                rec.label(1, "x", 7.4)
                rec.label(1, "u", 7.5)
                rec.label(1, "m", 7.6)
                for _ in range(4):
                    tick(False)
                for _ in range(150):
                    tick(True)
                self.assertEqual(rec.pending, 2)
                rec.label(1, "x", 13.)
                self.assertEqual(rec.pending, 2)
                self.s.reset_session("test")
                self.assertIs(self.s.collection, rec)
                self.assertTrue(self.s.need_empty)
            with (folder/"shots.csv").open() as f:
                shots = list(csv.DictReader(f))
            self.assertEqual([r["outcome"] for r in shots], ["make", "unlabeled"])
            self.assertTrue(list((folder/"images").glob("*.jpg")))
            with (folder/"frames.csv").open() as f:
                self.assertEqual(len(list(csv.DictReader(f))), self.index)
            self.assertTrue(all(r["forecast_mm"] for r in shots))

    def test_collection_interpolates_at_origin_and_excludes_gaps(self):
        from backend.collection import summarize
        with TemporaryDirectory() as d:
            folder = Path(d)
            (folder/"events.csv").write_text("shot_id,time_s,event\n1,1,make\n2,3,miss\n")
            (folder/"frames.csv").write_text(
                "fire_id,frame,time_s,send_s,rail_mm,forecast_mm,horizon_s,yaw_deg,yaw_us,press_us,mode\n"
                "1,1,0,.02,0,4,.466,0,1500,1982,p\n"
                ",2,.446,,2\n,3,.486,,8\n"
                "2,4,2,2.02,0,8,.466,0,1500,1982,p\n,5,2.6,,4\n")
            summarize(folder)
            with (folder/"shots.csv").open() as f:
                a,b = csv.DictReader(f)
            self.assertAlmostEqual(float(a["absolute_error_mm"]),1.)
            self.assertEqual(b["absolute_error_mm"],"")

    def test_scattered_cup_hits_expire(self):
        self.s.auto = True
        self.frame("a")
        for _ in range(30):
            self.frame()
        for ball in [True, None] * 12:
            self.frame(ball=ball)
        self.assertEqual(self.s.phase, "rest")
        self.assertEqual(self.s.present, 4)
        for _ in range(8):
            self.frame()
        self.assertEqual(self.s.present, 0)

    def test_auto_return_and_timeout_do_not_repeat_preload(self):
        self.s.auto = True
        self.frame("a")
        for _ in range(40):
            self.frame(ball=True, angle=6.)
        self.assertEqual(self.s.phase, "loaded")
        self.frame("r", ball=True)
        self.assertEqual(self.s.action, "R")
        for _ in range(70):
            self.frame(ball=True)
        self.assertTrue(self.s.need_empty)
        for _ in range(3):
            self.frame(ball=False)
        for _ in range(210):
            self.frame(ball=True, angle=6.)
        self.assertTrue(self.s.load_expired)
        self.assertEqual(self.s.shots, 0)
        self.assertEqual(sum(m.startswith(b"LL") for m in self.port.messages), 2)

    def test_auto_horizon_controls_and_recovery(self):
        s = self.s
        s.auto = True
        item = self.frame("]")
        self.assertAlmostEqual(s.yaw.follow.horizon, .476)
        self.assertEqual(dashboard("Demo", item, s, [], item.read_s, None).shape, (702, 1120, 3))
        self.assertFalse(any(row[3] in ("l", "f") for row in controls(s)))
        self.frame("a")
        for _ in range(60):
            self.frame(ball=True)
            if s.phase == "loaded":
                break
        self.assertEqual(s.phase, "loaded")
        self.frame("[")
        self.assertAlmostEqual(s.yaw.follow.horizon, .476)
        s.reset_session("Test")
        self.assertTrue(s.auto)
        self.assertFalse(s.yaw.armed)
        self.assertAlmostEqual(s.yaw.follow.horizon, .476)

    def test_stationary_bias_corrected_before_loaded_timeout(self):
        self.s.cfg["yaw"]["fire_tolerance_deg"] = .7
        # Approximate the observed 3.3 degree difference between map and camera.
        self.angle = 3.3
        self.frame("a")
        for _ in range(135):
            expected = self.s.yaw.mapping.angle(self.s.yaw.pulse) + 3.3
            self.angle += .35 * (expected - self.angle)
            self.frame("l" if self.s.can_load else None)
            if self.s.ready:
                break
        self.assertTrue(self.s.ready, self.s.reason)
        self.assertLess(abs(self.angle), .7)
        self.assertEqual(self.s.shots, 0)

    def test_missing_hoop_blocks_arm_and_draws_explanation(self):
        item = self.frame("a", missing=True)
        self.assertFalse(self.s.can_arm)
        self.assertIn("tag 2", self.s.reason)
        self.assertFalse(self.port.messages)
        self.assertEqual(dashboard("Demo", item, self.s, [], item.read_s, None).shape, (702, 1120, 3))

    def test_preview_recovers_after_camera_timeout_without_replaying_click(self):
        s = station.Station(self.s.cfg, self.s.yaw.mapping, self.s.stroke, False)
        times = iter([0., .04, .08, .40, .45, .49])
        clock = [0.]
        panel = Mock(quit=False)
        panel.take.side_effect = [None, "a", None, "f", None, "a"]
        snapshots = []

        def take(timeout):
            try:
                clock[0] = next(times)
            except StopIteration:
                panel.quit = True
                return None
            return station.simulated_frame(clock[0], 1, 0)

        stream = SimpleNamespace(observations=SimpleNamespace(take=take, closed=False))
        frames = Latest()
        frames.put = snapshots.append
        with patch.object(station, "monotonic", side_effect=lambda: clock[0]):
            station._control(panel, s, stream, None, csv.writer(io.StringIO()), frames)
        self.assertTrue(snapshots[1][1].yaw.armed)
        self.assertFalse(snapshots[3][1].yaw.armed)
        self.assertIn("Arm again", guidance("Preview", snapshots[3][1]))
        self.assertEqual(snapshots[3][1].phase, "off")
        self.assertTrue(s.yaw.armed)
        self.assertEqual(s.shots, 0)
        self.assertFalse(s.notice)
        self.assertFalse(snapshots[0][1].yaw.armed)

    def test_late_fire_before_usb_is_dropped_and_recovers(self):
        self.loaded()
        s = self.s
        held = s.confirmed
        # Previous camera sample had processing lag, but USB is still healthy.
        t = self.index / 30
        s.sent_at = t + .06
        self.port.drive.yaw.last = round(s.sent_at * 1000)
        item = station.simulated_frame(t + .01, self.index + 1, 0)
        item.state["rig"]["hoop_offset_m"] = 0.
        self.port.now = round((t + .165) * 1000)
        with patch.object(station, "monotonic", return_value=t + .165):
            s.update(item, t + .09, "f", self.port)
        self.assertTrue(s.camera_wait)
        self.assertFalse(s.ready)
        self.assertEqual((s.action, s.confirmed, s.shots), ("H", held, 0))
        self.index += 5
        for _ in range(30):
            self.frame()
        self.assertTrue(s.ready)
        self.assertFalse(any(m.startswith(b"FF") for m in self.port.messages))

    def test_live_camera_gap_holds_then_long_gap_disarms_without_exiting(self):
        s = self.s
        clock = [0.]
        panel = SimpleNamespace(quit=False, ui_time=0.)
        panel.take = lambda now: "a" if now in (.03, 1.30) else "f"
        ports, snapshots = [], []

        @contextmanager
        def connect():
            port = Port()
            ports.append(port)
            try:
                yield port
            finally:
                port.drive.stop()

        times = iter([(.03, True), (.06, True), (.14, False), (.22, False),
                      (.30, False), (.33, True), (.36, True), (.39, True)] +
                     [(.39 + .08*i, False) for i in range(1, 10)] +
                     [(1.2, True), (1.30, True)])
        stream = SimpleNamespace(latest=None)

        def take(timeout):
            try:
                now, fresh = next(times)
            except StopIteration:
                panel.quit = True
                return None
            panel.ui_time = clock[0] = now
            ports[-1].now = round(now * 1000)
            if fresh:
                stream.latest = station.simulated_frame(now, len(snapshots), 0.)
                return stream.latest

        stream.observations = SimpleNamespace(take=take, closed=False)
        with patch.object(station, "monotonic", side_effect=lambda: clock[0]):
            station._sessions(panel, s, stream, connect, csv.writer(io.StringIO()),
                              SimpleNamespace(put=snapshots.append))
        self.assertEqual(len(ports), 2)
        self.assertTrue(ports[0].drive.stopped)
        self.assertTrue(all(m.startswith(b"HH") for p in ports for m in p.messages))
        self.assertEqual(len(set(ports[0].messages[1:5])), 1)
        states = {t: view for _, view, t in snapshots}
        self.assertTrue(states[.22].camera_wait)
        self.assertTrue(states[.39].yaw.armed)
        self.assertFalse(states[.39].yaw.waiting_yaw)
        self.assertFalse(states[1.2].yaw.armed)
        self.assertTrue(states[1.30].yaw.armed)
        self.assertEqual(len(ports[1].messages), 1)

    def test_missed_watchdog_window_never_writes_late(self):
        self.frame("a")
        with self.assertRaises(station.CameraPause):
            self.s.wait_for_camera(self.port, .25)
        self.assertEqual(len(self.port.messages), 1)

    def test_hardware_timeout_still_stops(self):
        self.frame("a")
        with self.assertRaisesRegex(RuntimeError, "GP0 stopped"):
            self.s.yaw.check_time(1.)
        with self.assertRaises(RuntimeError):
            self.s.reset_preview("preview only")

    def test_moving_target_one_fire_and_return(self):
        s = self.s
        self.frame("a", moving=True)
        phases = set()
        for _ in range(150):
            key = "l" if s.can_load and not s.shots else "f" if s.ready or s.shots else None
            self.frame(key, moving=True)
            phases.add(s.phase)
        self.assertTrue({"preloading", "loaded", "firing", "fired", "returning", "rest"} <= phases)
        self.assertEqual(s.shots, 1)
        self.assertEqual(s.phase, "rest")
        self.assertEqual(sum(m.startswith(b"FF") for m in self.port.messages), 1)
        pulses = [call.args[0] // 1000 for call in self.port.channels[1].duty_ns.call_args_list]
        self.assertIn(s.stroke.preload, pulses)
        self.assertEqual((min(pulses), max(pulses)), tuple(sorted((s.stroke.rest, s.stroke.fire))))
        self.assertEqual(pulses[-1], s.stroke.rest)
        self.assertGreater(self.port.channels[0].duty_ns.call_count, 10)

    def test_early_fire_lost_tag_and_shifted_yaw_never_queue(self):
        self.frame("a")
        for _ in range(100):
            self.frame("f")
        self.assertEqual(self.s.phase, "rest")
        self.loaded()
        self.assertTrue(any(row[3] == "f" and row[4] for row in controls(self.s)))
        self.frame("f", angle=6.)
        self.assertFalse(self.s.ready)
        for _ in range(30):
            self.frame()
        self.assertTrue(self.s.ready)
        self.frame("f", missing=True)
        self.assertFalse(self.s.ready)
        for _ in range(30):
            self.frame()
        self.assertTrue(self.s.ready)
        self.frame("r")
        for _ in range(30):
            self.frame()
        self.assertEqual((self.s.shots, self.s.phase), (0, "rest"))

    def test_five_degree_gate_checks_both_yaw_readings(self):
        self.loaded()
        item = self.frame()
        y = self.s.yaw
        for sign in (-1, 1):
            y.measured = y.estimate = y.follow.arrival + sign * 5
            self.assertEqual(self.s.alignment(item, item.read_s, y.pulse), "")
            for field in ("measured", "estimate"):
                setattr(y, field, y.follow.arrival + sign * 5.01)
                self.assertIn("limit 5 deg", self.s.alignment(item, item.read_s, y.pulse))
                setattr(y, field, y.follow.arrival)

    def test_stuck_yaw_keeps_fire_locked(self):
        self.frame("a", angle=5.1)
        for _ in range(45):
            self.frame("l" if self.s.can_load else None, angle=5.1)
        self.assertEqual(self.s.phase, "loaded")
        self.assertIn("Aim error", self.s.reason)
        for _ in range(165):
            self.frame("f", angle=5.1)
            if self.s.phase == "rest":
                break
        self.assertEqual((self.s.shots, self.s.phase), (0, "rest"))
        self.assertIn("timed out", self.s.reason)

    def test_loaded_tag_loss_holds_then_requires_alignment_and_new_click(self):
        self.loaded()
        held, loaded_at = self.s.yaw.pulse, self.s.loaded_at
        for i in range(15):
            self.frame("f", lost_yaw=i < 13)
            self.assertEqual(self.s.yaw.pulse, held)
            self.assertFalse(self.s.ready or self.s.can_load or self.port.drive.stopped)
            self.assertEqual(self.s.action, "H")
            self.assertEqual(self.s.loaded_at, loaded_at)
        self.frame("f")
        self.assertFalse(self.s.yaw.waiting_yaw)
        self.assertFalse(self.s.ready)
        # Prediction must reacquire its own stationary hoop window too.
        for _ in range(25):
            self.frame()
        self.assertTrue(self.s.ready)
        self.assertEqual(self.s.shots, 0)
        self.frame("f")
        self.assertEqual(self.s.shots, 1)

    def test_long_total_tag_loss_parks_press_and_resumes_without_rearming(self):
        self.loaded()
        held = self.s.yaw.pulse
        for i in range(300):
            self.frame("f" if i < 150 else "l", missing=True, lost_yaw=True)
            self.assertEqual(self.s.yaw.pulse, held)
            self.assertFalse(self.s.ready or self.s.can_load or self.port.drive.stopped)
            self.assertEqual(self.s.action, "H")
        self.assertEqual((self.s.phase, self.s.press_us), ("rest", self.s.stroke.rest))
        for _ in range(90):
            self.frame(missing=True)
            self.assertFalse(self.s.can_load)
            self.assertEqual(self.s.yaw.pulse, held)
        for _ in range(30):
            self.frame()
        self.assertTrue(self.s.can_load and self.s.yaw.armed)
        self.assertEqual((self.s.shots, self.s.phase), (0, "rest"))

    def test_timeout_returns_without_fire(self):
        self.loaded()
        for _ in range(160):
            self.frame()
        self.assertEqual((self.s.shots, self.s.phase), (0, "rest"))
        self.assertIn("timed out", self.s.reason)

    def test_watchdog_partial_packet_and_bad_commands_stop_both(self):
        for message in (b"FF15002500\n", b"HL15002500\n", b"HH14992500\n", b"X", b"HH1500"):
            port = Port()
            port.write(b"HH15002500\n")
            port.now = 90
            port.write(message)
            if message == b"HH1500":
                port.drive.tick(150)
            self.assertTrue(port.drive.stopped)
            for output in port.channels.values():
                output.duty_ns.assert_called_with(0)

    def test_lost_ack_never_retries(self):
        self.loaded()
        with patch.object(self.port, "read_until", return_value=b""):
            with self.assertRaisesRegex(RuntimeError, "acknowledgement"):
                self.frame("f")
        self.assertEqual(sum(m.startswith(b"FF") for m in self.port.messages), 1)
        self.assertEqual(self.s.shots, 0)

    def test_stroke_validation_and_program(self):
        with self.assertRaises(ValueError):
            Stroke(1495, 2500, 2500, 200, 120, 80, 4200)
        program = station.program(self.s.yaw.mapping, 32, self.s.stroke)
        self.assertIn(b"Stroke(572, 2052, 2500, 200, 120, 80, 4200)", program)
        compile(program, "ram", "exec")
