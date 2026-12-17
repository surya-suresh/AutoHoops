"""Exercise the same CLI, camera handoff, dashboard and logs used in the lab."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from backend.config import load_config, make_policy, vision_config
from backend.aim.hoop import HoopFollow
from backend.ah1.dashboard import _fit_label, dashboard
from backend.ah1.policies import CamPolicy, RailPolicy, PixelPolicy
from backend.run import Operator, configure, main, options, press_allowed, run_live, show
from backend.ah1.session import Session
from backend.stream import Observation
from backend.ah1.transport import DryRun


def observation(i, *, present=True, lever="rest", yaw=0.0, preloaded=False):
    t = i / 30
    if preloaded:
        lever = "press"
    state = dict(schema=2, t_s=t, rig=dict(status="tracked"), hoop=dict(observed=True),
                 launcher=dict(status="tracked", lever=lever, lever_deg=4. if preloaded else 0.,
                               preload_observed=preloaded, ball_in_cup=present, yaw_deg=yaw,
                               yaw_rate_deg_s=0.))
    return Observation(i, t, t, None, state, t + .005)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = load_config()
        self.link = DryRun()
        self.session = Session(self.link, lambda _: (0., True), self.cfg, Mock(), arm_once=True)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)

    def write(self, obj):
        path = self.path / "settings.json"
        path.write_text(json.dumps(obj))
        return path

    def test_profile_precedence_and_camera_pairing(self):
        cfg = self.write(dict(pid=dict(kp=.15), prediction=dict(policy="rail"),
                              profiles=dict(physical=dict(pid=dict(kp=.42)),
                                            sim=dict(camera=dict(fps=60)))))
        self.assertAlmostEqual(load_config("physical", cfg)["pid"]["kp"], .42)
        args = options(["--sim-rig", "--print-config", "--control-config", str(cfg),
                        "--horizon-s", ".66", "--policy", "cam"])
        effective = configure(args)
        self.assertEqual(effective["profile"], "sim")
        self.assertEqual(effective["control"]["prediction"]["policy"], "cam")
        self.assertEqual(effective["control"]["pid"]["kp"], .15)
        self.assertEqual(effective["vision"]["camera"]["fps"], 60)
        self.assertEqual(effective["vision"]["prediction"]["horizon_s"], .66)
        self.assertEqual(load_config()["pid"], self.cfg["pid"])

    def test_invalid_tuning_and_mismatched_intrinsics(self):
        for values in (dict(pid=dict(p=.4)), dict(yaw=dict(limit_deg=40)),
                       dict(pid=dict(ki=float("nan"))), dict(ball=dict(empty_frames=1.5)),
                       dict(communication=dict(max_age_ms=151)), dict(profiles=dict(real={})),
                       dict(fsm=dict(max_hold_s=5)), dict(fsm=dict(preload_frames=1.5)),
                       dict(fsm=dict(preload_timeout_s=5)), dict(fsm=dict(recovery_timeout_s=.2))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                load_config("physical", self.write(values))
        self.cfg["camera"]["height"] = 480
        with self.assertRaisesRegex(ValueError, "resolution"):
            vision_config(self.cfg, True)

    def test_pid_overrides_reach_controller_and_logs(self):
        path = self.write(dict(pid=dict(kp=.1, ki=.2)))
        cfg = configure(options(["--print-config", "--control-config", str(path),
                                 "--kp", ".32", "--kd", "0"]))["control"]
        session = Session(self.link, make_policy(cfg, {}), cfg, Mock())
        game = session.sample(observation(0), 0.)
        self.assertEqual(game["pid_gains"], dict(kp=.32, ki=.2, kd=0.))
        self.assertEqual(session.log.append.call_args.args[0]["game"]["pid_gains"], game["pid_gains"])
        self.assertEqual(game["pid"], dict(p=0., i=0., d=0.))
        for key, value in [("--kp", "-1"), ("--ki", "nan"), ("--kd", "inf")]:
            with self.assertRaisesRegex(ValueError, "Invalid pid"):
                configure(options(["--print-config", key, value]))

    def forecast_frame(self, i, y, *, preloaded=False):
        item = observation(i, preloaded=preloaded)
        item.state["launcher"]["marker_yaw_deg"] = 0.
        rig = item.state["rig"]
        rig["hoop_status"] = "missing" if y is None else "tracked"
        if y is not None:
            rim = np.eye(4)
            rim[0, 3] = -.23
            rig.update(T_base_rim=rim.tolist(), hoop_offset_m=float(y))
        return item

    def test_default_backend_matches_p_mode_arrival_and_preview(self):
        for profile in ("sim", "physical"):
            cfg = load_config(profile)
            policy = make_policy(cfg, {})
            session = Session(DryRun(), policy, cfg, Mock())
            follow = HoopFollow(cfg["prediction"])
            for i in range(80):
                t = i / 30
                item = self.forecast_frame(i, follow.cycle.offset(t))
                follow.update(item.state, t)
                game = session.sample(item, t)
                self.assertEqual(game["policy"], "predict")
                self.assertEqual(game["target_deg"], follow.arrival)
                self.assertEqual(game["preview_deg"], follow.intercept)
                if i == 0:
                    self.assertIsNone(game["target_deg"])
                if i > 40:
                    self.assertIsNotNone(game["target_deg"])
            self.assertNotEqual(game["target_deg"], game["preview_deg"])

    def test_missing_hoop_can_only_track_during_bounded_gap(self):
        policy = make_policy(self.cfg, {})
        session = Session(self.link, policy, self.cfg, Mock(), arm_once=True)
        for i in range(43):
            t = i / 30
            item = self.forecast_frame(i, policy.cycle.offset(t) if i < 35 else None,
                                       preloaded=i >= 22)
            game = session.sample(item, t)
            if 35 <= i < 42:
                self.assertEqual(game["forecast_source"], "cycle")
                self.assertEqual(game["game_state"], "aiming")
                self.assertFalse(game["window_open"])
                self.assertFalse(game["settled"])
        self.assertEqual(game["fault"], "cue_lost")
        self.assertEqual(session.presses, 0)

    def test_stationary_forecast_requires_evidence_and_cannot_arm_on_loss(self):
        policy = make_policy(self.cfg, {})
        session = Session(self.link, policy, self.cfg, Mock())
        for i in range(17):
            item = self.forecast_frame(i, .01 if i < 16 else None)
            game = session.sample(item, item.t_s)
            self.assertEqual(game["window_open"], i == 15)
        self.assertFalse(session.controller.request_launch())

    def test_old_calibration_preserved_with_new_threshold_defaults(self):
        calibration = vision_config(self.cfg, False)
        del calibration["launcher"]["cup"]
        calibration["launcher"]["id"] = 11
        path = self.write(calibration)
        merged = vision_config(self.cfg, False, path)
        self.assertEqual(merged["launcher"]["id"], 11)
        self.assertIn("empty_min_red", merged["launcher"]["cup"])
        with self.assertRaisesRegex(ValueError, "lens"):
            configure(options(["--config", str(path), "--port", "mock"]))

    def test_operator_cancel_priority_and_no_deferred_request(self):
        op = Operator(150)
        for key in "ars":
            op.key(ord(key))
        self.assertEqual(op.take(), "stop")
        self.assertIsNone(op.take())
        with patch("backend.run.time.monotonic", side_effect=[1., 1.2]):
            op.key(ord("a"))
            self.assertIsNone(op.take())
        op.key(ord("a"))
        self.assertEqual(op.take(), "launch")
        self.assertIsNone(op.take())

    def test_tag_only_gate_applies_to_control_and_usb(self):
        op = Operator(150)
        stream = Mock(error=None)
        stream.raw.closed = False
        item = stream.latest = observation(4)
        item.state['hoop'] = None
        rim = np.eye(4)
        rim[0, 3] = -.23
        rig = item.state['rig']
        rig.update(hoop_status='tracked', T_base_rim=rim.tolist(), hoop_offset_m=.01,
                   hoop_velocity_m_s=0.)
        game = self.session.controller
        game.policy = PixelPolicy(500, 10)
        self.assertFalse(game.tracking_valid(item.state))
        for policy in (CamPolicy(), RailPolicy(vision_config(self.cfg, True)['camera'])):
            game.policy = policy
            self.assertTrue(game.tracking_valid(item.state))
            self.assertTrue(press_allowed(op, stream, item, game, True, preload=True))
            self.assertIsNotNone(policy(item.state))
            for key, value in [('status', 'partial'), ('hoop_status', 'rejected'),
                               ('T_base_rim', None), ('hoop_offset_m', float('nan'))]:
                original, rig[key] = rig[key], value
                item.state['hoop'] = dict(observed=True)
                self.assertFalse(game.tracking_valid(item.state))
                self.assertIsNone(policy(item.state))
                self.assertFalse(press_allowed(op, stream, item, game, True, preload=True))
                rig[key] = original
                item.state['hoop'] = None

    def test_single_view_is_preview_only(self):
        v = vision_config(self.cfg, True)
        v['launcher']['calibration_mode'] = 'single_view'
        args = ['--source', '0', '--config', str(self.write(v))]
        self.assertFalse(configure(options(args))['hardware'])
        with self.assertRaisesRegex(ValueError, 'preview only'):
            configure(options(args + ['--port', '/dev/mock']))

    def test_aiming_with_independent_tags_does_not_require_a_joint_fit(self):
        game = self.session.controller
        item = observation(0)
        op = Operator(150)
        stream = Mock(error=None, latest=item)
        stream.raw.closed = False
        item.state["launcher"]["marker_yaw_deg"] = 2.
        rim = np.eye(4)
        rim[0, 3] = -.23
        rig = item.state["rig"]
        rig.update(status="partial", hoop_status="tracked", launcher_status="inconsistent",
                   hoop_offset_m=.01, hoop_velocity_m_s=0., T_base_rim=rim.tolist())
        for policy in (CamPolicy(), RailPolicy(vision_config(self.cfg, True)["camera"])):
            game.policy = policy
            self.assertTrue(game.tracking_valid(item.state))
            self.assertIsNotNone(policy(item.state))
            self.assertTrue(press_allowed(op, stream, item, game, True, preload=True))
            for obj, key, value in ((rig, "hoop_status", "missing"), (item.state["launcher"], "status", "missing"),
                                    (item.state["launcher"], "marker_yaw_deg", None)):
                original, obj[key] = obj[key], value
                self.assertFalse(game.tracking_valid(item.state))
                self.assertIsNone(policy(item.state))
                self.assertFalse(press_allowed(op, stream, item, game, True, preload=True))
                obj[key] = original

    def test_pid_and_ticket_use_tag_measurement_not_joint_yaw(self):
        game = self.session.controller
        op = Operator(150)
        stream = Mock(error=None)
        stream.raw.closed = False
        for i in range(game.ball["present_frames"]):
            item = observation(i, yaw=10.)
            item.state['launcher']['marker_yaw_deg'] = 0.
            game.update(item.state, item.t_s)
        self.assertTrue(game.request_launch())
        item = observation(i+1, yaw=10.)
        item.state['launcher']['marker_yaw_deg'] = 0.
        self.assertEqual(game.update(item.state, item.t_s)['command_deg'], 0.)
        stream.latest = observation(i+2, yaw=10.)
        for yaw, allowed in [(0., True), (5., False), (None, False)]:
            stream.latest.state['launcher']['marker_yaw_deg'] = yaw
            self.assertEqual(press_allowed(op, stream, item, game, True, preload=True), allowed)

    def test_new_cue_can_veto_single_use_usb_ticket(self):
        op = Operator(150)
        game = self.session.controller
        game.target = 0.
        stream = Mock(error=None)
        stream.raw.closed = False
        item = observation(4, preloaded=True)
        stream.latest = observation(5)
        self.assertTrue(press_allowed(op, stream, observation(4), game, True, preload=True))
        stream.latest = observation(5, yaw=25)
        self.assertFalse(press_allowed(op, stream, observation(4), game, True, preload=True))
        self.assertFalse(press_allowed(op, stream, item, game, True))
        stream.latest = observation(5, preloaded=True)
        self.assertTrue(press_allowed(op, stream, item, game, True))
        self.assertFalse(press_allowed(op, stream, item, game, True, preload=True))
        for key, value in [("yaw_rate_deg_s", 12.), ("yaw_rate_deg_s", float("nan")),
                           ("lever_deg", None), ("preload_exceeded", True),
                           ("last_release_t_s", (item.t_s + stream.latest.t_s) / 2)]:
            stream.latest = observation(5, preloaded=True)
            stream.latest.state["launcher"][key] = value
            self.assertFalse(press_allowed(op, stream, item, game, True))
        for newer in (observation(5, present=False, preloaded=True), observation(5, lever="press"),
                      observation(5, preloaded=True, yaw=1.2), observation(6, preloaded=True, yaw=None),
                      observation(16, preloaded=True), None):
            stream.latest = newer
            self.assertFalse(press_allowed(op, stream, item, game, True))
        stream.latest = item
        with patch("backend.run.time.monotonic", return_value=item.read_s + .16):
            self.assertFalse(press_allowed(op, stream, item, game, False))
        op.key(ord("s"))
        self.assertFalse(press_allowed(op, stream, item, game, True))

    def test_camera_stall_and_reset_require_current_cues(self):
        for i in range(6):
            item = observation(i)
            self.session.sample(item, item.t_s)
        self.assertEqual(self.link.status(), "preloading")
        self.session.tick(item.t_s + .16)
        self.assertEqual(self.session.summary()["fault"], "camera_timeout")
        self.assertEqual(self.link.status(), "returning")
        self.assertTrue(self.session.display[2]["stale"])
        self.session.sample(observation(10, present=None), 10/30, action="reset")
        self.assertEqual(self.session.summary()["fault"], "camera_timeout")
        self.session.sample(observation(16), 16/30, action="reset")
        self.assertEqual(self.link.status(), "idle")
        self.assertIsNone(self.session.summary()["fault"])
        self.assertFalse(self.session.last["authorized"])

    def test_headless_live_camera_releases_on_eof(self):
        camera = Mock()
        camera.read.side_effect = [(True, "frame"), (False, None)]
        pipeline = Mock()
        def process(image, t):
            state = observation(1).state
            state["t_s"] = t
            return state, None
        pipeline.process.side_effect = process
        result = run_live(camera, pipeline, False, self.session, None, 0)
        self.assertEqual((result["captured"], result["processed"], self.session.frames), (1, 1, 1))
        camera.release.assert_called_once()
        self.assertFalse(self.link.driver.enabled)

    def test_cancel_starts_return_at_current_camera_time(self):
        for i in range(30):
            self.session.sample(observation(i, preloaded=i >= 10), i/30)
            if self.session.last["game_state"] == "aiming":
                break
        self.assertEqual(self.session.last["game_state"], "aiming")
        held = self.link.game.depth
        out = self.session.sample(observation(i+1, preloaded=True), (i+1)/30, action="stop")
        self.assertEqual(out["phase"], "returning")
        self.assertEqual(self.link.game.depth, held)
        self.assertEqual(out["launches"], 0)

    def test_dashboard_distinguishes_corner_error_and_yaw_limit(self):
        rig = dict(status="tracked", joint_error_px=2.33, max_joint_error_px=3.)
        self.assertEqual(_fit_label(rig), "tracked  2.33 / 3 px")
        rig.update(status="partial", fit_rejection=dict(fit="joint", reason="yaw_deg", value=-38.1, limit=37))
        self.assertEqual(_fit_label(rig), "yaw 38.1 > 37 deg")
        rig["fit_rejection"] = dict(fit="launcher", reason="error_px", value=2.4, limit=2.)
        self.assertEqual(_fit_label(rig), "launcher 2.40 > 2 px")

    def test_dashboard_never_writes_to_vision_input(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        def draw(frame, state, show_diagnostics):
            frame[:] = 255
            return frame
        result = dashboard(image, {}, self.session.last, {"link": "MOCK"}, draw)
        self.assertFalse(image.any())
        self.assertTrue(result[:, :1280].all())
        self.assertGreater(result.shape[1], image.shape[1])

    def test_checkerboard_toggle_only_runs_on_mock_preview(self):
        vision = Mock()
        vision.draw.side_effect = lambda frame, *args, **kwargs: frame
        vision.cv2.waitKey.side_effect = [ord("k"), -1, -1, ord("k")]
        op = Operator(100)
        item = Mock(image=np.zeros((720, 1280, 3), np.uint8), state={})
        snapshot = (item, self.session.last, {"link": "MOCK"})
        show(vision, op, snapshot)
        vision.board_preview.assert_not_called()
        show(vision, op, snapshot)
        self.assertIs(vision.board_preview.call_args.args[0], item.image)
        show(vision, op, snapshot, hardware=True)
        show(vision, op, snapshot, hardware=True)
        vision.board_preview.assert_called_once()
        self.assertIsNone(op.take())

    def test_cli_round_trip_uses_observations_only(self):
        path = self.path / "states.jsonl"
        rows = []
        for i in range(40):
            state = observation(i, present=i < 23, preloaded=10 <= i < 23,
                                lever="release" if i == 23 else "rest").state
            state.update(prediction=dict(x_px=320, target_t_s=state["t_s"]+.466))
            state["hoop"]["velocity_ready"] = True
            rows.append(json.dumps(state))
        path.write_text("\n".join(rows))
        for run in ("first", "replay", "unarmed"):
            dest = self.path / run
            main(["--sim-rig", "--states", str(path), "--log-dir", str(dest),
                  "--center-px", "320", "--px-per-degree", "5"] +
                 ([] if run == "unarmed" else ["--arm-once"]))
            folder, = dest.iterdir()
            path = folder / "frames.jsonl"
            summary = json.loads((folder / "summary.json").read_text())
            expected = int(run != "unarmed")
            self.assertEqual((summary["presses"], summary["launches"]), (expected, expected))
            self.assertEqual(summary["frames"], 40)
            self.assertEqual(summary["log_drops"], 0)
            self.assertIsNone(summary["fault"])
            self.assertFalse(json.loads((folder / "config.json").read_text())["hardware"])
            logged = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["vision"] for r in logged], list(map(json.loads, rows)))
            self.assertTrue(any(r["transition"] for r in logged))
            if expected:
                self.assertEqual({r["game"]["game_state"] for r in logged}, {
                    "waiting_for_ball", "ball_in", "preloading", "loaded", "aiming",
                    "ready", "release", "launched", "recovering"})
            self.assertIn("pid", logged[-1]["game"])
            self.assertEqual(logged[-1]["metrics"]["age_ms"], 0)
