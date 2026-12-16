"""Exercise the same CLI, camera handoff, dashboard and logs used in the lab."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from backend.config import load_config, vision_config
from backend.dashboard import dashboard
from backend.run import Operator, configure, main, options, press_allowed, run_live
from backend.session import Session
from backend.stream import Observation
from backend.transport import DryRun


def observation(i, *, present=True, lever="rest", yaw=0.0):
    t = i / 30
    state = dict(schema=2, t_s=t, rig=dict(status="tracked"), hoop=dict(observed=True),
                 launcher=dict(status="tracked", lever=lever, ball_in_cup=present, yaw_deg=yaw))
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
                       dict(communication=dict(max_age_ms=151)), dict(profiles=dict(real={}))):
            with self.subTest(values=values), self.assertRaises(ValueError):
                load_config("physical", self.write(values))
        self.cfg["camera"]["height"] = 480
        with self.assertRaisesRegex(ValueError, "resolution"):
            vision_config(self.cfg, True)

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

    def test_new_cue_can_veto_single_use_usb_ticket(self):
        op = Operator(150)
        game = self.session.controller
        game.target = 0.
        stream = Mock(error=None)
        stream.raw.closed = False
        item = observation(4)
        stream.latest = observation(5)
        self.assertTrue(press_allowed(op, stream, item, game, True))
        for newer in (observation(5, present=False), observation(5, lever="press"),
                      observation(5, yaw=1.2), observation(6, yaw=None), observation(16), None):
            stream.latest = newer
            self.assertFalse(press_allowed(op, stream, item, game, True))
        stream.latest = item
        with patch("backend.run.time.monotonic", return_value=item.read_s + .16):
            self.assertFalse(press_allowed(op, stream, item, game, False))
        op.key(ord("s"))
        self.assertFalse(press_allowed(op, stream, item, game, True))

    def test_camera_stall_and_reset_require_current_cues(self):
        for i in range(5):
            item = observation(i)
            self.session.sample(item, item.t_s)
        self.assertEqual(self.link.status(), "tracking")
        self.session.tick(item.t_s + .16)
        self.assertEqual(self.session.summary()["fault"], "camera_timeout")
        self.assertEqual(self.link.status(), "idle")
        self.assertTrue(self.session.display[2]["stale"])
        self.session.sample(observation(10, present=None), 10/30, action="reset")
        self.assertEqual(self.session.summary()["fault"], "camera_timeout")
        self.session.sample(observation(11), 11/30, action="reset")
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

    def test_dashboard_never_writes_to_vision_input(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        def draw(frame, state, show_diagnostics):
            frame[:] = 255
            return frame
        result = dashboard(image, {}, self.session.last, {"link": "MOCK"}, draw)
        self.assertFalse(image.any())
        self.assertTrue(result[:, :1280].all())
        self.assertGreater(result.shape[1], image.shape[1])

    def test_cli_round_trip_uses_observations_only(self):
        path = self.path / "states.jsonl"
        rows = []
        for i in range(40):
            state = observation(i, present=i < 18,
                                lever="release" if i == 18 else "press" if 10 <= i < 18 else "rest").state
            state.update(prediction=dict(x_px=320, target_t_s=state["t_s"]+.706))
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
            self.assertIn("pid", logged[-1]["game"])
            self.assertEqual(logged[-1]["metrics"]["age_ms"], 0)
