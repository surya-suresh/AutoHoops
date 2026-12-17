"""Station configuration, replay and virtual hardware boundaries."""
import io
import json
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import tempfile
import unittest

from backend.config import load_config, vision_config
from backend.run import configure, main, options
from backend.replay import Replay
from backend.station import CameraPause, simulated_frame
from backend.check_replay import run


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = load_config()

    def write(self, obj):
        path = self.path / "settings.json"
        path.write_text(json.dumps(obj))
        return path

    def test_profile_precedence_and_camera_pairing(self):
        cfg = self.write(dict(pid=dict(kp=.15),
                              profiles=dict(physical=dict(pid=dict(kp=.42)),
                                            sim=dict(camera=dict(fps=60)))))
        self.assertAlmostEqual(load_config("physical", cfg)["pid"]["kp"], .42)
        args = options(["--sim-rig", "--print-config", "--control-config", str(cfg),
                        "--horizon-s", ".66"])
        effective = configure(args)
        self.assertEqual(effective["profile"], "sim")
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

    def test_old_calibration_preserved_with_new_threshold_defaults(self):
        calibration = vision_config(self.cfg, False)
        del calibration["launcher"]["cup"]
        calibration["launcher"]["id"] = 11
        path = self.write(calibration)
        merged = vision_config(self.cfg, False, path)
        self.assertEqual(merged["launcher"]["id"], 11)
        self.assertIn("empty_min_red", merged["launcher"]["cup"])

    def test_replay_has_no_physical_port(self):
        for source in [["--states", "data.jsonl"], ["--source", "0"], ["--source", "sim:cam"]]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*source, "--port", "mock"])

    def rows(self, ball=True):
        for i in range(210):
            t = i / 30
            state = simulated_frame(t, i, 0.).state
            state["t_s"] = t
            state["rig"]["hoop_offset_m"] = 0.
            state["launcher"]["ball_in_cup"] = ball and i < 50
            yield state

    def test_cli_recomputes_from_vision_only(self):
        for ball in (False, True):
            path = self.path / "input.jsonl"
            path.write_text("".join(json.dumps(dict(vision=r, action="F")) + "\n" for r in self.rows(ball)))
            folder = self.path / str(ball)
            with redirect_stdout(io.StringIO()):
                main(["--sim-rig", "--states", str(path), "--arm-once", "--kp", ".5",
                      "--log-dir", str(folder)])
            log = next(folder.iterdir())
            self.assertEqual(json.loads((log/"config.json").read_text())["control"]["pid"]["kp"], .5)
            frames = [json.loads(line) for line in (log/"frames.jsonl").read_text().splitlines()]
            self.assertEqual(sum(r["action"] == "F" for r in frames), int(ball))
            self.assertEqual(frames[-1]["phase"], "rest")

    def test_rail_replay_models(self):
        for model in ("configured", "first_order_100ms"):
            self.assertEqual(run(list(self.rows()), self.cfg, model)[0], "completed")

    def test_watchdog_and_clock(self):
        session = Replay(self.cfg)
        item = simulated_frame(0., 0, 0.)
        session.sample(item, "a")
        with self.assertRaises(ValueError):
            session.sample(item)
        with self.assertRaises(CameraPause):
            session.sample(simulated_frame(.2, 1, 0.))
        self.assertTrue(session.port.device.stopped)
        self.assertEqual(session.port.device.pwm.value, 0)
        self.assertFalse(session.station.shots)
