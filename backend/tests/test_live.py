"""Verify the station and yaw CLI against saved references without opening USB."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from backend import live


class LiveTests(unittest.TestCase):
    def test_legacy_rim_defaults_preserve_camera_fingerprint(self):
        old = {"hoop": {"rim": True, "enabled": True}}
        saved = {"hoop": {"rim": True}}
        self.assertEqual(live.profile_id(0, saved), live.profile_id(0, old))
        self.assertNotIn("enabled", saved["hoop"])
        self.assertNotEqual(live.profile_id(1, saved), live.profile_id(0, old))

    def test_horizon_override_preserves_original_camera_checks(self):
        with TemporaryDirectory() as d, patch.object(live, "OUTPUT", Path(d)):
            profile = {"camera": {"width": 1280}, "prediction": {"horizon_s": .466}}
            digest = hashlib.sha256(json.dumps([0, profile], sort_keys=True).encode()).hexdigest()
            for axis in ("press", "yaw"):
                folder = Path(d) / axis
                folder.mkdir()
                (folder / "center.json").write_text(json.dumps(
                    dict(profile=digest, axis=axis, aligned_us=1500)))
            with patch("sys.argv", ["station", "--port", "mock", "--horizon-s", ".51"]):
                args, cfg = live.live_options(argparse.ArgumentParser())
            profile["prediction"]["horizon_s"] = cfg["prediction"]["horizon_s"]
            with patch.object(live, "vision_config", return_value=profile):
                axes = ("yaw", "press")
                self.assertEqual(live.camera_profile(args, cfg, axes)["prediction"]["horizon_s"], .51)
                args.source = 1
                with self.assertRaisesRegex(ValueError, "yaw"):
                    live.camera_profile(args, cfg, axes)
                args.source = 0
                profile["camera"]["width"] = 640
                with self.assertRaisesRegex(ValueError, "yaw"):
                    live.camera_profile(args, cfg, axes)
                profile["camera"]["width"] = 1280
                (Path(d) / "press/center.json").write_text("{}")
                live.camera_profile(args, cfg, ("yaw",))
                with self.assertRaisesRegex(ValueError, "press"):
                    live.camera_profile(args, cfg, axes)
