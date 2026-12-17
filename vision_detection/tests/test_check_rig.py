"""The two-tag camera check must stay independent of the launcher and phone lens."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from check_rig import RigCheck, Statistics, overlay
from vision import read_config, rig_config


class TwoTagTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rig_config(simulated=True)
        self.img = np.full((720, 1280, 3), 255, dtype=np.uint8)
        self.dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def insert(self, tag, x, y, turns=0):
        ink = cv2.aruco.generateImageMarker(self.dictionary, tag, 120)
        self.img[y:y+120, x:x+120] = np.rot90(ink, turns)[:, :, None]

    def test_photos_ignore_even_matching_calibration_and_visible_launcher(self):
        self.insert(6, 500, 450, 1)
        self.insert(2, 500, 70)
        self.insert(7, 960, 450)
        original = self.img.copy()
        row = RigCheck(self.cfg, photos=True).inspect(self.img)
        self.assertTrue(row['pair'])
        self.assertEqual(row['fit'], 'photo / pixels only')
        self.assertIsNone(row['rail_mm'])
        self.assertIsNone(row['separation_mm'])
        self.assertEqual({t['id'] for t in row['tags'].values()}, {2, 6})
        for role, top in [('court', [-60, 0]), ('backboard', [0, -60])]:
            tag = row['tags'][role]
            arrow = np.mean(tag['corners_px'][:2], axis=0) - tag['center_px']
            np.testing.assert_allclose(arrow, top, atol=1)
        overlay(self.img, row, None)
        np.testing.assert_array_equal(self.img, original)
        self.assertEqual(RigCheck(self.cfg).inspect(self.img[:640])['fit'],
                         'resolution mismatch / pixels only')
        self.assertEqual(RigCheck(rig_config()).inspect(self.img)['fit'], 'uncalibrated / pixels only')

    def test_loss_and_duplicates(self):
        self.insert(6, 500, 450, 1)
        check, stats = RigCheck(self.cfg), Statistics()
        stats.update(check.inspect(self.img))
        self.insert(2, 500, 70)
        stats.update(check.inspect(self.img))
        self.insert(2, 900, 70)
        for _ in range(2):
            row = check.inspect(self.img)
            self.assertEqual(row['tags']['backboard']['status'], 'duplicate')
            self.assertFalse(row['pair'])
            stats.update(row)
        result = stats.report()
        self.assertEqual(result['both_pct'], 25)
        self.assertEqual(result['longest_pair_loss_frames'], 2)
        self.assertEqual(result['court_jitter_px'], 0.)

    def test_physical_corner_order_rail_and_loss(self):
        # Explicit corners from the prints. Court starts at the near left
        # corner and goes away from the player. The board is 20 mm right.
        a = np.deg2rad(4.2856)
        dx, dz = .02 * np.cos(a), .02 * np.sin(a)
        court = np.array([[dx, -.02, -dz], [-dx, -.02, dz], [-dx, .02, dz],
                          [dx, .02, -dz]]) + [-.1461, 0., .022459]
        board = np.array([[-.2683, 0, .22], [-.2683, .04, .22],
                          [-.2683, .04, .18], [-.2683, 0, .18]])
        R = np.array([[0., 1., 0.], [.6, 0., -.8], [-.8, 0., -.6]])
        t = np.array([-.023, .12, .57])
        cam = self.cfg['camera']
        tags = {i: cv2.projectPoints(xyz, R, t, np.array(cam['matrix']),
                                     np.array(cam['distortion']))[0].reshape(4, 2)
                for i, xyz in [(6, court), (2, board)]}
        check = RigCheck(self.cfg)
        with patch.object(check.detector, 'observations', return_value=(tags, {})):
            row = check.inspect(self.img)
            self.assertEqual(row['fit'], 'accepted')
            self.assertAlmostEqual(row['rail_mm'], 20, places=3)
            self.assertAlmostEqual(row['separation_mm'], np.linalg.norm([122.2, 20, 177.541]), places=3)
            np.testing.assert_allclose(np.array(row['T_camera_base'])[:3], np.column_stack([R, t]), atol=1e-6)
            self.cfg['references']['court']['rotation_cw_deg'] = 90
            wrong = RigCheck(self.cfg)
            with patch.object(wrong.detector, 'observations', return_value=(tags, {})):
                rejected = wrong.inspect(self.img)
                self.assertEqual(rejected['fit'], 'rejected')
                self.assertIsNone(rejected['rail_mm'])
            del tags[6]
            missing = check.inspect(self.img)
            self.assertIsNone(missing['rail_mm'])
            self.assertIsNone(missing['T_court_backboard'])
            self.assertNotIn('T_base_rim', missing)

    def test_stock_upgrade_preserves_camera_file_and_custom_mounts(self):
        refs = self.cfg['references']
        refs['court'] = dict(id=9, center_m=[-.1461, .025, .022459], tilt_deg=4.2856)
        refs['backboard'] = dict(id=8, center_m=[-.2683, 0, .2], tilt_deg=90)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'calibration.json'
            path.write_text(json.dumps(self.cfg))
            updated = read_config(path)
            self.assertEqual(json.loads(path.read_text()), self.cfg)
            self.assertEqual(updated['camera'], self.cfg['camera'])
            self.assertEqual(updated['references'], rig_config(simulated=True)['references'])
            refs['court']['center_m'][1] = .01
            path.write_text(json.dumps(self.cfg))
            custom = read_config(path)['references']['court']
            self.assertEqual((custom['id'], custom['size_m'], custom['rotation_cw_deg']), (9, .036, 0))
