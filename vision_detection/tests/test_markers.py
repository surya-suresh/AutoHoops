"""Multitag pose estimation without a previously captured launcher zero."""
import json
import unittest

import cv2
import numpy as np

from markers import MarkerDetector, RigLayout
from vision import rig_config


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.cfg = rig_config(simulated=True)
        self.cfg['launcher']['zero_corners_px'] = None
        self.layout = RigLayout(self.cfg)
        self.R = np.array([[0., 1., 0.], [.6, 0., -.8], [-.8, 0., -.6]])
        self.t = np.array([-.023, .12, .57])

    def project(self, yaw=18., offset=-.035):
        camera = self.cfg['camera']
        xyz = self.layout.corners.copy()
        xyz[1] = xyz[1] @ cv2.Rodrigues(np.array([0., 0., np.radians(yaw)]))[0].T
        xyz[2, :, 1] += offset
        pts = cv2.projectPoints(xyz.reshape(-1, 3), self.R, self.t,
                                np.array(camera['matrix']), np.array(camera['distortion']))[0]
        return dict(zip([9, 7, 8], pts.reshape(3, 4, 2)))

    def test_transforms_after_repositioning_camera(self):
        for yaw, offset in [(18., -.035), (-29., .024)]:
            state = self.layout.estimate(self.project(yaw, offset))
            json.dumps(state, allow_nan=False)
            self.assertEqual(state['status'], 'tracked')
            np.testing.assert_allclose(np.array(state['T_camera_base'])[:3],
                                       np.column_stack([self.R, self.t]), atol=1e-6)
            self.assertAlmostEqual(state['yaw_deg'], yaw, places=4)
            self.assertAlmostEqual(state['hoop_offset_m'], offset, places=6)
            rim = np.array(state['T_base_launcher']) @ state['T_launcher_rim']
            np.testing.assert_allclose(rim, state['T_base_rim'], atol=1e-7)
            np.testing.assert_allclose(rim[:3, 3], [-.230, offset, .170], atol=1e-6)
            self.R = cv2.Rodrigues(np.array([.1, -.1, .2]))[0] @ self.R
            self.t += [.03, .005, .1]

    def test_occluded_tags_never_reuse_old_transforms(self):
        all_tags = self.project()
        self.assertEqual(self.layout.estimate(all_tags)['status'], 'tracked')
        for ids in ([7, 8], [9, 7], [9, 8], [9], []):
            out = self.layout.estimate({i: all_tags[i] for i in ids})
            self.assertEqual(out['status'], 'partial' if 9 in ids else 'missing')
            self.assertEqual(out['T_camera_base'] is not None, 9 in ids)
            self.assertEqual(out['T_base_launcher'] is not None, ids == [9, 7])
            self.assertEqual(out['T_base_rim'] is not None, ids == [9, 8])
            self.assertIsNone(out['T_launcher_rim'])

    def test_unreliable_inputs(self):
        bad = self.project()
        bad[8][0] += 50
        for tags in (bad, self.project(yaw=49), self.project(offset=.065)):
            state = self.layout.estimate(tags)
            self.assertEqual(state['status'], 'rejected')
            self.assertIsNone(state['T_camera_base'])
        del self.cfg['camera']['distortion']
        self.assertEqual(self.layout.estimate(bad)['status'], 'uncalibrated')
        self.cfg['references']['court']['id'] = 7
        with self.assertRaises(ValueError):
            RigLayout(self.cfg)

    def test_duplicate_id_invalidates_only_that_marker(self):
        image = np.full((220, 620), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for left, key in zip([40, 180, 320, 460], [7, 8, 9, 8]):
            image[50:170, left:left+120] = cv2.aruco.generateImageMarker(dictionary, key, 120)
        tags = MarkerDetector(self.cfg['launcher']).detect(image)
        self.assertEqual(set(tags), {7, 9})
