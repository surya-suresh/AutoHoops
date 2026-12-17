"""Multitag pose estimation without a previously captured launcher zero."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from calibrate_launcher import centered_config
from launcher import BALL, BALL_R, RigPose
from markers import MarkerDetector, RigLayout, mount, transform
from vision import VisionPipeline, rig_config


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
        return dict(zip([6, 7, 2], pts.reshape(3, 4, 2)))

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
        for ids in ([7, 2], [6, 7], [6, 2], [6], []):
            out = self.layout.estimate({i: all_tags[i] for i in ids})
            self.assertEqual(out['status'], 'partial' if 6 in ids else 'missing')
            self.assertEqual(out['T_camera_base'] is not None, 6 in ids)
            self.assertEqual(out['T_base_launcher'] is not None, ids == [6, 7])
            self.assertEqual(out['T_base_rim'] is not None, ids == [6, 2])
            self.assertIsNone(out['T_launcher_rim'])

    def test_signed_rates_use_capture_times_and_clear_on_dropout(self):
        pipeline = VisionPipeline(self.cfg)
        frame = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(pipeline.launcher.detector, 'detect') as detect:
            for i, t in enumerate([0., .015, .055, .080, .110, .125, .146, .16, .4]):
                detect.return_value = {} if i == 4 else self.project(30 * t, -.08 * t)
                state, _ = pipeline.process(frame, 5000 + t)
                self.assertEqual(state['schema'], 2)
                self.assertIsNone(state['launcher']['ball_in_cup'])
                yaw, rail = state['launcher']['yaw_rate_deg_s'], state['rig']['hoop_velocity_m_s']
                if i in (2, 3, 7):
                    self.assertAlmostEqual(yaw, 30, places=3)
                    self.assertAlmostEqual(rail, -.08, places=5)
                else:
                    self.assertEqual((yaw, rail), (None, None))

    def test_release_timestamp_survives_one_frame_event_and_clears_on_reset(self):
        pipeline = VisionPipeline(self.cfg)
        frame = np.zeros((720, 1280, 3), np.uint8)
        angles = [3, None, 0, 4, 1, 0, None]
        with patch.object(pipeline.launcher.detector, 'detect', return_value=self.project()), \
                patch('launcher.read_lever', side_effect=[(None, a, None) for a in angles]):
            states = [pipeline.process(frame, i/30)[0]['launcher'] for i in range(len(angles))]
        self.assertEqual([s['lever'] for s in states],
                         ['press', 'unknown', 'rest', 'press', 'release', 'rest', 'unknown'])
        self.assertEqual([s['last_release_t_s'] for s in states], [None]*4 + [4/30]*3)
        pipeline.reset()
        self.assertIsNone(pipeline.process(frame, 0)[0]['launcher']['last_release_t_s'])

    def test_unreliable_inputs(self):
        bad = self.project()
        bad[2][0] += 50
        for tags, failed in ((bad, 'hoop'), (self.project(yaw=49), 'launcher'),
                             (self.project(offset=.065), 'hoop')):
            state = self.layout.estimate(tags)
            self.assertEqual(state['status'], 'partial')
            self.assertEqual(state[failed + '_status'], 'rejected')
            self.assertIsNone(state['T_launcher_rim'])
            self.assertEqual(state['T_base_launcher'] is None, failed == 'launcher')
            self.assertEqual(state['T_base_rim'] is None, failed == 'hoop')
        bad[7][1] += 50
        self.assertEqual(self.layout.estimate(bad)['status'], 'rejected')
        del self.cfg['camera']['distortion']
        self.assertEqual(self.layout.estimate(bad)['status'], 'uncalibrated')
        self.cfg['references']['court']['id'] = 7
        with self.assertRaises(ValueError):
            RigLayout(self.cfg)

    def test_rail_survives_bad_launcher_without_red_or_old_zero(self):
        self.cfg['hoop']['enabled'] = False
        self.cfg['launcher']['zero_corners_px'] = rig_config(simulated=True)['launcher']['zero_corners_px']
        pipeline = VisionPipeline(self.cfg)
        image = np.zeros((720, 1280, 3), np.uint8)
        with patch.object(pipeline.launcher.detector, 'detect') as detect:
            for i in range(4):
                tags = self.project(offset=.01 * i / 30)
                tags[7][0] += 45
                detect.return_value = tags
                state, _ = pipeline.process(image, i / 30)
                rig = state['rig']
                self.assertIsNone(state['hoop'])
                self.assertIsNone(rig['rim_check_px'])
                self.assertEqual(rig['hoop_status'], 'tracked')
                self.assertEqual(state['launcher']['status'], 'rejected')
                self.assertIsNone(state['launcher']['yaw_deg'])
                self.assertIsNone(rig['T_launcher_rim'])
                expected = RigPose(self.cfg, transform(self.R, self.t)).project(
                    [self.layout.rim + [0, .01 * i / 30, 0]], 0)
                np.testing.assert_allclose(rig['rim_px'], expected[0], atol=1e-4)
            self.assertAlmostEqual(rig['hoop_velocity_m_s'], .01, places=5)

    def test_direct_tag_pose_is_independent_of_mount_and_model_limits(self):
        pipeline = VisionPipeline(self.cfg)
        image = np.zeros((720, 1280, 3), np.uint8)
        tags = self.project(yaw=49)
        camera = transform(self.R, self.t)
        turn = transform(cv2.Rodrigues(np.array([0., 0., np.radians(49)]))[0], np.zeros(3))
        marker = turn @ mount(self.cfg['launcher'])
        court = mount(self.cfg['references']['court'])
        with patch.object(pipeline.launcher.detector, 'detect', return_value=tags):
            obs = pipeline.process(image, 0)[0]['launcher']
            self.assertEqual(obs['status'], 'rejected')
            self.assertIsNone(obs['yaw_deg'])
            self.assertIsNone(obs['ball_in_cup'])
            self.assertLess(obs['marker_error_px'], 1e-4)
            np.testing.assert_allclose(obs['T_camera_marker'], camera @ marker, atol=1e-5)
            np.testing.assert_allclose(obs['T_court_marker'], np.linalg.inv(court) @ marker, atol=1e-5)
            del tags[6], tags[2]
            obs = pipeline.process(image, .04)[0]['launcher']
            np.testing.assert_allclose(obs['marker_camera_m'], (camera @ marker)[:3, 3], atol=1e-5)
            self.assertIsNone(obs['T_court_marker'])
            tags.clear()
            obs = pipeline.process(image, .08)[0]['launcher']
            self.assertIsNone(obs['marker_camera_m'])
            self.assertIsNone(obs['T_camera_marker'])
            self.assertIsNone(obs['marker_error_px'])

    def test_inconsistent_joint_fit_keeps_only_independent_hoop(self):
        tags = self.project()
        fit = self.layout._fit

        def disagree(indices, *args):
            T, yaw, offset, rms = fit(indices, *args)
            return T, yaw, offset, 3. if len(indices) == 3 else rms

        with patch.object(self.layout, '_fit', side_effect=disagree):
            rig = self.layout.estimate(tags)
        self.assertEqual(rig['status'], 'partial')
        self.assertEqual(rig['launcher_status'], 'inconsistent')
        self.assertEqual(rig['joint_error_px'], 3.)
        self.assertAlmostEqual(rig['hoop_offset_m'], -.035)
        self.assertIsNone(rig['T_base_launcher'])
        self.assertIsNone(rig['T_launcher_rim'])

    def test_independent_yaw_ignores_translation_and_absent_board(self):
        pipeline = VisionPipeline(self.cfg)
        image = np.zeros((720, 1280, 3), np.uint8)
        cfg = self.cfg['camera']
        with patch.object(pipeline.launcher.detector, 'detect') as detect:
            for i, yaw in enumerate((-21., -20., -19.)):
                self.R = cv2.Rodrigues(np.array([.01, -.02, .04]))[0] @ self.R
                tags = self.project(yaw=yaw)
                del tags[2]
                # Rotate the paper and give it a deliberately wrong pivot radius.
                turn = cv2.Rodrigues(np.array([0., 0., np.radians(yaw)]))[0]
                points = self.layout.corners[1] @ turn.T + [.02, .012*i, -.012]
                tags[7] = cv2.projectPoints(points, self.R, self.t, np.array(cfg['matrix']),
                                            np.array(cfg['distortion']))[0].reshape(4, 2)
                detect.return_value = tags
                state = pipeline.process(image, i / 30)[0]
                self.assertNotEqual(state['rig']['status'], 'tracked')
                self.assertAlmostEqual(state['launcher']['marker_yaw_deg'], yaw, places=4)
            self.assertAlmostEqual(state['launcher']['marker_yaw_rate_deg_s'], 30., places=3)
            del tags[6]
            obs = pipeline.process(image, .11)[0]['launcher']
            self.assertIsNotNone(obs['marker_camera_m'])
            self.assertIsNone(obs['marker_yaw_deg'])
            self.assertIsNone(obs['marker_yaw_rate_deg_s'])

    def test_centered_preview_fits_mount_and_seat_without_changing_lens_file(self):
        image = np.zeros((720, 1280, 3), np.uint8)
        self.cfg['launcher']['center_m'] = [.073, .034, .165]
        self.cfg['launcher']['tilt_deg'] = 31.
        self.layout = RigLayout(self.cfg)
        tags = self.project(yaw=0)
        pose = RigPose(self.cfg, transform(self.R, self.t))
        ball = BALL[0] + [.002, .006, .003]
        point = tuple(np.rint(pose.project([ball], 0)[0]).astype(int))
        radius = round(BALL_R * pose.K[0, 0] / (self.R[2] @ ball + self.t[2]))
        cv2.circle(image, point, radius, (30, 125, 245), -1)
        stock = rig_config(simulated=True)
        with patch.object(MarkerDetector, 'detect', return_value=tags):
            preview = centered_config(stock, image, point)
            self.assertEqual(preview['launcher']['calibration_mode'], 'single_view')
            self.assertIsNone(preview['launcher']['zero_corners_px'])
            np.testing.assert_allclose(mount(preview['launcher']), mount(self.cfg['launcher']), atol=1e-5)
            np.testing.assert_allclose(preview['launcher']['yaw_reference_axes'],
                                       mount(self.cfg['launcher'])[:3, :3], atol=1e-5)
            self.assertEqual(stock, rig_config(simulated=True))
            with self.assertRaises(ValueError):
                centered_config(stock, np.zeros_like(image), point)
            del tags[7]
            with self.assertRaisesRegex(ValueError, 'tag'):
                centered_config(stock, image, point)
        for axes in (np.diag([-1, 1, 1]), np.ones((3, 3))):
            with self.assertRaisesRegex(ValueError, 'axes'):
                mount(dict(axes=axes))

    def test_duplicate_id_invalidates_only_that_marker(self):
        image = np.full((220, 620), 255, np.uint8)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for left, key in zip([40, 180, 320, 460], [7, 8, 9, 8]):
            image[50:170, left:left+120] = cv2.aruco.generateImageMarker(dictionary, key, 120)
        tags = MarkerDetector(self.cfg['launcher']).detect(image)
        self.assertEqual(set(tags), {7, 9})
