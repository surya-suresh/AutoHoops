"""Image and geometry tests that run without a webcam or GPU."""
import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from calibrate import calibrate_lens, set_zero
from launcher import BALL, BALL_R, CUP, LIP, LauncherTracker, RigPose, read_lever
from vision import VisionPipeline, draw, rig_config


def calibrated_fixture():
    """Known fixed 720p view, independent of the user's camera calibration."""
    return rig_config(simulated=True)


def marker_frame(marker_id=7, duplicate=False):
    frame = np.full((720, 1280, 3), 230, np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    tag = cv2.aruco.generateImageMarker(dictionary, marker_id, 120)
    frame[340:460, 500:620] = tag[:, :, None]
    if duplicate:
        frame[340:460, 720:840] = tag[:, :, None]
    return frame


class RigTests(unittest.TestCase):
    def test_preview_ball_is_independent_of_lever_and_ignores_spares(self):
        cfg = calibrated_fixture()
        cfg['launcher']['calibration_mode'] = 'single_view'
        cfg['ball'].update(track_from_cup=False, min_area=10000)
        pipeline = VisionPipeline(cfg)
        pose = pipeline.launcher.pose
        frame = np.zeros((720, 1280, 3), np.uint8)
        s = dict(ball_in_cup=None, marker_yaw_deg=0., lever_deg=None)

        def observe(t):
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            return pipeline._track_ball(hsv, s, t, frame)[0]

        cv2.circle(frame, (350, 350), 30, (30, 125, 245), -1)
        self.assertIsNone(observe(0.))
        self.assertIsNone(s['rest_cup'])
        point = tuple(np.rint(pose.project(BALL, 0)[3]).astype(int))
        radius = round(BALL_R * pose.K[0, 0] / (pose.R[2] @ BALL[3] + pose.pivot[2]))
        cv2.circle(frame, point, radius, (0, 0, 245), -1)
        self.assertIsNone(observe(.03))
        self.assertIs(s['rest_cup'], False)
        cv2.circle(frame, point, radius, (30, 125, 245), -1)
        cv2.line(frame, (point[0]-radius, point[1]), (point[0]+radius, point[1]), (0, 0, 0), 3)
        self.assertTrue(observe(.06)['observed'])
        self.assertTrue(s['ball_near_cup'])
        self.assertIs(s['rest_cup'], True)
        self.assertIsNone(s['ball_in_cup'])
        self.assertIsNone(s['lever_deg'])

    def test_visible_ball_with_search_box_beyond_bottom_edge(self):
        from launcher import near_cup_ball
        cfg = calibrated_fixture()
        pose = RigPose(cfg)
        radius = round(BALL_R * pose.K[0, 0] / (pose.R[2] @ BALL[3] + pose.pivot[2]))
        for clearance, expected in ((1.65, True), (.35, False)):
            pose.K[1, 2] += 720 - radius * clearance - pose.project(BALL, 0)[3, 1]
            point = tuple(np.rint(pose.project(BALL, 0)[3]).astype(int))
            frame = np.zeros((720, 1280, 3), np.uint8)
            cv2.circle(frame, point, radius, (30, 125, 245), -1)
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            match = near_cup_ball(frame, hsv, pose, 0., cfg['ball'])
            self.assertEqual(match is not None, expected)

    def test_confirmed_seat_survives_flight_mask_miss(self):
        cfg = calibrated_fixture()
        cfg['ball']['track_from_cup'] = False
        pipeline = VisionPipeline(cfg)
        hsv = np.zeros((720, 1280, 3), np.uint8)
        s = dict(ball_in_cup=True, yaw_deg=0., lever_deg=0.)
        self.assertTrue(pipeline._track_ball(hsv, s, 0.)[0]['observed'])

    def test_simulator_calibration_is_separate_and_ignores_spares(self):
        pipeline = VisionPipeline(rig_config(simulated=True))
        self.assertIsNone(VisionPipeline(rig_config()).launcher.pose)
        hsv = np.zeros((720, 1280, 3), np.uint8)
        # A larger stationary ball must not take over the moving ball track.
        cv2.circle(hsv, (550, 460), 24, (13, 210, 240), -1)
        empty = dict(ball_in_cup=False)
        self.assertIsNone(pipeline._track_ball(hsv, empty, 0)[0])
        loaded = dict(ball_in_cup=True, lever_deg=0, yaw_deg=0)
        seated, _ = pipeline._track_ball(hsv, loaded, .03)
        self.assertGreater(seated["x_px"], 700)
        cv2.circle(hsv, (680, 360), 18, (13, 210, 240), -1)
        flying, _ = pipeline._track_ball(hsv, empty, .06)
        self.assertAlmostEqual(flying["x_px"], 680, delta=1)
        self.assertIsNone(pipeline._track_ball(hsv, empty, .8)[0])
        pipeline.reset()
        self.assertIsNone(pipeline._track_ball(hsv, empty, 0)[0])

    def test_red_launcher_is_larger_than_rim(self):
        cfg = rig_config()
        frame = np.zeros((720, 1280, 3), np.uint8)
        cv2.circle(frame, (720, 550), 90, (0, 0, 240), -1)
        pipeline = VisionPipeline(cfg)
        self.assertIsNone(pipeline.process(frame, 0)[0]['hoop'])
        for i in range(1, 12):
            image = frame.copy()
            x = 400 + 4 * i
            cv2.rectangle(image, (x-70, 60), (x+70, 220), (240, 240, 240), -1)
            cv2.rectangle(image, (x-40, 200), (x+40, 276), (0, 0, 240), -1)
            # Alternate shallow and steep views. The middle of the red band
            # sits about four pixels below the top plane of the rim.
            cv2.ellipse(image, (x, 204), (48, 27 if i % 2 else 10), 0, 0, 360, (0, 0, 240), 6)
            state, _ = pipeline.process(image, i / 30)
            self.assertAlmostEqual(state['hoop']['x_px'], x, delta=1.5)
            self.assertAlmostEqual(state['hoop']['y_px'], 200, delta=2)
            self.assertEqual(state['launcher']['status'], 'missing')
        self.assertAlmostEqual(state['hoop']['vx_px_s'], 120, delta=3)
        self.assertEqual(draw(image.copy(), state).shape, image.shape)

    def test_dim_backboard_and_dark_housing(self):
        cfg = rig_config()
        frame = np.zeros((720, 1280, 3), np.uint8)
        cv2.rectangle(frame, (350, 200), (450, 278), (0, 0, 240), -1)
        for value, visible in [(60, False), (135, True)]:
            frame[100:200, 320:480] = value
            state, _ = VisionPipeline(cfg).process(frame, 0)
            self.assertEqual(state['hoop'] is not None, visible)

    def test_cup_occupancy_and_lever_from_pixels(self):
        cfg = calibrated_fixture()
        pose = RigPose(cfg)
        frame = np.zeros((720, 1280, 3), np.uint8)

        def measure(image=frame):
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            return read_lever(image, hsv, pose, 0, cfg['ball'])

        # An orange object outside the cup is insufficient evidence.
        cv2.circle(frame, (300, 400), 22, (30, 125, 245), -1)
        self.assertEqual(measure(), (None, None, None))
        for angle in (0, 1, 3, 7):
            frame.fill(0)
            lip = pose.project(LIP[angle], 0)
            cup = pose.project(CUP, 0)[angle]
            outline = np.vstack([lip, cup + [0, -60], cup + [-45, -15]])
            cv2.fillConvexPoly(frame, cv2.convexHull(np.rint(outline).astype(np.int32)),
                               (0, 0, 245))
            self.assertEqual(measure()[:2], (False, angle))
            # At row 589 the lower edge at full travel is partially
            # cropped, but the cup and most of both lip edges are visible.
            self.assertEqual(measure(frame[:589])[:2], (False, angle))
            self.assertEqual(measure(frame[:580]), (None, None, None))
            centre = np.rint(pose.project(BALL, 0)[angle]).astype(int)
            depth = pose.R[2] @ BALL[angle] + pose.pivot[2]
            radius = round(pose.K[0, 0] * BALL_R / depth)
            if angle == 1:
                # A departing ball overlaps the sample ring while the lip
                # has already returned. Occupancy must remain unknown.
                partial = frame.copy()
                cv2.circle(partial, tuple(centre - [0, radius]), radius, (30, 125, 245), -1)
                hsv = cv2.cvtColor(partial, cv2.COLOR_BGR2HSV)
                self.assertEqual(read_lever(partial, hsv, pose, 0, cfg['ball'])[:2], (None, 1.))
            cv2.circle(frame, tuple(centre), radius, (30, 125, 245), -1)
            loaded, estimate, location = measure()
            self.assertEqual((loaded, estimate), (True, angle))
            self.assertEqual(measure(frame[:580])[:2], (True, angle))
            self.assertEqual(measure(frame[:560]), (None, None, None))
            np.testing.assert_allclose(location, cup)

    def test_uncalibrated_missing_and_rejected(self):
        for image, status in [(marker_frame(), 'uncalibrated'), (marker_frame(3), 'missing'),
                              (marker_frame(duplicate=True), 'missing')]:
            state, _ = VisionPipeline(rig_config()).process(image, 0)
            json.dumps(state, allow_nan=False)
            launcher = state['launcher']
            self.assertEqual(launcher['status'], status)
            self.assertIsNone(launcher['yaw_deg'])
            self.assertIsNone(launcher['ball_in_cup'])
            self.assertEqual(launcher['lever'], 'unknown')
            self.assertIs(launcher['preload_observed'], False)
        pipeline = VisionPipeline(calibrated_fixture())
        self.assertEqual(pipeline.process(marker_frame(), 0)[0]['launcher']['status'], 'rejected')
        with self.assertRaisesRegex(ValueError, 'resolution'):
            pipeline.process(marker_frame()[:480], 0.1)

    def test_yaw_against_independent_rendered_corners(self):
        pose = RigPose(calibrated_fixture())
        # Corners measured from the noisy 720p simulated camera at each limit.
        for yaw, corners in [
            (-30, [[739.59, 491.42], [813.39, 484.02], [824.58, 561.28], [749.42, 569.62]]),
            (30, [[821.66, 434.58], [838.99, 387.35], [887.35, 429.10], [872.30, 477.70]])
        ]:
            estimate, rms = pose.fit(np.asarray(corners))
            self.assertAlmostEqual(estimate, yaw, delta=0.6)
            self.assertLess(rms, 1.0)
        np.testing.assert_allclose(pose.pivot, [.037835, .132417, .571712], atol=.008)

    def test_one_release_and_no_inferred_transition_across_loss(self):
        track = LauncherTracker(rig_config())
        states = [track.phase(a, i/30) for i, a in enumerate([0, 3, 6, 2, 1, 0, 5, None, 0])]
        self.assertEqual(states, ['rest', 'press', 'press', 'press', 'release', 'rest',
                                  'press', 'unknown', 'rest'])
        self.assertEqual(track.phase(6, .4), 'press')
        self.assertEqual(track.phase(0, .7), 'rest')

    def test_preload_needs_a_seated_ball_at_a_measured_partial_angle(self):
        cfg = calibrated_fixture()
        # Use the measured zero corners and a synthetic ball edge in the image.
        # The lever and cup must be estimated from pixels even at zero yaw.
        cfg.pop('references')
        cfg['launcher']['lever'].update(preload_min_deg=4, preload_max_deg=5)
        tracker = LauncherTracker(cfg)
        pose = tracker.pose
        q = np.array(cfg['launcher']['zero_corners_px'])
        with patch.object(tracker.detector, 'detect', return_value={7: q}):
            for i, angle in enumerate([0, 3, 4, 5, 7, 2, 0, 4, None]):
                frame = np.zeros((720, 1280, 3), np.uint8)
                if angle is not None:
                    center = tuple(np.rint(pose.project(BALL, 0)[angle]).astype(int))
                    depth = pose.R[2] @ BALL[angle] + pose.pivot[2]
                    radius = round(pose.K[0, 0] * BALL_R / depth)
                    cv2.circle(frame, center, radius, (30, 125, 245), -1)
                state = tracker.update(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), i/30)
                self.assertIs(state['preload_observed'], angle in (4, 5))
                self.assertIs(state['preload_exceeded'], angle == 7)
                self.assertEqual(state['lever_deg'], angle)
                json.dumps(state, allow_nan=False)
        self.assertEqual(state['lever'], 'unknown')

    def test_adjustable_cup_and_lever_thresholds_and_legacy_defaults(self):
        cfg = calibrated_fixture()
        pose = RigPose(cfg)
        frame = np.zeros((720, 1280, 3), np.uint8)
        center = tuple(np.rint(pose.project(BALL, 0)[0]).astype(int))
        radius = round(pose.K[0, 0] * BALL_R / (pose.R[2] @ BALL[0] + pose.pivot[2]))
        cv2.circle(frame, center, radius, (30, 125, 245), -1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        marker = cfg['launcher']
        marker['cup']['red_hsv_low'] = [0, 65, 45]
        marker['cup']['red_hsv_high'] = [25, 255, 255]  # ambiguous colors
        self.assertEqual(read_lever(frame, hsv, pose, 0, cfg['ball'], marker), (None, None, None))
        marker.pop('cup')
        marker['lever'].update(press_deg=5, release_deg=2, min_edge_score=1e6)
        self.assertEqual(read_lever(frame, hsv, pose, 0, cfg['ball'], marker), (None, None, None))
        track = LauncherTracker(cfg)
        self.assertEqual([track.phase(a, i/30) for i, a in enumerate([3, 5, 2])],
                         ['rest', 'press', 'release'])
        marker.pop('lever')
        marker.pop('rate_window_s')
        cfg['references'].pop('rate_window_s')
        self.assertEqual(LauncherTracker(cfg).phase(3, 0.), 'press')
        self.assertEqual(read_lever(frame, hsv, pose, 0, cfg['ball'], marker)[:2], (True, 0.))

    def test_invalid_cup_and_lever_settings_fail_at_startup(self):
        for group, setting in [('cup', {'sample_radius_fraction': 0}),
                               ('cup', {'loaded_min_orange': .2}),
                               ('cup', {'red_hsv_low': [200, 10, 5]}),
                               ('lever', {'press_deg': 1}),
                               ('lever', {'preload_min_deg': 1}),
                               ('lever', {'preload_max_deg': 8}),
                               ('lever', {'preload_max_deg': 2}),
                               ('lever', {'preload_min_deg': 3.5}),
                               ('lever', {'min_score_span': -3})]:
            with self.subTest(setting=setting):
                cfg = rig_config()
                cfg['launcher'][group].update(setting)
                with self.assertRaises(ValueError):
                    VisionPipeline(cfg)

    def test_lens_and_zero_calibration(self):
        cfg = rig_config()
        with self.assertRaises(ValueError):
            set_zero(cfg, marker_frame())
        K = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1]])
        grid = np.zeros((54, 3), np.float32)
        grid[:, :2] = np.mgrid[:9, :6].T.reshape(-1, 2)
        views = [cv2.projectPoints(grid, np.array([i*.04, .2-i*.05, .07*i]),
                                   np.array([-3., -3., 12.+i/2]), K, None)[0] for i in range(12)]
        self.assertLess(calibrate_lens(cfg, (9, 6), views), .01)
        np.testing.assert_allclose(cfg['camera']['matrix'], K, atol=.1)
        set_zero(cfg, marker_frame())
        state, _ = VisionPipeline(cfg).process(marker_frame(), 0)
        self.assertAlmostEqual(state['launcher']['yaw_deg'], 0, delta=.05)
        self.assertIsNone(state['launcher']['ball_in_cup'])
        self.assertEqual(state['launcher']['lever'], 'unknown')
