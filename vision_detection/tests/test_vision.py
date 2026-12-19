import json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import cv2,numpy as np
from detection import detect, color_mask
from tracking import RimTracker
from vision import VisionPipeline, main, rig_config
from vision import read_config
from shot import ShotEstimator
from calibrate import sample_hsv
CFG = rig_config()

class VisionTests(unittest.TestCase):
    def test_disabled_preview_preserves_state_and_skips_idle_masks(self):
        cfg = rig_config(simulated=True)
        frame = np.zeros((720, 1280, 3), np.uint8)
        expected, masks = VisionPipeline(cfg).process(frame, 0.)
        self.assertEqual(len(masks), 2)
        with patch('vision.color_mask') as preview:
            actual, masks = VisionPipeline(cfg, masks=False).process(frame, 0.)
            preview.assert_not_called()
        self.assertIsNone(masks)
        self.assertEqual(actual, expected)

    def test_reject_color_profile(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'old.json'
            path.write_text('{"hoop": {}}')
            with self.assertRaisesRegex(ValueError, 'ArUco'):
                read_config(path)

    def test_rim_velocity_resets_on_missing_tag(self):
        tracker = RimTracker(CFG)
        rig = dict(hoop_status='tracked')
        for i in range(3):
            rig['rim_px'] = [200 + 4*i, 120]
            hoop, pred = tracker.update(i / 30, rig)
        self.assertAlmostEqual(hoop['vx_px_s'], 120)
        self.assertAlmostEqual(pred['x_px'], 208 + 120 * pred['horizon_s'])
        self.assertEqual(tracker.update(.1, dict(rig, hoop_status='missing')), (None, None))
        self.assertIsNone(tracker.update(.13, rig)[1])

    def test_rim_rate_uses_capture_intervals_and_expires(self):
        tracker = RimTracker(CFG)
        for t in (0., .02, .07, .4):
            rig = dict(hoop_status='tracked', rim_px=[200 - 100*t, 120 + 20*t])
            hoop, pred = tracker.update(t, rig)
            if t == .07:
                self.assertAlmostEqual(hoop['vx_px_s'], -100)
                self.assertAlmostEqual(hoop['vy_px_s'], 20)
            else:
                self.assertFalse(hoop['velocity_ready'])
                self.assertIsNone(pred)

    def test_roi_matches_full_mask_at_frame_and_crop_boundaries(self):
        rng = np.random.default_rng(324)
        hsv = np.zeros((90, 140, 3), np.uint8)
        hsv[:, :, 0] = rng.choice([0, 90, 175], hsv.shape[:2])
        hsv[:, :, 1:] = 255
        cfg = dict(CFG['ball'], hsv_low=[170,100,100], hsv_high=[8,255,255], roi=None)
        full = color_mask(hsv, cfg)
        for x, y, w, h in [(0, 0, 33, 17), (20, 30, 120, 60), (6, 3, 76, 30)]:
            expected = np.zeros_like(full)
            expected[y:y+h, x:x+w] = full[y:y+h, x:x+w]
            np.testing.assert_array_equal(color_mask(hsv, dict(cfg, roi=[x, y, w, h])), expected)

    def test_wrap(self):
        hsv=np.zeros((80,80,3),np.uint8); cv2.circle(hsv,(40,40),14,(178,255,255),-1)
        cfg=dict(CFG['ball'],hsv_low=[170,100,100],hsv_high=[8,255,255]); d,_=detect(hsv,cfg)
        self.assertIsNotNone(d)
        patch=cv2.cvtColor(np.full((10,10,3),(178,255,255),np.uint8),cv2.COLOR_HSV2BGR)
        low,high=sample_hsv(patch); self.assertGreater(low[0],high[0])

    def test_sim_ball_profile_rejects_court_print(self):
        cfg = rig_config(simulated=True)['ball']
        hsv = np.zeros((720, 1280, 3), np.uint8)
        cv2.rectangle(hsv, (515, 490), (764, 630), (22, 190, 220), -1)
        cv2.circle(hsv, (630, 525), 18, (22, 220, 245), -1)
        self.assertIsNone(detect(hsv, cfg)[0])

        cv2.circle(hsv, (525, 570), 19, (12, 190, 225), -1)
        ball, _ = detect(hsv, cfg)
        self.assertIsNotNone(ball)
        self.assertAlmostEqual(ball.x, 525, delta=1)
        self.assertAlmostEqual(ball.y, 570, delta=1)

    def test_shot_crossing(self):
        estimator = ShotEstimator(CFG['shot'])
        estimator.arm(0)
        def obs(x, y):
            return dict(observed=True, measurement=dict(x_px=x, y_px=y))
        estimator.update(.01, obs(100, 50), obs(102, 45))
        event = estimator.update(.03, obs(102, 50), obs(108, 55))
        self.assertEqual(event['status'], 'crossing')
        self.assertAlmostEqual(event['t_s'], .02)
        self.assertAlmostEqual(event['error_x_px'], 4)

    def test_no_crossing_after_gap(self):
        q=ShotEstimator(CFG['shot']); q.arm(0)
        def obs(x,y):return {'observed':True,'measurement':{'x_px':x,'y_px':y}}
        self.assertIsNone(q.update(.01,obs(1,50),obs(2,45)))
        self.assertIsNone(q.update(.02,None,obs(2,49)))
        self.assertIsNone(q.update(.03,obs(1,50),obs(2,55)))
        self.assertEqual(q.update(2.1,None,None)['status'],'no_valid_crossing')

    def test_live_sim_uses_capture_times_and_resets_after_rewind(self):
        cap = Mock()
        source = iter([None, (1.00, 12), (1.04, 13), (1.04, 14), (1.11, 17), (0.0, 18)])
        frame = np.zeros((720, 1280, 3), np.uint8)

        def read_frame(timeout_s):
            sample = next(source, None)
            if sample is None:
                return False, None
            cap.timestamp, cap.frame_index = sample
            return True, frame

        cap.read.side_effect = read_frame
        cap.isOpened.side_effect = [True, True, False]
        with TemporaryDirectory() as directory:
            log = Path(directory) / 'live.jsonl'
            args = ['vision.py', '--source', 'sim:test', '--headless', '--log', str(log),
                    '--sim-rig']
            with patch('sys.argv', args), patch('vision.open_source', return_value=(cap, True)):
                main()
            states = [json.loads(line) for line in log.read_text().splitlines()]

        self.assertEqual([s['t_s'] for s in states], [1.0, 1.04, 1.11, 0.0])
        self.assertEqual([s['source_frame'] for s in states], [12, 13, 17, 18])
        self.assertTrue(all(s['time_basis'] == 'sim_capture' for s in states))
        self.assertTrue(all(s['hoop'] is None for s in states))
        cap.release.assert_called_once()

if __name__=='__main__':unittest.main()
