import json,math,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
import cv2,numpy as np
from detection import detect, color_mask
from tracking import Tracker,HoopModel
from vision import VisionPipeline, main, rig_config
from synthetic import frame_at,scene
from shot import ShotEstimator
from calibrate import sample_hsv
CFG=json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())

class VisionTests(unittest.TestCase):
    def test_tag_reanchors_rim_away_from_larger_red_object(self):
        cfg = rig_config()
        cfg['camera'].update(width=1280, height=720)
        pipe = VisionPipeline(cfg)
        pipe.launcher = Mock(rig={'rim_px': None})
        pipe.launcher.update.return_value = None
        frame = np.full((720, 1280, 3), 255, np.uint8)
        cv2.circle(frame, (850, 600), 85, (0, 0, 255), -1)
        cv2.circle(frame, (550, 190), 45, (0, 0, 255), -1)
        self.assertAlmostEqual(pipe.process(frame, 0.)[0]['hoop']['x_px'], 850., delta=1.)
        pipe.launcher.rig['rim_px'] = [550., 190.]
        self.assertAlmostEqual(pipe.process(frame, .03)[0]['hoop']['x_px'], 550., delta=1.)
        pipe.launcher.rig['rim_px'] = None
        self.assertAlmostEqual(pipe.process(frame, .06)[0]['hoop']['x_px'], 550., delta=1.)

    def test_roi_matches_full_mask_at_frame_and_crop_boundaries(self):
        rng = np.random.default_rng(324)
        hsv = np.zeros((90, 140, 3), np.uint8)
        hsv[:, :, 0] = rng.choice([0, 90, 175], hsv.shape[:2])
        hsv[:, :, 1:] = 255
        cfg = dict(CFG['hoop'], hsv_low=[170,100,100], hsv_high=[8,255,255], roi=None)
        full = color_mask(hsv, cfg)
        for x, y, w, h in [(0, 0, 33, 17), (20, 30, 120, 60), (6, 3, 76, 30)]:
            expected = np.zeros_like(full)
            expected[y:y+h, x:x+w] = full[y:y+h, x:x+w]
            np.testing.assert_array_equal(color_mask(hsv, dict(cfg, roi=[x, y, w, h])), expected)

    def test_skip_period_scan_retains_velocity_prediction(self):
        model = HoopModel(dict(CFG['prediction'], fit_sinusoid=False, velocity_fit_s=.2))
        with patch('tracking.np.linalg.lstsq', side_effect=AssertionError('unexpected fit')):
            for i in range(120):
                model.update(i/60, {'x_px': i})
        state = dict(observed=True, velocity_ready=True)
        p = model.predict(119/60, .2, state)
        self.assertEqual(p['method'], 'constant_velocity')
        self.assertAlmostEqual(p['x_px'], 131)

    def test_detection(self):
        h,b=scene(4.5); hsv=cv2.cvtColor(frame_at(4.5),cv2.COLOR_BGR2HSV)
        for key,truth in [('hoop',h),('ball',b)]:
            d,_=detect(hsv,CFG[key]); self.assertIsNotNone(d)
            self.assertLess(math.hypot(d.x-truth[0],d.y-truth[1]),1.5)
    def test_wrap(self):
        hsv=np.zeros((80,80,3),np.uint8); cv2.circle(hsv,(40,40),10,(178,255,255),-1)
        cfg=dict(CFG['ball'],hsv_low=[170,100,100],hsv_high=[8,255,255]); d,_=detect(hsv,cfg)
        self.assertIsNotNone(d)
        patch=cv2.cvtColor(np.full((10,10,3),(178,255,255),np.uint8),cv2.COLOR_HSV2BGR)
        low,high=sample_hsv(patch); self.assertGreater(low[0],high[0])

    def test_sim_ball_profile_rejects_court_print(self):
        profile = Path(__file__).resolve().parents[1] / 'config_sim.json'
        cfg = json.loads(profile.read_text())['ball']
        hsv = np.zeros((720, 1280, 3), np.uint8)
        cv2.rectangle(hsv, (515, 490), (764, 630), (22, 190, 220), -1)
        cv2.circle(hsv, (630, 525), 18, (22, 220, 245), -1)
        self.assertIsNone(detect(hsv, cfg)[0])

        cv2.circle(hsv, (525, 621), 19, (12, 190, 225), -1)
        ball, _ = detect(hsv, cfg)
        self.assertIsNotNone(ball)
        self.assertAlmostEqual(ball.x, 525, delta=1)
        self.assertAlmostEqual(ball.y, 621, delta=1)

    def test_occlusion(self):
        p=VisionPipeline(CFG)
        for t in [1.95,1.97,1.99,2.01,2.10]: s,_=p.process(frame_at(t),t)
        self.assertFalse(s['hoop']['observed']); self.assertIsNone(s['prediction'])
        s,_=p.process(frame_at(2.30),2.30); self.assertIsNone(s['hoop'])
        s,_=p.process(frame_at(2.45),2.45); self.assertTrue(s['hoop']['observed']); self.assertFalse(s['hoop']['velocity_ready'])
    def test_prediction(self):
        m=HoopModel(CFG['prediction']); st={'observed':True,'velocity_ready':True,'x_px':0,'vx_px_s':0}
        for t in np.arange(0,7,1/60): m.update(float(t),{'x_px':scene(t)[0][0]})
        p=m.predict(7,.35,st); self.assertEqual(p['method'],'sinusoid'); self.assertLess(abs(p['x_px']-scene(7.35)[0][0]),3)

    def test_short_velocity_fit_uses_recent_observation_times(self):
        model = HoopModel(dict(CFG['prediction'], velocity_fit_s=0.24))
        state = dict(observed=True, velocity_ready=True, x_px=0, vx_px_s=0)
        for t in (0.0, 0.07):
            model.update(t, {'x_px': 600 + 100*t})
        self.assertIsNone(model.predict(0.07, 0.30, state))
        model.update(0.19, {'x_px': 619})
        self.assertAlmostEqual(model.predict(0.19, 0.30, state)['x_px'], 649)
        self.assertIsNone(model.predict(0.20, 0.30, dict(state, observed=False)))
        model.update(0.50, {'x_px': 610})
        self.assertIsNone(model.predict(0.50, 0.30, state))
    def test_shot(self):
        p=VisionPipeline(CFG); p.shot.arm(4.0); event=None
        for i in range(240,310):
            t=i/60; s,_=p.process(frame_at(t),t); event=s['shot'] or event
        self.assertEqual(event['status'],'crossing'); self.assertAlmostEqual(event['t_s'],4.8,delta=.02)
        h,b=scene(4.8); self.assertAlmostEqual(event['error_x_px'],b[0]-h[0],delta=3)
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
        frame = frame_at(0.0)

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
                    '--config', str(Path(__file__).resolve().parents[1] / 'config.json')]
            with patch('sys.argv', args), patch('vision.open_source', return_value=(cap, True)):
                main()
            states = [json.loads(line) for line in log.read_text().splitlines()]

        self.assertEqual([s['t_s'] for s in states], [1.0, 1.04, 1.11, 0.0])
        self.assertEqual([s['source_frame'] for s in states], [12, 13, 17, 18])
        self.assertTrue(all(s['time_basis'] == 'sim_capture' for s in states))
        self.assertTrue(states[2]['hoop']['velocity_ready'])
        self.assertFalse(states[3]['hoop']['velocity_ready'])
        cap.release.assert_called_once()

if __name__=='__main__':unittest.main()
