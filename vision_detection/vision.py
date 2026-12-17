"""Run live camera or replay; no actuator commands are generated."""
import argparse, json, math, sys, time
from pathlib import Path
import cv2
import numpy as np
from checkerboard import board_preview
from detection import color_mask, detect
from launcher import LauncherTracker, near_cup_ball, rest_cup_evidence
from tracking import Tracker, HoopModel
from shot import ShotEstimator

SIM_SOURCE_PREFIX = 'sim:'


def read_config(path):
    """Upgrade only the original stock mounts, preserving the saved camera and tuning."""
    cfg = json.loads(Path(path).read_text())
    refs = cfg.get('references', {})
    if (refs.get('court') == dict(id=9, center_m=[-.1461, .025, .022459], tilt_deg=4.2856)
            and refs.get('backboard') == dict(id=8, center_m=[-.2683, 0, .2], tilt_deg=90)):
        mounts = rig_config()['references']
        for role in ('court', 'backboard'):
            refs[role] = mounts[role]
        print('Using updated court and backboard mounts with the saved lens calibration.', file=sys.stderr)
    # Older custom mounts shared the launcher size with no in-plane rotation.
    for role in ('court', 'backboard'):
        if role in refs:
            refs[role].setdefault('size_m', cfg.get('launcher', {}).get('size_m', .036))
            refs[role].setdefault('rotation_cw_deg', 0)
    return cfg


def rig_config(*, simulated=False):
    cfg = json.loads(Path(__file__).with_name('config_rig.json').read_text())
    if simulated:
        sim = json.loads(Path(__file__).with_name('config_sim.json').read_text())
        for key, options in sim['rig'].items():
            cfg[key].update(options)
        cfg['prediction'].update(sim['shooting']['prediction'])
    return cfg


class VisionPipeline:
    def __init__(self,cfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        self.hoop = Tracker(self.cfg['hoop'])
        self.ball = Tracker(self.cfg['ball'])
        self.model = HoopModel(self.cfg['prediction'])
        self.shot = ShotEstimator(self.cfg['shot'])
        self.launcher = LauncherTracker(self.cfg) if 'launcher' in self.cfg else None
        self.loaded_mask = None
        self.last_loaded_t = None
        self.was_loaded = False

    def on_launch(self, t):
        """Start a crossing window and reacquire the ball after the velocity jump."""
        self.ball = Tracker(self.cfg['ball'])
        self.shot.arm(t)

    def _track_ball(self, hsv, launcher, t, frame=None):
        cfg = self.cfg['ball']
        if launcher is not None and cfg.get('track_from_cup'):
            loaded = launcher['ball_in_cup'] is True
            if loaded != self.was_loaded:
                # Do not extrapolate the flight into reload or vice versa.
                self.ball = Tracker(cfg)
                self.was_loaded = loaded
            if loaded:
                mask = color_mask(hsv, cfg)
                self.last_loaded_t = t
                self.loaded_mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
                return self.ball.update(t, self.launcher.seated_ball(launcher)), mask
            if self.last_loaded_t is None or t - self.last_loaded_t > cfg['max_flight_s']:
                # Ignore spares and rail motion outside the flight window.
                return None, color_mask(hsv, cfg)
        elif launcher is not None:
            # A confirmed cup match already contains a ball measurement.
            # The general flight detector can miss a ball split by dark seams.
            match = None
            marker = self.cfg['launcher']
            if (frame is not None and marker.get('calibration_mode') == 'single_view'
                    and launcher['ball_in_cup'] is not False and launcher.get('marker_yaw_deg') is not None
                    and self.launcher.pose is not None):
                cup = marker.get('cup', {})
                orange = cup.get('orange', cfg)
                match = near_cup_ball(frame, hsv, self.launcher.pose, launcher['marker_yaw_deg'], orange)
                launcher['ball_near_cup'] = match is not None
                launcher['rest_cup'] = rest_cup_evidence(hsv, self.launcher.pose,
                                                        launcher['marker_yaw_deg'], cup, orange, match)
            if match is None and launcher['ball_in_cup'] is True:
                match = self.launcher.seated_ball(launcher)
            if match is not None:
                if not self.was_loaded:
                    self.ball = Tracker(cfg)
                self.was_loaded = True
                return self.ball.update(t, match), color_mask(hsv, cfg)
            self.was_loaded = False
        bd, mask = detect(hsv, cfg, self.ball.expected(t), background=self.loaded_mask)
        return self.ball.update(t, bd), mask

    def process(self,frame,t):
        camera = self.cfg['camera']
        if self.launcher and frame.shape[:2] != (camera['height'], camera['width']):
            raise ValueError('Frame resolution does not match the rig calibration')
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        launcher = self.launcher.update(frame, hsv, t) if self.launcher else None
        if self.cfg['hoop'].get('enabled', True):
            expected = self.hoop.expected(t)
            rig = self.launcher.rig if self.launcher else None
            if rig and rig.get('rim_px') is not None:
                # Anchor the color search to the carriage. A larger red object
                # can otherwise win the initial contour search indefinitely.
                anchor = rig['rim_px']
                if expected is not None and math.dist(anchor, expected) > self.cfg['hoop']['gate_px']:
                    self.hoop = Tracker(self.cfg['hoop'])
                    self.model = HoopModel(self.cfg['prediction'])
                expected = anchor
            hd,hm=detect(hsv,self.cfg['hoop'],expected)
        else:
            hd,hm=None,np.zeros(frame.shape[:2], np.uint8)
        h=self.hoop.update(t,hd)
        b,bm=self._track_ball(hsv, launcher, t, frame)
        self.model.update(t,None if hd is None else h['measurement'])
        pred=self.model.predict(t,self.cfg['prediction']['horizon_s'],h)
        event=self.shot.update(t,h,b)
        state = {'type':'vision_state','schema':1,'t_s':t,'hoop':h,'ball':b,
                 'prediction':pred,'shot':event}
        if self.launcher:
            state['schema'] = 2
            state['launcher'] = launcher
            if self.launcher.rig is not None:
                rig = state['rig'] = self.launcher.rig
                rig['rim_check_px'] = None
                if rig['rim_px'] is not None and h and h['observed']:
                    rig['rim_check_px'] = math.dist(rig['rim_px'], [h['x_px'], h['y_px']])
        return state, (hm, bm)


def launcher_label(s):
    yaw = f"fit {s['status']}" if s['yaw_deg'] is None else f"fit {s['yaw_deg']:+.1f} deg"
    if s.get('marker_yaw_deg') is not None:
        yaw = f"tag yaw {s['marker_yaw_deg']:+.1f} deg   " + yaw
    elif s.get('marker_camera_m') is not None:
        yaw = 'seen   ' + yaw
    cup = {None: 'unknown', True: 'loaded', False: 'empty'}[s['ball_in_cup']]
    lever = "preload range" if s.get('preload_observed') else s['lever']
    return f"ID {s['marker_id']}  {yaw}   cup {cup}   lever {lever}"

def draw(frame,state,*,show_diagnostics=True):
    if 'launcher' in state:
        s = state['launcher']
        rig = state.get('rig')
        if rig:
            if rig.get('rim_px') is not None:
                cv2.drawMarker(frame, tuple(np.rint(rig['rim_px']).astype(np.int32)),
                               (0, 205, 255), cv2.MARKER_CROSS, 21, 2)
            for marker_id, corners in rig['corners_px'].items():
                pts = np.rint(corners).astype(np.int32)
                if int(marker_id) != s['marker_id']:
                    cv2.polylines(frame, [pts], True, (0, 205, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, marker_id, tuple(pts[0] - [18, 4]), cv2.FONT_HERSHEY_SIMPLEX,
                            .55, (0, 205, 255), 2, cv2.LINE_AA)
        if s['corners_px'] is not None:
            points = np.rint(s['corners_px']).astype(np.int32)
            cv2.polylines(frame, [points], True, (255, 230, 0), 2, cv2.LINE_AA)
            cv2.circle(frame, tuple(points[0]), 4, (255, 230, 0), -1)
            if s.get('marker_camera_m') is not None:
                xyz = '  '.join(f'{v * 1000:.0f}' for v in s['marker_camera_m'])
                label = f"Tag {s['marker_id']}  XYZ {xyz} mm"
                left = min(max(5, points[:, 0].min()), max(5, frame.shape[1] - 280))
                y = max(20, points[:, 1].min() - 12)
                for color, width in [((0, 0, 0), 3), ((255, 230, 0), 1)]:
                    cv2.putText(frame, label, (left, y), cv2.FONT_HERSHEY_SIMPLEX,
                                .50, color, width, cv2.LINE_AA)
        if s['cup_px'] is not None:
            cv2.drawMarker(frame, tuple(np.rint(s['cup_px']).astype(np.int32)),
                           (255, 230, 0), cv2.MARKER_CROSS, 15, 2)
        if show_diagnostics:
            hoop = state['hoop']
            label = 'Red rim unavailable'
            if hoop:
                label = f"Red rim ({hoop['x_px']:.0f}, {hoop['y_px']:.0f}) px"
                if hoop['velocity_ready']:
                    label += f"   velocity ({hoop['vx_px_s']:+.0f}, {hoop['vy_px_s']:+.0f}) px/s"
                if not hoop['observed']:
                    label += '   (coast)'
            for color, width in [((0, 0, 0), 4), ((255, 230, 0), 1)]:
                if rig:
                    info = 'Rig ' + rig['status']
                    if rig['hoop_offset_m'] is not None:
                        info += f"   rail {1000 * rig['hoop_offset_m']:+.1f} mm"
                    if rig.get('rim_check_px') is not None:
                        info += f"   tag vs red {rig['rim_check_px']:.1f} px"
                    cv2.putText(frame, info, (10, frame.shape[0]-78),
                                cv2.FONT_HERSHEY_SIMPLEX, .65, color, width, cv2.LINE_AA)
                cv2.putText(frame, label, (10, frame.shape[0]-48),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, color, width, cv2.LINE_AA)
                cv2.putText(frame, launcher_label(s), (10, frame.shape[0]-18),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, color, width, cv2.LINE_AA)
    for key,color in [('hoop',(0,255,0)),('ball',(0,165,255))]:
        s=state[key]
        if s is None: continue
        p=(round(s['x_px']),round(s['y_px']))
        thickness = 2 if s['observed'] else 1
        cv2.circle(frame, p, 9, (0, 0, 0), thickness+2, cv2.LINE_AA)
        cv2.circle(frame, p, 9, color, thickness, cv2.LINE_AA)
        label = key if s['observed'] else f'{key} (coast)'
        if key == 'ball' and s['observed'] and not show_diagnostics:
            launcher = state.get('launcher') or {}
            if launcher.get('rest_cup') is True:
                label = 'cup outline'
            elif launcher.get('ball_in_cup') is not True:
                label = 'ball only'
        origin = (p[0]+12, p[1]+4)
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, label, origin, cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)
    if not show_diagnostics:
        return frame
    p=state['prediction']; h=state['hoop']
    if p is not None:
        x=round(p['x_px']); y=round(h['y_px'])
        cv2.drawMarker(frame,(x,y),(255,255,0),cv2.MARKER_CROSS,18,2)
        cv2.putText(frame,f"{p['method']} +{p['horizon_s']:.2f}s",(10,42),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
    cv2.putText(frame,f"t={state['t_s']:.2f}s | A: arm shot | Q: quit",(10,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return frame

def open_source(source,cfg):
    if source.startswith(SIM_SOURCE_PREFIX):
        name = source[len(SIM_SOURCE_PREFIX):]
        if not name:
            raise ValueError('Specify a shared-memory stream name, for example sim:autohoops_cam')
        sim_root = Path(__file__).resolve().parents[1] / 'autohoops-sim'
        if str(sim_root) not in sys.path:
            sys.path.insert(0, str(sim_root))
        from simulation.live import LiveCamera
        return LiveCamera(name), True
    live=source.isdecimal(); cap=cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {source}; check camera permission/index or file path')
    if live:
        for prop,key in [(cv2.CAP_PROP_FRAME_WIDTH,'width'),(cv2.CAP_PROP_FRAME_HEIGHT,'height'),(cv2.CAP_PROP_FPS,'fps')]:
            cap.set(prop,cfg['camera'][key])
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)  # backend may ignore this
    return cap,live

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',default='0',help='Camera index, video path, or sim:<stream name>')
    ap.add_argument('--config',help='Override the default camera or simulator detection config')
    ap.add_argument('--rig', action='store_true', help='Rev3.3 red rim and ArUco launcher profile. K toggles checkerboard preview.')
    ap.add_argument('--sim-rig', action='store_true', help='Use the fitted simulator webcam calibration for a recording')
    ap.add_argument('--log',default='vision_log.jsonl'); ap.add_argument('--headless',action='store_true')
    ap.add_argument('--masks',action='store_true'); ap.add_argument('--annotated',help='Optional output MP4 (nominal FPS)')
    ap.add_argument('--serial',help='Optional port for hoop-only telemetry; requires matching Pico parser')
    ap.add_argument('--arm-at',type=float,action='append',default=[],help='Arm shot at a time on the source clock; repeatable')
    args=ap.parse_args()
    simulated = args.source.startswith(SIM_SOURCE_PREFIX)
    if args.serial and not args.source.isdecimal():
        ap.error('--serial requires a physical camera index')
    default_config = Path(__file__).with_name('config_sim.json' if simulated else 'config.json')
    if args.sim_rig and args.source.isdecimal():
        ap.error('--sim-rig is only for the simulated webcam or its recordings')
    if (args.rig or args.sim_rig) and not args.config:
        cfg = rig_config(simulated=simulated or args.sim_rig)
    else:
        cfg = read_config(args.config or default_config)
    pipeline = VisionPipeline(cfg)
    cap,live=open_source(args.source,cfg); ser=writer=None
    fps=cfg['camera']['fps'] if simulated else cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<=0:
        if not live: cap.release(); raise RuntimeError('Video FPS unavailable; re-encode to constant frame rate')
        fps=cfg['camera']['fps']
    start=time.monotonic(); previous=-1.; index=0; last_serial=-1.; last_output=time.monotonic()
    arm_times = sorted(args.arm_at)
    arms = iter(arm_times)
    next_arm = next(arms, None)
    show_board = False
    try:
        if args.serial:
            import serial
            ser=serial.Serial(args.serial,cfg['serial']['baud'],timeout=0,write_timeout=.05)
        with open(args.log,'w',encoding='utf-8',buffering=1 if simulated else -1) as log:
            while True:
                ok,frame=cap.read(timeout_s=0.1) if simulated else cap.read()
                received=time.monotonic()
                if simulated and (not ok or cap.timestamp == previous):
                    if not cap.isOpened() or (not args.headless and (cv2.waitKey(1) & 0xff) in (ord('q'), 27)):
                        break
                    continue
                if not ok: break
                if simulated:
                    t, basis = cap.timestamp, 'sim_capture'
                    if t < previous:
                        pipeline.reset()
                        arms = iter(arm_times)
                        next_arm = next(arms, None)
                elif live: t=received-start; basis='host_read_completion'
                else:
                    t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000.; basis='video_position'
                    if not math.isfinite(t) or t<=previous:
                        t=max(index/fps,previous+1/fps); basis='nominal_fps_fallback'
                previous=t; index+=1
                while next_arm is not None and t>=next_arm:
                    pipeline.shot.arm(t); next_arm=next(arms,None)
                state,masks=pipeline.process(frame,t)
                state.update({'frame':index,'time_basis':basis,'frame_width':frame.shape[1],'frame_height':frame.shape[0],
                              'processing_ms':(time.monotonic()-received)*1000})
                if simulated:
                    state['source_frame'] = cap.frame_index
                log.write(json.dumps(state,allow_nan=False)+'\n')
                if state['shot']: print('SHOT:',state['shot'],flush=True)
                if ser and t-last_serial>=1/cfg['serial']['rate_hz']:
                    h=state['hoop']; valid=bool(h and h['observed'] and h['velocity_ready'])
                    # V1,seq,host_elapsed_us,valid,x_px,vx_px_s,read_to_send_us\n
                    packet=f"V1,{index},{round(t*1e6)},{int(valid)},{h['x_px'] if valid else 0:.2f},{h['vx_px_s'] if valid else 0:.2f},{round((time.monotonic()-received)*1e6)}\n"
                    ser.write(packet.encode('ascii')); last_serial=t
                if not args.headless or args.annotated:
                    out=draw(frame.copy(),state)
                    if writer is None and args.annotated:
                        writer=cv2.VideoWriter(args.annotated,cv2.VideoWriter_fourcc(*'mp4v'),fps,(frame.shape[1],frame.shape[0]))
                        if not writer.isOpened(): raise RuntimeError('Could not create annotated video')
                    if writer: writer.write(out)
                    if not args.headless:
                        cv2.imshow('AutoHoops', board_preview(frame, out) if show_board else out)
                        if args.masks: cv2.imshow('Hoop mask',masks[0]); cv2.imshow('Ball mask',masks[1])
                        key=cv2.waitKey(1 if live else max(1,round(1000/fps))) & 0xff
                        if key in (ord('q'),27): break
                        if key==ord('k'): show_board = not show_board
                        if key==ord('a'): pipeline.shot.arm(t)
                if time.monotonic()-last_output>2:
                    print(f'frame={index} hoop={bool(state["hoop"] and state["hoop"]["observed"])} processing={state["processing_ms"]:.1f} ms',flush=True)
                    last_output=time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if ser: ser.close()
        if writer: writer.release()
        if not args.headless: cv2.destroyAllWindows()
    print(f'Logged {index} frames to {args.log}')

if __name__=='__main__': main()
