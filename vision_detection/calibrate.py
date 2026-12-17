"""Calibrate a camera or tune detection on a recorded video. S saves the config."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from checkerboard import MIN_VIEWS, detect_board, draw_board
from detection import detect
from launcher import RigPose, marker_corners
from markers import MarkerDetector, RigLayout
from vision import open_source, read_config, rig_config


def calibrate_lens(cfg, board, views):
    """Fit intrinsics from a flat checkerboard. Only the square aspect matters."""
    if len(views) < MIN_VIEWS:
        raise ValueError(f'Collect at least {MIN_VIEWS} varied checkerboard views first')
    if not board or any(len(view) != board[0] * board[1] for view in views):
        raise ValueError('All views must have the same complete inner-corner grid')
    points = np.zeros((board[0] * board[1], 3), np.float32)
    points[:, :2] = np.mgrid[:board[0], :board[1]].T.reshape(-1, 2)
    camera = cfg['camera']
    resolution = (camera['width'], camera['height'])
    rms, K, dist, _, _ = cv2.calibrateCamera([points] * len(views), views, resolution, None, None)
    if not np.isfinite(rms) or rms > 1.0:
        raise ValueError(f'Lens fit RMS {rms:.2f} px. Retry with sharper views at different tilts.')
    camera.update(matrix=K.tolist(), distortion=dist.ravel().tolist())
    cfg['launcher']['zero_corners_px'] = None
    return rms


def set_zero(cfg, frame):
    if 'matrix' not in cfg['camera']:
        raise ValueError('Calibrate the lens before setting zero')
    q = marker_corners(frame, cfg['launcher'])
    if q is None:
        raise ValueError('Show one complete, in-focus launcher marker')
    marker = dict(cfg['launcher'], zero_corners_px=q.tolist())
    RigPose(dict(cfg, launcher=marker))  # validate before replacing the previous zero
    cfg['launcher'] = marker

def sample_hsv(patch):
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV).reshape(-1,3).astype(float)
    hsv=hsv[(hsv[:,1]>55)&(hsv[:,2]>50)]
    if len(hsv)<10: raise ValueError('Select a tighter, well-lit saturated color patch')
    ang=hsv[:,0]*2*np.pi/180
    center=(np.arctan2(np.sin(ang).mean(),np.cos(ang).mean())*180/(2*np.pi))%180
    offsets=(hsv[:,0]-center+90)%180-90
    lo,hi=np.percentile(offsets,[5,95]); lo-=5; hi+=5
    if hi-lo>80: raise ValueError('Sample contains too many different hues; select a tighter patch')
    low=[int(np.floor(center+lo))%180,max(40,int(np.percentile(hsv[:,1],5))-35),max(35,int(np.percentile(hsv[:,2],5))-40)]
    high=[int(np.ceil(center+hi))%180,255,255]
    return low,high

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='0')
    p.add_argument('--config', help='Start from a saved config')
    p.add_argument('--rig', action='store_true', help='Start from rev3.3 defaults')
    p.add_argument('--board', nargs=2, type=int, metavar=('COLS', 'ROWS'),
                   help='Require this inner-corner grid. Auto-detects 8 5 (iPad) or 9 6 (PDF) by default.')
    p.add_argument('--output', default='config_local.json')
    a = p.parse_args()
    cfg = rig_config() if a.rig else json.loads(Path(__file__).with_name('config.json').read_text())
    if a.config:
        cfg = read_config(a.config)
    rig = 'launcher' in cfg
    if a.board and min(a.board) < 3:
        p.error('Each checkerboard dimension must have at least 3 inner corners')
    requested = tuple(sorted(a.board, reverse=True)) if a.board else None
    board, views, rms = requested, [], None
    cap, live = open_source(a.source, cfg)
    print('H selects hoop color | B ball color | R hoop region | T ball region | O rim offset | S save | Q quit')
    if rig:
        detector = MarkerDetector(cfg['launcher'])
        layout = RigLayout(cfg) if 'references' in cfg else None
        print('C captures a checkerboard view | X clears views | I fits intrinsics | Z records a launcher-only zero')
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            preview = frame
            if rig:
                if frame.shape[:2] != (cfg['camera']['height'], cfg['camera']['width']):
                    raise ValueError('Set camera width and height to the actual capture resolution')
                preview = frame.copy()
                tags = detector.detect(frame)
                for key, q in tags.items():
                    color = (255, 230, 0) if key == cfg['launcher']['id'] else (0, 205, 255)
                    pts = q.round().astype(np.int32)
                    cv2.polylines(preview, [pts], True, color, 2)
                    cv2.putText(preview, str(key), tuple(pts[0] - [18, 4]),
                                cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
                if layout:
                    cv2.putText(preview, 'Rig tags / ' + layout.estimate(tags)['status'], (12, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 205, 255), 2)
                rim, _ = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), cfg['hoop'])
                if rim:
                    cv2.drawMarker(preview, (round(rim.x), round(rim.y)), (0, 255, 0))
                size, corners = detect_board(frame, requested)
                preview = draw_board(preview, size, corners, expected=board, captured=len(views), rms=rms)
            cv2.imshow('Calibration',preview); key=cv2.waitKey(1 if live else 30)&255
            if key in (ord('q'),27): break
            if rig and key in map(ord, 'cxiz'):
                try:
                    if key == ord('c'):
                        if corners is None:
                            raise ValueError('Show the full checkerboard before capturing')
                        if board and size != board:
                            raise ValueError(f'Found {size}, expecting {board} inner corners')
                        board, rms = size, None
                        views.append(corners)
                        print(f'Captured view {len(views)} with {board[0]}x{board[1]} inner corners')
                    elif key == ord('x'):
                        board, views, rms = requested, [], None
                        print('Cleared checkerboard views')
                    elif key == ord('i'):
                        rms = calibrate_lens(cfg, board, views)
                        print(f'Lens fit RMS {rms:.3f} px. '
                              'Show the rig tags or set a launcher-only zero with Z.')
                    else:
                        set_zero(cfg, frame)
                        print('Recorded zero. S saves this calibration.')
                except (ValueError, cv2.error) as exc:
                    print(exc)
                continue
            if key==ord('s'):
                Path(a.output).write_text(json.dumps(cfg,indent=2)+'\n'); print('Saved',a.output); break
            if key in map(ord,'hbrto'):
                if key==ord('o'):
                    if rig:
                        if rim:
                            print('Box the rim opening, centred on its physical centre')
                            x, y, w, h = cv2.selectROI('Calibration', frame, False, False)
                            if w and h:
                                ox, oy = cfg['hoop']['offset_px']
                                cfg['hoop']['offset_px'] = [ox + x + w/2 - rim.x, oy + y + h/2 - rim.y]
                        continue
                    print('Select tight marker box, then tight rim-center reference box in same frame')
                    rects=[cv2.selectROI('Calibration',frame,False,False) for _ in range(2)]
                    if all(r[2] and r[3] for r in rects):
                        m,r=rects; cfg['hoop']['offset_px']=[r[0]+r[2]/2-m[0]-m[2]/2,r[1]+r[3]/2-m[1]-m[3]/2]; print('Offset',cfg['hoop']['offset_px'])
                    continue
                x,y,w,h=cv2.selectROI('Calibration',frame,False,False)
                if not w or not h: continue
                name='hoop' if key in (ord('h'),ord('r')) else 'ball'
                if key in (ord('r'),ord('t')): cfg[name]['roi']=[x,y,w,h]; print(name,'ROI',cfg[name]['roi'])
                else:
                    try:
                        low,high=sample_hsv(frame[y:y+h,x:x+w]); cfg[name]['hsv_low']=low; cfg[name]['hsv_high']=high; print(name,low,high)
                    except ValueError as e: print(e)
    finally: cap.release(); cv2.destroyAllWindows()

if __name__=='__main__': main()
