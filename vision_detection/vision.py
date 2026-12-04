"""Run live camera or replay; no actuator commands are generated."""
import argparse, json, math, time
from pathlib import Path
import cv2
from detection import detect
from tracking import Tracker, HoopModel
from shot import ShotEstimator

class VisionPipeline:
    def __init__(self,cfg):
        self.cfg=cfg; self.hoop=Tracker(cfg['hoop']); self.ball=Tracker(cfg['ball'])
        self.model=HoopModel(cfg['prediction']); self.shot=ShotEstimator(cfg['shot'])
    def process(self,frame,t):
        hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        hd,hm=detect(hsv,self.cfg['hoop'],self.hoop.expected(t))
        bd,bm=detect(hsv,self.cfg['ball'],self.ball.expected(t))
        h=self.hoop.update(t,hd); b=self.ball.update(t,bd)
        self.model.update(t,None if hd is None else h['measurement'])
        pred=self.model.predict(t,self.cfg['prediction']['horizon_s'],h)
        event=self.shot.update(t,h,b)
        return {'type':'vision_state','schema':1,'t_s':t,'hoop':h,'ball':b,
                'prediction':pred,'shot':event},(hm,bm)

def draw(frame,state):
    for key,color in [('hoop',(0,255,0)),('ball',(0,165,255))]:
        s=state[key]
        if s is None: continue
        p=(round(s['x_px']),round(s['y_px']))
        cv2.circle(frame,p,8,color,2 if s['observed'] else 1)
        cv2.putText(frame,key+('' if s['observed'] else ' (coast)'),(p[0]+10,p[1]),cv2.FONT_HERSHEY_SIMPLEX,.45,color,1)
    p=state['prediction']; h=state['hoop']
    if p is not None:
        x=round(p['x_px']); y=round(h['y_px'])
        cv2.drawMarker(frame,(x,y),(255,255,0),cv2.MARKER_CROSS,18,2)
        cv2.putText(frame,f"{p['method']} +{p['horizon_s']:.2f}s",(10,42),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1)
    cv2.putText(frame,f"t={state['t_s']:.2f}s | A: arm shot | Q: quit",(10,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1)
    return frame

def open_source(source,cfg):
    live=source.isdecimal(); cap=cv2.VideoCapture(int(source) if live else source)
    if not cap.isOpened(): raise RuntimeError(f'Cannot open {source}; check camera permission/index or file path')
    if live:
        for prop,key in [(cv2.CAP_PROP_FRAME_WIDTH,'width'),(cv2.CAP_PROP_FRAME_HEIGHT,'height'),(cv2.CAP_PROP_FPS,'fps')]:
            cap.set(prop,cfg['camera'][key])
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)  # backend may ignore this
    return cap,live

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',default='0'); ap.add_argument('--config',default=str(Path(__file__).with_name('config.json')))
    ap.add_argument('--log',default='vision_log.jsonl'); ap.add_argument('--headless',action='store_true')
    ap.add_argument('--masks',action='store_true'); ap.add_argument('--annotated',help='Optional output MP4 (nominal FPS)')
    ap.add_argument('--serial',help='Optional port for hoop-only telemetry; requires matching Pico parser')
    ap.add_argument('--arm-at',type=float,action='append',default=[],help='Arm shot at source-relative time; repeatable')
    args=ap.parse_args(); cfg=json.loads(Path(args.config).read_text()); pipeline=VisionPipeline(cfg)
    cap,live=open_source(args.source,cfg); ser=writer=None
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not math.isfinite(fps) or fps<=0:
        if not live: cap.release(); raise RuntimeError('Video FPS unavailable; re-encode to constant frame rate')
        fps=cfg['camera']['fps']
    start=time.monotonic(); previous=-1.; index=0; last_serial=-1.; last_output=time.monotonic(); arms=iter(sorted(args.arm_at)); next_arm=next(arms,None)
    try:
        if args.serial:
            if not live: raise ValueError('Serial telemetry is disabled during replay')
            import serial
            ser=serial.Serial(args.serial,cfg['serial']['baud'],timeout=0,write_timeout=.05)
        with open(args.log,'w',encoding='utf-8') as log:
            while True:
                ok,frame=cap.read(); received=time.monotonic()
                if not ok: break
                if live: t=received-start; basis='host_read_completion'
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
                        cv2.imshow('AutoHoops',out)
                        if args.masks: cv2.imshow('Hoop mask',masks[0]); cv2.imshow('Ball mask',masks[1])
                        key=cv2.waitKey(1 if live else max(1,round(1000/fps))) & 0xff
                        if key in (ord('q'),27): break
                        if key==ord('a'): pipeline.shot.arm(t)
                if time.monotonic()-last_output>2:
                    print(f'frame={index} hoop={bool(state["hoop"] and state["hoop"]["observed"])} processing={state["processing_ms"]:.1f} ms',flush=True)
                    last_output=time.monotonic()
    finally:
        cap.release()
        if ser: ser.close()
        if writer: writer.release()
        if not args.headless: cv2.destroyAllWindows()
    print(f'Logged {index} frames to {args.log}')

if __name__=='__main__': main()
