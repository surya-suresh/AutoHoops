"""Select tight, saturated color samples from camera/video; saves a new JSON config."""
import argparse,json
from pathlib import Path
import cv2,numpy as np
from vision import open_source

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
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--source',default='0'); p.add_argument('--config',default=str(Path(__file__).with_name('config.json'))); p.add_argument('--output',default='config_local.json'); a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text()); cap,live=open_source(a.source,cfg)
    print('H: select hoop marker color | B: select ball color | R: hoop search ROI | T: ball search ROI | O: set marker-to-rim offset | S: save | Q: quit')
    try:
        while True:
            ok,frame=cap.read()
            if not ok: break
            cv2.imshow('Calibration',frame); key=cv2.waitKey(1 if live else 30)&255
            if key in (ord('q'),27): break
            if key==ord('s'):
                Path(a.output).write_text(json.dumps(cfg,indent=2)+'\n'); print('Saved',a.output); break
            if key in map(ord,'hbrto'):
                if key==ord('o'):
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
