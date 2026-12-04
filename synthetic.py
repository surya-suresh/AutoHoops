"""Create a repeatable synthetic scene and known truth, no physical fidelity claimed."""
import argparse,csv,math
import cv2,numpy as np

def scene(t):
    x=320+100*math.sin(2*math.pi*t/2.4); y=255.
    # One synthetic shot beginning at 4s; crosses rim height at 4.8s.
    s=t-4.; ball=(232+160*s,255+180*(s-.8)+130*(s-.8)**2) if 0<=s<=1.15 else None
    return (x,y),ball

def frame_at(t):
    hoop,ball=scene(t); frame=np.full((480,640,3),45,np.uint8)
    x,y=map(round,hoop); cv2.line(frame,(x-30,y),(x+30,y),(140,140,140),3)
    # Brief occlusion outside the shot to test stale-state handling.
    if not 2.0<=t<2.4: cv2.circle(frame,(x,y),10,(0,255,0),-1)
    if ball: cv2.circle(frame,tuple(map(round,ball)),12,(0,140,255),-1)
    return frame

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',default='synthetic.mp4'); p.add_argument('--truth',default='synthetic_truth.csv'); a=p.parse_args()
    fps=60; writer=cv2.VideoWriter(a.output,cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,480))
    if not writer.isOpened(): raise RuntimeError('Video writer unavailable')
    try:
        with open(a.truth,'w',newline='') as f:
            w=csv.writer(f); w.writerow(['frame','t_s','hoop_x_px','hoop_y_px','ball_x_px','ball_y_px','hoop_visible'])
            for i in range(8*fps):
                t=i/fps; hoop,ball=scene(t); writer.write(frame_at(t)); w.writerow([i+1,t,*hoop,*(ball or ('','')),not 2<=t<2.4])
    finally: writer.release()
    print('Created',a.output,a.truth)
if __name__=='__main__': main()
