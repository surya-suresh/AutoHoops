"""Signed image-plane error at descending ball/rim-height crossing, not a score detector."""
class ShotEstimator:
    def __init__(self,cfg):
        self.cfg=cfg; self.armed_at=None; self.prev=None; self.shot_id=0
    def arm(self,t):
        self.armed_at=t; self.prev=None; self.shot_id+=1
    def update(self,t,hoop,ball):
        if self.armed_at is None: return None
        if t-self.armed_at>self.cfg['max_duration_s']:
            self.armed_at=None; self.prev=None
            return {'shot_id':self.shot_id,'status':'no_valid_crossing','t_s':t}
        if not hoop or not ball or not hoop['observed'] or not ball['observed']:
            self.prev=None; return None  # never interpolate over lost observations
        h,b=hoop['measurement'],ball['measurement']
        y=b['y_px']-h['y_px']; x=b['x_px']-h['x_px']
        previous=self.prev; self.prev=(t,x,y,b['y_px'])
        if previous is None: return None
        t0,x0,y0,by0=previous; dt=t-t0
        if (0<dt<=self.cfg['max_pair_gap_s'] and y0<0<=y and
            (y-y0)/dt>=self.cfg['min_relative_down_speed_px_s'] and b['y_px']>by0):
            a=-y0/(y-y0); error=x0+a*(x-x0)
            self.armed_at=None; self.prev=None
            return {'shot_id':self.shot_id,'status':'crossing','t_s':t0+a*dt,
                    'error_x_px':error,'coordinate':'image_x_right_positive'}
        return None
