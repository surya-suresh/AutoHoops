"""Timestamped ball tracking and projected ArUco rim measurements."""
from collections import deque
import math
import numpy as np


class MeasuredRate:
    """Slope of fresh positions over a short window on the capture clock."""
    def __init__(self, window_s, max_gap_s):
        if not (0 < window_s < math.inf and 0 < max_gap_s < math.inf):
            raise ValueError('Rate window and maximum observation gap must be positive and finite')
        self.window = window_s
        self.max_gap = max_gap_s
        self.samples = deque()

    def update(self, t, value):
        if value is None or not math.isfinite(value) or not math.isfinite(t):
            self.samples.clear()
            return None
        if self.samples and not 0 < t - self.samples[-1][0] <= self.max_gap:
            self.samples.clear()
        self.samples.append((t, value))
        while t - self.samples[0][0] > self.window + 1e-9:
            self.samples.popleft()
        if len(self.samples) < 3:
            return None
        # center the small time differences before fitting to avoid precision
        # loss when the host's monotonic clock has been running for days.
        avg_dt = sum(ts - t for ts, _ in self.samples) / len(self.samples)
        denom = sum((ts - t - avg_dt)**2 for ts, _ in self.samples)
        return float(sum((ts - t - avg_dt) * (x - value) for ts, x in self.samples) / denom)


class Tracker:
    def __init__(self,cfg):
        self.cfg=cfg
        self.p=self.v=self.t=self.last_obs=None
        self.hits=0
    def expected(self,t):
        if self.p is None or t-self.last_obs>self.cfg['max_gap_s']: return None
        return self.p+self.v*max(0.,t-self.t)
    def update(self,t,detection):
        if self.t is not None and t<=self.t:
            raise ValueError('Frame timestamps must increase')
        if self.last_obs is not None and t-self.last_obs>self.cfg['max_gap_s']:
            self.p=self.v=self.t=self.last_obs=None
            self.hits=0
        if self.p is None:
            if detection is None: return None
            self.p=np.array([detection.x,detection.y],float)
            self.v=np.zeros(2); self.hits=1
        else:
            dt=t-self.t
            self.p=self.p+self.v*dt
            if detection is not None:
                r=np.array([detection.x,detection.y])-self.p
                self.p+=self.cfg['alpha']*r
                self.v+=self.cfg['beta']*r/dt
                self.hits+=1
        self.t=t
        if detection is not None: self.last_obs=t
        return {'x_px':float(self.p[0]),'y_px':float(self.p[1]),
                'vx_px_s':float(self.v[0]),'vy_px_s':float(self.v[1]),
                'observed':detection is not None,'age_s':float(t-self.last_obs),
                'velocity_ready':self.hits>=3,
                'measurement':None if detection is None else {'x_px':detection.x,'y_px':detection.y,'radius_px':detection.radius}}


class RimTracker:
    """Use the board/backboard projection only while the tag pair is tracked."""

    def __init__(self, cfg):
        self.options = cfg['prediction']
        self.max_gap = cfg['hoop']['max_gap_s']
        self.samples = deque(maxlen=3)

    def update(self, t, rig):
        pixel = rig.get('rim_px') if rig and rig.get('hoop_status') == 'tracked' else None
        if pixel is None or (self.samples and not 0 < t - self.samples[-1][0] <= self.max_gap):
            self.samples.clear()
        if pixel is None:
            return None, None
        self.samples.append((t, np.asarray(pixel, float)))
        vx = vy = None
        if len(self.samples) == 3:
            # a long slope window lags at reversals. Extrapolate halfway
            # from the latest interval's mean velocity to its endpoint.
            (a, p), (b, q), (_, r) = self.samples
            previous = (q - p) / (b - a)
            latest = (r - q) / (t - b)
            vx, vy = (latest + .5 * (t - b) / (t - a) * (latest - previous)).tolist()
        x, y = pixel
        hoop = dict(x_px=x, y_px=y, vx_px_s=vx or 0., vy_px_s=vy or 0.,
                    observed=True, age_s=0., velocity_ready=vx is not None,
                    measurement=dict(x_px=x, y_px=y, radius_px=None))
        # display diagnostic only. Station uses the cam model in backend.aim.
        horizon = self.options['horizon_s']
        if vx is None or not 0 <= horizon <= self.options['max_horizon_s']:
            return hoop, None
        return hoop, dict(method='constant_velocity', target_t_s=t+horizon,
                          x_px=x+vx*horizon, horizon_s=horizon)
