"""Timestamp-aware alpha-beta tracking and a diagnostic sinusoidal hoop fit."""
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
        # Center the small time differences before fitting to avoid precision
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

class HoopModel:
    """Optional baseline only; replace with Surya's model if motion is not sinusoidal."""
    def __init__(self,cfg):
        self.cfg=cfg; self.history=deque(); self.fit=None; self.last_fit=-float('inf')
    def update(self,t,measurement):
        if measurement is not None:
            self.history.append((t,measurement['x_px']))
        while self.history and t-self.history[0][0]>self.cfg['history_s']:
            self.history.popleft()
        # The measured cam policy estimates phase independently. Keep the
        # observation history for velocity prediction without the period scan.
        if not self.cfg.get('fit_sinusoid', True):
            self.fit = None
            return
        if t-self.last_fit<self.cfg['fit_interval_s']: return
        self.last_fit=t; self.fit=None
        if len(self.history)<20: return
        a=np.array(self.history); origin=a[-1,0]; ts=a[:,0]-origin; xs=a[:,1]
        span=-ts[0]
        upper=min(self.cfg['period_max_s'],span/1.3)
        if upper<self.cfg['period_min_s']: return
        best=None
        # Fit x=c+a*cos(w*t)+b*sin(w*t), using actual observation times.
        def evaluate(period):
            w=2*np.pi/period
            X=np.column_stack([np.ones_like(ts),np.cos(w*ts),np.sin(w*ts)])
            coef=np.linalg.lstsq(X,xs,rcond=None)[0]
            rmse=float(np.sqrt(np.mean((X@coef-xs)**2)))
            return rmse,period,coef
        periods=np.linspace(self.cfg['period_min_s'],upper,180)
        best=min((evaluate(p) for p in periods),key=lambda a:a[0])
        step=(upper-self.cfg['period_min_s'])/179
        refined=np.linspace(max(self.cfg['period_min_s'],best[1]-step),min(upper,best[1]+step),41)
        best=min((evaluate(p) for p in refined),key=lambda a:a[0])
        rmse,period,coef=best
        amp=float(np.hypot(coef[1],coef[2]))
        if rmse<=self.cfg['max_rmse_px'] and amp>=max(5.,2*rmse):
            self.fit=(origin,float(period),coef,rmse)
    def predict(self,t,horizon,state):
        if state is None or not state['observed'] or not state['velocity_ready']: return None
        if not 0<=horizon<=self.cfg['max_horizon_s']: return None
        if self.fit is not None:
            origin,period,coef,rmse=self.fit
            phase=2*np.pi*(t+horizon-origin)/period
            x=coef[0]+coef[1]*np.cos(phase)+coef[2]*np.sin(phase)
            return {'method':'sinusoid','target_t_s':t+horizon,'x_px':float(x),
                    'period_s':period,'fit_rmse_px':rmse,'horizon_s':horizon}
        # Short-horizon diagnostic; unreliable near a reversal.
        window = self.cfg.get('velocity_fit_s')
        if window:
            # Estimate the slope in pixels per second directly from observations.
            # The filtered velocity can lag a new stroke by several camera frames.
            recent = [(ts - t, x) for ts, x in self.history if t - ts <= window]
            if len(recent) < 3:
                return None
            times, positions = np.array(recent).T
            slope, intercept = np.polyfit(times, positions, 1)
            residual = positions - (intercept + slope * times)
            if np.sqrt(np.mean(residual**2)) > self.cfg['max_rmse_px']:
                return None
            return {'method':'constant_velocity','target_t_s':t+horizon,
                    'x_px':float(intercept + slope*horizon),'horizon_s':horizon}
        return {'method':'constant_velocity','target_t_s':t+horizon,
                'x_px':state['x_px']+state['vx_px_s']*horizon,'horizon_s':horizon}
