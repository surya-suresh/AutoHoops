"""Hoop motion. The position s (metres) is each carriage's sideways offset in
its own lane, computed directly from time, so it doesn't depend on frame rate.

Modes: cam_strokes (default, matches the real toy), random_strokes,
sinusoidal, triangle, constant_speed_bounce, keyframes, manual.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import PchipInterpolator

from .config import CONFIG_DIR, resolve


def hoop_replay(clip):
    """Motion overrides for a single pass through a measured recording."""
    return {"mode": "keyframes", "speed_scale": 1.0, "time_offset_s": 0.0,
            "keyframes": {"csv": f"configs/hoop/IMG_{clip}.csv", "loop": False, "smooth": True}}


def _measured_cam():
    """Convert the recorded right-home cycle to fractions of full travel."""
    t, s = np.loadtxt(CONFIG_DIR / "hoop/cycle.csv", delimiter=",", skiprows=1).T
    # The first sample is at rest. Include the preceding hold so the
    # shape-preserving spline also starts at zero velocity on every wrap.
    frac = (s.max() - s) / np.ptp(s)
    return PchipInterpolator(np.r_[t[-2] - t[-1], t], np.r_[frac[-2], frac])


def _smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _ramp(x, edge):
    """Monotone 0->1 profile over x in [0,1] with limited-jerk smoothed ends.

    edge: fraction of the interval used for smooth acceleration at each end
    (0 = constant velocity with instantaneous start/stop).
    """
    x = np.clip(x, 0.0, 1.0)
    if edge <= 1e-6:
        return x
    e = min(edge, 0.5)
    # constant-velocity middle segment with quadratic (accel-limited) blends
    v = 1.0 / (1.0 - e)  # peak normalised velocity
    if x < e:
        return 0.5 * v / e * x * x
    if x > 1 - e:
        y = 1 - x
        return 1 - 0.5 * v / e * y * y
    return 0.5 * v * e + v * (x - e)


@dataclass
class Stroke:
    amplitude: float  # fraction of travel (0..1), measured from home
    out: float
    hold: float
    back: float
    dwell: float

    @property
    def duration(self):
        return self.out + self.hold + self.back + self.dwell


class HoopMotion:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.mode = cfg.get("mode", "cam_strokes")
        self.strokes = [Stroke(**s) for s in cfg.get("strokes") or []]
        measured = self.mode == "cam_strokes" and not self.strokes
        self._cam = _measured_cam() if measured else None
        self.travel = float(cfg.get("travel_m", 0.065 if measured else 0.060))
        self.center = float(cfg.get("center_m", 0.0055 if measured else 0.0))
        self.home_side = cfg.get("home_side", "right" if measured else "left")
        self.speed_scale = float(cfg.get("speed_scale", 1.0))
        self.time_offset = float(cfg.get("time_offset_s", 0.0))
        self.edge = float(cfg.get("edge_smoothing", 0.12))
        self.seed = int(cfg.get("seed", 0))
        self.manual_s = float(cfg.get("initial_position_m", self.home_position()))
        self.running = bool(cfg.get("autostart", True))
        self.sin = cfg.get("sinusoidal", {"period_s": 2.4, "amplitude_m": None, "phase_deg": -90})
        self.tri = cfg.get("triangle", {"period_s": 2.4})
        self.rand = cfg.get("random_strokes", {"amplitude_range": [0.3, 1.0], "out_speed_mps": 0.075,
                                              "back_speed_mps": 0.30, "hold_range": [0.03, 0.15], "dwell_range": [0.10, 0.30]})
        self.keyframes = None
        if self.mode == "keyframes":
            kf = cfg.get("keyframes", {})
            if "csv" in kf:
                data = np.loadtxt(resolve(kf["csv"]), delimiter=",", comments="#", skiprows=kf.get("skiprows", 1))
                self.keyframes = data[:, :2]
            else:
                self.keyframes = np.array(kf["points"], float)
            self.kf_loop = bool(kf.get("loop", True))
            # Smooth recorded velocities between samples without overshooting
            # the measured positions. Keep linear interpolation for old files.
            self._spline = PchipInterpolator(*self.keyframes.T) if kf.get("smooth") else None
        self._period = float(self._cam.x[-1]) if measured else sum(s.duration for s in self.strokes)
        self._rand_cache = {}

    # ------------------------------------------------------------------ util
    def home_position(self):
        return self._from_home(float(self._cam(0)) if self._cam is not None else 0.0)

    def _from_home(self, frac):
        sgn = 1.0 if self.home_side == "left" else -1.0
        return self.center + sgn * (frac - 0.5) * self.travel

    @property
    def period(self):
        if self.mode == "cam_strokes":
            return self._period / self.speed_scale
        if self.mode == "sinusoidal":
            return self.sin.get("period_s", 2.4) / self.speed_scale
        if self.mode in ("triangle", "constant_speed_bounce"):
            return self._tri_period()
        return None

    def _tri_period(self):
        if self.mode == "constant_speed_bounce":
            v = self.cfg.get("constant_speed_bounce", {}).get("speed_mps", 0.05) * self.speed_scale
            return 2 * self.travel / max(v, 1e-9)
        return self.tri.get("period_s", 2.4) / self.speed_scale

    # -------------------------------------------------------------- strokes
    def _stroke_pos(self, s: Stroke, tau):
        if tau < s.out:
            return s.amplitude * _ramp(tau / s.out, self.edge)
        tau -= s.out
        if tau < s.hold:
            return s.amplitude
        tau -= s.hold
        if tau < s.back:
            return s.amplitude * (1 - _ramp(tau / s.back, self.edge * 1.5))
        return 0.0

    def _random_stroke(self, k):
        if k in self._rand_cache:
            return self._rand_cache[k]
        r = np.random.default_rng([self.seed, k])
        R = self.rand
        a = r.uniform(*R["amplitude_range"])
        dist = a * self.travel
        st = Stroke(a, max(0.05, dist / R["out_speed_mps"]), r.uniform(*R["hold_range"]),
                    max(0.03, dist / R["back_speed_mps"]), r.uniform(*R["dwell_range"]))
        if len(self._rand_cache) > 4096:
            self._rand_cache.clear()
        self._rand_cache[k] = st
        return st

    # ------------------------------------------------------------- evaluate
    def position(self, t: float) -> float:
        """Lateral carriage offset s(t) in metres (lane frame)."""
        if self.mode == "manual" or not self.running:
            return self.manual_s
        t = (t + self.time_offset) * self.speed_scale
        if self.mode == "cam_strokes":
            tau = t % self._period
            if self._cam is not None:
                return self._from_home(float(self._cam(tau)))
            for s in self.strokes:
                if tau < s.duration:
                    return self._from_home(self._stroke_pos(s, tau))
                tau -= s.duration
            return self.home_position()
        if self.mode == "random_strokes":
            # strokes are laid out sequentially; mean duration bounds the search
            if t < 0:
                return self.home_position()
            k, t0 = self._random_index(t)
            return self._from_home(self._stroke_pos(self._random_stroke(k), t - t0))
        if self.mode == "sinusoidal":
            T = self.sin.get("period_s", 2.4)
            A = self.sin.get("amplitude_m") or self.travel / 2
            ph = np.radians(self.sin.get("phase_deg", -90))
            return self.center + A * np.sin(2 * np.pi * t / T + ph)
        if self.mode in ("triangle", "constant_speed_bounce"):
            T = self._tri_period() * self.speed_scale
            x = (t % T) / T
            frac = _ramp(2 * x, self.edge) if x < 0.5 else 1 - _ramp(2 * x - 1, self.edge)
            return self._from_home(frac)
        if self.mode == "keyframes":
            kt, ks = self.keyframes[:, 0], self.keyframes[:, 1]
            if self.kf_loop:
                t = kt[0] + (t - kt[0]) % (kt[-1] - kt[0])
            if self._spline is not None:
                return float(self._spline(np.clip(t, kt[0], kt[-1])))
            return float(np.interp(t, kt, ks))
        raise ValueError(self.mode)

    def _random_index(self, t):
        # cumulative start times computed incrementally with a coarse cache
        if not hasattr(self, "_rand_starts"):
            self._rand_starts = [0.0]
        starts = self._rand_starts
        while starts[-1] <= t:
            k = len(starts) - 1
            starts.append(starts[-1] + self._random_stroke(k).duration)
        k = int(np.searchsorted(starts, t, side="right") - 1)
        return k, starts[k]

    def state(self, t: float, h: float = 1e-4) -> dict:
        p0 = self.position(t)
        pm, pp = self.position(t - h), self.position(t + h)
        v = (pp - pm) / (2 * h)
        a = (pp - 2 * p0 + pm) / (h * h)
        # guard against the finite-difference spike exactly at a C1 discontinuity
        a = float(np.clip(a, -50.0, 50.0))
        direction = int(np.sign(v)) if abs(v) > 1e-4 else 0
        return {"position_m": p0, "velocity_mps": v, "acceleration_mps2": a, "direction": direction}

    # ------------------------------------------------------------- controls
    def set_manual(self, s):
        self.manual_s = float(np.clip(s, self.center - self.travel / 2 - 0.02, self.center + self.travel / 2 + 0.02))

    def sample(self, t0, t1, dt):
        ts = np.arange(t0, t1, dt)
        return ts, np.array([self.position(t) for t in ts])
