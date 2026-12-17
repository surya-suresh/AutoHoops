"""Shared hoop forecast for GP0 tracking and the two-servo shot controller."""
from collections import deque
import math

import numpy as np

from .config import ROOT
from .control import rig_observed


def tag_observed(state):
    """Require a fresh physical rail position and a usable forward distance."""
    rig = state.get("rig") or {}
    offset = rig.get("hoop_offset_m")
    if (not rig_observed(state) or rig.get("hoop_status", "tracked") != "tracked"
            or isinstance(offset, bool) or not isinstance(offset, (float, int))
            or not math.isfinite(offset) or abs(offset) > .044):
        return False
    try:
        rim = np.asarray(rig.get("T_base_rim"), float)
    except (ValueError, TypeError):
        return False
    return bool(rim.shape == (4, 4) and np.isfinite(rim).all() and rim[0, 3] < 0)


class CamCycle:
    """Periodic rail displacement shared by shot planning and GP0 tracking."""

    def __init__(self, period_s):
        csv = ROOT / "autohoops-sim/configs/hoop/cycle.csv"
        self.times, self.offsets = np.loadtxt(csv, delimiter=",", skiprows=1).T
        self.times *= period_s / self.times[-1]
        self.phases = np.arange(0, self.times[-1], .004)

    def offset(self, times):
        return np.interp(times % self.times[-1], self.times, self.offsets)

    def phase_errors(self, ts, y):
        predicted = self.offset(self.phases[:, None] + (ts - ts[-1]))
        return np.sqrt(np.mean((predicted - y) ** 2, axis=1))


def bearing(offset, forward):
    return math.degrees(math.atan2(-offset, forward))


def hoop_target(state):
    if tag_observed(state):
        rig = state["rig"]
        return bearing(rig["hoop_offset_m"], -rig["T_base_rim"][0][3])
    return None


def rim_pixel(state):
    # The vision tracker also reports coasted positions. Only take raw detections.
    hoop = state.get("hoop") or {}
    m = hoop.get("measurement") or {}
    xy = (m.get("x_px"), m.get("y_px"))
    if hoop.get("observed") is True and all(type(v) in (float, int) and math.isfinite(v) for v in xy):
        return xy
    return None


class HoopFollow:
    def __init__(self, prediction):
        self.cycle = CamCycle(prediction["period_s"])
        self.lead = prediction["yaw_lead_s"]
        self.horizon = prediction["horizon_s"]
        self.max_gap = prediction["hoop_gap_s"]
        self.max_error = prediction["max_fit_error_m"]
        self.samples = deque(maxlen=120)
        self.phase = self.rms = self.forward = None
        self.phase_time = None
        self.last_stationary = -math.inf
        self.variance = 0.
        self.clear_frame()

    def clear_frame(self):
        self.source = "missing"
        self.current = self.tag = self.gap = None
        self.arrival = self.intercept = None
        self.plausible = None
        self.leading = False

    def _fit_window(self, ts, offsets):
        if len(ts) < 8 or ts[-1] - ts[0] < .4 or np.ptp(offsets) < .012:
            return None
        errors = self.cycle.phase_errors(ts, offsets)
        self.rms = float(errors.min())
        if self.rms > self.max_error:
            return None
        # Reject ambiguous portions of the two sweeps, accounting for wraparound.
        best = self.cycle.phases[errors.argmin()]
        near = self.cycle.phases[errors <= self.rms + .0002]
        period = self.cycle.times[-1]
        if np.max(abs((near - best + period / 2) % period - period / 2)) <= .04:
            self.plausible = self.cycle.phases[errors <= self.rms + .001]
            return best
        return None

    def _fit(self, t):
        self.rms = None
        ts, offsets = np.array([(a, y) for a, y, _ in self.samples]).T
        best = self._fit_window(ts, offsets)
        # Starting the motor partway through the history is common. Retry
        # using just the moving segment before the first fast return.
        if best is None and ts[0] < t - .75 and self.last_stationary >= ts[0]:
            recent = ts >= t - .75
            best = self._fit_window(ts[recent], offsets[recent])
        if best is None:
            self.phase = None
            return
        # The fit identifies the branch of the cam. Keep the filtered timing
        # across adjacent frames rather than counting overlapping fits twice.
        period = self.cycle.times[-1]
        if self.phase is not None:
            diff = best - (self.phase + t - self.phase_time)
            if abs((diff + period / 2) % period - period / 2) < .05:
                return
        self.phase, self.phase_time = best, t
        self.variance = .015**2

    def _correct_phase(self, t, y):
        # Scalar extended Kalman filter. Phase advances in seconds, while
        # the sensor observes displacement in metres through the cam curve.
        dt = t - self.phase_time
        phase = self.phase + dt
        var = min(.025**2, self.variance + .035**2 * dt)
        offset = self.cycle.offset
        # Re-linearize at the corrected phase near the steep return. Update
        # the covariance only once, since this is still one observation.
        prior = phase
        for _ in range(2):
            slope = (offset(phase + .008) - offset(phase - .008)) / .016
            gain = var * slope / (slope**2 * var + .002**2)
            correction = gain * (y - offset(phase) + slope * (phase - prior))
            phase = prior + np.clip(correction, -.04, .04)
        if abs(offset(phase) - y) > self.max_error:
            self.phase = None
            return
        self.phase, self.phase_time = phase % self.cycle.times[-1], t
        self.variance = (1 - gain * slope) * var

    def _from_rim(self, xy):
        if xy is None:
            return None
        pairs = [(y, *p) for _, y, p in self.samples if p is not None]
        if len(pairs) < 8:
            return None
        data = np.array(pairs)
        # Fit both image axes against the measured rail offset. This works
        # with a tilted camera and rejects red objects away from the rail.
        y, pixels = data[:, 0], data[:, 1:]
        if np.ptp(y) < .016:
            return None
        dy = y - y.mean()
        center = pixels.mean(axis=0)
        slope = dy @ (pixels - center) / (dy @ dy)
        scale = np.linalg.norm(slope)
        if scale < 300:  # fewer than 12 pixels per 40 mm
            return None
        residual = pixels - center - dy[:, None] * slope
        if np.sqrt(np.mean(np.sum(residual**2, axis=1))) / scale > .003:
            return None
        delta = (xy - center) @ slope / scale**2
        offset = float(y.mean() + delta)
        if abs(offset) <= .044 and np.linalg.norm(xy - center - delta * slope) <= 8:
            return offset
        return None

    def update(self, state, t):
        """Return a bearing for yaw control. Only verified tags refresh history."""
        self.clear_frame()
        self.tag = hoop_target(state)
        xy = rim_pixel(state)
        if self.tag is not None:
            rig = state["rig"]
            y = rig["hoop_offset_m"]
            self.forward = -rig["T_base_rim"][0][3]
            if self.samples and t - self.samples[-1][0] > self.max_gap + .05:
                self.samples.clear()
                self.phase = None
            while self.samples and t - self.samples[0][0] > 1.8:
                self.samples.popleft()
            self.samples.append((t, y, xy))
            self._fit(t)
            self.source = "tag"
            self.gap = 0.
        else:
            if not self.samples:
                return None
            self.gap = t - self.samples[-1][0]
            if not 0 < self.gap <= self.max_gap:
                return None
            y = self._from_rim(xy)
            if y is not None:
                self.source = "rim"
            elif self.phase is not None:
                self.source = "cycle"
                y = self.cycle.offset(self.phase + (t - self.phase_time))
            else:
                # Motion has started but the phase may still be ambiguous.
                # Keep the previous pulse instead of steering on a guess.
                if len(self.samples) >= 8 and np.ptp([s[1] for s in self.samples]) >= .012:
                    self.source = "hold"
                return None

        self.current = bearing(y, self.forward)
        if self.phase is not None and self.source != "cycle":
            self._correct_phase(t, y)
        if self.phase is None:
            # A stationary target has the same bearing at arrival. Do not
            # switch back to current position on a transient loss of phase.
            recent = [s for s in self.samples if t - s[0] <= .65]
            if (self.tag is not None and len(recent) >= 8 and t - recent[0][0] >= .5
                    and np.ptp([s[1] for s in recent]) < .004):
                self.last_stationary = t
                self.arrival = self.intercept = self.current
            return self.current
        self.leading = bool(self.lead)
        phase = self.phase + (t - self.phase_time)
        # Arrival is where a press requested on this frame would land.
        # The servo must start moving earlier to track that changing bearing.
        def forecast(seconds):
            return bearing(self.cycle.offset(phase + seconds), self.forward)

        self.arrival = forecast(self.horizon)
        self.intercept = forecast(self.horizon + self.lead)
        return forecast(self.lead) if self.leading else self.current


class PredictPolicy(HoopFollow):
    """Aim at arrival. Only fresh, mutually consistent forecasts can open a shot window."""

    hoop_observed = staticmethod(tag_observed)

    def __init__(self, prediction):
        super().__init__(prediction)
        self.max_spread = prediction["max_spread_m"]
        self.predicted_offset_m = None

    def __call__(self, state):
        self.predicted_offset_m = None
        self.update(state, state["t_s"])
        if self.arrival is None:
            return None
        self.predicted_offset_m = -self.forward * math.tan(math.radians(self.arrival))
        if self.tag is None:
            return self.arrival, False
        if self.phase is None:
            # update() supplies an arrival without a phase only after a stationary dwell.
            return self.arrival, True
        future = self.cycle.offset(self.plausible + self.horizon)
        spread = np.ptp(np.append(future, self.predicted_offset_m))
        return self.arrival, bool(spread < self.max_spread)

    def coast(self, state):
        # Only tag 2 may be absent. Never coast through a rejected measurement.
        if ((state.get("rig") or {}).get("hoop_status") == "missing"
                and state["launcher"].get("marker_yaw_deg") is not None):
            return self(state)
        return None
