"""Vision strategy boundary and Pico links for the tabletop basketball game."""
import math
from pathlib import Path

from .config import load_config
from .control import GameController, rig_observed
from .transport import DryRun, MockServos, SerialLink  # original public imports


def forecast_x(state, horizon_s):
    pred = state.get("prediction")
    if (not pred or not (state.get("hoop") or {}).get("velocity_ready")
            or abs(pred["target_t_s"] - state["t_s"] - horizon_s) > 0.01
            or not math.isfinite(pred["target_t_s"]) or not math.isfinite(pred["x_px"])):
        return None
    return pred["x_px"]


class PixelPolicy:
    """Use a signed pixel calibration measured with this camera and cup."""

    def __init__(self, center_px, px_per_degree, horizon_s=.466):
        if not (math.isfinite(px_per_degree) and px_per_degree and math.isfinite(center_px)
                and 0 < horizon_s <= 1):
            raise ValueError("Invalid pixel calibration or horizon")
        self.center = center_px
        self.scale = px_per_degree
        self.horizon = horizon_s

    def __call__(self, state):
        x = forecast_x(state, self.horizon)
        return None if x is None else ((x - self.center) / self.scale, True)


def tag_observed(state):
    """Require a fresh physical rail position and a usable forward distance."""
    import numpy as np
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


class RailPolicy:
    """Convert a forecast displacement to yaw using the observed rail geometry."""

    def __init__(self, camera, horizon_s=.466):
        import numpy as np
        self.K = np.asarray(camera["matrix"], float)
        self.dist = np.asarray(camera["distortion"], float)
        if self.K.shape != (3, 3) or not 0 < horizon_s <= 1:
            raise ValueError("Check lens calibration and forecast horizon")
        self.horizon = horizon_s
        self.predicted_offset_m = None

    @staticmethod
    def hoop_observed(state):
        if "hoop_offset_m" in (state.get("rig") or {}):
            return tag_observed(state)
        return (state.get("hoop") or {}).get("observed") is True

    def __call__(self, state):
        self.predicted_offset_m = None
        rig = state.get("rig") or {}
        if "hoop_offset_m" in rig:
            speed = rig.get("hoop_velocity_m_s")
            if (not tag_observed(state) or type(speed) not in (int, float)
                    or not math.isfinite(speed)):
                return None
            lateral = rig["hoop_offset_m"] + self.horizon * speed
            return self._target(lateral, rig["T_base_rim"][0][3])
        return self._legacy_forecast(state)

    def _legacy_forecast(self, state):
        """Replay older states that only recorded image velocity."""
        import cv2
        import numpy as np
        x = forecast_x(state, self.horizon)
        rig = state.get("rig")
        if x is None or not rig or rig.get("status") != "tracked" or not self.hoop_observed(state):
            return None
        base = np.asarray(rig.get("T_camera_base"), float)
        rim = np.asarray(rig.get("T_base_rim"), float)
        if any(t.shape != (4, 4) or not np.isfinite(t).all() for t in (base, rim)):
            return None
        # Local image scale along the rail, including perspective and lens distortion.
        q = (base @ rim)[:3, 3]
        points = np.array([q - .01 * base[:3, 1], q + .01 * base[:3, 1]])
        if np.min(points[:, 2]) <= 0 or rim[0, 3] >= 0:
            return None
        pixels = cv2.projectPoints(points, np.zeros(3), np.zeros(3), self.K, self.dist)[0]
        dx = float(pixels[1, 0, 0] - pixels[0, 0, 0])
        if abs(dx) < 3:  # too little horizontal motion to invert reliably
            return None
        lateral = rim[1, 3] + (x - state["hoop"]["x_px"]) * .02 / dx
        return self._target(lateral, rim[0, 3])

    def _target(self, lateral, forward):
        self.predicted_offset_m = float(lateral)
        if abs(lateral) > .044:
            return 0., False
        return math.degrees(math.atan2(-lateral, -forward)), True


class CamCycle:
    """Periodic rail displacement shared by shot planning and GP0 tracking."""

    def __init__(self, period_s):
        import numpy as np
        csv = Path(__file__).resolve().parents[1] / "autohoops-sim/configs/hoop/cycle.csv"
        self.times, self.offsets = np.loadtxt(csv, delimiter=",", skiprows=1).T
        self.times *= period_s / self.times[-1]
        self.phases = np.arange(0, self.times[-1], .004)

    def offset(self, times):
        import numpy as np
        return np.interp(times % self.times[-1], self.times, self.offsets)

    def phase_errors(self, ts, y):
        import numpy as np
        predicted = self.offset(self.phases[:, None] + (ts - ts[-1]))
        return np.sqrt(np.mean((predicted - y) ** 2, axis=1))


class CamPolicy(CamCycle):
    """Estimate the phase of the measured cam from recent board observations."""

    hoop_observed = staticmethod(tag_observed)

    def __init__(self, horizon_s=.466, *, period_s=2.831, max_fit_error_m=.004, max_spread_m=.008):
        super().__init__(period_s)
        self.max_fit_error_m = max_fit_error_m
        self.max_spread_m = max_spread_m
        self.predicted_offset_m = None
        self.samples = []
        self.horizon = horizon_s

    def __call__(self, state):
        import numpy as np
        self.predicted_offset_m = None
        rig = state.get("rig") or {}
        if not self.hoop_observed(state):
            return None
        t = state["t_s"]
        if self.samples and t - self.samples[-1][0] > .15:
            self.samples.clear()
        self.samples = [(a, y) for a, y in self.samples if 0 < t - a < 1.8]
        self.samples.append((t, rig["hoop_offset_m"]))
        if len(self.samples) < 8 or t - self.samples[0][0] < .4:
            return 0., False
        ts, y = np.array(self.samples).T

        rms = self.phase_errors(ts, y)
        if rms.min() > self.max_fit_error_m:
            return 0., False
        # Withhold presses if plausible phases disagree at crossing time.
        future = self.offset(self.phases[rms <= rms.min() + .001] + self.horizon)
        self.predicted_offset_m = float(np.median(future))
        yaw = math.degrees(math.atan2(-self.predicted_offset_m, -rig["T_base_rim"][0][3]))
        return yaw, bool(np.ptp(future) < self.max_spread_m)


class VisionController:
    """Compatibility facade. Manual arm requires the same confirmed ball as the CLI."""

    def __init__(self, link, policy, cfg=None):
        self.link = link
        self.policy = policy
        self.controller = GameController(link, policy, cfg if cfg is not None else load_config("physical"))

    @property
    def phase(self):
        return self.controller.phase

    @property
    def target(self):
        return self.controller.target

    def arm(self):
        return self.controller.request_launch()

    def stop(self):
        return self.controller.cancel()["phase"]

    def update(self, state, now_s):
        return self.controller.update(state, now_s)["phase"]
