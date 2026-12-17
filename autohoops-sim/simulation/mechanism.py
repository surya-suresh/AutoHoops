"""Motion of the two-servo launcher drive: yaw servo under the base, firing servo on the turntable.

Quasi-static and rigid. The lever height comes from tables computed from the CAD nose and lever profiles
for every nose (S12 / M15 / L18) and every firing-servo position (fx, fz) on a 1 mm grid; after the release
the lever returns at once. The separate flight model uses the release event and yaw.

Cam angle: 0 is the nominal release, negative is before it. A shot presses from park (12 deg before first
contact) to `overtravel` past the release, then turns back while the nose folds past the tab. A partial
press can hold the lever during aiming or back out over the same profile while the ball stays seated.

Adjusters (mm) mirror the printed mount: fx / fy / fz move the firing servo (+x toward the player, +z up);
yx / yy move the yaw servo inside its frame; beam_spacer sets the yaw servo height (more = lower).
`shift()` is the same function as fabrication/cad/assembly.py:shift.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np


@dataclass
class LauncherState:
    yaw_deg: float = 0.0
    cam_deg: float = 0.0
    fold_deg: float = 0.0     # nose fold on the way back
    drop_m: float = 0.0       # finger tab pressed down by
    lever_deg: float = 0.0    # lever rotation, positive = pressed
    phase: str = "parked"     # parked | preloading | preloaded | unloading | pressing | returning
    shots: int = 0
    nose: str = "M15"
    adjust: dict = field(default_factory=dict)


def shift(adj: str, a: dict, nominal: dict) -> tuple:
    """translation (mm) of an adjuster group; the yaw servo stays on the yaw axis and the frame moves instead"""
    a = {**nominal, **a}
    db = a["beam_spacer"] - nominal["beam_spacer"]
    return dict(fixed=(0, 0, 0), gantry=(a["fx"], a["fy"], 0), railscrew=(a["fx"], 0, 0), cradle=(a["fx"], a["fy"], a["fz"]),
                yawservo=(0, 0, -db), beam=(-a["yx"], 0, -db), beamspacer=(-a["yx"], 0, 0), stop=(-a["yx"], 0, 0),
                frame=(-a["yx"], -a["yy"], 0))[adj]


class LauncherMechanism:
    def __init__(self, mech: dict, cfg: dict):
        self.mech = mech
        self.tables = mech["tables"]
        c = mech["cam"]
        self.yaw_limit = float(mech["yaw_limit_deg"])
        self.rates = {k: float(cfg[k + "_rate_deg_s"]) for k in ("yaw", "press", "return")}
        if any(not math.isfinite(v) or v <= 0 for v in self.rates.values()):
            raise ValueError("Servo rates must be finite and positive")
        self.nominal = dict(mech["adjust"]["nominal"])
        self.ranges = mech["adjust"]["ranges"]
        self.overtravel = float(c["overtravel_deg"])
        self.set_adjust(cfg.get("adjust") or {}, cfg.get("nose") or c["default_nose"])
        self.reset()

    # ------------------------------------------------------------------ adjusters
    def set_adjust(self, adjust: dict | None = None, nose: str | None = None):
        """Move the servos on their slots (values clipped to the printed range) and/or swap the nose."""
        a = {**self.nominal, **(getattr(self, "adjust", None) or {}), **(adjust or {})}
        for k, (lo, hi) in self.ranges.items():
            a[k] = float(np.clip(a[k], lo, hi))
        self.adjust = a
        if nose is not None:
            if nose not in self.mech["cam"]["noses"]:
                raise ValueError(f"nose {nose!r} not in {self.mech['cam']['noses']}")
            self.nose = nose
        t = self.tables
        i = int(np.argmin(np.abs(t["fx_mm"] - a["fx"])))      # the cam tables are on a 1 mm grid
        j = int(np.argmin(np.abs(t["fz_mm"] - a["fz"])))
        self._th = t["theta_deg"]
        self._drop = t[f"{self.nose}_drop_mm"][i, j].astype(float) / 1000
        self._fold = t[f"{self.nose}_fold_deg"][i, j].astype(float)
        contact, release, peak = (float(v) for v in t[f"{self.nose}_events"][i, j])
        self.contact, self.release, self.peak_m = contact, release, peak / 1000
        self.usable = not (math.isnan(contact) or math.isnan(release)) and peak <= self.mech["cam"]["max_travel_mm"]
        base = contact if not math.isnan(contact) else -55.0
        self.park = base - float(self.mech["cam"]["park_before_contact_deg"])
        self.end = (release if not math.isnan(release) else 0.0) + self.overtravel
        if hasattr(self, "state"):
            self.state.nose, self.state.adjust = self.nose, dict(a)
            if self.state.phase == "parked":
                self.state.cam_deg = self.park
            self._update(self.state.phase == "returning")

    def reset(self):
        self.yaw_target = 0.0
        self._preload_cam = self.park
        self.state = LauncherState(cam_deg=self.park, nose=self.nose, adjust=dict(self.adjust))
        self._update(False)

    def aim(self, yaw_deg: float) -> float:
        """Set the yaw target; returns it after the software limit."""
        self.yaw_target = float(np.clip(yaw_deg, -self.yaw_limit, self.yaw_limit))
        return self.yaw_target

    def yaw_after(self, dt):
        d = self.rates["yaw"] * dt
        return self.state.yaw_deg + float(np.clip(self.yaw_target - self.state.yaw_deg, -d, d))

    @property
    def release_delay_s(self):
        """Remaining press time from this cam pose, or None if it cannot release."""
        if (not self.usable or self.state.phase in ("preloading", "unloading", "returning")
                or self.state.cam_deg >= self.release):
            return None
        return (self.release - self.state.cam_deg) / self.rates["press"]

    def preload(self, depth: float) -> bool:
        """Advance partway through the full stroke, stopping before the cam trips."""
        if not self.usable or self.state.phase != "parked" or not 0 < depth < 1:
            return False
        target = self.park + depth * (self.end - self.park)
        if not self.contact < target < self.release or self.state.cam_deg > target:
            return False
        self._preload_cam = target
        self.state.phase = "preloading"
        return True

    def unload(self) -> bool:
        """Back out before the trip. After separation the ball is already in flight."""
        st = self.state
        if st.phase not in ("preloading", "preloaded", "pressing") or st.cam_deg >= self.release:
            return False
        st.phase = "unloading"
        return True

    def fire(self) -> bool:
        """Start from park or complete a held preload. Ignore a press during motion."""
        if self.state.phase not in ("parked", "preloaded"):
            return False
        self.state.phase = "pressing"
        return True

    def pose(self, yaw=None, cam=None, returning=False):
        """Place the servos directly (inspection and tests)."""
        if yaw is not None:
            self.state.yaw_deg = self.aim(yaw)
        if cam is not None:
            self.state.cam_deg = float(np.clip(cam, self.park, self.end))
            self._update(returning)

    def step(self, dt: float):
        st = self.state
        st.yaw_deg = self.yaw_after(dt)
        if st.phase == "preloading":
            st.cam_deg = min(self._preload_cam, st.cam_deg + self.rates["press"] * dt)
            if st.cam_deg >= self._preload_cam:
                st.phase = "preloaded"
        elif st.phase == "pressing":
            before = st.cam_deg
            st.cam_deg = min(self.end, before + self.rates["press"] * dt)
            st.shots += before < self.release <= st.cam_deg
            if st.cam_deg >= self.end:
                st.phase = "returning"
                # Spend the remainder of a coarse step on the return stroke.
                dt = max(0, dt - (self.end - before) / self.rates["press"])
        if st.phase in ("returning", "unloading"):
            st.cam_deg = max(self.park, st.cam_deg - self.rates["return"] * dt)
            if st.cam_deg <= self.park:
                st.phase = "parked"
        # On a cancelled stroke, the nose still bears against the tab. Only
        # a completed shot folds the nose under the tab during the return.
        self._update(st.phase == "returning")

    def _drop_at(self, cam):
        """table lookup; across the release (a cliff in the table) the lever stays on the nose until the next sample"""
        i = int(np.clip(np.searchsorted(self._th, cam) - 1, 0, len(self._th) - 2))
        a, b = self._drop[i], self._drop[i + 1]
        if b < a - 0.001:          # keep rising at the last slope until the release sample
            if cam >= self._th[i + 1]:
                return float(b)
            slope = (a - self._drop[i - 1]) / (self._th[i] - self._th[i - 1]) if i else 0.0
            return float(a + max(slope, 0.0) * (cam - self._th[i]))
        return float(np.interp(cam, self._th, self._drop))

    def _update(self, returning):
        st = self.state
        d = 0.0 if returning else self._drop_at(st.cam_deg)
        st.drop_m = d + 5e-5 if d > 0 else 0.0      # drawn 0.05 mm clear of the nose, as in fabrication/cad/validate.py
        st.fold_deg = float(np.interp(st.cam_deg, self._th, self._fold)) if returning else 0.0
        a = self.mech["arm"]
        st.lever_deg = math.degrees(math.atan2(a["tab_z"], a["tab_x"]) - math.asin((a["tab_z"] - st.drop_m) / a["tab_r"]))
