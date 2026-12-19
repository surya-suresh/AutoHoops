"""Motion of the servo launcher: one servo turns the launcher to aim, the other fires it.

The firing servo turns a cam with a nose on it. The nose pushes the finger tab of
the lever down until it slips off the end, and the spring throws the lever back up.
Then the servo turns back, and the nose folds to get past the tab.

Cam angles are in degrees. The nose slips off close to 0, and negative angles are
before that. The lever height comes from tables made from the CAD of each nose.
Spring force and servo strength are not simulated. The flight of the ball is in shooting.py.

To shoot sooner, the cam can press part of the way and wait there (preload). It can also
back out again (unload), as long as the nose hasn't slipped off yet.

The servo mounts can be adjusted on the printed parts, so they can be here too, in mm:
  fx, fy, fz    move the firing servo (+x toward the player, +z up)
  yx, yy        move the yaw servo inside its frame
  beam_spacer   sets the height of the yaw servo (more is lower)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np


@dataclass
class LauncherState:
    """Current position of everything that moves on a launcher."""
    yaw_deg: float = 0.0
    cam_deg: float = 0.0
    fold_deg: float = 0.0     # how far the nose has folded
    elbow_deg: float = 0.0    # fold of the second joint, on the two-joint nose
    drop_m: float = 0.0       # how far the tab is pressed down
    lever_deg: float = 0.0    # lever angle, positive is pressed
    phase: str = "parked"     # parked | preloading | preloaded | unloading | pressing | returning
    shots: int = 0
    nose: str = "M15"
    adjust: dict = field(default_factory=dict)


def shift(adj: str, a: dict, nominal: dict) -> tuple:
    """How far (mm) a group of parts moves for the adjuster settings a.

    The yaw servo has to stay under the turning axis, so yx and yy move its frame the other way.
    """
    a = {**nominal, **a}
    db = a["beam_spacer"] - nominal["beam_spacer"]
    return {
        "fixed": (0, 0, 0),
        "gantry": (a["fx"], a["fy"], 0),
        "railscrew": (a["fx"], 0, 0),
        "cradle": (a["fx"], a["fy"], a["fz"]),
        "yawservo": (0, 0, -db),
        "beam": (-a["yx"], 0, -db),
        "beamspacer": (-a["yx"], 0, 0),
        "stop": (-a["yx"], 0, 0),
        "frame": (-a["yx"], -a["yy"], 0),
    }[adj]


class LauncherMechanism:
    def __init__(self, mech: dict, cfg: dict):
        self.elbow_preview = 0.0  # fold of the second joint while parked, set by the viewer's slider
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

    def set_adjust(self, adjust: dict | None = None, nose: str | None = None):
        """Move the servos in their slots, swap the nose, or both. Values are kept within the slots."""
        a = {**self.nominal, **(getattr(self, "adjust", None) or {}), **(adjust or {})}
        for k, (lo, hi) in self.ranges.items():
            a[k] = float(np.clip(a[k], lo, hi))
        self.adjust = a
        if nose is not None:
            if nose not in self.mech["cam"]["noses"]:
                raise ValueError(f"nose {nose!r} not in {self.mech['cam']['noses']}")
            self.nose = nose
        t = self.tables
        i = int(np.argmin(np.abs(t["fx_mm"] - a["fx"])))  # the tables have one entry per mm
        j = int(np.argmin(np.abs(t["fz_mm"] - a["fz"])))
        self._th = t["theta_deg"]
        self._drop = t[f"{self.nose}_drop_mm"][i, j].astype(float) / 1000
        self._fold = t[f"{self.nose}_fold_deg"][i, j].astype(float)
        k = f"{self.nose}_elbow_deg"
        self._elbow = t[k][i, j].astype(float) if k in t else np.zeros_like(self._fold)
        self.has_elbow = k in t
        contact, release, peak = (float(v) for v in t[f"{self.nose}_events"][i, j])
        self.contact, self.release, self.peak_m = contact, release, peak / 1000
        cam = self.mech["cam"]
        # A setting that presses the lever too far counts as unusable. The X22 noses are allowed to go further.
        limit = cam.get("max_travel_by_nose_mm", {}).get(self.nose, cam["max_travel_mm"])
        self.usable = not (math.isnan(contact) or math.isnan(release)) and peak <= limit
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
        """Turn toward this angle. Returns the angle after limiting it to the allowed range."""
        self.yaw_target = float(np.clip(yaw_deg, -self.yaw_limit, self.yaw_limit))
        return self.yaw_target

    def yaw_after(self, dt):
        d = self.rates["yaw"] * dt
        return self.state.yaw_deg + float(np.clip(self.yaw_target - self.state.yaw_deg, -d, d))

    @property
    def release_delay_s(self):
        """Seconds until the nose slips off if the cam keeps pressing, or None if it won't."""
        if (not self.usable or self.state.phase in ("preloading", "unloading", "returning")
                or self.state.cam_deg >= self.release):
            return None
        return (self.release - self.state.cam_deg) / self.rates["press"]

    def preload(self, depth: float) -> bool:
        """Press part of the way and wait there. depth is the share of the full stroke, between 0 and 1."""
        if not self.usable or self.state.phase != "parked" or not 0 < depth < 1:
            return False
        target = self.park + depth * (self.end - self.park)
        if not self.contact < target < self.release or self.state.cam_deg > target:
            return False
        self._preload_cam = target
        self.state.phase = "preloading"
        return True

    def unload(self) -> bool:
        """Turn back without shooting. Returns False once the nose has slipped off, as the ball is then in the air."""
        st = self.state
        if st.phase not in ("preloading", "preloaded", "pressing") or st.cam_deg >= self.release:
            return False
        st.phase = "unloading"
        return True

    def fire(self) -> bool:
        """Start a shot, or finish a preloaded one. Returns False if the cam is already moving."""
        if self.state.phase not in ("parked", "preloaded"):
            return False
        self.state.phase = "pressing"
        return True

    def pose(self, yaw=None, cam=None, returning=False):
        """Put the servos at these angles at once, without moving there."""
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
                # use what is left of this time step to start turning back
                dt = max(0, dt - (self.end - before) / self.rates["press"])
        if st.phase in ("returning", "unloading"):
            st.cam_deg = max(self.park, st.cam_deg - self.rates["return"] * dt)
            if st.cam_deg <= self.park:
                st.phase = "parked"
        # The nose only folds after a shot. After a cancelled one it is still on top of the tab.
        self._update(st.phase == "returning")

    def _drop_at(self, cam):
        """How far the tab is pressed down at this cam angle, from the table."""
        i = int(np.clip(np.searchsorted(self._th, cam) - 1, 0, len(self._th) - 2))
        a, b = self._drop[i], self._drop[i + 1]
        if b < a - 0.001:
            # The nose slips off between these two entries. Keep pressing at the same rate until then.
            if cam >= self._th[i + 1]:
                return float(b)
            slope = (a - self._drop[i - 1]) / (self._th[i] - self._th[i - 1]) if i else 0.0
            return float(a + max(slope, 0.0) * (cam - self._th[i]))
        return float(np.interp(cam, self._th, self._drop))

    def _update(self, returning):
        st = self.state
        d = 0.0 if returning else self._drop_at(st.cam_deg)
        st.drop_m = d + 5e-5 if d > 0 else 0.0  # leave a 0.05 mm gap to the nose
        st.fold_deg = float(np.interp(st.cam_deg, self._th, self._fold)) if returning else 0.0
        st.elbow_deg = float(np.interp(st.cam_deg, self._th, self._elbow)) if returning else float(self.elbow_preview if self.has_elbow else 0.0)
        a = self.mech["arm"]
        st.lever_deg = math.degrees(math.atan2(a["tab_z"], a["tab_x"]) - math.asin((a["tab_z"] - st.drop_m) / a["tab_r"]))
