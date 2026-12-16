"""SI flight model for the red lane. The moving target never sets the velocity."""
from __future__ import annotations

import math
import numpy as np

from .product.geometry import Ry, Rz


class RedLaneShot:
    gravity = 9.81
    press_s = 0.30  # visual wind-up only, independent of webcam-triggered release

    def __init__(self, product):
        self.product = product
        self.hoop = h = product.hoops["red"]
        self.neutral_rim = h.carriage_origin + h.rim_center_c
        self.ball_radius = product.params["balls"]["diameter"] / 2
        self.clearance = h.rim_inner_radius - self.ball_radius
        self.axis = product.part("launcher_red").matrix[:3, 3]
        self.hinge = product.part("launcher_lever_red").matrix[:3, 3]
        self.config = cfg = product.params["shot"]
        self.reload_s = cfg["reload_s"]
        # Recover the seat in the unrotated turntable frame from the built mesh.
        turn = product.part("launcher_turntable_red").matrix[:3, :3]
        self.seat = turn.T @ (product.cup_centers["red"] - self.axis)
        launcher = product.params["launcher"]
        arm = launcher["arm"]
        dx = arm["tab_end_x"] - launcher["hinge"]["x"]
        dz = arm["tab_top_z"] - launcher["hinge"]["z"]
        # Rotate the rigid lever until the tab has fallen by the estimated travel.
        if not 0 < arm["max_drop"] < dz + math.hypot(dx, dz):
            raise ValueError("Tab travel is outside the rigid lever range")
        self.press_angle = math.atan2(dz, dx) - math.asin((dz - arm["max_drop"]) / math.hypot(dx, dz))
        radius = np.linalg.norm(self.seat - self.hinge)
        self.stroke = radius * self.press_angle
        self.configure(launcher["yaw_deg"], cfg["energy_scale"])
        self.reset()

    def swivel_distances(self, offset):
        """Along-lane and horizontal straight-line distances to the rim center, in metres."""
        dx, dy = (self.axis - self.neutral_rim)[:2]
        return abs(dx), math.hypot(dx, dy - offset)

    def configure(self, yaw_deg, energy_scale):
        """Set the next shot while loaded. Energy scales as speed squared."""
        if not abs(yaw_deg) <= self.product.params["launcher"]["yaw_hard_stop_deg"]:
            raise ValueError("Yaw is outside the turntable stops")
        if not math.isfinite(energy_scale) or energy_scale <= 0:
            raise ValueError("Energy scale must be positive and finite")
        self.yaw_deg, self.energy_scale = yaw_deg, energy_scale
        self.rotation = Rz(math.radians(yaw_deg))[:3, :3]
        self.cup = self.seated_position(0)
        self.lift = self.cup[2] - self.seated_position(self.press_angle)[2]
        cfg = self.config
        self.velocity = self.rotation @ np.array([-cfg["forward_mps"], 0, cfg["up_mps"]]) * math.sqrt(energy_scale)
        self.speed = np.linalg.norm(self.velocity)
        self.apex_s = self.velocity[2] / self.gravity
        self.apex = self.trajectory(self.apex_s)
        z = self.neutral_rim[2]
        self.flight_s = self.descending_time(z)
        self.crossing = None if self.flight_s is None else self.trajectory(self.flight_s)
        self.clear_s = self.descending_time(z - self.hoop.rim_band_height - self.ball_radius)
        self.net_s = self.descending_time(z - self.hoop.net_height)
        court = self.product.params["base"]["court"]
        edge = self.axis[0] - court["end_from_launcher"]
        start = self.product.params["tower"]["depth"] / 2
        slope = (court["z_at_end"] - court["z_at_tower"]) / (edge - start)
        # Signed clearance from the sloping plane through the printed insert.
        height = self.cup[2] - court["z_at_end"] - slope * (self.cup[0] - edge)
        gap = height - self.ball_radius * math.hypot(1, slope)
        vz = self.velocity[2] - slope * self.velocity[0]
        self.floor_s = (vz + math.sqrt(vz**2 + 2 * self.gravity * gap)) / self.gravity
        self.fired_at = self.pressed_at = None
        self.end_s = self.floor_s

    def seated_position(self, angle):
        local = self.hinge + Ry(angle)[:3, :3] @ (self.seat - self.hinge)
        return self.axis + self.rotation @ local

    def ball_load(self, mass_g=None):
        """Work-equivalent mean tangential force on the ball, excluding rotation/losses."""
        if mass_g is None:
            mass_g = self.product.params["balls"].get("mass_g")
        per_gram = mass_g is None
        mass = 0.001 if per_gram else mass_g / 1000
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError("Mass must be positive and finite")
        kinetic = 0.5 * mass * self.speed**2
        work = kinetic + mass * self.gravity * self.lift
        return dict(per_gram=per_gram, mass_g=mass_g, stroke_mm=1000 * self.stroke,
                    kinetic_J=kinetic, work_J=work, impulse_Ns=mass * self.speed,
                    mean_force_N=work / self.stroke)

    def energy_from_force(self, force_N, mass_g=None):
        """Convert a stroke-averaged tangential force at the ball to relative energy."""
        load = self.ball_load(mass_g)
        if load["per_gram"]:
            raise ValueError("Supply a ball mass in grams to use force in newtons")
        kinetic = force_N * self.stroke - load["mass_g"] * 0.001 * self.gravity * self.lift
        if not math.isfinite(kinetic) or kinetic <= 0:
            raise ValueError("Force must supply enough work to lift the ball to release")
        return kinetic / (load["kinetic_J"] / self.energy_scale)

    def descending_time(self, height):
        gap = self.apex[2] - height
        return self.apex_s + math.sqrt(2 * gap / self.gravity) if gap > 0 else None

    def reset(self):
        self.fired_at = self.pressed_at = None
        self.attempts = self.makes = 0
        self.last_result = self.contact = None
        self.end_s = self.floor_s

    def trajectory(self, elapsed):
        p = self.cup + self.velocity * elapsed
        p[2] -= self.gravity * elapsed**2 / 2
        return p

    def phase(self, t):
        if self.fired_at is None or t >= self.fired_at + self.end_s + self.reload_s:
            return "loaded"
        if t < self.fired_at:
            return "pressing" if self.pressed_at is not None else "loaded"
        return "in flight" if t < self.fired_at + self.end_s else "reloading"

    def lever_angle(self, t):
        if self.pressed_at is None or not self.pressed_at < t < self.fired_at:
            return 0.0
        # Slow press, then a constant-acceleration approximation up to separation.
        u = (t - self.pressed_at) / self.press_s
        if u < 1:
            return self.press_angle * u * u * (3 - 2 * u)
        spring_s = self.fired_at - self.pressed_at - self.press_s
        return self.press_angle * (1 - ((t - self.pressed_at - self.press_s) / spring_s)**2)

    def position(self, t, hoop_offset=0.0):
        phase = self.phase(t)
        if phase == "pressing":
            return self.seated_position(self.lever_angle(t))
        if phase != "in flight":
            return self.cup if phase == "loaded" else None
        elapsed = t - self.fired_at
        p = self.trajectory(elapsed)
        if self.last_result == "make" and elapsed > self.clear_s:
            # After a clean pass, guide the ball to the moving net's outlet.
            u = (elapsed - self.clear_s) / (self.net_s - self.clear_s)
            p[:2] += u * (self.neutral_rim[:2] + [0, hoop_offset] - p[:2])
        return p

    def release(self, t, *, wind_up=False):
        if self.phase(t) != "loaded":
            return False
        self.pressed_at = t if wind_up else None
        self.fired_at = t + (self.press_s + 2 * self.stroke / self.speed if wind_up else 0)
        self.attempts += 1
        self.last_result = self.contact = None
        self.end_s = self.floor_s
        return True

    def _contact(self, p, offset):
        """Sphere against the moving annular band and a box around the board."""
        local = p - self.hoop.carriage_origin - [0, offset, 0]
        d = local - self.hoop.rim_center_c
        radial = math.hypot(*d[:2])
        dr = max(self.hoop.rim_inner_radius - radial, radial - self.hoop.rim_outer_radius, 0)
        dz = max(d[2], -self.hoop.rim_band_height - d[2], 0)
        if dr*dr + dz*dz <= self.ball_radius**2:
            return "rim"
        lo, hi = self.hoop.board_box_c
        gap = np.maximum(np.maximum(lo - local, local - hi), 0)
        if gap @ gap <= self.ball_radius**2:
            return "backboard"
        return None

    def advance(self, t0, t1, offset_at):
        """Check contacts through the whole band, including between rendered frames."""
        if self.fired_at is None or self.last_result is not None or t1 <= self.fired_at:
            return
        begin = max(0, t0 - self.fired_at)
        end = min(t1 - self.fired_at, self.floor_s)
        # Include the exact crossing and full-clearance instants. Sample at most
        # 0.5 ms apart near the target, with the motor's own clock at each sample.
        events = [x for x in (self.flight_s, self.clear_s) if x is not None and begin < x <= end]
        times = np.arange(begin, end, 0.0005)
        for dt in sorted([*times, *events, end]):
            p = self.trajectory(dt)
            if p[0] > self.neutral_rim[0] + self.hoop.rim_outer_radius + self.ball_radius:
                continue
            offset = offset_at(self.fired_at + dt)
            hit = self._contact(p, offset)
            if hit:
                self.contact, self.last_result, self.end_s = hit, "miss", dt
                return
            if dt == self.clear_s and self.flight_s is not None:
                # By this instant the entire sphere must have cleared the band.
                if np.linalg.norm(p[:2] - self.neutral_rim[:2] - [0, offset]) < self.hoop.rim_inner_radius:
                    self.makes += 1
                    self.last_result, self.end_s = "make", self.net_s
                    return
        if end >= self.floor_s:
            self.contact, self.last_result = "court", "miss"

    def release_window(self, state, camera):
        """Decide from this frame's observations, a forecast and fixed cup calibration."""
        if self.crossing is None:
            return False, "Below rim height"
        if abs(self.crossing[0] - self.neutral_rim[0]) > self.clearance:
            return False, "Shot falls outside rim depth"
        ball, hoop, pred = state["ball"], state["hoop"], state["prediction"]
        if not ball or not ball["observed"]:
            return False, "Waiting for the ball in the cup"
        if not hoop or not hoop["observed"] or not hoop["velocity_ready"] or not pred:
            return False, "Waiting for a hoop forecast"
        if not np.isclose(pred["target_t_s"], state["t_s"] + self.flight_s):
            return False, "Waiting for a forecast at rim-crossing time"
        uv, depths = camera.project([self.cup, self.crossing,
                                     self.crossing + [0, self.clearance / 2, 0]])
        if np.any(depths <= camera.near):
            return False, "Check the webcam pose"
        m = ball["measurement"]
        if np.linalg.norm(uv[0] - [m["x_px"], m["y_px"]]) > m["radius_px"]:
            return False, "Waiting for the ball in the cup"
        error = pred["x_px"] - uv[1, 0]
        tolerance = abs(uv[2, 0] - uv[1, 0])
        return abs(error) <= tolerance, f"Predicted offset {error:+.1f} px"
