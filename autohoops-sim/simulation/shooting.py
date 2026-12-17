"""SI flight model for the red lane. The moving target never sets the velocity."""
from __future__ import annotations

import math
import numpy as np

from .product.geometry import Ry, Rz


class RedLaneShot:
    gravity = 9.81
    press_s = 0.30  # visual wind-up only, independent of webcam-triggered release

    def __init__(self, product, drive=None):
        self.product = product
        self.drive = drive
        self.hoop = h = product.hoops["red"]
        # Flight and the ball node use product coordinates. Apply the riser
        # translation exactly once for world-space overlays and camera projection.
        self.world_offset = h.lane_matrix[:3, 3]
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
        self._update_stroke()
        self.configure(drive.state.yaw_deg if drive else launcher["yaw_deg"], cfg["energy_scale"])
        self.reset()

    def _update_stroke(self):
        launcher = self.product.params["launcher"]
        arm = launcher["arm"]
        dx = arm["tab_end_x"] - launcher["hinge"]["x"]
        dz = arm["tab_top_z"] - launcher["hinge"]["z"]
        # Rotate the rigid lever until the tab has fallen by the estimated travel.
        drop = self.drive.peak_m if self.drive and self.drive.usable else arm["max_drop"]
        if not 0 < drop < dz + math.hypot(dx, dz):
            raise ValueError("Tab travel is outside the rigid lever range")
        self.drop = drop
        self.press_angle = math.atan2(dz, dx) - math.asin((dz - drop) / math.hypot(dx, dz))
        radius = np.linalg.norm(self.seat - self.hinge)
        self.stroke = radius * self.press_angle

    @property
    def forecast_s(self):
        """Time from command to descending rim crossing, including the cam press."""
        delay = self.drive.release_delay_s if self.drive else 0
        if delay is None or self.flight_s is None:
            return None
        return delay + self.flight_s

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
        if self.drive:
            self.drive.aim(yaw_deg)
            yaw_deg = self.drive.state.yaw_deg
        self._update_path(yaw_deg, energy_scale)
        self.fired_at = self.pressed_at = None

    def _update_path(self, yaw_deg, energy_scale):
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
        self.end_s = self.floor_s

    def sync_drive(self, t, dt=0.0):
        """Track the seated ball until release, then freeze its flight direction."""
        drive = self.drive
        if not drive or self.phase(t) not in ("loaded", "pressing"):
            return
        if drive.state.phase == "unloading" and self.phase(t) == "pressing":
            # STOP before the cam trip cancels the pending takeoff. Do this
            # before advance() can step across the previously scheduled time.
            self.fired_at = self.pressed_at = None
            self.attempts -= 1
        if self.phase(t) == "loaded":
            self.fired_at = self.pressed_at = None
            # A program may also start the motor directly through drive.fire().
            if drive.state.phase == "pressing" and drive.release_delay_s is not None:
                self._schedule(t, drive.release_delay_s)
        if self.fired_at is not None:
            dt = min(dt, max(0, self.fired_at - t))
        yaw = drive.yaw_after(dt)
        changed = drive.usable and self.drop != drive.peak_m
        if changed:
            self._update_stroke()
        if changed or self.yaw_deg != yaw:
            self._update_path(yaw, self.energy_scale)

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
        if self.drive:
            return math.radians(self.drive.state.lever_deg)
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
        if phase == "pressing" or (self.drive and phase == "loaded"):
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
        if self.drive:
            delay = self.drive.release_delay_s
            if delay is None or not self.drive.fire():
                return False
        else:
            delay = self.press_s + 2 * self.stroke / self.speed if wind_up else 0
        self._schedule(t, delay)
        return True

    def _schedule(self, t, delay):
        self.pressed_at = t if delay else None
        self.fired_at = t + delay
        self.attempts += 1
        self.last_result = self.contact = None
        self.end_s = self.floor_s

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
        if self.forecast_s is None:
            return False, "Check the cam pose and travel"
        if self.drive and self.drive.yaw_target != self.yaw_deg:
            return False, "Waiting for yaw to settle"
        if abs(self.crossing[0] - self.neutral_rim[0]) > self.clearance:
            return False, "Shot falls outside rim depth"
        ball, hoop, pred = state["ball"], state["hoop"], state["prediction"]
        if self.drive:
            launcher = state.get("launcher")
            if not launcher or launcher["status"] != "tracked":
                return False, "Waiting for the launcher marker"
            if launcher["ball_in_cup"] is not True or launcher["lever"] != "rest":
                return False, "Waiting for a loaded cup at rest"
        if not ball or not ball["observed"]:
            return False, "Waiting for the ball in the cup"
        if not hoop or not hoop["observed"] or not hoop["velocity_ready"] or not pred:
            return False, "Waiting for a hoop forecast"
        if not np.isclose(pred["target_t_s"], state["t_s"] + self.forecast_s):
            return False, "Waiting for a forecast at rim-crossing time"
        points = np.array([self.position(state["t_s"]), self.crossing,
                           self.crossing + [0, self.clearance / 2, 0]])
        uv, depths = camera.project(points + self.world_offset)
        if np.any(depths <= camera.near):
            return False, "Check the webcam pose"
        m = ball["measurement"]
        if np.linalg.norm(uv[0] - [m["x_px"], m["y_px"]]) > m["radius_px"]:
            return False, "Waiting for the ball in the cup"
        error = pred["x_px"] - uv[1, 0]
        tolerance = abs(uv[2, 0] - uv[1, 0])
        return abs(error) <= tolerance, f"Predicted offset {error:+.1f} px"
