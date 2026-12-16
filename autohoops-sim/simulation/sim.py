"""Simulation state: product, environment, hoop motion and time.

t is simulation time and only changes through step() / set_time().
motion_t is the hoop mechanism's clock; it stops while the motor is off, so
restarting the motor doesn't make the hoop jump.
"""
from __future__ import annotations

import copy
import numpy as np

from .config import ROOT, load_yaml, deep_update
from .product.builder import build_product
from .product import geometry as G
from .environment import build_environment
from .motion import HoopMotion
from .shooting import RedLaneShot
from .mechanism import LauncherMechanism

SIDES = ("red", "blue")


class Simulation:
    def __init__(self, product="configs/product.yaml", environment="configs/environment.yaml",
                 motion="configs/hoop_motion.yaml", render="configs/render.yaml",
                 quality: str | None = None, seed: int | None = None, with_renderer: bool = True,
                 overrides: dict | None = None):
        """overrides: optional {"product": {...}, "environment": {...}, "motion": {...}} deep-merged into configs."""
        overrides = overrides or {}
        self.product_cfg = deep_update(load_yaml(product), overrides.get("product"))
        self.env_cfg = deep_update(load_yaml(environment), overrides.get("environment"))
        self.motion_cfg = deep_update(load_yaml(motion), overrides.get("motion"))
        self.render_cfg = deep_update(load_yaml(render), overrides.get("render"))
        if seed is not None:
            self.motion_cfg["seed"] = int(seed)
            self.env_cfg.setdefault("seed", int(seed))
        self.quality_name = quality or self.render_cfg.get("quality", "interactive")
        self.quality = dict(self.render_cfg["levels"][self.quality_name])

        self.product = build_product(self.product_cfg, texture_dir=ROOT / "assets" / "textures")
        self.env = build_environment(self.env_cfg)
        self.renderer = None
        if with_renderer:
            from .renderer import SimRenderer
            self.renderer = SimRenderer(self.product, self.env, self.quality)

        self._init_motion()
        mc = self.product_cfg.get("mechanism") or {}
        self.launchers = {s: LauncherMechanism(self.product.mechanism, mc)
                          for s in SIDES if self.product.mechanism and s in mc["sides"]}
        self.t = 0.0
        self.motion_t = 0.0
        self.paused = False
        self.motor_on = bool(self.motion_cfg.get("autostart", True))
        self.frame = 0
        self.shot = None
        self.led_text = {s: self.product_cfg["graphics"].get(f"display_text_{s}", "00") for s in SIDES}
        self.apply()

    # ------------------------------------------------------------------ motion
    def _init_motion(self):
        mc = self.motion_cfg
        self.motion = HoopMotion(mc)
        cp = mc.get("coupling", {}) or {}
        self.coupling = cp.get("blue", "mirror")
        self.blue_time_offset = float(cp.get("blue_time_offset_s", 0.0))
        self.blue_static = float(cp.get("blue_static_position_m", self.motion.home_position()))
        self.motion_blue = None
        if self.coupling == "independent":
            bc = copy.deepcopy(mc)
            deep_update(bc, cp.get("blue_overrides", {}) or {})
            bc["seed"] = int(bc.get("seed", 0)) + 1
            self.motion_blue = HoopMotion(bc)

    def set_motion_config(self, cfg: dict, keep_time=True):
        self.motion_cfg = copy.deepcopy(cfg)
        self._init_motion()
        if not keep_time:
            self.motion_t = 0.0
        self.apply()

    def hoop_offset(self, side: str, motion_t: float | None = None) -> float:
        """Lateral carriage offset s (m) along the lane's +y at mechanism time motion_t."""
        mt = self.motion_t if motion_t is None else motion_t
        if side == "red":
            return self.motion.position(mt)
        if self.coupling == "mirror":
            return self.motion.position(mt + self.blue_time_offset)
        if self.coupling == "independent":
            return self.motion_blue.position(mt)
        return self.blue_static

    def hoop_offset_derivatives(self, side, motion_t=None, h=1e-4):
        """(s, ds/dt, d2s/dt2) with respect to SIMULATION time (0 while the motor is stopped)."""
        mt = self.motion_t if motion_t is None else motion_t
        s0 = self.hoop_offset(side, mt)
        if not self.motor_on:
            return s0, 0.0, 0.0
        sp, sm = self.hoop_offset(side, mt + h), self.hoop_offset(side, mt - h)
        v = (sp - sm) / (2 * h)
        a = float(np.clip((sp - 2 * s0 + sm) / (h * h), -50, 50))
        return s0, v, a

    def set_manual_position(self, s: float, side: str = "red"):
        """Switch to manual mode and place the carriage(s) at offset s (m, lane frame)."""
        m = self.motion if side == "red" or self.coupling == "mirror" else self.motion_blue
        if m is None:
            self.blue_static = float(s)
        else:
            m.mode = "manual"
            m.set_manual(s)
        self.apply()

    # -------------------------------------------------------------- kinematics
    def carriage_to_world(self, side: str, s: float | None = None) -> np.ndarray:
        h = self.product.hoops[side]
        s = self.hoop_offset(side) if s is None else s
        return h.lane_matrix @ G.T(*(h.carriage_origin + np.array([0.0, s, 0.0])))

    def lane_axis_world(self, side: str) -> np.ndarray:
        """Unit vector (world) of the carriage's +s direction."""
        return self.product.hoops[side].lane_matrix[:3, 1].copy()

    def hoop_state(self, side: str) -> dict:
        """World-frame kinematic state of a hoop (rim centre at the rim's top plane)."""
        h = self.product.hoops[side]
        s, v, a = self.hoop_offset_derivatives(side)
        M = self.carriage_to_world(side, s)
        c = (M @ np.r_[h.rim_center_c, 1.0])[:3]
        ax = self.lane_axis_world(side)
        return {
            "side": side, "offset_m": s, "speed_mps": v, "accel_mps2": a,
            "direction": int(np.sign(v)) if abs(v) > 1e-4 else 0,
            "rim_center_world": c, "velocity_world": ax * v, "acceleration_world": ax * a,
            "rim_normal_world": M[:3, 2].copy(), "carriage_to_world": M,
            "rim_inner_diameter_m": 2 * h.rim_inner_radius, "rim_outer_diameter_m": 2 * h.rim_outer_radius,
        }

    # -------------------------------------------------------------------- time
    def set_shooting(self, enabled):
        """Load a red ball in the cup, or restore it to its original position."""
        if enabled == (self.shot is not None):
            return
        if enabled:
            if not self.product_cfg["balls"]["placed_on_court"] or not self.product_cfg["balls"]["count"]:
                raise ValueError("Shooting requires a red-lane ball")
            self.shot = RedLaneShot(self.product, self.launchers.get("red"))
        else:
            self.shot = None
            if self.renderer is not None:
                self.renderer.set_ball_position(self.product.part("ball_00").matrix[:3, 3])
                self.renderer.set_launcher_pose("red", self.product_cfg["launcher"]["yaw_deg"], 0)
        if self.renderer is not None:
            self.renderer.set_visible("ball_cup_red", not enabled)
        self.apply()

    def apply(self, exposure_offset=0.0):
        """Pose the scene at the frame time or at a sample within its exposure."""
        if self.shot is not None:
            self.shot.sync_drive(self.t)
        if self.renderer is None:
            return
        mt = self.motion_t + (exposure_offset if self.motor_on else 0.0)
        for side in SIDES:
            self.renderer.set_hoop_offset(side, self.hoop_offset(side, mt))
            if side in self.launchers:
                self.renderer.set_launcher_state(side, self.launchers[side].state)
        if self.shot is not None:
            t = self.t + exposure_offset
            if not self.shot.drive:
                self.renderer.set_launcher_pose("red", self.shot.yaw_deg, self.shot.lever_angle(t))
            self.renderer.set_ball_position(self.shot.position(t, self.hoop_offset("red", mt)))

    def step(self, dt: float):
        """Advance by dt seconds (no-op while paused)."""
        if self.paused:
            return
        if self.shot is not None:
            self.shot.sync_drive(self.t, dt)
            def offset_at(t):
                return self.hoop_offset("red", self.motion_t + (t - self.t if self.motor_on else 0))
            self.shot.advance(self.t, self.t + dt, offset_at)
        self.t += dt
        if self.motor_on:
            self.motion_t += dt
        for m in self.launchers.values():
            m.step(dt)
        self.frame += 1
        self.apply()

    def single_step(self, dt: float):
        """Advance exactly one step even while paused (frame stepping)."""
        p = self.paused
        self.paused = False
        self.step(dt)
        self.paused = p

    def set_time(self, t: float):
        """Jump to simulation time t (deterministic: motor assumed running since t=0)."""
        self.t = float(t)
        self.motion_t = float(t)
        for m in self.launchers.values():
            if m.state.phase != "parked":
                m.reset()
        if self.shot is not None:
            self.shot.reset()
        self.apply()

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def stop_motor(self):
        self.motor_on = False

    def start_motor(self):
        self.motor_on = True

    def reset(self, seed: int | None = None):
        if seed is not None:
            self.motion_cfg["seed"] = int(seed)
        self._init_motion()
        self.t = 0.0
        self.motion_t = 0.0
        self.frame = 0
        if self.shot is not None:
            self.shot.reset()
        self.motor_on = bool(self.motion_cfg.get("autostart", True))
        for m in self.launchers.values():
            m.reset()
        self.apply()

    # ------------------------------------------------------------- environment
    def set_environment_config(self, cfg: dict, seed: int | None = None):
        self.env_cfg = copy.deepcopy(cfg)
        self.env = build_environment(self.env_cfg, seed)
        if self.renderer is not None:
            self.renderer.set_environment(self.env)

    def set_led_text(self, side, text):
        self.led_text[side] = text
        if self.renderer is not None:
            self.renderer.set_led_text(side, text)

    def snapshot_state(self) -> dict:
        return {"t": self.t, "motion_t": self.motion_t, "frame": self.frame, "paused": self.paused,
                "motor_on": self.motor_on, "mode": self.motion.mode, "coupling": self.coupling,
                "offsets_m": {s: self.hoop_offset(s) for s in SIDES},
                "launchers": {s: vars(m.state).copy() for s, m in self.launchers.items()}}
