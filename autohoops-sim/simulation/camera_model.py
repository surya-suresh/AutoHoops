"""Pinhole camera with Brown-Conrady distortion (OpenCV conventions).

World: metres, +Z up, origin on the table at the tower centre, +X toward the red
launcher. Camera: x right, y down, z forward. T_cam_world maps world points to
camera coordinates. Pixels: the centre of the top-left pixel is (0, 0).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import cv2


def _rot_from_ypr(yaw_deg, pitch_deg, roll_deg):
    """World->camera rotation from yaw/pitch/roll of the optical axis.

    yaw: angle of the optical axis about world +Z, measured from +X (CCW).
    pitch: elevation of the optical axis above the horizontal (+ = look up).
    roll: rotation about the optical axis; + rotates the camera clockwise as
          seen from behind it (scene appears rotated counter-clockwise).
    Returns R_wc (columns = camera x,y,z axes expressed in world).
    """
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    f = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
    up = np.array([0, 0, 1.0])
    right = np.cross(f, up)
    if np.linalg.norm(right) < 1e-9:  # looking straight up/down
        right = np.array([np.sin(y), -np.cos(y), 0.0])
    right /= np.linalg.norm(right)
    down = np.cross(f, right)
    xr = np.cos(r) * right + np.sin(r) * down
    yr = -np.sin(r) * right + np.cos(r) * down
    return np.stack([xr, yr, f], 1)


def ypr_from_rotation(R_wc):
    f = R_wc[:, 2]
    yaw = np.degrees(np.arctan2(f[1], f[0]))
    pitch = np.degrees(np.arcsin(np.clip(f[2], -1, 1)))
    R0 = _rot_from_ypr(yaw, pitch, 0.0)
    x0 = R0[:, 0]
    y0 = R0[:, 1]
    xr = R_wc[:, 0]
    roll = np.degrees(np.arctan2(np.dot(xr, y0), np.dot(xr, x0)))
    return yaw, pitch, roll


@dataclass
class CameraModel:
    width: int = 1280
    height: int = 720
    fx: float = 900.0
    fy: float = 900.0
    cx: float = 639.5
    cy: float = 359.5
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))
    R_wc: np.ndarray = field(default_factory=lambda: np.eye(3))  # camera axes in world
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    near: float = 0.02
    far: float = 20.0
    pixel_size_um: float = 3.0  # physical pixel pitch (sensor model), used for mm reporting
    fps: float = 30.0

    # ------------------------------------------------------------------ build
    @classmethod
    def from_config(cls, cfg: dict) -> "CameraModel":
        res = cfg.get("resolution", [1280, 720])
        W, H = int(res[0]), int(res[1])
        proj = cfg.get("projection", {"mode": "fov", "diagonal_deg": 78.0})
        mode = proj.get("mode", "fov")
        sensor_w_mm = proj.get("sensor_width_mm")
        if mode == "fov":
            if "horizontal_deg" in proj:
                fx = (W / 2) / np.tan(np.radians(proj["horizontal_deg"]) / 2)
            elif "vertical_deg" in proj:
                fx = (H / 2) / np.tan(np.radians(proj["vertical_deg"]) / 2)
            else:
                d = np.hypot(W, H)
                fx = (d / 2) / np.tan(np.radians(proj.get("diagonal_deg", 78.0)) / 2)
            fy = fx * proj.get("aspect_fy_over_fx", 1.0)
            cx = (W - 1) / 2 + proj.get("principal_offset_px", [0, 0])[0]
            cy = (H - 1) / 2 + proj.get("principal_offset_px", [0, 0])[1]
        elif mode == "focal_mm":
            f_mm = proj["focal_length_mm"]
            sw = proj["sensor_width_mm"]
            sh = proj.get("sensor_height_mm", sw * H / W)
            fx = f_mm / sw * W
            fy = f_mm / sh * H
            cx = (W - 1) / 2 + proj.get("principal_offset_px", [0, 0])[0]
            cy = (H - 1) / 2 + proj.get("principal_offset_px", [0, 0])[1]
            sensor_w_mm = sw
        elif mode == "matrix":
            cal = proj.get("calibration_resolution", [W, H])
            sx, sy = W / cal[0], H / cal[1]
            fx, fy = proj["fx"] * sx, proj["fy"] * sy
            # scale principal point about pixel-corner origin (OpenCV centre convention)
            cx = (proj["cx"] + 0.5) * sx - 0.5
            cy = (proj["cy"] + 0.5) * sy - 0.5
        else:
            raise ValueError(f"unknown projection.mode {mode}")
        if sensor_w_mm is None:
            sensor_w_mm = proj.get("sensor_width_mm", 4.8)
        pixel_um = sensor_w_mm / W * 1000.0
        dist = np.array(cfg.get("distortion", {}).get("coeffs", [0, 0, 0, 0, 0]), float)
        if not cfg.get("distortion", {}).get("enabled", True):
            dist = np.zeros(5)
        cam = cls(W, H, fx, fy, cx, cy, dist, near=cfg.get("clip", {}).get("near", 0.02),
                  far=cfg.get("clip", {}).get("far", 20.0), pixel_size_um=pixel_um, fps=cfg.get("fps", 30.0))
        cam.set_pose_from_config(cfg.get("pose", {}))
        return cam

    def set_pose_from_config(self, pose: dict):
        mode = pose.get("mode", "look_at")
        if mode == "look_at":
            self.look_at(pose.get("position", [0.6, 0, 0.2]), pose.get("target", [0, 0, 0.15]), pose.get("roll_deg", 0.0))
        elif mode == "ypr":
            self.position = np.array(pose["position"], float)
            self.R_wc = _rot_from_ypr(pose.get("yaw_deg", 180), pose.get("pitch_deg", 0), pose.get("roll_deg", 0))
        elif mode == "relative":
            # target + horizontal distance along a bearing + height above table
            tgt = np.array(pose.get("target", [0, 0, 0.15]), float)
            d = pose.get("distance", 0.5)
            az = np.radians(pose.get("bearing_deg", 0.0))  # 0 => camera on +X side (red player)
            pos = tgt + np.array([d * np.cos(az), d * np.sin(az), 0.0])
            pos[1] += pose.get("lateral_offset", 0.0)
            pos[2] = pose.get("height_above_table", tgt[2])
            self.look_at(pos, tgt, pose.get("roll_deg", 0.0))
        else:
            raise ValueError(f"unknown pose.mode {mode}")

    def look_at(self, position, target, roll_deg=0.0):
        self.position = np.asarray(position, float)
        f = np.asarray(target, float) - self.position
        f /= np.linalg.norm(f)
        yaw = np.degrees(np.arctan2(f[1], f[0]))
        pitch = np.degrees(np.arcsin(np.clip(f[2], -1, 1)))
        self.R_wc = _rot_from_ypr(yaw, pitch, roll_deg)

    def set_ypr(self, yaw, pitch, roll):
        self.R_wc = _rot_from_ypr(yaw, pitch, roll)

    @property
    def ypr(self):
        return ypr_from_rotation(self.R_wc)

    # ------------------------------------------------------------- matrices
    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @property
    def T_world_cam(self):
        M = np.eye(4)
        M[:3, :3] = self.R_wc
        M[:3, 3] = self.position
        return M

    @property
    def T_cam_world(self):
        M = np.eye(4)
        M[:3, :3] = self.R_wc.T
        M[:3, 3] = -self.R_wc.T @ self.position
        return M

    @property
    def has_distortion(self):
        return bool(np.any(np.abs(self.dist) > 1e-9))

    def fov_deg(self):
        """Pinhole FOVs (ignoring distortion) at the output resolution."""
        h = np.degrees(np.arctan((self.cx + 0.5) / self.fx) + np.arctan((self.width - self.cx - 0.5) / self.fx))
        v = np.degrees(np.arctan((self.cy + 0.5) / self.fy) + np.arctan((self.height - self.cy - 0.5) / self.fy))
        dg = 2 * np.degrees(np.arctan(np.hypot(self.width / 2 / self.fx, self.height / 2 / self.fy)))
        return h, v, dg

    def describe(self) -> dict:
        h, v, d = self.fov_deg()
        yaw, pitch, roll = self.ypr
        return {
            "resolution": [self.width, self.height],
            "K": self.K.tolist(),
            "fx": self.fx, "fy": self.fy, "cx": self.cx, "cy": self.cy,
            "hfov_deg": h, "vfov_deg": v, "dfov_deg": d,
            "focal_length_mm": self.fx * self.pixel_size_um / 1000.0,
            "sensor_mm": [self.width * self.pixel_size_um / 1000.0, self.height * self.pixel_size_um / 1000.0],
            "pixel_size_um": self.pixel_size_um,
            "distortion": self.dist.tolist(),
            "position": self.position.tolist(),
            "yaw_pitch_roll_deg": [yaw, pitch, roll],
            "T_cam_world": self.T_cam_world.tolist(),
            "T_world_cam": self.T_world_cam.tolist(),
            "near": self.near, "far": self.far, "fps": self.fps,
        }

    def with_resolution(self, W, H) -> "CameraModel":
        sx, sy = W / self.width, H / self.height
        c = CameraModel(W, H, self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5,
                        self.dist.copy(), self.R_wc.copy(), self.position.copy(), self.near, self.far,
                        self.pixel_size_um / sx, self.fps)
        return c

    def copy(self):
        return self.with_resolution(self.width, self.height)

    # ------------------------------------------------------------ projection
    def world_to_cam(self, Xw):
        Xw = np.atleast_2d(np.asarray(Xw, float))
        return (Xw - self.position) @ self.R_wc

    def project(self, Xw, distort=True):
        """World points (N,3) -> pixel coords (N,2), plus camera-frame depth (N,)."""
        Xc = self.world_to_cam(Xw)
        z = Xc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = Xc[:, 0] / z
            y = Xc[:, 1] / z
        if distort and self.has_distortion:
            x, y = self._distort(x, y)
        u = self.fx * x + self.cx
        v = self.fy * y + self.cy
        return np.stack([u, v], 1), z

    def _distort(self, x, y):
        k1, k2, p1, p2, k3 = (list(self.dist) + [0] * 5)[:5]
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        xd = x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        return xd, yd

    def undistort_pixels(self, uv, iters=20):
        """Distorted pixel coords (N,2) -> ideal normalised coords (N,2).

        Inverts ``_distort`` with Newton iterations (analytic 2x2 Jacobian), so it is
        consistent with ``project`` to ~1e-10 (OpenCV's undistortPoints uses a
        cruder fixed-point iteration).
        """
        uv = np.asarray(uv, np.float64)
        xd = (uv[:, 0] - self.cx) / self.fx
        yd = (uv[:, 1] - self.cy) / self.fy
        if not self.has_distortion:
            return np.stack([xd, yd], 1)
        k1, k2, p1, p2, k3 = (list(self.dist) + [0] * 5)[:5]
        x, y = xd.copy(), yd.copy()
        old_err = np.seterr(all="ignore")
        for _ in range(iters):
            r2 = x * x + y * y
            rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
            drad = k1 + 2 * k2 * r2 + 3 * k3 * r2 ** 2          # d rad / d r2
            fx_ = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x) - xd
            fy_ = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y - yd
            j11 = rad + x * drad * 2 * x + 2 * p1 * y + p2 * 6 * x
            j12 = x * drad * 2 * y + 2 * p1 * x + p2 * 2 * y
            j21 = y * drad * 2 * x + p1 * 2 * x + 2 * p2 * y
            j22 = rad + y * drad * 2 * y + p1 * 6 * y + 2 * p2 * x
            det = j11 * j22 - j12 * j21
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            dx = (j22 * fx_ - j12 * fy_) / det
            dy = (-j21 * fx_ + j11 * fy_) / det
            x -= dx
            y -= dy
            x = np.clip(x, -20, 20)
            y = np.clip(y, -20, 20)
            if np.nanmax(np.abs(dx)) < 1e-13 and np.nanmax(np.abs(dy)) < 1e-13:
                break
        np.seterr(**old_err)
        return np.stack([x, y], 1)

    # ----------------------------------------------------- render planning
    def opengl_projection(self, W=None, H=None, K=None):
        """Off-axis OpenGL/WebGPU projection (depth range 0..1) reproducing K exactly."""
        W = W or self.width
        H = H or self.height
        if K is None:
            fx, fy, cx, cy = self.fx, self.fy, self.cx, self.cy
        else:
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        n, f = self.near, self.far
        # image plane extents at the near plane (pixel-corner convention: edges at -0.5, W-0.5)
        left = -(cx + 0.5) / fx * n
        right = (W - 0.5 - cx) / fx * n
        top = (cy + 0.5) / fy * n
        bottom = -(H - 0.5 - cy) / fy * n
        P = np.zeros((4, 4))
        P[0, 0] = 2 * n / (right - left)
        P[0, 2] = (right + left) / (right - left)
        P[1, 1] = 2 * n / (top - bottom)
        P[1, 2] = (top + bottom) / (top - bottom)
        P[2, 2] = -f / (f - n)
        P[2, 3] = -f * n / (f - n)
        P[3, 2] = -1.0
        return P

    def max_valid_radius(self):
        """Largest undistorted radius r (normalised) for which the radial model stays monotonic.

        Strong barrel distortion (k1 << 0) folds back beyond some radius. Rays past it
        cannot be imaged and are rendered black, as in the dark corners of a real wide lens.
        """
        k1, k2, p1, p2, k3 = (list(self.dist) + [0] * 5)[:5]
        r = np.linspace(0, 4.0, 4001)
        rd = r * (1 + k1 * r ** 2 + k2 * r ** 4 + k3 * r ** 6)
        bad = np.nonzero(np.diff(rd) <= 0)[0]
        return float(r[bad[0]]) if len(bad) else 4.0

    def render_plan(self, margin=1.0, max_size=8192):
        """Plan the ideal (undistorted) render and the remap to the final image.

        Returns dict(width, height, K, map1, map2, map_x, map_y). map1 is None when the
        render can be used directly (no distortion). Output pixels whose ray cannot be
        imaged (beyond the monotonic range of a strong barrel model) map outside the
        render and come out black.
        """
        if not self.has_distortion:
            return {"width": self.width, "height": self.height, "K": self.K, "map1": None, "map2": None}
        u, v = np.meshgrid(np.arange(self.width, dtype=np.float64), np.arange(self.height, dtype=np.float64))
        uv = np.stack([u.ravel(), v.ravel()], 1)
        und = self.undistort_pixels(uv)
        # validity: finite, inside the monotonic range, and re-distorts to the same pixel
        r_ok = self.max_valid_radius()
        valid = np.all(np.isfinite(und), 1) & (np.hypot(und[:, 0], und[:, 1]) < r_ok * 0.999)
        with np.errstate(invalid="ignore", over="ignore"):
            xd, yd = self._distort(und[:, 0], und[:, 1])
            res = np.hypot(xd * self.fx + self.cx - uv[:, 0], yd * self.fy + self.cy - uv[:, 1])
        valid &= res < 1e-3
        uvalid = und[valid] if valid.any() else np.zeros((1, 2))
        f = max(self.fx, self.fy) * margin
        half_w = max(abs(uvalid[:, 0].min()), abs(uvalid[:, 0].max())) * f + 2
        half_h = max(abs(uvalid[:, 1].min()), abs(uvalid[:, 1].max())) * f + 2
        scale = min(1.0, (max_size / 2 - 1) / max(half_w, half_h))   # cap the render size
        f *= scale
        half_w *= scale
        half_h *= scale
        Wr = int(np.ceil(half_w)) * 2
        Hr = int(np.ceil(half_h)) * 2
        Kr = np.array([[f, 0, (Wr - 1) / 2], [0, f, (Hr - 1) / 2], [0, 0, 1.0]])
        mx = und[:, 0] * f + Kr[0, 2]
        my = und[:, 1] * f + Kr[1, 2]
        mx[~valid] = -10.0
        my[~valid] = -10.0
        mx = mx.reshape(self.height, self.width).astype(np.float32)
        my = my.reshape(self.height, self.width).astype(np.float32)
        map1, map2 = cv2.convertMaps(mx, my, cv2.CV_16SC2)
        return {"width": Wr, "height": Hr, "K": Kr, "map1": map1, "map2": map2, "map_x": mx, "map_y": my,
                "valid_fraction": float(valid.mean()), "render_scale": scale}
