"""Seeded scene randomisation with three presets: baseline, realistic, stress.

Randomizer(preset).sample(seed, env_cfg, cam_cfg, motion_cfg) returns modified
copies of the three configs. The same seed always gives the same result. The
product itself is never changed.
"""
from __future__ import annotations

import copy
import numpy as np

from .config import load_yaml, deep_update, CONFIG_DIR


def _u(rng, r):
    if isinstance(r, (list, tuple)) and len(r) == 2:
        return float(rng.uniform(r[0], r[1]))
    return float(r)


def _iu(rng, r):
    if isinstance(r, (list, tuple)):
        return int(rng.integers(int(r[0]), int(r[1]) + 1))
    return int(r)


class Randomizer:
    def __init__(self, preset: str | dict = "realistic"):
        self.p = preset if isinstance(preset, dict) else load_yaml(CONFIG_DIR / "presets" / f"{preset}.yaml")
        self.name = self.p.get("name", str(preset))

    def sample(self, seed: int, env_cfg: dict, cam_cfg: dict, motion_cfg: dict):
        rng = np.random.default_rng([int(seed), 0xA407])
        env = copy.deepcopy(env_cfg)
        cam = copy.deepcopy(cam_cfg)
        mot = copy.deepcopy(motion_cfg)
        P = self.p
        env["seed"] = int(seed)
        env["randomize_textures"] = True

        # ----------------------------------------------------------- lighting
        L = P.get("lighting", {})
        lt = env["lighting"]
        lt["ambient"]["intensity"] = lt["ambient"].get("intensity", 0.8) * _u(rng, L.get("ambient_scale", 1.0))
        lt["ambient"]["color_temperature_k"] = _u(rng, L.get("ambient_temperature_k", [4800, 5800]))
        cl = lt["ceiling"]
        cl["intensity"] = cl.get("intensity", 20.0) * _u(rng, L.get("ceiling_scale", 1.0))
        cl["color_temperature_k"] = _u(rng, L.get("ceiling_temperature_k", cl.get("color_temperature_k", 4500)))
        j = float(L.get("ceiling_position_jitter_m", 0.0))
        pos = np.array(cl.get("position", [0.15, 0.25, 1.75]), float)
        pos[:2] += rng.uniform(-j, j, 2)
        cl["position"] = pos.tolist()
        wl = lt["window"]
        wl["enabled"] = bool(rng.random() < float(L.get("window_prob", 1.0)))
        wl["intensity"] = wl.get("intensity", 2.0) * _u(rng, L.get("window_scale", 1.0))
        wl["azimuth_deg"] = _u(rng, L.get("window_azimuth_deg", wl.get("azimuth_deg", 160)))
        wl["elevation_deg"] = _u(rng, L.get("window_elevation_deg", wl.get("elevation_deg", 38)))
        wl["color_temperature_k"] = _u(rng, L.get("window_temperature_k", wl.get("color_temperature_k", 6000)))
        env["room"].setdefault("window", {})["enabled"] = wl["enabled"]

        # --------------------------------------------------------- background
        B = P.get("background", {})
        walls = B.get("wall_colors", [env["room"].get("wall_color", "#E9E7E1")])
        env["room"]["wall_color"] = walls[int(rng.integers(len(walls)))]
        floors = B.get("floors", [env["room"].get("floor", "wood_floor")])
        env["room"]["floor"] = floors[int(rng.integers(len(floors)))]

        # -------------------------------------------------------------- table
        T = P.get("table", {})
        mats = T.get("materials", [env["table"].get("material", "dark_wood")])
        env["table"]["material"] = mats[int(rng.integers(len(mats)))]
        env["table"]["roughness_scale"] = _u(rng, T.get("roughness_scale", 1.0))
        env["table"]["reflectivity"] = _u(rng, T.get("reflectivity", 1.0))
        oj = T.get("offset_jitter_m", [0.0, 0.0])
        env["table"]["offset"] = [float(rng.uniform(-oj[0], oj[0])), float(rng.uniform(-oj[1], oj[1]))]

        # ------------------------------------------------------------ clutter
        C = P.get("clutter", {})
        env.setdefault("clutter", {})
        env["clutter"]["enabled"] = bool(rng.random() < float(C.get("prob", 0.0)))
        env["clutter"]["count"] = _iu(rng, C.get("count", [0, 0]))
        env["clutter"]["behind_only"] = bool(rng.random() < 0.6)

        # ------------------------------------------------------------- camera
        K = P.get("camera", {})
        pose = cam.setdefault("pose", {})
        if pose.get("mode", "look_at") != "look_at":
            raise ValueError("randomisation expects a look_at camera pose in the base config")
        pj = np.array(K.get("position_jitter_m", [0, 0, 0]), float)
        tj = np.array(K.get("target_jitter_m", [0, 0, 0]), float)
        p0 = np.array(pose["position"], float) + rng.uniform(-pj, pj)
        p0[2] = max(p0[2], 0.06)
        pose["position"] = p0.tolist()
        pose["target"] = (np.array(pose["target"], float) + rng.uniform(-tj, tj)).tolist()
        pose["roll_deg"] = _u(rng, K.get("roll_deg", 0.0))
        cam["projection"] = {"mode": "fov", "diagonal_deg": _u(rng, K.get("diagonal_fov_deg", 78)),
                             "sensor_width_mm": cam.get("projection", {}).get("sensor_width_mm", 4.8),
                             "principal_offset_px": [float(rng.normal(0, 3)), float(rng.normal(0, 3))]}
        cam["distortion"] = {"enabled": True, "coeffs": [_u(rng, K.get("k1", 0.04)), _u(rng, K.get("k2", -0.09)),
                                                         float(rng.normal(0, 0.0007)), float(rng.normal(0, 0.0007)), 0.0]}
        s = cam.setdefault("sensor", {})
        s["exposure_ev"] = _u(rng, K.get("exposure_ev", 0.0))
        s["auto_exposure"] = bool(rng.random() < float(K.get("auto_exposure_prob", 0.0)))
        s["white_balance"] = {"mode": "auto" if rng.random() < float(K.get("auto_wb_prob", 0.0)) else "fixed",
                              "temperature_k": _u(rng, K.get("white_balance_k", 4300)), "tint": float(rng.normal(0, 0.05))}
        ns = _u(rng, K.get("noise_scale", 1.0))
        nz = s.setdefault("noise", {"enabled": True, "shot": 0.0025, "read": 0.0015, "row": 0.0006})
        for k in ("shot", "read", "row"):
            nz[k] = float(nz.get(k, 0.001)) * ns
        nz["seed"] = int(seed)
        s["motion_blur"] = {"enabled": bool(rng.random() < float(K.get("motion_blur_prob", 0.0))),
                            "exposure_time_s": _u(rng, K.get("exposure_time_s", 0.012)), "samples": 8}
        s["jpeg"] = {"enabled": True, "quality": _iu(rng, K.get("jpeg_quality", 85))}
        for k in ("vignetting", "sharpening", "chromatic_aberration_px"):
            if k in K:
                s[k] = _u(rng, K[k])

        # ---------------------------------------------------------- occluders
        O = P.get("occluders", {})
        env["occluders"] = []
        if rng.random() < float(O.get("prob", 0.0)):
            cpos = np.array(pose["position"], float)
            hoop = np.array([0.07, 0.0, 0.15])
            for i in range(_iu(rng, O.get("count", [1, 1]))):
                f = rng.uniform(0.35, 0.75)
                xy = cpos[:2] + f * (hoop[:2] - cpos[:2]) + rng.normal(0, 0.03, 2)
                # keep occluders off the product's base footprint (they stand on the table)
                if abs(xy[1]) < 0.11 and abs(xy[0]) < 0.37:
                    xy[1] = np.sign(xy[1] if xy[1] != 0 else 1) * rng.uniform(0.11, 0.14)
                w = _u(rng, O.get("width_m", [0.03, 0.06]))
                h = _u(rng, O.get("height_m", [0.12, 0.25]))
                env["occluders"].append({
                    "kind": "cylinder" if rng.random() < 0.5 else "box", "size": [w, w * rng.uniform(0.5, 1.5), h],
                    "position": [float(xy[0]), float(xy[1]), 0.0], "yaw_deg": float(rng.uniform(0, 180)),
                    "color": "#%02X%02X%02X" % tuple(int(c) for c in rng.integers(30, 230, 3)),
                    "roughness": float(rng.uniform(0.3, 0.9))})

        # ------------------------------------------------------------- motion
        M = P.get("motion", {})
        mot["speed_scale"] = _u(rng, M.get("speed_scale", 1.0))
        mot["time_offset_s"] = _u(rng, M.get("time_offset_s", 0.0))
        if rng.random() < float(M.get("random_strokes_prob", 0.0)):
            mot["mode"] = "random_strokes"
        mot["seed"] = int(seed)
        return env, cam, mot

    def describe(self, seed, env, cam, mot) -> dict:
        """Compact record of the sampled factors (stored with every generated sample)."""
        s = cam["sensor"]
        return {
            "preset": self.name, "seed": int(seed),
            "table": env["table"]["material"], "wall": env["room"]["wall_color"], "floor": env["room"]["floor"],
            "window": env["lighting"]["window"]["enabled"], "clutter": env["clutter"]["enabled"],
            "occluders": len(env.get("occluders", [])),
            "camera_position": cam["pose"]["position"], "camera_target": cam["pose"]["target"],
            "dfov_deg": cam["projection"]["diagonal_deg"], "dist": cam["distortion"]["coeffs"],
            "exposure_ev": s["exposure_ev"], "auto_exposure": s["auto_exposure"], "wb": s["white_balance"],
            "motion_blur": s["motion_blur"], "jpeg_quality": s["jpeg"]["quality"],
            "motion_mode": mot["mode"], "speed_scale": mot["speed_scale"], "time_offset_s": mot["time_offset_s"],
        }
