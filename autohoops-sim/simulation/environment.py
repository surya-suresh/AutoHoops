"""Table, room, lights, clutter and occluders. Kept separate from the product so
it can be changed or randomised on its own.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from PIL import Image, ImageFilter

from .product import geometry as G
from .product.builder import Part


def kelvin_to_rgb(K: float) -> np.ndarray:
    """Approximate blackbody colour (sRGB 0..1, normalised so max=1). T. Helland fit."""
    t = K / 100.0
    if t <= 66:
        r = 255
        g = 99.4708025861 * np.log(t) - 161.1195681661
        b = 0 if t <= 19 else 138.5177312231 * np.log(t - 10) - 305.0447927307
    else:
        r = 329.698727446 * (t - 60) ** -0.1332047592
        g = 288.1221695283 * (t - 60) ** -0.0755148492
        b = 255
    c = np.clip(np.array([r, g, b], float), 0, 255) / 255.0
    return c / c.max()


def srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


# ----------------------------------------------------------------------------
# Procedural surface textures
# ----------------------------------------------------------------------------

WOOD_PRESETS = {
    "dark_wood": {"base": (52, 38, 32), "grain": (34, 24, 20), "contrast": 0.35, "roughness": 0.45},   # espresso desk (photos)
    "walnut": {"base": (92, 62, 42), "grain": (60, 38, 26), "contrast": 0.4, "roughness": 0.5},
    "light_oak": {"base": (196, 160, 116), "grain": (160, 120, 80), "contrast": 0.35, "roughness": 0.55},
    "white_laminate": {"base": (226, 226, 222), "grain": (214, 214, 210), "contrast": 0.05, "roughness": 0.35},
    "black_laminate": {"base": (28, 28, 30), "grain": (20, 20, 22), "contrast": 0.15, "roughness": 0.4},
    "grey_lab_bench": {"base": (95, 98, 100), "grain": (85, 88, 90), "contrast": 0.08, "roughness": 0.6},
}


def wood_texture(preset="dark_wood", px=(2048, 1024), seed=1, plank_count=0):
    p = WOOD_PRESETS.get(preset, WOOD_PRESETS["dark_wood"])
    rng = np.random.default_rng(seed)
    W, H = px
    y = np.linspace(0, 1, H)[:, None]
    x = np.linspace(0, 1, W)[None, :]
    # long grain along x, warped by low-frequency noise
    warp = np.zeros((H, W))
    for f, a in ((1.3, 0.012), (3.1, 0.005), (7.7, 0.002)):
        ph = rng.uniform(0, 6.28, 2)
        warp += a * np.sin(2 * np.pi * f * x + ph[0]) * np.cos(2 * np.pi * f * 0.5 * y + ph[1])
    rings = 0.5 + 0.5 * np.sin(2 * np.pi * (y + warp) * rng.uniform(90, 130))
    fine = rng.normal(0, 1, (H // 2, W // 8))
    fine = np.array(Image.fromarray(fine.astype(np.float32)).resize((W, H), Image.BICUBIC))
    g = np.clip(0.65 * rings ** 3 + 0.35 * (0.5 + 0.15 * fine), 0, 1) * p["contrast"]
    base = np.array(p["base"], float)
    grain = np.array(p["grain"], float)
    img = base[None, None] * (1 - g[..., None]) + grain[None, None] * g[..., None]
    if plank_count:
        for k in range(1, plank_count):
            yy = int(H * k / plank_count)
            img[max(0, yy - 1):yy + 1] *= 0.6
    img *= (1 + 0.04 * rng.normal(0, 1, (1, 1, 1)))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def paint_texture(color=(232, 230, 224), px=512, seed=2, amount=1.5):
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (px, px)).astype(np.float32)
    import cv2
    n = cv2.GaussianBlur(n, (0, 0), 2)
    n /= n.std() + 1e-9
    img = np.array(color, float)[None, None] + amount * n[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def floor_texture(kind="wood_floor", px=1024, seed=3):
    if kind == "wood_floor":
        return wood_texture("walnut", (px * 2, px), seed, plank_count=8)
    if kind == "carpet":
        rng = np.random.default_rng(seed)
        n = rng.normal(0, 1, (px, px))
        img = np.array((95, 98, 104), float)[None, None] + 14 * n[..., None]
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    # vinyl tile
    rng = np.random.default_rng(seed)
    img = np.full((px, px, 3), 200.0) + rng.normal(0, 4, (px, px, 1))
    for k in range(0, px, px // 4):
        img[k:k + 2] *= 0.8
        img[:, k:k + 2] *= 0.8
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


# ----------------------------------------------------------------------------
@dataclass
class LightSpec:
    kind: str  # ambient | directional | spot | point
    color: np.ndarray
    intensity: float
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    cast_shadow: bool = False
    angle_deg: float = 60.0
    penumbra: float = 0.5
    shadow_extent: float = 1.2
    name: str = "light"


@dataclass
class EnvironmentModel:
    parts: list[Part]
    lights: list[LightSpec]
    textures: dict          # name -> PIL image
    materials: dict         # name -> material spec dict
    env_params: dict        # for the analytic environment map
    cfg: dict


def build_environment(cfg: dict, seed: int | None = None) -> EnvironmentModel:
    rng = np.random.default_rng(cfg.get("seed", 0) if seed is None else seed)
    parts: list[Part] = []
    tex: dict = {}
    mats: dict = {}

    tb = cfg["table"]
    th = tb["height"]
    tl, td, tt = tb["length"], tb["depth"], tb["top_thickness"]
    off = np.array(tb.get("offset", [0.0, 0.0]), float)
    parts.append(Part("environment", None, np.eye(4), semantic="environment"))
    parts.append(Part("table", "environment", G.T(off[0], off[1], 0), semantic="table"))
    top = G.rounded_box(tl, td, tt, tb.get("corner_radius", 0.01), center=(0, 0, -tt / 2))
    # UVs for the top: planar from xy
    top.uvs = np.stack([(top.positions[:, 0] + tl / 2) / tl, (top.positions[:, 1] + td / 2) / td], 1).astype(np.float32)
    parts.append(Part("table_top", "table", np.eye(4), top, "table_top", semantic="table"))
    leg_w = tb.get("leg_width", 0.05)
    inset = tb.get("leg_inset", 0.04)
    legs = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            legs.append(G.box(leg_w, leg_w, th - tt, center=(sx * (tl / 2 - inset - leg_w / 2), sy * (td / 2 - inset - leg_w / 2), -tt - (th - tt) / 2)))
    apron_h = tb.get("apron_height", 0.08)
    for sy in (-1, 1):
        legs.append(G.box(tl - 2 * inset, 0.02, apron_h, center=(0, sy * (td / 2 - inset - 0.01), -tt - apron_h / 2)))
    for sx in (-1, 1):
        legs.append(G.box(0.02, td - 2 * inset, apron_h, center=(sx * (tl / 2 - inset - 0.01), 0, -tt - apron_h / 2)))
    parts.append(Part("table_frame", "table", np.eye(4), G.merge(legs), "table_frame", semantic="table"))
    wp = tb.get("material", "dark_wood")
    tex["table_top"] = wood_texture(wp, seed=int(rng.integers(1e6)) if cfg.get("randomize_textures") else 1)
    mats["table_top"] = {"color": "#FFFFFF", "roughness": WOOD_PRESETS.get(wp, WOOD_PRESETS["dark_wood"])["roughness"] * tb.get("roughness_scale", 1.0),
                         "metalness": 0.0, "map": "table_top", "env_map_intensity": tb.get("reflectivity", 1.0)}
    mats["table_frame"] = {"color": tb.get("frame_color", "#2A2522"), "roughness": 0.5, "metalness": 0.0}

    # ---------------------------------------------------------------- room
    rm = cfg["room"]
    rx, ry = rm["size"]
    rh = rm["height"]
    c = np.array(rm.get("center_offset", [0.0, 0.6]), float)  # room centre relative to table (table near a wall)
    zf = -th
    floor = G.planar_quad(rx, ry, (0, 0, rx / 1.5, ry / 1.5)).transformed(G.T(c[0], c[1], zf))
    parts.append(Part("floor", "environment", np.eye(4), floor, "floor", cast_shadow=False, semantic="environment"))
    ceil = G.planar_quad(rx, ry).transformed(G.T(c[0], c[1], zf + rh) @ G.Rx(np.pi))
    parts.append(Part("ceiling", "environment", np.eye(4), ceil, "ceiling", cast_shadow=False, semantic="environment"))
    walls = [
        ("wall_back", G.T(c[0], c[1] + ry / 2, zf + rh / 2) @ G.Rx(np.pi / 2), rx),
        ("wall_front", G.T(c[0], c[1] - ry / 2, zf + rh / 2) @ G.Rx(-np.pi / 2), rx),
        ("wall_left", G.T(c[0] - rx / 2, c[1], zf + rh / 2) @ G.Rz(np.pi / 2) @ G.Rx(np.pi / 2), ry),
        ("wall_right", G.T(c[0] + rx / 2, c[1], zf + rh / 2) @ G.Rz(-np.pi / 2) @ G.Rx(np.pi / 2), ry),
    ]
    for name, Mw, wlen in walls:
        q = G.planar_quad(wlen, rh, (0, 0, wlen / 1.0, rh / 1.0)).transformed(Mw)
        parts.append(Part(name, "environment", np.eye(4), q, "wall", cast_shadow=False, semantic="environment"))
    # baseboards
    bb = []
    for name, Mw, wlen in walls:
        bb.append(G.box(wlen, 0.012, 0.08).transformed(Mw @ G.T(0, -rh / 2 + 0.04, 0.006) @ G.Rx(np.pi / 2)))
    parts.append(Part("baseboards", "environment", np.eye(4), G.merge(bb), "baseboard", semantic="environment"))
    tex["floor"] = floor_texture(rm.get("floor", "wood_floor"))
    mats["floor"] = {"color": "#FFFFFF", "roughness": 0.6, "metalness": 0.0, "map": "floor"}
    wall_rgb = tuple(int(rm.get("wall_color", "#E8E6E0").lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    tex["wall"] = paint_texture(wall_rgb)
    mats["wall"] = {"color": "#FFFFFF", "roughness": 0.9, "metalness": 0.0, "map": "wall"}
    mats["ceiling"] = {"color": "#F2F2F0", "roughness": 0.95, "metalness": 0.0}
    mats["baseboard"] = {"color": "#F4F4F2", "roughness": 0.5, "metalness": 0.0}
    # window on the left wall (emissive panel) -> also drives env map highlight
    win = rm.get("window", {"enabled": True})
    if win.get("enabled", True):
        ww, wh = win.get("size", [1.2, 1.2])
        wq = G.planar_quad(ww, wh).transformed(G.T(c[0] - rx / 2 + 0.01, c[1] + win.get("offset", 0.2), zf + win.get("sill", 0.9) + wh / 2) @ G.Rz(np.pi / 2) @ G.Rx(np.pi / 2))
        parts.append(Part("window", "environment", np.eye(4), wq, "window", cast_shadow=False, semantic="environment"))
        mats["window"] = {"color": "#000000", "roughness": 1.0, "metalness": 0.0, "emissive": win.get("color", "#DCE8F5"),
                          "emissive_intensity": win.get("emissive_intensity", 2.0), "unlit_color": True}

    # ceiling light fixture (emissive panel)
    lt = cfg["lighting"]
    cl = lt.get("ceiling", {})
    if cl.get("enabled", True):
        fx = G.box(0.6, 0.6, 0.02, center=(cl.get("position", [0, 0.1, 1.6])[0], cl.get("position", [0, 0.1, 1.6])[1], zf + rh - 0.01))
        parts.append(Part("ceiling_fixture", "environment", np.eye(4), fx, "fixture", cast_shadow=False, semantic="environment"))
        mats["fixture"] = {"color": "#000000", "roughness": 1.0, "metalness": 0.0, "emissive": "#FFFFFF", "emissive_intensity": 3.0}

    # ------------------------------------------------------------- clutter
    cl_cfg = cfg.get("clutter", {})
    if cl_cfg.get("enabled", False):
        _add_clutter(parts, mats, tex, cl_cfg, tb, rng)

    # ------------------------------------------------------------ occluders
    for i, oc in enumerate(cfg.get("occluders", []) or []):
        if not oc.get("enabled", True):
            continue
        sz = oc.get("size", [0.03, 0.03, 0.12])
        kind = oc.get("kind", "box")
        if kind == "cylinder":
            m = G.cylinder(sz[0] / 2, sz[2], 32, center=(0, 0, sz[2] / 2))
        else:
            m = G.box(*sz, center=(0, 0, sz[2] / 2))
        parts.append(Part(f"occluder_{i}", "environment", G.T(*oc.get("position", [0.25, 0.0, 0.0])) @ G.Rz(np.radians(oc.get("yaw_deg", 0))), m,
                          f"occluder_{i}", semantic="occluder"))
        mats[f"occluder_{i}"] = {"color": oc.get("color", "#C9A27E"), "roughness": oc.get("roughness", 0.7), "metalness": 0.0}

    # --------------------------------------------------------------- lights
    lights: list[LightSpec] = []
    def col(spec):
        return kelvin_to_rgb(spec.get("color_temperature_k", 4000)) * np.array(spec.get("tint", [1, 1, 1]), float)
    amb = lt.get("ambient", {})
    lights.append(LightSpec("ambient", col(amb), amb.get("intensity", 0.25), name="ambient"))
    if cl.get("enabled", True):
        lights.append(LightSpec("spot", col(cl), cl.get("intensity", 8.0), np.array(cl.get("position", [0, 0.1, 1.6]), float),
                                np.array(cl.get("target", [0, 0, 0]), float), cl.get("cast_shadow", True),
                                cl.get("angle_deg", 70), cl.get("penumbra", 0.8), name="ceiling"))
    wl = lt.get("window", {})
    if wl.get("enabled", True):
        az, el = np.radians(wl.get("azimuth_deg", 200)), np.radians(wl.get("elevation_deg", 35))
        d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
        lights.append(LightSpec("directional", col(wl), wl.get("intensity", 1.5), d * 3.0, np.zeros(3), wl.get("cast_shadow", True),
                                shadow_extent=wl.get("shadow_extent", 1.4), name="window"))
    for k, fl in enumerate(lt.get("fill", []) or []):
        lights.append(LightSpec("point", col(fl), fl.get("intensity", 0.5), np.array(fl.get("position", [0.5, -1.0, 1.0]), float),
                                cast_shadow=fl.get("cast_shadow", False), name=f"fill_{k}"))
    env_params = {
        "wall": np.array(wall_rgb) / 255.0, "floor": np.array([0.30, 0.22, 0.16]), "ceiling": np.array([0.9, 0.9, 0.88]),
        "window_dir": None if not win.get("enabled", True) else np.array([-1.0, 0.1, 0.25]),
        "window_color": kelvin_to_rgb(wl.get("color_temperature_k", 6500)), "intensity": lt.get("env_intensity", 0.6),
        "lamp_color": col(cl) if cl.get("enabled", True) else np.ones(3),
    }
    return EnvironmentModel(parts, lights, tex, mats, env_params, cfg)


def _add_clutter(parts, mats, tex, cc, tb, rng):
    """A few ordinary desk objects placed away from the product's lanes."""
    tl, td = tb["length"], tb["depth"]
    items = cc.get("items", ["book", "mug", "box", "laptop", "pencil_cup"])
    count = cc.get("count", 4)
    palette = ["#2E4A7D", "#9C2F2F", "#3E6B48", "#D9C9A3", "#5A5A5A", "#E0E0E0", "#A0522D"]
    keepout_x, keepout_y = 0.42, 0.13  # product footprint margin
    placed = []
    for i in range(count):
        kind = items[int(rng.integers(len(items)))]
        for _ in range(50):
            x = rng.uniform(-tl / 2 + 0.1, tl / 2 - 0.1)
            y = rng.uniform(-td / 2 + 0.08, td / 2 - 0.08)
            if abs(x) < keepout_x and abs(y) < keepout_y + 0.06:
                continue
            if cc.get("behind_only", True) and y < 0.12:
                continue
            if all(np.hypot(x - px, y - py) > 0.16 for px, py in placed):
                break
        placed.append((x, y))
        colr = palette[int(rng.integers(len(palette)))]
        yaw = rng.uniform(0, np.pi)
        if kind == "book":
            sx, sy, sz = rng.uniform(0.15, 0.24), rng.uniform(0.11, 0.17), rng.uniform(0.015, 0.04)
            m = G.box(sx, sy, sz, center=(0, 0, sz / 2))
        elif kind == "mug":
            m = G.merge([G.cylinder(0.04, 0.095, 40, center=(0, 0, 0.0475)), G.torus(0.025, 0.006).transformed(G.T(0.045, 0, 0.05) @ G.Rx(np.pi / 2))])
        elif kind == "box":
            sx, sy, sz = rng.uniform(0.08, 0.2), rng.uniform(0.06, 0.15), rng.uniform(0.05, 0.14)
            m = G.box(sx, sy, sz, center=(0, 0, sz / 2))
            colr = "#B98F62"
        elif kind == "laptop":
            m = G.merge([G.box(0.31, 0.21, 0.012, center=(0, 0, 0.006)), G.box(0.31, 0.008, 0.2, center=(0, 0.11, 0.1))])
            colr = "#9A9EA3"
        else:  # pencil cup
            m = G.merge([G.cylinder(0.035, 0.1, 32, center=(0, 0, 0.05))] + [G.cylinder(0.003, 0.17, 6, center=(rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), 0.09)) for _ in range(5)])
        name = f"clutter_{i}_{kind}"
        parts.append(Part(name, "environment", G.T(x, y, 0) @ G.Rz(yaw), m, name, semantic="clutter"))
        mats[name] = {"color": colr, "roughness": float(rng.uniform(0.35, 0.8)), "metalness": 0.6 if kind == "laptop" else 0.0}
