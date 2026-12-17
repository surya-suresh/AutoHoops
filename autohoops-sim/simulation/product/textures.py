"""Procedural textures for the printed graphics (court, apron, backboard, LED
display, ball). They are deterministic and saved to assets/textures.
"""
from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

SCRIPT_FONTS = [
    "/System/Library/Fonts/Supplemental/Brush Script.ttf",
    "/Library/Fonts/Brush Script.ttf",
]
SANS_FONTS = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
]


def _font(cands, size):
    for c in cands:
        if os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except OSError:
                pass
    return ImageFont.load_default()


def _hex(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _text_centered(img: Image.Image, text, center, width_px, color, font_cands, angle=0.0):
    """Draw text scaled so its width equals width_px, centred, optionally rotated."""
    size = 200
    f = _font(font_cands, size)
    bbox = f.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    scale = width_px / max(tw, 1)
    f = _font(font_cands, max(8, int(size * scale)))
    bbox = f.getbbox(text)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    layer = Image.new("RGBA", (tw + 40, th + 40), (0, 0, 0, 0))
    ImageDraw.Draw(layer).text((20 - bbox[0], 20 - bbox[1]), text, font=f, fill=color)
    if angle:
        layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    img.alpha_composite(layer, (int(center[0] - layer.width / 2), int(center[1] - layer.height / 2)))


# ----------------------------------------------------------------------------
# Court graphic (one lane). Image x = lateral (left->right as seen by the
# player at the launcher), image y = from tower (top) to launcher (bottom).
# ----------------------------------------------------------------------------

def court_texture(px_w=1024, px_h=1792, seed=7, logo="EastPoint", style="photo") -> Image.Image:
    rng = np.random.default_rng(seed)
    W, H = px_w, px_h
    base = np.zeros((H, W, 3), np.float32)
    # plank palette sampled (by eye) from the real-unit photos (warm yellow/orange print)
    # plank palette sampled (by eye) from the real-unit photos: warm yellow print with
    # orange / light boards; boards run along the lane (image y)
    pal = np.array([_hex(c) for c in ("#F4BC3A", "#F1B033", "#F6C750", "#EFA632", "#F3B946", "#E99B35", "#F7CD5A", "#EDA23C")], np.float32)
    plank_w = W / 22.0
    x = 0.0
    while x < W:
        y = -rng.uniform(0, 400)
        while y < H:
            L = rng.uniform(220, 640)
            c = pal[rng.integers(len(pal))] * rng.uniform(0.97, 1.03)
            x0, x1 = int(x), int(min(W, x + plank_w))
            y0, y1 = int(max(0, y)), int(min(H, y + L))
            if y1 > y0:
                base[y0:y1, x0:x1] = c
                base[y0:min(H, y0 + 2), x0:x1] *= 0.90
            y += L
        base[:, int(x):int(x) + 1] *= 0.93
        x += plank_w
    # fine printed grain lines along the boards
    g = rng.normal(0, 1, (H // 16, W)).astype(np.float32)
    g = np.array(Image.fromarray(g).resize((W, H), Image.BICUBIC))
    base *= (1 + 0.03 * g)[..., None]
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")
    d = ImageDraw.Draw(img)

    grey = _hex("#7C7C7A") + (255,)
    dark = _hex("#3A3A38") + (255,)
    black = (25, 25, 25, 255)
    cx = W / 2
    lw = int(W * 0.012)
    # --- key / paint: two thick grey bands from the tower to the free-throw line
    key_w = W * 0.48
    band = W * 0.075
    ft_y = H * 0.55
    for sx in (-1, 1):
        x0 = cx + sx * key_w / 2 - (band if sx > 0 else 0)
        d.rectangle([x0, 0, x0 + band, ft_y], fill=grey, outline=dark, width=lw)
        # tick marks along the outside of the key
        for ty in (0.18, 0.30, 0.42):
            tx = cx + sx * (key_w / 2 + W * 0.0)
            d.rectangle([min(tx, tx + sx * W * 0.06), H * ty - lw / 2, max(tx, tx + sx * W * 0.06), H * ty + lw / 2], fill=dark)
    # free-throw line
    d.rectangle([cx - key_w / 2, ft_y - lw, cx + key_w / 2, ft_y + lw], fill=dark)
    # free-throw circle: solid half toward the player, dashed half inside the key
    r = W * 0.23
    bb = [cx - r, ft_y - r, cx + r, ft_y + r]
    d.arc(bb, 0, 180, fill=black, width=lw)
    for a in range(180, 360, 20):
        d.arc(bb, a, a + 11, fill=black, width=lw)
    # three-point arc near the launcher end
    r3 = W * 0.47
    y3 = H * 0.60
    d.arc([cx - r3, y3 - r3, cx + r3, y3 + r3], 15, 165, fill=black, width=lw)
    d.line([cx - r3 * np.cos(np.radians(15)) + 2, y3 + r3 * np.sin(np.radians(15)), cx - r3 * 0.97, 0], fill=black, width=lw)
    d.line([cx + r3 * np.cos(np.radians(15)) - 2, y3 + r3 * np.sin(np.radians(15)), cx + r3 * 0.97, 0], fill=black, width=lw)
    # logo inside the circle (rotated as in the photos)
    if logo:
        _text_centered(img, logo, (cx + W * 0.01, ft_y + r * 0.35), W * 0.34, (40, 40, 40, 255), SCRIPT_FONTS, angle=28)
    # print is a matte laminate: slight blur to remove aliasing
    return img.filter(ImageFilter.GaussianBlur(0.8)).convert("RGB")


# ----------------------------------------------------------------------------
# Backboard face
# ----------------------------------------------------------------------------

def backboard_texture(outline_uv, px_w=880, px_h=980, logo="EastPoint", display_rect_uv=(0.23, 0.50, 0.77, 0.80)):
    """White ABS board with red pinstripe, red display frame and script logo.

    ``outline_uv``: (N,2) board outline in UV units (0..1, v up).
    ``display_rect_uv``: (u0, v0, u1, v1) of the red frame around the LED window.
    """
    W, H = px_w, px_h
    img = Image.new("RGBA", (W, H), (244, 244, 241, 255))
    d = ImageDraw.Draw(img)
    red = _hex("#C9252C") + (255,)

    def to_px(uv):
        return [(u * W, (1 - v) * H) for u, v in uv]

    # inset pinstripe following the outline
    from shapely.geometry import Polygon
    poly = Polygon(outline_uv)
    inset = poly.buffer(-0.055, join_style=1)
    if not inset.is_empty:
        pts = list(inset.exterior.coords)
        d.line(to_px(pts) + [to_px(pts)[0]], fill=red, width=max(3, int(W * 0.010)), joint="curve")
    # red frame around display
    u0, v0, u1, v1 = display_rect_uv
    d.rectangle([u0 * W, (1 - v1) * H, u1 * W, (1 - v0) * H], outline=red, width=max(3, int(W * 0.012)))
    # baseline pinstripe under the logo (as on the real board)
    if logo:
        _text_centered(img, logo, (0.50 * W, (1 - 0.36) * H), 0.60 * W, (20, 20, 20, 255), SCRIPT_FONTS)
        _text_centered(img, "®", (0.83 * W, (1 - 0.32) * H), 0.025 * W, (20, 20, 20, 255), SANS_FONTS)
    return img.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB")


SEG = {  # 7-segment map a,b,c,d,e,f,g
    "0": "abcdef", "1": "bc", "2": "abged", "3": "abgcd", "4": "fgbc", "5": "afgcd",
    "6": "afgcde", "7": "abc", "8": "abcdefg", "9": "abcdfg", " ": "", "-": "g",
}


def led_display_texture(text="00", px_w=320, px_h=240, on="#FF2A1C", off="#3A0806", bg="#140303"):
    """Two-digit 7-segment LED module behind a dark red window."""
    img = Image.new("RGB", (px_w, px_h), _hex(bg))
    d = ImageDraw.Draw(img)
    n = max(1, len(text))
    dw = px_w / (n + 0.6)
    for i, ch in enumerate(text):
        x0 = px_w * 0.12 + i * dw * 1.0
        _seven_seg(d, x0, px_h * 0.14, dw * 0.70, px_h * 0.72, SEG.get(ch, ""), _hex(on), _hex(off))
        # decimal point
        d.ellipse([x0 + dw * 0.78, px_h * 0.80, x0 + dw * 0.86, px_h * 0.88], fill=_hex(off))
    return img.filter(ImageFilter.GaussianBlur(1.2))


def _seven_seg(d, x, y, w, h, lit, on, off):
    t = w * 0.17
    sk = w * 0.12  # italic skew
    hh = h / 2

    def P(px, py):
        return (x + px + sk * (1 - py / h), y + py)

    segs = {
        "a": [P(t, 0), P(w - t, 0), P(w - 1.5 * t, t), P(1.5 * t, t)],
        "g": [P(t, hh), P(1.5 * t, hh - t / 2), P(w - 1.5 * t, hh - t / 2), P(w - t, hh), P(w - 1.5 * t, hh + t / 2), P(1.5 * t, hh + t / 2)],
        "d": [P(1.5 * t, h - t), P(w - 1.5 * t, h - t), P(w - t, h), P(t, h)],
        "f": [P(0, t), P(t, 1.5 * t), P(t, hh - t / 2), P(0, hh)],
        "b": [P(w, t), P(w, hh), P(w - t, hh - t / 2), P(w - t, 1.5 * t)],
        "e": [P(0, hh), P(t, hh + t / 2), P(t, h - 1.5 * t), P(0, h - t)],
        "c": [P(w, hh), P(w, h - t), P(w - t, h - 1.5 * t), P(w - t, hh + t / 2)],
    }
    for k, poly in segs.items():
        d.polygon(poly, fill=on if k in lit else off)


# ----------------------------------------------------------------------------
# Tower apron (sloped panel under the hoop) and misc
# ----------------------------------------------------------------------------

def apron_texture(px_w=1024, px_h=640, logo="EastPoint", grille=True):
    img = Image.new("RGBA", (px_w, px_h), (22, 22, 23, 255))
    d = ImageDraw.Draw(img)
    # recessed band (slightly lighter matte panel)
    d.rectangle([0, px_h * 0.18, px_w, px_h * 0.86], fill=(31, 31, 33, 255))
    if grille:
        # speaker grille slots, lower left
        for k in range(7):
            y = px_h * (0.60 + 0.035 * k)
            d.rounded_rectangle([px_w * 0.06, y, px_w * 0.19, y + px_h * 0.016], radius=4, fill=(8, 8, 8, 255))
    if logo:
        _text_centered(img, logo, (px_w * 0.52, px_h * 0.50), px_w * 0.62, (236, 236, 236, 255), SCRIPT_FONTS, angle=8)
    return img.filter(ImageFilter.GaussianBlur(0.6)).convert("RGB")


def ball_texture(px=512, base="#EE7D1F", line="#141414", line_w=0.028):
    """Equirectangular basketball texture (u = longitude, v = latitude)."""
    H, W = px, px * 2
    u = (np.arange(W) + 0.5) / W
    v = (np.arange(H) + 0.5) / H
    lon = (u - 0.5) * 2 * np.pi
    lat = (0.5 - v) * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    x = np.cos(LAT) * np.cos(LON)
    y = np.cos(LAT) * np.sin(LON)
    z = np.sin(LAT)
    m = np.zeros_like(x)
    for dist in (np.abs(x), np.abs(z), np.abs(np.abs(y) - 0.72)):
        m = np.maximum(m, np.clip(1 - dist / line_w, 0, 1))
    m = np.clip(m * 2.0, 0, 1)
    b = np.array(_hex(base), np.float32)
    l = np.array(_hex(line), np.float32)
    # subtle pebble noise
    rng = np.random.default_rng(3)
    nz = 1 + 0.05 * rng.normal(0, 1, x.shape)
    img = (b[None, None] * nz[..., None]) * (1 - m[..., None]) + l[None, None] * m[..., None]
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def plastic_bump_texture(px=512, seed=0, scale=1.0):
    """Fine matte micro-texture used as a roughness/normal modulation for PP."""
    rng = np.random.default_rng(seed)
    n = rng.normal(0, 1, (px, px)).astype(np.float32)
    img = Image.fromarray(((n * 18 + 128).clip(0, 255)).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0 * scale))
    return img


def save_all(out_dir: Path, product_cfg: dict, board_outline_uv, display_rect_uv):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    g = product_cfg.get("graphics", {})
    logo = g.get("logo_text", "EastPoint")
    paths = {}
    jobs = {
        "court.png": lambda: court_texture(logo=logo),
        "backboard.png": lambda: backboard_texture(board_outline_uv, logo=logo, display_rect_uv=display_rect_uv),
        "apron.png": lambda: apron_texture(logo=logo),
        "ball.png": lambda: ball_texture(),
        "led_red_side.png": lambda: led_display_texture(g.get("display_text_red", "00")),
        "led_blue_side.png": lambda: led_display_texture(g.get("display_text_blue", "00")),
    }
    # A viewer and a test process may render from the same checkout.
    # Publish only complete PNGs so readers never see a partially written file.
    with TemporaryDirectory(dir=out_dir) as staging:
        for name, fn in jobs.items():
            tmp = Path(staging) / name
            fn().save(tmp)
            tmp.replace(out_dir / name)
            paths[Path(name).stem] = out_dir / name
    return paths
