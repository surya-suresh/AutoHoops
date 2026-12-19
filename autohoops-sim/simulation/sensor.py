"""Makes a clean render look like a webcam picture.

The steps, in order: colour fringing, darker corners, exposure, white balance,
noise, tone curve, sharpening and JPEG compression. Lens distortion and motion
blur happen earlier, in camera.py.

The noise depends only on the seed and the frame number, so a run can be repeated.
"""
from __future__ import annotations

import numpy as np
import cv2

from .environment import kelvin_to_rgb

N_STRIPES = 8  # the image is processed in this many bands at once
_POOL = None


def _pool():
    global _POOL
    if _POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=min(N_STRIPES, os.cpu_count() or 4), thread_name_prefix="sensor")
    return _POOL


_LUT_MAX = 4.0  # brightest value covered by the tone curve table
_LUT_N = 16384


def _tone_lut(mode: str) -> np.ndarray:
    x = np.linspace(0, _LUT_MAX, _LUT_N, dtype=np.float64)
    if mode == "filmic":
        # John Hable's filmic curve, scaled so that W comes out as white
        A, B, C, D, E, F, W = 0.22, 0.30, 0.10, 0.20, 0.01, 0.30, 3.0

        def h(v):
            return ((v * (A * v + C * B) + D * E) / (v * (A * v + B) + D * F)) - E / F
        y = h(x * 1.6) / h(W)
    else:
        y = x
    y = np.clip(y, 0, 1)
    out = np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(y, 1 / 2.4) - 0.055)
    return out.astype(np.float32)


def _srgb_oetf_fast(x):
    """Linear light to sRGB, about 10 times faster than with numpy.

    sRGB is a straight line below t and a power curve above it. The right one is
    always the smaller of the two, so this takes the minimum instead of branching.
    """
    t = 0.0031308
    shp = x.shape
    x = x.reshape(shp[0], -1)  # as one channel, because OpenCV would apply a plain number to the first channel only
    x = cv2.min(cv2.max(x, 0.0), 1.0)
    p = cv2.pow(cv2.max(x, t), 1 / 2.4)
    p = cv2.addWeighted(p, 1.055, p, 0.0, -0.055)
    return cv2.min(p, x * 12.92).reshape(shp)


def _jpeg_roundtrip(img, quality, bands=4):
    """Compress and decompress the image to add JPEG artefacts.

    For speed this is done in bands. JPEG works on 16-pixel blocks, so the bands are cut
    between blocks and the result is almost the same as compressing the whole image.
    """
    H = img.shape[0]
    mcu = H // 16
    if mcu < bands * 2:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    edges = [16 * (mcu * i // bands) for i in range(bands)] + [H]
    out = np.empty_like(img)

    def band(i):
        y0, y1 = edges[i], edges[i + 1]
        ok, buf = cv2.imencode(".jpg", img[y0:y1], [cv2.IMWRITE_JPEG_QUALITY, quality])
        out[y0:y1] = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    list(_pool().map(band, range(bands)))
    return out


class WebcamSensor:
    def __init__(self, cfg: dict, width: int, height: int, principal_point=None):
        self.cfg = cfg or {}
        self.width, self.height = int(width), int(height)
        self.pp = principal_point if principal_point is not None else ((width - 1) / 2, (height - 1) / 2)
        self._lut_mode = None
        self._vig = None
        self.reset()

    # State
    def reset(self):
        self.ae_gain = 1.0
        self.awb_gains = np.ones(3, np.float32)
        self._first = True

    def configure(self, cfg: dict | None = None, width=None, height=None, principal_point=None):
        if cfg is not None:
            self.cfg = cfg
        if width is not None:
            self.width, self.height = int(width), int(height)
        if principal_point is not None:
            self.pp = principal_point
        self._vig = None

    def _vignette(self):
        v = float(self.cfg.get("vignetting", 0.0))
        key = (self.width, self.height, v, tuple(np.round(self.pp, 3)))
        if self._vig is None or self._vig[0] != key:
            yy, xx = np.mgrid[0:self.height, 0:self.width].astype(np.float32)
            cx, cy = self.pp
            r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / ((self.width / 2) ** 2 + (self.height / 2) ** 2)
            # darkens smoothly from the centre, by v at the corners
            g = (1.0 - v * r2 * (0.6 + 0.4 * r2)).clip(0.05, 1.0).astype(np.float32)
            self._vig = (key, cv2.merge([g, g, g]))
        return self._vig[1]

    def _lut(self):
        mode = self.cfg.get("gamma", "srgb")
        if self._lut_mode != mode:
            self._lut_tab = _tone_lut(mode)
            self._lut_mode = mode
        return self._lut_tab

    def wb_gains(self, img=None) -> np.ndarray:
        wb = self.cfg.get("white_balance", {"mode": "off"}) or {}
        mode = wb.get("mode", "fixed")
        if mode == "off":
            return np.ones(3, np.float32)
        if mode == "fixed":
            # cancel the colour of a light with this temperature
            c = kelvin_to_rgb(float(wb.get("temperature_k", 4300)))
            g = (c[1] / c).astype(np.float32)
            tint = float(wb.get("tint", 0.0))  # positive is more magenta
            g[1] *= (1.0 - 0.25 * tint)
            return g
        # auto: assume the picture is grey on average, and adapt over several frames
        if img is not None:
            m = img[::8, ::8].reshape(-1, 3).mean(0) + 1e-6
            target = (m[1] / m).clip(0.4, 2.5).astype(np.float32)
            a = 1.0 if self._first else float(wb.get("adaptation", 0.15))
            self.awb_gains = (self.awb_gains * (1 - a) + target * a).astype(np.float32)
        return self.awb_gains

    def exposure_gain(self, img=None) -> float:
        ev = float(self.cfg.get("exposure_ev", 0.0))
        g = 2.0 ** ev
        if self.cfg.get("auto_exposure", False) and img is not None:
            h, w = img.shape[:2]
            c = img[h // 6: h - h // 6: 4, w // 6: w - w // 6: 4]  # measure the middle of the picture
            lum = float((c @ np.array([0.2126, 0.7152, 0.0722], np.float32)).mean()) + 1e-6
            desired = float(np.clip(self.cfg.get("auto_exposure_target", 0.18) / lum, 1 / 16, 16))
            a = 1.0 if self._first else float(self.cfg.get("auto_exposure_speed", 0.25))
            self.ae_gain = float(self.ae_gain * (desired / self.ae_gain) ** a)
            g *= self.ae_gain
        return g

    def process(self, lin: np.ndarray, frame_index: int, output="bgr"):
        """Turn a linear RGB render into an 8-bit webcam image. Also returns the gains that were used."""
        cfg = self.cfg
        img = np.ascontiguousarray(lin, dtype=np.float32)
        H, W = img.shape[:2]
        if (W, H) != (self.width, self.height):
            self.configure(width=W, height=H, principal_point=((W - 1) / 2, (H - 1) / 2))

        ca = float(cfg.get("chromatic_aberration_px", 0.0))
        if abs(ca) > 1e-3:
            cx, cy = self.pp
            rmax = np.hypot(W / 2, H / 2)
            chans = list(cv2.split(img))  # copies, so the caller's image isn't changed
            for ch, sgn in ((0, 1.0), (2, -1.0)):  # red slightly larger, blue slightly smaller
                s = 1.0 + sgn * ca / rmax
                M = np.array([[s, 0, (1 - s) * cx], [0, s, (1 - s) * cy]], np.float32)
                chans[ch] = cv2.warpAffine(chans[ch], M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                           borderMode=cv2.BORDER_REPLICATE)
            img = cv2.merge(chans)

        eg = self.exposure_gain(img)
        wg = self.wb_gains(img)
        gain = np.diag((wg * eg).astype(np.float32))
        vig = self._vignette() if float(cfg.get("vignetting", 0.0)) > 0 else None
        nz = cfg.get("noise", {}) or {}
        noise_on = bool(nz.get("enabled", True))
        shot, read, row = float(nz.get("shot", 0.0)), float(nz.get("read", 0.0)), float(nz.get("row", 0.0))
        base_seed = int(nz.get("seed", 0)) * 1000003 + int(frame_index) * 7919 + 17
        srgb = cfg.get("gamma", "srgb") == "srgb"
        lut = None if srgb else self._lut()
        out = np.empty((H, W, 3), np.uint8)

        def stripe(i):
            # Each band has its own noise seed, so the result doesn't depend on which thread
            # finishes first or how many cores there are.
            y0, y1 = H * i // N_STRIPES, H * (i + 1) // N_STRIPES
            x = img[y0:y1]
            if vig is not None:
                x = cv2.multiply(x, vig[y0:y1])
            x = cv2.transform(x, gain)
            if noise_on:
                cv2.setRNGSeed((base_seed + 104729 * i) & 0x7FFFFFFF)
                n = np.empty_like(x)
                cv2.randn(n, 0.0, 1.0)
                # brighter pixels are noisier: variance = shot * brightness + read^2
                var = cv2.max(x, 0.0)
                var = cv2.addWeighted(var, shot, var, 0.0, read * read)
                x = cv2.add(x, cv2.multiply(n, cv2.sqrt(var)))
                if row > 0:
                    rn = np.empty((y1 - y0, 1), np.float32)
                    cv2.randn(rn, 0.0, row)
                    x = cv2.add(x, cv2.merge([cv2.repeat(rn, 1, W)] * 3))
            if srgb:
                d = _srgb_oetf_fast(x)
            else:
                d = lut[np.clip(x * ((_LUT_N - 1) / _LUT_MAX), 0, _LUT_N - 1).astype(np.uint16)]
            out[y0:y1] = cv2.convertScaleAbs(cv2.max(d.reshape(y1 - y0, -1), 0.0), alpha=255.0).reshape(y1 - y0, W, 3)

        list(_pool().map(stripe, range(N_STRIPES)))

        sh = float(cfg.get("sharpening", 0.0))
        if sh > 0:  # sharpen by subtracting a blurred copy
            blur = cv2.GaussianBlur(out, (0, 0), 1.0)
            out = cv2.addWeighted(out, 1 + sh, blur, -sh, 0)

        out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        jp = cfg.get("jpeg", {}) or {}
        if jp.get("enabled", False):
            out = _jpeg_roundtrip(out, int(jp.get("quality", 85)))
        if output == "rgb":
            out = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        self._first = False
        meta = {"exposure_gain": eg, "ae_gain": self.ae_gain, "wb_gains": wg.tolist()}
        return out, meta
