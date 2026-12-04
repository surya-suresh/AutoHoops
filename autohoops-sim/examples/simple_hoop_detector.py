"""A simple colour-threshold hoop detector, as a starting point for the
evaluation script.

    detect(frame_bgr) -> {"center": (u, v), "bbox": [x0, y0, x1, y1], "score": s} or None

It thresholds the red plastic in HSV, picks the most hoop-like blob, and takes
the rim centre from the top band of that blob.
"""
from __future__ import annotations

import numpy as np
import cv2


class SimpleHoopDetector:
    def __init__(self, hue_tol=10, s_min=110, v_min=60, min_area_frac=0.0004, max_area_frac=0.08):
        self.hue_tol, self.s_min, self.v_min = hue_tol, s_min, v_min
        self.min_af, self.max_af = min_area_frac, max_area_frac

    def mask(self, img):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        m = (((h <= self.hue_tol) | (h >= 180 - self.hue_tol)) & (s >= self.s_min) & (v >= self.v_min)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return m

    def __call__(self, img):
        H, W = img.shape[:2]
        m = self.mask(img)
        n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
        best, best_s = None, -1
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            af = area / (W * H)
            if af < self.min_af or af > self.max_af or y > 0.8 * H:
                continue
            fill = area / (w * h)
            aspect = w / max(h, 1)
            # hoop (rim + net) ~ as wide as tall with a lattice (low fill); pod: wide, solid, low in the image
            score = (1.0 - abs(np.log(max(aspect, 1e-3)))) + (1.0 - y / H) + 0.5 * (1 - fill)
            if score > best_s:
                best, best_s = i, score
        if best is None:
            return None
        x, y, w, h, _ = stats[best]
        blob = lab[y:y + h, x:x + w] == best
        band = max(3, int(round(0.22 * h)))
        rows = blob[:band]
        widths = rows.sum(1)
        r = int(np.argmax(widths))
        cols = np.nonzero(rows.any(0))[0]
        u = x + (cols.min() + cols.max()) / 2.0
        v = y + r
        ys, xs = np.nonzero(rows)
        bbox = [float(x + xs.min()) - 0.5, float(y + ys.min()) - 0.5, float(x + xs.max()) + 0.5, float(y + ys.max()) + 0.5]
        return {"center": (float(u), float(v)), "bbox": bbox, "score": float(best_s)}


_default = SimpleHoopDetector()


def detect(frame_bgr):
    return _default(frame_bgr)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from simulation.camera import SimulatedCamera
    cam = SimulatedCamera("configs/camera.yaml")
    for _ in range(10):
        ok, f = cam.read()
        d = detect(f)
        g = cam.ground_truth["hoop"]["rim_center_image"]
        print("det", None if d is None else np.round(d["center"], 1), "gt", np.round(g, 1))
