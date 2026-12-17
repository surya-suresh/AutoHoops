"""Color segmentation and contour measurements. All coordinates are image pixels."""
from dataclasses import dataclass
import cv2
import numpy as np

@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    radius: float
    area: float
    circularity: float


def hsv_mask(hsv, cfg):
    low, high = cfg['hsv_low'], cfg['hsv_high']
    if low[0] <= high[0]:
        mask = cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    else:  # hue wraps around red at 179 -> 0
        mask = cv2.bitwise_or(
            cv2.inRange(hsv, np.array(low, np.uint8), np.array([179,*high[1:]], np.uint8)),
            cv2.inRange(hsv, np.array([0,*low[1:]], np.uint8), np.array(high, np.uint8)))
    return mask


def color_mask(hsv, cfg):
    roi = cfg.get('roi')
    if roi is not None:
        x,y,w,h = map(int, roi)
        H,W = hsv.shape[:2]
        if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > W or y+h > H:
            raise ValueError('ROI must lie inside actual frame dimensions')
        # Opening and closing each apply two 3x3 operations. Keep the four
        # pixels of context that can affect a result at the crop boundary.
        left, top = max(0, x-4), max(0, y-4)
        hsv = hsv[top:y+h+4, left:x+w+4]
    mask = hsv_mask(hsv, cfg)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    if roi is None:
        return mask
    restricted = np.zeros((H,W), np.uint8)
    restricted[y:y+h,x:x+w] = mask[y-top:y+h-top,x-left:x+w-left]
    return restricted


def detect(hsv, cfg, expected=None, *, background=None):
    mask = color_mask(hsv, cfg)
    if background is not None:
        # Separate a ball in flight from the stationary orange rails and spares.
        mask = cv2.subtract(mask, background)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    ox,oy = cfg.get('offset_px',[0,0])
    for c in contours:
        area = cv2.contourArea(c)
        if not cfg['min_area'] <= area <= cfg['max_area']:
            continue
        perimeter = cv2.arcLength(c, True)
        if perimeter <= 0: continue
        circ = min(1., 4*np.pi*area/perimeter**2)
        if circ < cfg['min_circularity']: continue
        m = cv2.moments(c)
        if not m['m00']: continue
        x,y = m['m10']/m['m00']+ox, m['m01']/m['m00']+oy
        _, radius = cv2.minEnclosingCircle(c)
        d = Detection(float(x),float(y),float(radius),float(area),float(circ))
        if expected is not None:
            dist = float(np.linalg.norm(np.array([x,y])-expected))
            if dist > cfg['gate_px']: continue
            score = circ - dist/cfg['gate_px']  # prefer plausible nearby blobs
        else:
            score = area*circ  # initialization: isolate object with ROI/color
        candidates.append((score,d))
    return (max(candidates,key=lambda p:p[0])[1] if candidates else None),mask
