"""Check that rendered masks line up with the projected labels across several
camera setups (resolutions, strong distortion, off-centre principal point).
Writes outputs/validation/ and exits with 1 if any check fails.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import cv2
from simulation.camera import SimulatedCamera
from simulation.sim import Simulation
from simulation.renderer import SEMANTIC_IDS
from simulation.ground_truth import _bbox_from_mask, _bbox_from_points, _to_world

# A mask bbox edge is a pixel edge, so without distortion |err| <= 0.5 px (pixel-centre coverage rule).
# With distortion the ID pass is rendered as an ideal pinhole image and nearest-neighbour remapped,
# adding up to 1 render-pixel of boundary quantisation -> |err| <= ~1.5 px. Projected (analytic) GT is exact.
TOL_NO_DIST = 0.55
TOL_DIST = 1.5
CASES = [
    {"name": "pinhole_720p", "cfg": {"distortion": {"enabled": False}}},
    {"name": "default_720p", "cfg": {}},
    {"name": "vga_640x480", "cfg": {"resolution": [640, 480]}},
    {"name": "fhd_1920x1080", "cfg": {"resolution": [1920, 1080]}},
    {"name": "strong_barrel", "cfg": {"distortion": {"enabled": True, "coeffs": [-0.32, 0.12, 0.001, -0.001, 0.0]}}},
    {"name": "pincushion_offcentre", "cfg": {"distortion": {"enabled": True, "coeffs": [0.18, 0.05, 0.0, 0.0, 0.0]},
                                             "projection": {"mode": "fov", "diagonal_deg": 70, "principal_offset_px": [23.0, -17.0]}}},
    {"name": "oblique_left_high", "cfg": {"pose": {"mode": "look_at", "position": [0.45, -0.35, 0.45], "target": [0.07, -0.02, 0.15]}}},
    {"name": "telephoto_focal_mm", "cfg": {"projection": {"mode": "focal_mm", "focal_length_mm": 8.0, "sensor_width_mm": 4.8},
                                           "pose": {"mode": "look_at", "position": [0.9, 0.05, 0.25], "target": [0.07, 0.0, 0.15]}}},
]


def main():
    out = Path(__file__).resolve().parent.parent / "outputs" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    sim = Simulation()
    sim.set_time(0.5)
    report, panels, ok_all = [], [], True
    for case in CASES:
        cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="external", overrides=case["cfg"],
                              ground_truth={"sides": ["red"]})
        # noiseless RGB for the colour check
        cam.configure({"sensor": {"noise": {"enabled": False}, "jpeg": {"enabled": False}, "chromatic_aberration_px": 0.0, "sharpening": 0.0}})
        ok, img = cam.read()
        gt = cam.ground_truth["hoops"]["red"]
        plan = cam._render_plan()
        m = cam.model
        r = sim.renderer
        rid, bid = SEMANTIC_IDS["rim_red"], SEMANTIC_IDS["backboard_red"]

        def amodal(ids_only):
            ids = r.render_ids(m, plan["width"], plan["height"], plan["K"], only=ids_only)
            if plan["map1"] is not None:
                ids = cv2.remap(ids, plan["map1"], plan["map2"], cv2.INTER_NEAREST)
            return ids
        rim_mask = amodal({rid}) == rid
        board_mask = amodal({bid}) == bid
        b_mask = _bbox_from_mask(rim_mask)
        b_proj = gt["bbox_rim_amodal"]
        err_rim = float(np.max(np.abs(np.array(b_mask) - np.array(b_proj))))
        b_board_proj = gt["bbox_backboard_amodal"]
        b_board_mask = _bbox_from_mask(board_mask)
        err_board = float(np.max(np.abs(np.array(b_board_mask) - np.array(b_board_proj))))
        # image/label agreement: fraction of visible-rim-mask pixels that are rim-red in the RGB image
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        red = (((hsv[..., 0] < 10) | (hsv[..., 0] > 170)) & (hsv[..., 1] > 90) & (hsv[..., 2] > 40))
        vis = cam.ground_truth["masks"]["semantic"] == rid
        red_frac = float((red & vis).sum() / max(vis.sum(), 1))
        # keypoint round trip: rim centre through the undistortion used by the renderer
        uv = np.array(gt["rim_center_image"])
        n = m.undistort_pixels(uv[None])[0]
        ray = m.R_wc @ np.array([n[0], n[1], 1.0])
        c = np.array(gt["rim_center_world"])
        perp = np.linalg.norm(np.cross(ray / np.linalg.norm(ray), c - m.position))
        tol = TOL_DIST if m.has_distortion else TOL_NO_DIST
        ok = err_rim <= tol and err_board <= tol and red_frac > 0.9 and perp < 1e-6
        ok_all &= ok
        rec = {"case": case["name"], "resolution": [m.width, m.height], "dist": m.dist.tolist(),
               "rim_bbox_mask": b_mask, "rim_bbox_projected": b_proj, "rim_bbox_max_err_px": err_rim,
               "board_bbox_max_err_px": err_board, "rim_mask_pixels_red_in_rgb": red_frac,
               "rim_center_ray_miss_m": float(perp), "tolerance_px": tol, "pass": bool(ok)}
        report.append(rec)
        print(f"{case['name']:24s} rim bbox err {err_rim:.3f}px  board bbox err {err_board:.3f}px  rim-mask px red in RGB {red_frac:.3f}  ray miss {perp*1e9:.2f} nm  {'PASS' if ok else 'FAIL'}")
        # visual crop
        vis_img = img.copy()
        cnt, _ = cv2.findContours(rim_mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis_img, cnt, -1, (255, 255, 0), 1)
        ol_px = np.array(gt["rim_outline_image"])
        cv2.polylines(vis_img, [(ol_px * 4).round().astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA, shift=2)
        cv2.drawMarker(vis_img, tuple(int(round(v)) for v in uv), (0, 255, 255), cv2.MARKER_CROSS, 10, 1)
        cx, cy = int(uv[0]), int(uv[1])
        hw = max(int((b_mask[2] - b_mask[0]) * 0.9), 40)
        crop = vis_img[max(cy - hw, 0): cy + hw, max(cx - hw, 0): cx + hw]
        crop = cv2.resize(crop, (360, 360), interpolation=cv2.INTER_NEAREST)
        cv2.putText(crop, case["name"], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(crop, case["name"], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(crop, f"bbox err {err_rim:.2f}px", (6, 350), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        panels.append(crop)
    while len(panels) % 4:
        panels.append(np.zeros_like(panels[0]))
    rows = [np.hstack(panels[i:i + 4]) for i in range(0, len(panels), 4)]
    cv2.imwrite(str(out / "projection_alignment.png"), np.vstack(rows))
    with open(out / "projection_report.json", "w") as f:
        json.dump({"tolerance_px": {"no_distortion": TOL_NO_DIST, "with_distortion": TOL_DIST}, "cases": report,
                   "legend": "cyan = rendered rim mask contour, green = projected GT rim outline, yellow = projected rim centre"}, f, indent=1)
    print("ALL PASS" if ok_all else "FAILURES")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
