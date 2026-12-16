"""Per-frame labels for the simulated webcam, computed from the same camera
model that rendered the image.

Pixel coordinates follow OpenCV (centre of the top-left pixel is (0, 0)). Boxes
are [x_min, y_min, x_max, y_max]. "amodal" boxes come from the projected 3D
geometry and ignore occlusion; "visible" boxes come from the rendered mask.
rim_center_image is the projected 3D rim centre, which is generally not the
same point as the bbox centre.
"""
from __future__ import annotations

import numpy as np
import cv2

from .renderer import SEMANTIC_IDS

SIDES = ("red", "blue")


def _bbox_from_points(uv):
    uv = np.asarray(uv)
    uv = uv[np.all(np.isfinite(uv), 1)]
    if len(uv) == 0:
        return None
    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]


def _bbox_from_mask(m):
    x, y, w, h = cv2.boundingRect(m.view(np.uint8) if m.dtype == bool else m)
    if w == 0 or h == 0:
        return None
    return [x - 0.5, y - 0.5, x + w - 0.5, y + h - 0.5]


def _clip_bbox(b, W, H):
    if b is None:
        return None
    x0, y0, x1, y1 = max(b[0], -0.5), max(b[1], -0.5), min(b[2], W - 0.5), min(b[3], H - 0.5)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0, y0, x1, y1]


def bbox_center(b):
    return None if b is None else [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]


def _circle(center_c, radius, z_off=0.0, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return center_c + np.c_[radius * np.cos(a), radius * np.sin(a), np.full(n, z_off)]


def _to_world(M, pts_c):
    pts_c = np.atleast_2d(pts_c)
    return (M[:3, :3] @ pts_c.T).T + M[:3, 3]


class GroundTruth:
    """Computes the ground-truth record for one frame."""

    def __init__(self, sim, options: dict | None = None):
        self.sim = sim
        o = {"masks": True, "depth": True, "amodal_masks": True, "sides": ["red", "blue"],
             "target_side": "red", "rim_outline_points": 72, "visibility_depth_tol_m": 0.004}
        o.update(options or {})
        self.opt = o

    # ------------------------------------------------------------ geometry
    def keypoints_carriage(self, side):
        h = self.sim.product.hoops[side]
        c = h.rim_center_c
        Ro, Ri, bh = h.rim_outer_radius, h.rim_inner_radius, h.rim_band_height
        bmin, bmax = h.board_box_c
        xf = bmax[0]  # board front face
        P = self.sim.product_cfg["hoop"]
        d = P["display"]
        ol = h.board_outline_c
        top_z = ol[:, 2].max()
        kp = {
            "rim_center": c,
            "rim_front": c + [Ro, 0, 0],          # toward the player
            "rim_back": c + [-Ro, 0, 0],          # toward the backboard
            "rim_left": c + [0, -Ro, 0],          # player's left
            "rim_right": c + [0, Ro, 0],          # player's right
            "rim_bottom_center": c + [0, 0, -bh],
            "net_bottom_center": c + [0, 0, -h.net_height],
            "board_top_center": np.array([xf, 0.0, top_z]),
            # outline extremes along the diagonals: points ON the board's front-face silhouette
            "board_top_left": ol[np.argmax(-ol[:, 1] + ol[:, 2])],
            "board_top_right": ol[np.argmax(ol[:, 1] + ol[:, 2])],
            "board_bottom_left": ol[np.argmax(-ol[:, 1] - ol[:, 2])],
            "board_bottom_right": ol[np.argmax(ol[:, 1] - ol[:, 2])],
            "display_center": np.array([xf, 0.0, bmin[2] + d["center_from_bottom"]]),
        }
        return kp

    def _rim_samples_carriage(self, side):
        h = self.sim.product.hoops[side]
        c = h.rim_center_c
        n = int(self.opt["rim_outline_points"])
        return {
            "outer_top": _circle(c, h.rim_outer_radius, 0.0, n),
            "inner_top": _circle(c, h.rim_inner_radius, 0.0, n),
            "outer_bottom": _circle(c, h.rim_outer_radius, -h.rim_band_height, n),
            "net_bottom": _circle(c, h.net_bottom_radius, -h.net_height, n),
        }

    def _part_vertices_carriage(self, side, names):
        """Mesh vertices (carriage frame) of the named product parts -> exact amodal extents."""
        key = (side, tuple(names))
        cache = self.__dict__.setdefault("_vcache", {})
        if key not in cache:
            pts = []
            for p in self.sim.product.parts:
                if p.name in names and p.mesh is not None:
                    V = p.mesh.positions.astype(np.float64)
                    pts.append(V @ p.matrix[:3, :3].T + p.matrix[:3, 3])
            cache[key] = np.vstack(pts) if pts else np.zeros((0, 3))
        return cache[key]

    def rim_world_samples(self, side):
        """World points on the rim band (outer top + outer bottom circles) at the current state."""
        M = self.sim.carriage_to_world(side)
        sm = self._rim_samples_carriage(side)
        return _to_world(M, np.vstack([sm["outer_top"], sm["outer_bottom"], sm["inner_top"]]))

    # -------------------------------------------------------------- compute
    def compute(self, cam, frame_index: int, timestamp_s: float, sem: np.ndarray | None = None,
                depth: np.ndarray | None = None, rim_stats: dict | None = None) -> dict:
        sim = self.sim
        W, H = cam.width, cam.height
        R_cw = cam.R_wc.T
        gt = {
            "frame_index": int(frame_index),
            "timestamp_s": float(timestamp_s),
            "sim_time_s": float(sim.t),
            "camera": {
                "width": W, "height": H, "K": cam.K.tolist(), "dist_coeffs": cam.dist.tolist(),
                "T_cam_world": cam.T_cam_world.tolist(), "T_world_cam": cam.T_world_cam.tolist(),
                "near": cam.near, "far": cam.far,
                "convention": "OpenCV camera (x right, y down, z forward); pixel centre of top-left pixel = (0,0)",
            },
            "target_side": self.opt["target_side"],
            "hoops": {},
        }
        for side in self.opt["sides"]:
            gt["hoops"][side] = self._hoop(cam, side, sem, depth, (rim_stats or {}).get(side))
        gt["hoop"] = gt["hoops"].get(self.opt["target_side"])
        if sim.product.markers and sim.renderer is not None:
            gt["markers"] = {}
            for node, marker in sim.product.markers.items():
                # Project the outer black corners in decoded ArUco order.
                h = marker["size_m"] / 2
                corners = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]])
                world = np.array(sim.renderer.nodes[node].world.matrix)
                uv, _ = cam.project(_to_world(world, corners))
                gt["markers"][node] = dict(marker, T_world_marker=world.tolist(),
                                           T_camera_marker=(cam.T_cam_world @ world).tolist(),
                                           corners_px_amodal=uv.tolist())
        return gt

    def _hoop(self, cam, side, sem, depth, rim_stats):
        sim = self.sim
        W, H = cam.width, cam.height
        st = sim.hoop_state(side)
        M = st["carriage_to_world"]
        R_cw = cam.R_wc.T

        c_w = st["rim_center_world"]
        (c_uv,), (c_z,) = cam.project(c_w[None])
        in_front = c_z > cam.near
        in_frame = bool(in_front and -0.5 <= c_uv[0] <= W - 0.5 and -0.5 <= c_uv[1] <= H - 0.5)

        # image-plane velocity / acceleration from the analytic motion (central differences)
        h = 1e-3
        ax = sim.lane_axis_world(side)
        s0 = st["offset_m"]
        vel = st["velocity_world"]
        pts = np.stack([c_w + ax * (sim.hoop_offset(side, sim.motion_t + dh) - s0) for dh in (-h, h)])
        if not sim.motor_on:
            pts = np.stack([c_w, c_w])
        uv_pm, _ = cam.project(pts)
        uv_vel = (uv_pm[1] - uv_pm[0]) / (2 * h)

        samples = {k: _to_world(M, v) for k, v in self._rim_samples_carriage(side).items()}
        proj = {k: cam.project(v)[0] for k, v in samples.items()}
        outer = proj["outer_top"]
        ellipse = None
        if np.all(np.isfinite(outer)) and in_front:
            (ex, ey), (ma, mi), ang = cv2.fitEllipse(outer.astype(np.float32))
            ellipse = {"center": [ex, ey], "axes": [ma, mi], "angle_deg": ang,
                       "note": "cv2.fitEllipse of the projected outer top rim circle (full axes lengths)"}

        ot = np.vstack([proj["outer_top"], proj["outer_bottom"]])
        inside = (ot[:, 0] >= -0.5) & (ot[:, 0] <= W - 0.5) & (ot[:, 1] >= -0.5) & (ot[:, 1] <= H - 0.5)
        rim_in_frame_fraction = float(inside.mean()) if in_front else 0.0
        # amodal boxes from the actual mesh vertices (exact w.r.t. the rendered geometry)
        rim_v = cam.project(_to_world(M, self._part_vertices_carriage(side, [f"rim_{side}"])))[0]
        net_v = cam.project(_to_world(M, self._part_vertices_carriage(side, [f"net_{side}"])))[0]
        board_v = cam.project(_to_world(M, self._part_vertices_carriage(side, [f"backboard_{side}", f"backboard_face_{side}"])))[0]
        rim_amodal = _bbox_from_points(rim_v) if in_front else None
        hoop_amodal = _bbox_from_points(np.vstack([rim_v, net_v])) if in_front else None
        board_amodal = _bbox_from_points(board_v) if in_front else None

        kps = {}
        for name, p_c in self.keypoints_carriage(side).items():
            p_w = _to_world(M, p_c)[0]
            (uv,), (z,) = cam.project(p_w[None])
            inf = bool(z > cam.near and -0.5 <= uv[0] <= W - 0.5 and -0.5 <= uv[1] <= H - 0.5)
            vis = None
            if depth is not None and inf:
                iu, iv = int(round(uv[0])), int(round(uv[1]))
                d = depth[min(max(iv, 0), H - 1), min(max(iu, 0), W - 1)]
                vis = bool(np.isfinite(d) and z <= d + self.opt["visibility_depth_tol_m"] + 0.01 * z)
            kps[name] = {"world": p_w.tolist(), "image": uv.tolist(), "depth_m": float(z), "in_frame": inf, "visible": vis}

        rec = {
            "side": side,
            "offset_m": float(s0),
            "rim_center_world": c_w.tolist(),
            "rim_center_camera": (R_cw @ (c_w - cam.position)).tolist(),
            "rim_center_image": c_uv.tolist(),
            "rim_center_depth_m": float(c_z),
            "rim_center_in_frame": in_frame,
            "rim_in_frame_fraction": rim_in_frame_fraction,
            "rim_normal_world": st["rim_normal_world"].tolist(),
            "rim_normal_camera": (R_cw @ st["rim_normal_world"]).tolist(),
            "rim_inner_diameter_m": st["rim_inner_diameter_m"],
            "rim_outer_diameter_m": st["rim_outer_diameter_m"],
            "rim_outline_image": proj["outer_top"].tolist(),   # nominal outer top edge circle (ignores 0.9 mm fillet)
            "rim_inner_outline_image": proj["inner_top"].tolist(),
            "rim_ellipse": ellipse,
            "velocity_world_mps": vel.tolist(),
            "velocity_camera_mps": (R_cw @ vel).tolist(),
            "velocity_image_pxps": uv_vel.tolist(),
            "acceleration_world_mps2": st["acceleration_world"].tolist(),
            "speed_mps": float(st["speed_mps"]),
            "direction": st["direction"],
            "direction_note": "+1 = moving toward this lane's player's right (lane +y), -1 = left, 0 = stationary",
            "direction_image_u": int(np.sign(uv_vel[0])) if abs(uv_vel[0]) > 1.0 else 0,
            "keypoints": kps,
            "bbox_rim_amodal": rim_amodal,
            "bbox_rim_net_amodal": hoop_amodal,
            "bbox_backboard_amodal": board_amodal,
            "bbox_rim_amodal_clipped": _clip_bbox(rim_amodal, W, H),
        }
        rec["bbox_rim_amodal_center"] = bbox_center(rim_amodal)

        if sem is not None:
            rid = SEMANTIC_IDS[f"rim_{side}"]
            nid = SEMANTIC_IDS[f"net_{side}"]
            bid = SEMANTIC_IDS[f"backboard_{side}"]
            rim_m = sem == rid
            net_m = sem == nid
            board_m = sem == bid
            rec["bbox_rim_visible"] = _bbox_from_mask(rim_m)
            rec["bbox_rim_net_visible"] = _bbox_from_mask(rim_m | net_m)
            rec["bbox_backboard_visible"] = _bbox_from_mask(board_m)
            rec["bbox_rim_visible_center"] = bbox_center(rec["bbox_rim_visible"])
            rec["rim_visible_pixels"] = int(cv2.countNonZero(rim_m.view(np.uint8)))
            rec["net_visible_pixels"] = int(cv2.countNonZero(net_m.view(np.uint8)))
            rec["backboard_visible_pixels"] = int(cv2.countNonZero(board_m.view(np.uint8)))
            if rim_stats is not None:
                full = rim_stats["amodal_px"]
                rec["rim_amodal_pixels_in_frame"] = full
                # fraction of the rim's in-frame area that is not occluded (measured before lens remap)
                rec["rim_visible_fraction"] = float(rim_stats["visible_px"] / full) if full > 0 else 0.0
        rec["visibility"] = self._visibility_state(rec, in_front, in_frame)
        return rec

    @staticmethod
    def _visibility_state(rec, in_front, in_frame):
        if not in_front:
            return "behind_camera"
        frac = rec.get("rim_visible_fraction")
        b = rec.get("bbox_rim_amodal_clipped")
        if b is None:
            return "out_of_frame"
        if frac is None:
            return "in_frame" if in_frame else "partially_out_of_frame"
        if frac <= 0.02:
            return "occluded"
        if frac < 0.85:  # (the rim's own net hides ~5-10 % of the rim's inner back surface from typical views)
            return "partially_occluded"
        if not in_frame or b != rec.get("bbox_rim_amodal"):
            return "partially_out_of_frame"
        return "visible"


# ------------------------------------------------------------------ helpers
def to_jsonable(gt: dict) -> dict:
    """Strip numpy arrays (masks/depth) for JSON export."""
    def conv(x):
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items() if not isinstance(v, np.ndarray) or v.ndim <= 1}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating, np.integer, np.bool_)):
            return x.item()
        return x
    return conv({k: v for k, v in gt.items() if k not in ("masks", "depth")})


def draw_overlay(img_bgr: np.ndarray, gt: dict, sides=None, show_keypoints=True, show_mask=False) -> np.ndarray:
    """Visualise ground truth on a copy of the image (BGR)."""
    out = img_bgr.copy()
    sides = sides or list(gt["hoops"].keys())
    if show_mask and gt.get("masks") is not None:
        sem = gt["masks"]["semantic"]
        col = np.zeros_like(out)
        for side, c in (("red", (60, 60, 255)), ("blue", (255, 120, 40))):
            col[sem == SEMANTIC_IDS[f"rim_{side}"]] = c
            col[sem == SEMANTIC_IDS[f"net_{side}"]] = (180, 255, 180)
            col[sem == SEMANTIC_IDS[f"backboard_{side}"]] = (200, 200, 60)
        m = col.any(-1)
        out[m] = (0.45 * out[m] + 0.55 * col[m]).astype(np.uint8)
    S = 4  # sub-pixel drawing shift

    def P(p):
        return (int(round((p[0]) * S)), int(round((p[1]) * S)))
    for side in sides:
        hp = gt["hoops"][side]
        c = (0, 255, 255) if side == gt.get("target_side") else (200, 200, 200)
        ol = np.array(hp["rim_outline_image"])
        if np.all(np.isfinite(ol)):
            cv2.polylines(out, [(ol * S).round().astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA, shift=2)
        for key, colr in (("bbox_rim_amodal", (255, 200, 0)), ("bbox_rim_visible", (0, 140, 255))):
            b = hp.get(key)
            if b:
                cv2.rectangle(out, P(b[:2]), P(b[2:]), colr, 1, cv2.LINE_AA, shift=2)
        if show_keypoints:
            for name, kp in hp["keypoints"].items():
                if not kp["in_frame"]:
                    continue
                kc = (255, 0, 255) if kp.get("visible", True) is not False else (120, 0, 120)
                cv2.circle(out, P(kp["image"]), 2 * S, kc, 1, cv2.LINE_AA, shift=2)
        u, v = hp["rim_center_image"]
        if np.isfinite(u):
            cv2.drawMarker(out, (int(round(u)), int(round(v))), c, cv2.MARKER_CROSS, 14, 1, cv2.LINE_AA)
            vel = np.array(hp["velocity_image_pxps"]) * 0.25
            cv2.arrowedLine(out, (int(round(u)), int(round(v))), (int(round(u + vel[0])), int(round(v + vel[1]))), (0, 255, 255), 1, cv2.LINE_AA, tipLength=0.25)
            label = f"{side} s={hp['offset_m']*1000:+.1f}mm v={hp['speed_mps']*1000:+.0f}mm/s {hp['visibility']}"
            cv2.putText(out, label, (int(u) + 10, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(out, label, (int(u) + 10, int(v) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    return out
