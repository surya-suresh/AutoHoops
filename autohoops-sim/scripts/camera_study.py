"""Webcam placement study: one camera that sees the red hoop over its whole travel AND the launcher's ArUco
marker over the whole yaw range, with the cam, the lever and a ball in the cup in every state.

    .venv/bin/python scripts/camera_study.py            # full study, writes outputs/camera_study/
    .venv/bin/python scripts/camera_study.py --quick    # fewer configurations (smoke test)

For each candidate pose (world frame: metres, table z = 0, tower centre at the origin, +x toward the red player)
the camera is aimed at the midpoint of the hoop and the marker, then every combination of
    hoop offset  x  yaw  x  cam angle  x  ball in cup
is posed in the simulator and checked by projection (corners, rim outline, with lens distortion) and by an
ID render (what is really in front of what: the servo, cam, gantry, launcher, ball, nets, tower ...).

Marker visible: all 4 corners inside the image (4 px margin), >= 98 % of its area unoccluded,
                every side >= MIN_SIDE_PX, viewing angle (marker normal vs. ray to the camera) <= MAX_ANGLE.
Hoop visible:   rim outline inside the image, >= 50 % of the rim unoccluded, rim >= MIN_RIM_PX wide.
Intrinsics: configs/camera.yaml (provisional: 78 deg diagonal, 1280x720, mild barrel).  Replace with a real
calibration (projection.mode: matrix) and rerun; every number here scales with it.
"""
from __future__ import annotations
import sys, json, copy, time, itertools, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import cv2
from simulation.sim import Simulation
from simulation.camera_model import CameraModel
from simulation.config import load_yaml
from simulation.renderer import SEMANTIC_IDS as IDS

OUT = ROOT / "outputs" / "camera_study"
SIDE = "red"
RIM, MK = IDS["rim_red"], IDS["aruco_marker"]
MIN_SIDE_PX, MAX_ANGLE, MIN_RIM_PX = 24.0, 65.0, 25.0
LOW = (640, 360)                     # occlusion renders (pinhole, scaled intrinsics)
HOOP_S = [-0.044, 0.0, 0.044]        # carriage at both ends of its mechanical travel and centred
YAWS = [-35.55, -30, -15, 0, 15, 30, 35.55]


def candidates(H, M):
    """name -> (position, target); H rim centre, M marker centre (both at yaw 0, hoop centred)"""
    mid = (H + M) / 2
    c = {
        "current (low, behind launcher)": (np.array([0.62, 0.0, 0.20]), np.array([0.075, 0.0, 0.15])),
        "behind launcher, 0.30 m up": (np.array([0.66, 0.0, 0.30]), mid),
        "behind launcher, 0.40 m up": (np.array([0.66, 0.0, 0.40]), mid),
        "behind launcher, 0.50 m up": (np.array([0.62, 0.0, 0.50]), mid),
        "behind, offset -y, 0.40 m up": (np.array([0.64, -0.16, 0.40]), mid),
        "behind, offset +y, 0.40 m up": (np.array([0.64, 0.16, 0.40]), mid),
        "overhead, 0.70 m": (np.array([0.22, 0.0, 0.72]), mid),
        "oblique -y, 0.40 m up": (np.array([0.48, -0.36, 0.40]), mid),
        "oblique +y, 0.40 m up": (np.array([0.48, 0.36, 0.40]), mid),
        "side -y, 0.35 m up": (np.array([0.20, -0.46, 0.35]), mid),
        "side +y, 0.35 m up": (np.array([0.20, 0.46, 0.35]), mid),
        "near launcher -y, 0.30 m up": (np.array([0.44, -0.20, 0.30]), mid),
        "near launcher +y, 0.30 m up": (np.array([0.44, 0.20, 0.30]), mid),
    }
    return c


def cam_for(base_cfg, pos, tgt):
    cfg = copy.deepcopy(base_cfg)
    cfg["pose"] = {"mode": "look_at", "position": [float(v) for v in pos], "target": [float(v) for v in tgt], "roll_deg": 0.0}
    return CameraModel.from_config(cfg), cfg


class Rig:
    def __init__(self):
        self.sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}, "balls": {"in_cup": [SIDE]}}})
        self.r = self.sim.renderer
        self.L = self.sim.launchers[SIDE]
        m = self.sim.product.mechanism
        self.mk = m["marker"]
        self.base_cfg = load_yaml(ROOT / "configs" / "camera.yaml")
        L = self.L
        self.cams = {"parked": L.park, "pressing (mid)": (L.contact + L.release) / 2,
                     "full press": L.release - 0.5, "released": L.end}

    def pose(self, s=0.0, yaw=0.0, cam="parked", ball=True):
        self.sim.set_manual_position(s, SIDE)
        self.L.pose(yaw=float(np.clip(yaw, -self.L.yaw_limit, self.L.yaw_limit)), cam=self.cams[cam])
        self.L.state.yaw_deg = float(yaw)                 # the hard-stop cases go past the software limit
        self.r.set_visible(f"ball_cup_{SIDE}", ball)
        self.sim.apply()

    def marker_world(self, size=None, extra=np.eye(4)):
        """corners (4,3) OpenCV order, centre, normal; from the scene graph, so yaw and adjusters are included"""
        W = np.asarray(self.r.nodes[f"mech_marker_{SIDE}"].world.matrix, float) @ extra
        h = (size or self.mk["size_m"]) / 2
        P = np.array([[-h, h, 0, 1], [h, h, 0, 1], [h, -h, 0, 1], [-h, -h, 0, 1.0]]) @ W.T
        return P[:, :3], W[:3, 3], W[:3, 2] / np.linalg.norm(W[:3, 2])

    def rim(self, n=48):
        st = self.sim.hoop_state(SIDE)
        c, nz = st["rim_center_world"], st["rim_normal_world"]
        a = np.cross(nz, [1, 0, 0]) if abs(nz[0]) < .9 else np.cross(nz, [0, 1, 0]); a /= np.linalg.norm(a); b = np.cross(nz, a)
        r = st["rim_outer_diameter_m"] / 2; t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return c, c + r * (np.outer(np.cos(t), a) + np.outer(np.sin(t), b))

    def ids(self, cam, only=None):
        lo = cam.with_resolution(*LOW)
        return self.r.render_ids(lo, LOW[0], LOW[1], lo.K, only=only)


def inside(uv, cam, m=4.0):
    return bool(np.all((uv[:, 0] >= m) & (uv[:, 0] <= cam.width - 1 - m) & (uv[:, 1] >= m) & (uv[:, 1] <= cam.height - 1 - m)))


def evaluate(rig, cam, cfgs):
    rows, amod_rim, amod_mk = [], {}, {}
    for s, yaw, cs, ball in cfgs:
        rig.pose(s, yaw, cs, ball)
        corners, mc, n = rig.marker_world()
        uv, z = cam.project(corners)
        sides = np.linalg.norm(np.roll(uv, -1, 0) - uv, axis=1)
        view = cam.position - mc; ang = float(np.degrees(np.arccos(np.clip(np.dot(n, view / np.linalg.norm(view)), -1, 1))))
        rc, ring = rig.rim(); ruv, rz = cam.project(ring)
        rim_w = float(np.ptp(ruv[:, 0])) if np.all(rz > 0) else 0.0
        ids = rig.ids(cam)
        if yaw not in amod_mk: amod_mk[yaw] = (rig.ids(cam, {MK}) == MK).sum()
        if s not in amod_rim: amod_rim[s] = (rig.ids(cam, {RIM}) == RIM).sum()
        mv = float((ids == MK).sum() / max(amod_mk[yaw], 1)); rv = float((ids == RIM).sum() / max(amod_rim[s], 1))
        m_in = bool(np.all(z > 0)) and inside(uv, cam); h_in = bool(np.all(rz > 0)) and inside(ruv, cam)
        m_ok = m_in and mv >= .98 and sides.min() >= MIN_SIDE_PX and ang <= MAX_ANGLE
        h_ok = h_in and rv >= .5 and rim_w >= MIN_RIM_PX
        rows.append(dict(hoop_s=s, yaw=yaw, cam=cs, ball=ball, marker_in_frame=m_in, marker_unoccluded=round(mv, 3), marker_min_side_px=round(float(sides.min()), 1),
                         marker_angle_deg=round(ang, 1), rim_in_frame=h_in, rim_unoccluded=round(rv, 3), rim_width_px=round(rim_w, 1),
                         marker_ok=bool(m_ok), hoop_ok=bool(h_ok), both=bool(m_ok and h_ok)))
    return rows


def margin(s):
    """smallest safety factor over the worst configuration: marker size, rim size and view angle each against its
    limit, capped at 2 (beyond twice the limit more is not better)"""
    m = [s["marker_min_side_px"] / MIN_SIDE_PX, s["rim_min_width_px"] / MIN_RIM_PX, (90 - s["marker_max_angle_deg"]) / (90 - MAX_ANGLE)]
    return round(float(min(min(m), 2.0)), 2)


def summarise(rows):
    f = lambda k: round(100 * np.mean([r[k] for r in rows]), 1)
    return dict(n=len(rows), both_pct=f("both"), hoop_pct=f("hoop_ok"), marker_pct=f("marker_ok"),
                marker_min_side_px=min(r["marker_min_side_px"] for r in rows), marker_max_angle_deg=max(r["marker_angle_deg"] for r in rows),
                marker_min_unoccluded=min(r["marker_unoccluded"] for r in rows), rim_min_width_px=min(r["rim_width_px"] for r in rows),
                rim_min_unoccluded=min(r["rim_unoccluded"] for r in rows), rim_mean_unoccluded=round(float(np.mean([r["rim_unoccluded"] for r in rows])), 3),
                fails=[{k: r[k] for k in ("hoop_s", "yaw", "cam", "ball", "marker_ok", "hoop_ok", "marker_unoccluded", "rim_unoccluded", "marker_angle_deg", "marker_min_side_px")}
                       for r in rows if not r["both"]][:12])


def marker_variants(rig, cam, cfg):
    """marker size 30/40/50 mm x tilt 0/20/35/50 deg, on the chosen camera: projected size, angle, and real detection
    by cv2.aruco on noisy webcam renders.  The plate is re-posed in the sim by rotating the marker about its low edge."""
    from simulation.camera import SimulatedCamera
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, rig.mk["dictionary"])), cv2.aruco.DetectorParameters())
    node = rig.r.nodes[f"mech_marker_{SIDE}"]; M0 = np.asarray(node.local.matrix, float).copy()
    sc = SimulatedCamera(ROOT / "configs" / "camera.yaml", sim=rig.sim, mode="external", overrides={"pose": cfg["pose"]}, ground_truth=False)
    tilt0 = rig.mk["tilt_deg"]; s0 = rig.mk["size_m"]; out = []
    rig.r.set_visible(f"mech_marker_deck_{SIDE}", False)      # the printed deck is drawn at one tilt only: compare the marker alone
    for size_mm, tilt in itertools.product((30, 40, 50), (0, 20, 35, 50)):
        k = size_mm / 1000 / s0; d = np.radians(tilt - tilt0); hq = (size_mm / 1000) / 2 + rig.mk["quiet_m"]
        # rotate about the plate's low edge (marker frame: y = -hq), then scale the printed square
        Tm = np.eye(4); Tm[1, 3] = -hq; Ti = np.eye(4); Ti[1, 3] = hq
        R = np.eye(4); R[1, 1], R[1, 2], R[2, 1], R[2, 2] = np.cos(d), -np.sin(d), np.sin(d), np.cos(d)   # about marker x (v): + tilts the face toward +x
        Rv = Tm @ R @ Ti; S = np.diag([k, k, 1, 1])
        node.local.matrix = M0 @ Rv @ S
        hits = []; sides = []; angs = []
        for yaw, cs in itertools.product((-35.55, -15, 0, 15, 35.55), ("parked", "full press")):
            rig.pose(0.0, yaw, cs, True)
            corners, mc, n = rig.marker_world()
            uv, _ = cam.project(corners); sides.append(np.linalg.norm(np.roll(uv, -1, 0) - uv, axis=1).min())
            v = cam.position - mc; angs.append(np.degrees(np.arccos(np.dot(n, v / np.linalg.norm(v)))))
            ok, img = sc.read()
            c, ids, _ = det.detectMarkers(img)
            hits.append(ids is not None and int(rig.mk["id"]) in ids.ravel().tolist())
        out.append(dict(size_mm=size_mm, tilt_deg=tilt, footprint_mm=size_mm + 2 * rig.mk["quiet_m"] * 1000, detected_pct=round(100 * np.mean(hits), 1),
                        min_side_px=round(float(min(sides)), 1), min_cell_px=round(float(min(sides)) / 6, 2), max_angle_deg=round(float(max(angs)), 1)))
        print(f"  marker {size_mm} mm tilt {tilt:2d}: detected {out[-1]['detected_pct']:5.1f} %  min side {out[-1]['min_side_px']:5.1f} px  max angle {out[-1]['max_angle_deg']:.0f}", flush=True)
    node.local.matrix = M0; rig.r.set_visible(f"mech_marker_deck_{SIDE}", True)
    return out


def render_views(rig, cam, cfg, rows):
    """webcam images of the chosen pose with overlays: projected marker corners (green, numbered), detected marker
    (red, from cv2.aruco on the noisy image), projected rim outline and its box (yellow)"""
    from simulation.camera import SimulatedCamera
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, rig.mk["dictionary"])), cv2.aruco.DetectorParameters())
    sc = SimulatedCamera(ROOT / "configs" / "camera.yaml", sim=rig.sim, mode="external", overrides={"pose": cfg["pose"]}, ground_truth=False)
    # which hoop end shows on the image's left?
    rig.pose(-0.044, 0, "parked"); lft = cam.project(rig.rim()[0][None])[0][0, 0]; rig.pose(0.044, 0, "parked"); rgt = cam.project(rig.rim()[0][None])[0][0, 0]
    sL, sR = (-0.044, 0.044) if lft < rgt else (0.044, -0.044)
    rig.pose(0, -35.55, "parked"); yl = cam.project(rig.marker_world()[1][None])[0][0, 0]; rig.pose(0, 35.55, "parked"); yr = cam.project(rig.marker_world()[1][None])[0][0, 0]
    yL, yR = (-35.55, 35.55) if yl < yr else (35.55, -35.55)
    worst = min(rows, key=lambda r: min(r["marker_min_side_px"] / MIN_SIDE_PX, r["rim_unoccluded"] / .5, (90 - r["marker_angle_deg"]) / (90 - MAX_ANGLE), r["marker_unoccluded"] / .98))
    views = {"centred": (0, 0, "parked", True), "hoop max left": (sL, 0, "parked", True), "hoop max right": (sR, 0, "parked", True),
             "yaw max left": (0, yL, "parked", True), "yaw max right": (0, yR, "parked", True),
             "worst combined": (worst["hoop_s"], worst["yaw"], worst["cam"], worst["ball"])}
    out, tiles = {}, []
    for name, (s, yaw, cs, ball) in views.items():
        rig.pose(s, yaw, cs, ball); ok, img = sc.read(); g = img.copy()
        corners, _, _ = rig.marker_world(); uv, _ = cam.project(corners)
        cv2.polylines(g, [np.round(uv * 4).astype(np.int32)], True, (0, 220, 0), 2, cv2.LINE_AA, shift=2)
        for i, q in enumerate(uv): cv2.putText(g, str(i), tuple(int(v) + 4 for v in q), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 220, 0), 1, cv2.LINE_AA)
        c, ids, _ = det.detectMarkers(img); found = ids is not None and int(rig.mk["id"]) in ids.ravel().tolist()
        if found: cv2.polylines(g, [np.round(c[list(ids.ravel()).index(int(rig.mk["id"]))][0] * 4).astype(np.int32)], True, (0, 0, 255), 1, cv2.LINE_AA, shift=2)
        rc, ring = rig.rim(); ruv, _ = cam.project(ring)
        cv2.polylines(g, [np.round(ruv * 4).astype(np.int32)], True, (0, 230, 255), 2, cv2.LINE_AA, shift=2)
        x0, y0 = ruv.min(0) - 6; x1, y1 = ruv.max(0) + 6; cv2.rectangle(g, (int(x0), int(y0)), (int(x1), int(y1)), (0, 230, 255), 1)
        side = float(np.linalg.norm(np.roll(uv, -1, 0) - uv, axis=1).min())
        lab = f"{name}: hoop {s*1000:+.0f} mm, yaw {yaw:+.1f}, cam {cs}, ball {'in cup' if ball else 'none'} | marker {'DETECTED' if found else 'not detected'}, side {side:.0f} px"
        cv2.rectangle(g, (0, 0), (g.shape[1], 30), (0, 0, 0), -1); cv2.putText(g, lab, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
        fn = OUT / f"view_{name.replace(' ', '_')}.png"; cv2.imwrite(str(fn), g); tiles.append(cv2.resize(g, (640, 360)))
        out[name] = dict(hoop_s=s, yaw=yaw, cam=cs, ball=ball, marker_detected=found, marker_min_side_px=round(side, 1), file=fn.name)
    cv2.imwrite(str(OUT / "webcam_views.png"), np.vstack([np.hstack(tiles[i:i + 3]) for i in (0, 3)]))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rig = Rig(); t0 = time.time()
    rig.pose(0.0, 0.0, "parked", True)
    H, _ = rig.rim(); _, M, _ = rig.marker_world()
    yaws = [-35.55, 0, 35.55] if a.quick else YAWS
    cams = ["parked", "full press"] if a.quick else list(rig.cams)
    cfgs = list(itertools.product(HOOP_S, yaws, cams, (True, False)))
    res = {}
    for name, (pos, tgt) in candidates(H, M).items():
        cam, cfg = cam_for(rig.base_cfg, pos, tgt)
        rows = evaluate(rig, cam, cfgs); s = summarise(rows)
        res[name] = dict(position=[round(float(v), 3) for v in pos], target=[round(float(v), 3) for v in tgt], summary=s, rows=rows)
        print(f"{name:34s} both {s['both_pct']:5.1f} %  hoop {s['hoop_pct']:5.1f}  marker {s['marker_pct']:5.1f}  "
              f"marker side >= {s['marker_min_side_px']:5.1f} px  angle <= {s['marker_max_angle_deg']:4.0f}  rim >= {s['rim_min_width_px']:4.0f} px  ({time.time()-t0:.0f} s)", flush=True)
    for k in res: res[k]["summary"]["margin"] = margin(res[k]["summary"])
    # 1) both visible in the most configurations, 2) the largest worst-case margin, 3) the lowest mount (steadier, easier to clamp)
    rank = sorted(res, key=lambda k: (-res[k]["summary"]["both_pct"], -res[k]["summary"]["margin"], res[k]["position"][2]))
    best = rank[0]
    cam, cfg = cam_for(rig.base_cfg, res[best]["position"], res[best]["target"])
    variants = [] if a.quick else marker_variants(rig, cam, cfg)
    views = render_views(rig, cam, cfg, res[best]["rows"])
    rep = dict(generated_by="scripts/camera_study.py", intrinsics=cam.describe() | {"T_cam_world": None, "T_world_cam": None},
               criteria=dict(marker=f"in frame (4 px margin), >= 98 % unoccluded, every side >= {MIN_SIDE_PX} px, view angle <= {MAX_ANGLE} deg",
                             hoop=f"rim in frame, >= 50 % unoccluded, >= {MIN_RIM_PX} px wide"),
               configurations=dict(hoop_s_m=HOOP_S, yaw_deg=yaws, cam=cams, cam_deg={k: round(v, 1) for k, v in rig.cams.items()}, ball_in_cup=[True, False], count=len(cfgs)),
               ranking=rank, best=best, views=views, candidates={k: {kk: v for kk, v in r.items() if kk != "rows"} for k, r in res.items()}, marker_variants=variants)
    (OUT / "camera_study.json").write_text(json.dumps(rep, indent=1, default=float))
    (OUT / "camera_study_rows.json").write_text(json.dumps({k: r["rows"] for k, r in res.items()}, default=float))
    print("best:", best)


if __name__ == "__main__":
    main()
