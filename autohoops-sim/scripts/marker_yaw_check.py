"""Yaw of the red launcher from the ArUco marker in simulated webcam images, against the simulator's ground truth.

    .venv/bin/python scripts/marker_yaw_check.py        # -> outputs/marker_yaw/{report.json, yaw_check.png}

Frames (see fabrication/DESIGN_REVIEW.md, "Yaw feedback"):
  W  world          metres, table z = 0, tower centre at the origin, +x toward the red player, +z up
  B  launcher base  table-fixed, origin on the yaw axis at the skirt foot, axes parallel to W (red side)
  T  turntable      B rotated about its z axis by the yaw angle (positive = CCW seen from above)
  M  marker         origin at the centre of the black square, x = image right, y = up the slope, z = out of the face
                    (OpenCV's ArUco convention); fixed in T by the CAD transform  T_T_M  (mechanism.json "marker")
  C  camera         OpenCV: x right, y down, z forward
solvePnP gives  R_C_M, t_C_M.  Because M is rigid on T, the yaw is a rotation about one fixed axis:
  method A (camera extrinsics known):  R_B_T = R_W_B^T  R_W_C  R_C_M  R_T_M^T;   yaw = atan2(R_B_T[1,0], R_B_T[0,0])
  method B (zero-yaw reference only):  R_rel = R_C_M(0)^T R_C_M(yaw) is a rotation by yaw about a_M = R_T_M^T z_T,
                                       so yaw = rotvec(R_rel) . a_M.  Needs no extrinsics: one frame at commanded yaw 0.
  method C (extrinsics known, position only): p_B = T_W_B^-1 (R_W_C t_C_M + c_W);  yaw = atan2(p_B) - atan2(c_T)
                                       where c_T is the marker centre in T (CAD).  Uses where the marker is, not how it
                                       is turned.  Kept for comparison: in practice it is the worst of the three, because PnP depth
                                       errors (and any focal-length error) move the centre along the viewing ray.
Use method B: it needs only the CAD axis and one reference frame, and it was the most accurate here.
The raw in-image rotation of the marker is NOT the yaw (perspective, tilt and camera roll all enter it); it is
reported here only to show the difference."""
from __future__ import annotations
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import cv2
from simulation.sim import Simulation
from simulation.camera import SimulatedCamera
from simulation.product.mechanism import marker_frame

OUT = ROOT / "outputs" / "marker_yaw"
SIDE = "red"


def rotvec(R):
    v, _ = cv2.Rodrigues(R)
    return v.ravel()


def run(sim, cam, K, dist, yaws, cams=("parked", "full press")):
    L = sim.launchers[SIDE]; mk = sim.product.mechanism["marker"]; s = mk["size_m"]
    obj = np.array([[-s/2, s/2, 0], [s/2, s/2, 0], [s/2, -s/2, 0], [-s/2, -s/2, 0]], np.float32)
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, mk["dictionary"])), cv2.aruco.DetectorParameters())
    R_T_M = marker_frame(mk)[:3, :3]                        # from CAD: marker axes in the turntable frame
    a_M = R_T_M.T @ np.array([0, 0, 1.0])                   # yaw axis seen in the marker frame
    W_B = np.asarray(sim.renderer.nodes[f"launcher_{SIDE}"].world.matrix, float)
    R_W_C = cam.model.R_wc; c_W = cam.model.position       # extrinsics (from calibration in practice)
    c_T = np.array(mk["center"]); a0 = np.degrees(np.arctan2(c_T[1], c_T[0]))
    camdeg = {"parked": L.park, "full press": L.release - 0.5}
    rows, R0 = [], None
    for cs in cams:
        for yaw in yaws:
            sim.set_manual_position(0.0, SIDE); L.pose(yaw=float(np.clip(yaw, -L.yaw_limit, L.yaw_limit)), cam=camdeg[cs]); L.state.yaw_deg = float(yaw); sim.apply()
            ok, img = cam.read()
            c, ids, _ = det.detectMarkers(img)
            r = dict(cam=cs, yaw_true=float(yaw), detected=False)
            if ids is not None and int(mk["id"]) in ids.ravel().tolist():
                q = c[list(ids.ravel()).index(int(mk["id"]))][0].astype(np.float32)
                okp, rv, tv = cv2.solvePnP(obj, q, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                R_C_M, _ = cv2.Rodrigues(rv)
                R_B_T = W_B[:3, :3].T @ R_W_C @ R_C_M @ R_T_M.T
                yA = float(np.degrees(np.arctan2(R_B_T[1, 0], R_B_T[0, 0])))
                if R0 is None and cs == cams[0] and abs(yaw) < 1e-9: R0 = R_C_M
                yB = float(np.degrees(rotvec(R0.T @ R_C_M) @ a_M)) if R0 is not None else None
                pB = np.linalg.inv(W_B) @ np.r_[R_W_C @ tv.ravel() + c_W, 1.0]
                yC = float(np.degrees(np.arctan2(pB[1], pB[0])) - a0)
                r.update(yaw_C=yC, err_C=yC - yaw)
                top = q[1] - q[0]; img_ang = float(np.degrees(np.arctan2(top[1], top[0])))
                r.update(detected=True, yaw_A=yA, err_A=yA - yaw, yaw_B=yB, err_B=None if yB is None else yB - yaw, image_rotation_deg=img_ang,
                         marker_distance_m=float(np.linalg.norm(tv)))
            rows.append(r)
    return rows, R0


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}, "balls": {"in_cup": [SIDE]}}})
    cam = SimulatedCamera(ROOT / "configs" / "camera.yaml", sim=sim, mode="external", ground_truth=False)   # noisy webcam image
    yaws = list(np.round(np.r_[np.arange(-35, 35.1, 2.5), [-35.55, 35.55]], 2)); yaws = sorted(set(yaws), key=lambda v: (v != 0, v))  # yaw 0 first (reference)
    K, dist = cam.model.K, cam.model.dist
    rep = {}
    rows, _ = run(sim, cam, K, dist, yaws); rep["calibrated"] = rows
    Kb = K.copy(); Kb[0, 0] *= 1.03; Kb[1, 1] *= 1.03                                   # focal length off by 3 %
    rows_b, _ = run(sim, cam, Kb, dist, yaws, cams=("parked",)); rep["focal_3pct_off"] = rows_b
    rows_c, _ = run(sim, cam, K, np.zeros(5), yaws, cams=("parked",)); rep["distortion_ignored"] = rows_c

    def stats(rs, k):
        e = np.array([r[k] for r in rs if r["detected"] and r.get(k) is not None])
        return dict(n=int(len(e)), rms_deg=round(float(np.sqrt(np.mean(e**2))), 3), max_abs_deg=round(float(np.max(np.abs(e))), 3)) if len(e) else None
    summ = {name: dict(detected_pct=round(100 * np.mean([r["detected"] for r in rs]), 1), method_A=stats(rs, "err_A"), method_B=stats(rs, "err_B"), method_C=stats(rs, "err_C"))
            for name, rs in rep.items()}
    det = [r for r in rows if r["detected"]]
    ia = np.array([r["image_rotation_deg"] for r in det]); yt = np.array([r["yaw_true"] for r in det])
    summ["raw_image_rotation_vs_yaw"] = dict(slope=round(float(np.polyfit(yt, ia - ia[np.argmin(np.abs(yt))], 1)[0]), 3),
                                             max_dev_from_yaw_deg=round(float(np.max(np.abs((ia - ia[np.argmin(np.abs(yt))]) - yt))), 2))
    out = dict(generated_by="scripts/marker_yaw_check.py", camera=cam.model.describe() | {"T_cam_world": None}, marker=sim.product.mechanism["marker"], summary=summ, rows=rep)
    (OUT / "report.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in summ.items(): print(k, v)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
        for cs, mkr in (("parked", "o"), ("full press", "x")):
            d = [r for r in rows if r["detected"] and r["cam"] == cs]
            ax[0].plot([r["yaw_true"] for r in d], [r["err_A"] for r in d], mkr, label=f"A (extrinsics), cam {cs}")
            ax[0].plot([r["yaw_true"] for r in d], [r["err_B"] for r in d], mkr, mfc="none", label=f"B (zero-yaw ref), cam {cs}")
            ax[0].plot([r["yaw_true"] for r in d], [r["err_C"] for r in d], "^" if cs == "parked" else "v", ms=4, label=f"C (marker position), cam {cs}")
        d = [r for r in rows_b if r["detected"]]; ax[0].plot([r["yaw_true"] for r in d], [r["err_B"] for r in d], "s", ms=3, label="B, focal length 3 % off")
        ax[0].axhline(0, color="k", lw=.5); ax[0].set_xlabel("true yaw (deg)"); ax[0].set_ylabel("estimate - truth (deg)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        ax[0].set_title("Yaw from the ArUco marker (noisy 1280x720 webcam renders)")
        ax[1].plot(yt, ia - ia[np.argmin(np.abs(yt))], "o", label="raw in-image rotation of the marker"); ax[1].plot(yt, yt, "k--", lw=.8, label="true yaw")
        ax[1].set_xlabel("true yaw (deg)"); ax[1].set_ylabel("deg"); ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_title("Raw image rotation is not yaw")
        fig.tight_layout(); fig.savefig(OUT / "yaw_check.png", dpi=110)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
