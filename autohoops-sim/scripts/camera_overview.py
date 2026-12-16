"""Where the webcam (configs/camera.yaml) sits relative to the game: two overview renders with the camera's
frustum, its sight lines to the red hoop and to the launcher's ArUco marker, and the ball's path direction.

    .venv/bin/python scripts/camera_overview.py   # -> outputs/camera_study/placement_overview.png
"""
from __future__ import annotations
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np
import cv2
from simulation.sim import Simulation
from simulation.camera import SimulatedCamera
from simulation.camera_model import CameraModel
from simulation.config import load_yaml

OUT = ROOT / "outputs" / "camera_study"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = Simulation(overrides={"product": {"mechanism": {"enabled": True}, "balls": {"in_cup": ["red"]}}})
    web = CameraModel.from_config(load_yaml(ROOT / "configs" / "camera.yaml"))
    W, H = web.width, web.height
    rays = web.undistort_pixels(np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float))
    far = [web.position + web.R_wc @ (np.array([x, y, 1.0]) * .32) for x, y in rays]
    rim = sim.hoop_state("red")["rim_center_world"]
    mk = np.asarray(sim.renderer.nodes["mech_marker_red"].world.matrix, float)[:3, 3]
    tiles = []
    for name, pos, tgt in (("oblique", [0.95, -0.85, 0.80], [0.32, 0.0, 0.16]), ("side", [0.30, -0.78, 0.26], [0.33, 0.0, 0.22])):
        cam = SimulatedCamera(ROOT / "configs" / "camera.yaml", sim=sim, mode="external", ground_truth=False,
                              overrides={"pose": {"mode": "look_at", "position": pos, "target": tgt}, "projection": {"mode": "fov", "diagonal_deg": 60},
                                         "distortion": {"enabled": False}, "sensor": {"noise": {"enabled": False}, "jpeg": {"enabled": False}}})
        ok, img = cam.read()
        P = lambda X: tuple(int(v) for v in np.round(cam.model.project(np.atleast_2d(X))[0][0]))
        c = P(web.position)
        for q in far: cv2.line(img, c, P(q), (40, 40, 220), 2, cv2.LINE_AA)
        for a, b in zip(far, far[1:] + far[:1]): cv2.line(img, P(a), P(b), (40, 40, 220), 2, cv2.LINE_AA)
        cv2.line(img, c, P(rim), (0, 200, 255), 1, cv2.LINE_AA); cv2.line(img, c, P(mk), (0, 180, 0), 1, cv2.LINE_AA)
        cv2.circle(img, c, 9, (40, 40, 220), -1)
        cv2.putText(img, "webcam", (c[0] + 12, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .8, (40, 40, 220), 2, cv2.LINE_AA)
        cv2.putText(img, f"webcam at x {web.position[0]:.2f}  y {web.position[1]:.2f}  z {web.position[2]:.2f} m (table z = 0); orange: to the rim, green: to the marker",
                    (14, 30), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(img, "the ball flies from the cup toward -x (left in the side view), away from the camera", (14, 56), cv2.FONT_HERSHEY_SIMPLEX, .6, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.append(img)
    cv2.imwrite(str(OUT / "placement_overview.png"), np.vstack(tiles))
    print("wrote", OUT / "placement_overview.png")


if __name__ == "__main__":
    main()
