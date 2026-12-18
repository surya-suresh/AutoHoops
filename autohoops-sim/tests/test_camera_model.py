import numpy as np
import pytest

from simulation.camera_model import CameraModel
from simulation.config import load_yaml


def make(cfg_over=None):
    cfg = load_yaml("configs/camera.yaml")
    for k, v in (cfg_over or {}).items():
        cfg[k] = v
    return CameraModel.from_config(cfg)


def test_fov_mode_matches_requested_diagonal():
    m = make({"projection": {"mode": "fov", "diagonal_deg": 78.0}, "distortion": {"enabled": False}})
    assert m.fov_deg()[2] == pytest.approx(78.0, abs=1e-6)


def test_focal_mm_mode_consistent():
    m = make({"projection": {"mode": "focal_mm", "focal_length_mm": 4.0, "sensor_width_mm": 4.8}})
    assert m.fx == pytest.approx(4.0 / 4.8 * m.width)
    assert m.describe()["focal_length_mm"] == pytest.approx(4.0)


def test_matrix_mode_scales_with_resolution():
    proj = {"mode": "matrix", "fx": 900, "fy": 902, "cx": 641.2, "cy": 358.9, "calibration_resolution": [1280, 720]}
    a = make({"projection": proj, "resolution": [1280, 720]})
    b = make({"projection": proj, "resolution": [640, 360]})
    assert b.fx == pytest.approx(a.fx / 2)
    # same normalised ray for corresponding pixels (pixel-corner scaling)
    assert (b.cx + 0.5) * 2 - 0.5 == pytest.approx(a.cx)


def test_undistort_roundtrip_subnanometre():
    m = make({"distortion": {"enabled": True, "coeffs": [-0.25, 0.08, 0.001, -0.0008, 0.01]}})
    u, v = np.meshgrid(np.linspace(0, m.width - 1, 40), np.linspace(0, m.height - 1, 30))
    uv = np.stack([u.ravel(), v.ravel()], 1)
    n = m.undistort_pixels(uv)
    Xw = np.c_[n, np.ones(len(n))] @ m.R_wc.T + m.position
    uv2, _ = m.project(Xw)
    assert np.abs(uv2 - uv).max() < 1e-6


def test_opengl_projection_reproduces_K():
    m = make({"distortion": {"enabled": False}, "projection": {"mode": "fov", "diagonal_deg": 70, "principal_offset_px": [12.0, -7.0]}})
    P = m.opengl_projection()
    rng = np.random.default_rng(0)
    Xc = np.c_[rng.uniform(-0.3, 0.3, 50), rng.uniform(-0.2, 0.2, 50), rng.uniform(0.3, 2.0, 50)]
    # in OpenGL eye space: x right, y up, z backwards
    Xe = np.c_[Xc[:, 0], -Xc[:, 1], -Xc[:, 2], np.ones(50)]
    clip = Xe @ P.T
    ndc = clip[:, :2] / clip[:, 3:4]
    u = (ndc[:, 0] + 1) / 2 * m.width - 0.5
    v = (1 - ndc[:, 1]) / 2 * m.height - 0.5
    uv_k = (Xc[:, :2] / Xc[:, 2:3]) * [m.fx, m.fy] + [m.cx, m.cy]
    assert np.abs(np.c_[u, v] - uv_k).max() < 1e-6


def test_with_resolution_preserves_rays():
    m = make()
    m2 = m.with_resolution(640, 360)
    X = np.array([[0.07, 0.01, 0.15]])
    uv1, _ = m.project(X, distort=False)
    uv2, _ = m2.project(X, distort=False)
    assert (uv2[0] + 0.5) * 2 - 0.5 == pytest.approx(uv1[0], abs=1e-9)


def test_pose_modes_agree():
    m = make()
    y, p, r = m.ypr
    m2 = make({"pose": {"mode": "ypr", "position": m.position.tolist(), "yaw_deg": y, "pitch_deg": p, "roll_deg": r}})
    assert np.allclose(m.R_wc, m2.R_wc, atol=1e-9)
    assert np.allclose(m.T_cam_world @ m.T_world_cam, np.eye(4), atol=1e-12)


def test_strong_barrel_render_plan_is_bounded():
    m = make({"projection": {"mode": "fov", "diagonal_deg": 120}, "distortion": {"enabled": True, "coeffs": [-0.35, 0.1, 0, 0, 0]}})
    plan = m.render_plan()
    assert plan["width"] <= 8192 and plan["height"] <= 8192


def test_project_matches_cv2_projectPoints():
    import cv2
    m = make({"distortion": {"enabled": True, "coeffs": [-0.2, 0.05, 0.001, -0.002, 0.01]}})
    X = np.random.default_rng(0).uniform([-0.3, -0.2, 0.0], [0.3, 0.2, 0.25], (200, 3))
    uv, _ = m.project(X)
    rvec, _ = cv2.Rodrigues(m.R_wc.T)
    uv2, _ = cv2.projectPoints(X, rvec, -m.R_wc.T @ m.position, m.K, m.dist)
    assert np.abs(uv - uv2.reshape(-1, 2)).max() < 1e-6
