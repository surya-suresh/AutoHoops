import numpy as np
import pytest

from simulation.camera import SimulatedCamera


def test_mirror_coupling_world(sim):
    sim.set_time(0.5)
    r, b = sim.hoop_state("red"), sim.hoop_state("blue")
    assert r["offset_m"] == pytest.approx(b["offset_m"])
    # blue lane = red lane rotated 180 deg about Z
    assert b["rim_center_world"][0] == pytest.approx(-r["rim_center_world"][0])
    assert b["rim_center_world"][1] == pytest.approx(-r["rim_center_world"][1])


def test_stop_start_is_continuous(sim):
    sim.reset()
    sim.step(0.3)
    s0 = sim.hoop_offset("red")
    sim.stop_motor()
    for _ in range(10):
        sim.step(0.05)
    assert sim.hoop_offset("red") == s0
    sim.start_motor()
    sim.step(1e-4)
    assert abs(sim.hoop_offset("red") - s0) < 1e-4
    sim.reset()


def test_deterministic_frames_and_labels(sim):
    a = SimulatedCamera("configs/camera.yaml", sim=sim, seed=11)
    fa = [a.read()[1] for _ in range(4)]
    ga = a.ground_truth
    b = SimulatedCamera("configs/camera.yaml", sim=sim, seed=11)
    fb = [b.read()[1] for _ in range(4)]
    gb = b.ground_truth
    assert all(np.array_equal(x, y) for x, y in zip(fa, fb))
    assert ga["hoop"]["rim_center_image"] == gb["hoop"]["rim_center_image"]
    assert np.array_equal(ga["masks"]["semantic"], gb["masks"]["semantic"])
    c = SimulatedCamera("configs/camera.yaml", sim=sim, seed=12)
    fc = [c.read()[1] for _ in range(4)]
    assert not np.array_equal(fa[-1], fc[-1])   # different noise seed


def test_videocapture_api(sim):
    import cv2
    cam = SimulatedCamera("configs/camera.yaml", sim=sim)
    assert cam.isOpened()
    ok, f = cam.read()
    assert ok and f.shape == (720, 1280, 3) and f.dtype == np.uint8
    assert cam.get(cv2.CAP_PROP_FRAME_WIDTH) == 1280
    assert cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    ok, f = cam.read()
    assert f.shape == (360, 640, 3)
    t1 = cam.timestamp
    cam.read()
    assert cam.timestamp - t1 == pytest.approx(1 / 30)
    cam.release()
    assert not cam.isOpened()


def test_blue_hoop_hidden_from_red_player_view(sim):
    sim.set_time(0.5)
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="external")
    cam.read()
    gt = cam.ground_truth
    assert gt["hoops"]["red"]["rim_visible_fraction"] > 0.8
    assert gt["hoops"]["blue"]["visibility"] == "occluded"


def test_camera_pose_recording_and_export(sim, tmp_path):
    camera = SimulatedCamera(sim=sim, seed=11)
    camera.set_pose([.53, -.22, .54], target=[.225, .01, .165])
    video = tmp_path / "rig.mp4"
    camera.start_recording(video)
    try:
        assert camera.read()[0]
    finally:
        camera.stop_recording()
    assert video.stat().st_size > 0
    assert len(video.with_suffix(".jsonl").read_text().splitlines()) == 1
    out = camera.export_sequence(tmp_path / "sequence", 1, depth=True)
    for folder in ("images", "masks", "depth"):
        assert len(list((out / folder).glob("*.png"))) == 1


def test_label_pass_restores_scene_on_render_failure(sim):
    from unittest.mock import Mock
    import pygfx as gfx

    renderer = sim.renderer
    meshes = [(obj, obj.material, obj.visible) for obj in renderer.nodes.values() if isinstance(obj, gfx.Mesh)]
    target = Mock()
    target.render.side_effect = RuntimeError("render failed")
    with pytest.raises(RuntimeError, match="render failed"):
        renderer._render_labels(target, None, only={1, 2})
    assert all(obj.material is material and obj.visible == visible for obj, material, visible in meshes)
