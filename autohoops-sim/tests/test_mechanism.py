"""Servo mechanism: geometry stays in step with the CAD, kinematics, clearances and labels."""
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.config import load_yaml
from simulation.mechanism import LauncherMechanism
from simulation.product.mechanism import load_mechanism
from simulation.sim import Simulation

ON = {"product": {"mechanism": {"enabled": True}}}


@pytest.fixture(scope="module")
def mech():
    return load_mechanism()


def make(mech):
    return LauncherMechanism(mech, load_yaml("configs/product.yaml")["mechanism"])


def test_launcher_dimensions_match_the_cad(mech):
    P = Simulation(overrides=ON, with_renderer=False).product.params
    lc, g = P["launcher"], mech["game"]
    hk, hg, ar = lc["hooks"], lc["hinge"], lc["arm"]
    pairs = {
        "deck_z": P["base"]["rim_height"], "cup_floor_z": lc["cup_floor_z"], "pod_outer_radius": lc["pod_outer_radius"],
        "pod_inner_radius": lc["pod_inner_radius"], "pod_top_z": lc["pod_top_z"], "turntable_radius": lc["turntable_radius"],
        "court_edge_x": -P["base"]["court"]["end_from_launcher"], "hinge_x": hg["x"], "hinge_z": hg["z"],
        "arm_half_w": ar["half_width"], "arm_start_x": ar["start_x"], "arm_start_z": ar["start_z"], "arm_tip_x": ar["tip_x"],
        "arm_tip_z": ar["tip_z"], "cup_x": ar["cup_x"], "cup_r": ar["cup_radius"], "tab_half_w": ar["tab_half_width"],
        "tab_end_x": ar["tab_end_x"], "tab_top_z": ar["tab_top_z"], "tab_lip_z": ar["tab_lip_z"],
        "hook_outer_r": hk["outer_r"], "hook_inner_r": hk["inner_r"], "hook_protrusion": hk["protrusion"],
        "hook_half_angle_deg": hk["half_angle_deg"], "slot_half_angle_deg": hk["slot_half_angle_deg"]}
    off = {k: (v, g[k]) for k, v in pairs.items() if abs(v - g[k]) > 5e-5}
    assert not off, f"product.yaml and fabrication/parameters.json disagree: {off}"
    assert np.allclose(P["base"]["end_outline"], g["foot_outline"], atol=5e-5)
    assert lc["yaw_hard_stop_deg"] == pytest.approx(mech["yaw_hard_stop_deg"], abs=0.1)


def test_one_shot_presses_releases_and_resets(mech):
    m = make(mech)
    assert m.fire() and not m.fire()        # a second request mid-shot is ignored
    peak, drops_returning, folds = 0.0, [], []
    for _ in range(400):
        m.step(1 / 200)
        peak = max(peak, m.state.drop_m)
        if m.state.phase == "returning":
            drops_returning.append(m.state.drop_m)
            folds.append(m.state.fold_deg)
        if m.state.phase == "parked":
            break
    assert m.state.phase == "parked" and m.state.shots == 1
    assert 0.010 < peak < 0.0125            # the S12 nose at fz -2 (rev 3.3): about 11.2 mm
    assert max(drops_returning) == 0.0      # the return stroke must not press the lever
    assert max(folds) > 10                  # it gets past the tab by folding
    assert m.state.lever_deg == pytest.approx(0.0, abs=1e-4)


def test_yaw_and_firing_are_independent_and_yaw_is_limited(mech):
    m = make(mech)
    assert m.aim(80) == m.yaw_limit < mech["yaw_hard_stop_deg"]
    m.fire()
    for _ in range(400):
        m.step(1 / 200)
    assert m.state.yaw_deg == pytest.approx(m.yaw_limit) and m.state.shots == 1


def test_no_interference_in_the_scene():
    from scripts.check_mechanism import Checker
    ck = Checker()
    assert not ck.skipped
    for yaw, cam, ret in ck.cases():
        assert ck.overlaps(yaw, cam, ret) == [], (yaw, cam, ret)
    # the check has to be able to fail: hold the lever up and the nose must run into it
    m = ck.sim.launchers["red"]
    m._drop = m._drop * 0
    assert any("nose" in a and "arm" in b for a, b, _ in ck.overlaps(0, -10))


def test_adjusters_and_noses_change_the_shot(mech):
    m = make(mech)
    base = m.peak_m
    m.set_adjust({"fz": -3})
    assert m.peak_m > base + 0.0005 and m.usable         # lower servo presses further (fz -4 with S12 is past the ~12.4 mm hand-pressed travel)
    m.set_adjust({"fz": 4})
    assert m.peak_m < base - 0.002
    m.set_adjust({"fz": 0, "fx": 99})
    assert m.adjust["fx"] == mech["adjust"]["ranges"]["fx"][1]   # clipped to the printed slot
    m.set_adjust(dict(m.nominal), nose="S12")
    s = m.peak_m
    m.set_adjust(nose="M15")
    m15 = m.peak_m
    m.set_adjust(nose="L18")
    assert s < m15 < m.peak_m
    with pytest.raises(ValueError):
        m.set_adjust(nose="XL")


def test_adjusters_move_the_right_parts():
    sim = Simulation(overrides=ON)
    m = sim.launchers["red"]
    w = lambda n: np.array(sim.renderer.nodes[n].world.matrix)[:3, 3].copy()
    m.set_adjust({"fz": 0, "fx": 0, "yx": 0})            # measure from zero (the configured start is fz -2)
    sim.apply()
    cr, ga, pt = w("mech_cradle_red"), w("mech_gantry_red"), w("mech_portal_front_red")
    m.set_adjust({"fz": 5, "fx": 3, "yx": 4})
    sim.apply()
    assert np.allclose(w("mech_cradle_red") - cr, [0.003, 0, 0.005], atol=1e-6)
    assert np.allclose(w("mech_gantry_red") - ga, [0.003, 0, 0], atol=1e-6)
    assert np.allclose(w("mech_portal_front_red") - pt, [-0.004, 0, 0], atol=1e-6)   # frame moves, servo stays on the axis


def test_fitting_the_mechanism_lifts_the_hoop_and_its_label(mech):
    a, b = Simulation(), Simulation(overrides=ON)
    d = b.hoop_state("red")["rim_center_world"] - a.hoop_state("red")["rim_center_world"]
    assert np.allclose(d, [0, 0, mech["raise_m"]], atol=1e-9)
    n = b.renderer.nodes["hoop_red"].world.matrix
    assert np.allclose(n, b.carriage_to_world("red"), atol=1e-5)    # drawn where it is labelled
    assert not a.launchers and set(b.launchers) == {"red"}


def test_rendered_rim_matches_its_label_with_the_mechanism_fitted():
    from simulation.camera import SimulatedCamera
    from simulation.ground_truth import _bbox_from_mask
    from simulation.renderer import SEMANTIC_IDS
    sim = Simulation(overrides=ON)
    sim.set_time(0.4)
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="external", overrides={"distortion": {"enabled": False}})
    cam.read()
    plan = cam._render_plan()
    ids = sim.renderer.render_ids(cam.model, plan["width"], plan["height"], plan["K"], only={SEMANTIC_IDS["rim_red"]})
    b = _bbox_from_mask(ids == SEMANTIC_IDS["rim_red"])
    assert np.max(np.abs(np.array(b) - np.array(cam.ground_truth["hoops"]["red"]["bbox_rim_amodal"]))) <= 0.55


@pytest.fixture(scope="module")
def fitted():
    return Simulation(with_renderer=False, overrides=ON)


def test_preload_validates_cam_travel(mech):
    d = make(mech)
    for depth in (float("nan"), -1, 0, .1, .9, 1):
        assert not d.preload(depth)
        assert d.state.phase == "parked" and d.state.cam_deg == d.park
    d.set_adjust({"fz": -4})
    assert not d.usable and not d.preload(.6)


def test_aim_with_preload_and_complete_remaining_stroke(fitted):
    sim = fitted
    sim.reset()
    sim.set_shooting(True)
    sim.set_manual_position(0)
    d, shot = sim.launchers["red"], sim.shot
    full = shot.forecast_s
    assert d.preload(.60)
    sim.step(.1)
    assert d.state.phase == "preloading"
    assert shot.forecast_s is None and not d.preload(.6)
    assert not shot.release(sim.t)
    sim.step(.14)
    assert d.state.phase == "preloaded"
    assert d.state.lever_deg == pytest.approx(4.27, abs=.01)
    assert shot.forecast_s == pytest.approx(full - .24)
    assert d.release_delay_s == pytest.approx(.106667, abs=.000001)
    drop = d.state.drop_m
    for yaw in [8., -7., 0.]:
        d.aim(yaw)
        sim.step(.5)
        assert d.state.drop_m == drop and d.state.yaw_deg == yaw
        assert shot.phase(sim.t) == "loaded" and shot.attempts == d.state.shots == 0
        assert shot.position(sim.t) == pytest.approx(shot.seated_position(np.radians(d.state.lever_deg)))
        assert shot.position(sim.t)[2] < shot.cup[2]
    assert shot.release(sim.t)
    assert shot.fired_at == pytest.approx(sim.t + d.release_delay_s)
    sim.step(.100)
    assert d.state.shots == 0 and shot.phase(sim.t) == "pressing"
    sim.step(.010)
    assert d.state.shots == 1 and shot.phase(sim.t) == "in flight"
    assert not d.unload()
    sim.step(.5)
    assert (d.state.phase, shot.attempts, shot.makes) == ("parked", 1, 1)


@pytest.mark.parametrize("interrupt_at", ["preloading", "preloaded", "pressing"])
def test_unload_retraces_cam_without_releasing(fitted, interrupt_at):
    sim = fitted
    sim.reset()
    sim.set_shooting(True)
    d, shot = sim.launchers["red"], sim.shot
    assert d.preload(.6)
    sim.step(.2 if interrupt_at == "preloading" else .4)
    if interrupt_at == "pressing":
        assert shot.release(sim.t)
        sim.step(.08)
    assert d.state.phase == interrupt_at
    before = d.state.drop_m
    assert d.unload()
    assert not d.fire() and not d.preload(.6)
    sim.step(.01)
    assert d.state.phase == "unloading" and d.state.fold_deg == 0.
    assert 0 < d.state.drop_m < before
    assert shot.phase(sim.t) == "loaded" and shot.forecast_s is None
    assert shot.position(sim.t)[2] < shot.cup[2]
    sim.step(1.)
    assert (d.state.phase, d.state.cam_deg, d.state.drop_m) == ("parked", d.park, 0.)
    assert shot.attempts == d.state.shots == shot.makes == 0
    assert shot.fired_at is None and shot.last_result is None
    assert d.preload(.6)


@pytest.mark.parametrize("dt", [1, 1 / 15, 1 / 120])
def test_rig_command_press_and_flight_share_one_clock(fitted, dt):
    sim = fitted
    sim.reset()
    sim.set_manual_position(0)
    sim.set_shooting(True)
    shot = sim.shot
    drive = sim.launchers["red"]
    delay = (drive.release - drive.park) / drive.rates["press"]
    assert shot.forecast_s == pytest.approx(delay + shot.flight_s)
    assert shot.forecast_s == pytest.approx(.7062, abs=.0001)
    assert shot.swivel_distances(0)[0] == pytest.approx(.230)
    assert shot.neutral_rim + shot.world_offset == pytest.approx(sim.hoop_state("red")["rim_center_world"])
    assert shot.cup[2] + shot.world_offset[2] == pytest.approx(.1063, abs=.0001)
    assert shot.drop == drive.peak_m
    assert shot.release(0, wind_up=True)
    assert not shot.release(0)
    assert shot.fired_at == pytest.approx(delay)
    assert shot.phase(.30) == "pressing"
    while sim.t < .95:
        sim.step(dt)
    assert (drive.state.phase, drive.state.shots) == ("parked", 1)
    assert (shot.attempts, shot.makes, shot.last_result) == (1, 1, "make")
    sim.step(1)
    assert shot.phase(sim.t) == "loaded"
    assert shot.release(sim.t)
    sim.step(.25)
    assert shot.position(sim.t)[2] < shot.cup[2]
    sim.set_time(0)
    assert drive.state.phase == "parked" and shot.attempts == 0


def test_yaw_is_sampled_at_cam_release_even_in_one_large_step(fitted):
    sim = fitted
    sim.reset()
    sim.set_shooting(True)
    drive = sim.launchers["red"]
    drive.pose(yaw=-30)
    drive.aim(30)
    expected_yaw = -30 + drive.release_delay_s * drive.rates["yaw"]
    assert drive.fire()
    sim.step(.55)
    assert drive.state.yaw_deg == 30
    assert sim.shot.yaw_deg == pytest.approx(expected_yaw)
    assert sim.shot.attempts == 1 and sim.shot.phase(sim.t) == "in flight"


def test_unusable_cams_do_not_launch_a_ball(fitted):
    sim = fitted
    sim.reset()
    sim.set_shooting(True)
    drive = sim.launchers["red"]
    try:
        for nose, adjust in (("L18", {}), ("S12", {"fx": -5}), ("S12", {"fx": 8}), ("S12", {"fz": -4})):
            drive.set_adjust({**drive.nominal, **adjust}, nose)
            sim.apply()
            assert not drive.usable and sim.shot.forecast_s is None
            assert not sim.shot.release(sim.t)
            sim.step(.8)
            assert sim.shot.attempts == 0 and drive.state.shots == 0
    finally:
        cfg = sim.product_cfg["mechanism"]
        drive.set_adjust(cfg["adjust"], cfg["nose"])
        sim.reset()


def test_rig_camera_sees_cup_and_waits_for_the_cam():
    from app.viewer import Viewer
    viewer = Viewer(size=(800, 600), offscreen=True, mechanism=True)
    try:
        viewer.start_practice()
        sim = viewer.sim
        viewer.set_auto_shooting(True)
        viewer.show_gt3d = False
        shot = sim.shot
        assert viewer.arc.local.position == pytest.approx(shot.world_offset)
        assert viewer.vision_pipeline.cfg["prediction"]["horizon_s"] == viewer.robot.station.yaw.follow.horizon
        sim.renderer.set_ball_position(None)
        for _ in range(4):
            viewer._capture()
            sim.step(1 / 30)
            sim.renderer.set_ball_position(None)
        assert shot.attempts == 0
        assert viewer.vision_state["launcher"]["ball_in_cup"] is False
        assert viewer.vision_state["ball"] is None
        sim.apply()
        for _ in range(75):
            viewer._capture()
            if shot.attempts:
                break
            sim.step(1 / 30)
        assert shot.attempts == viewer.robot.station.shots == 1
        assert {"rest", "preloading", "settling", "loaded", "firing"} <= viewer.robot.phases
        assert viewer.vision_state["launcher"]["ball_in_cup"] is True
        assert viewer.vision_state["launcher"]["preload_observed"]
        sim.step((shot.fired_at - sim.t) / 2)
        assert shot.phase(sim.t) == "pressing" and shot.drive.state.shots == 0
        rendered = sim.renderer.nodes["ball_00"].world.matrix[:3, 3]
        assert rendered == pytest.approx(shot.position(sim.t) + shot.world_offset, abs=1e-6)
        sim.step(.5)
        assert (shot.drive.state.shots, shot.makes, shot.attempts) == (1, 1, 1)
    finally:
        viewer.canvas.close()


def test_camera_observes_preload_through_yaw_and_unload(monkeypatch):
    from simulation.camera import SimulatedCamera
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "vision_detection"))
    from vision import VisionPipeline, rig_config

    sim = Simulation(overrides=ON)
    sim.set_shooting(True)
    d = sim.launchers["red"]
    camera = SimulatedCamera(sim=sim, mode="external", seed=23, ground_truth=False)
    pipeline = VisionPipeline(rig_config(simulated=True))

    def observe():
        sim.step(1 / camera.fps)
        ok, frame = camera.read()
        assert ok
        state, _ = pipeline.process(frame, camera.timestamp)
        assert state["rig"]["status"] == "tracked"
        assert state["launcher"]["ball_in_cup"] is True
        return state["launcher"]

    try:
        assert observe()["preload_observed"] is False
        assert d.preload(.6)
        while d.state.phase == "preloading":
            observe()
        for yaw in [10., -10., 0.]:
            d.aim(yaw)
            for _ in range(6):
                launcher = observe()
                assert launcher["preload_observed"] is True, (d.state.yaw_deg, launcher["lever_deg"])
            assert d.state.yaw_deg == yaw
        assert d.unload()
        while d.state.phase == "unloading":
            observe()
        launcher = observe()
        assert launcher["lever"] == "rest" and not launcher["preload_observed"]
        assert sim.shot.attempts == d.state.shots == 0
    finally:
        camera.release()


def test_three_tags_register_the_game_from_pixels_without_a_zero(monkeypatch):
    from simulation.camera import SimulatedCamera
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "vision_detection"))
    from check_rig import RigCheck
    from vision import VisionPipeline, rig_config

    sim = Simulation(overrides=ON)
    cam = SimulatedCamera(sim=sim, mode="external", seed=23,
                          ground_truth={"depth": False, "masks": False})
    cfg = rig_config(simulated=True)
    cfg["launcher"]["zero_corners_px"] = None
    pipeline = VisionPipeline(cfg)
    check = RigCheck(cfg)
    try:
        for yaw, offset in [(-30, .038), (0, 0.), (30, -.027)]:
            sim.set_manual_position(offset)
            sim.launchers["red"].pose(yaw=yaw)
            sim.apply()
            ok, frame = cam.read()
            assert ok
            pair = check.inspect(frame)
            assert pair["pair"] and pair["fit"] == "accepted"
            assert pair["rail_mm"] == pytest.approx(offset * 1000, abs=4)
            state, _ = pipeline.process(frame, cam.timestamp)
            rig = state["rig"]
            assert rig["status"] == "tracked"
            assert rig["yaw_deg"] == pytest.approx(yaw, abs=1.5)
            assert rig["hoop_offset_m"] == pytest.approx(offset, abs=.003)
            assert state["launcher"]["yaw_deg"] == state["launcher"]["marker_yaw_deg"]
            assert state["launcher"]["marker_yaw_deg"] == pytest.approx(yaw, abs=.75)
            markers = cam.ground_truth["markers"]
            assert {m["id"] for m in markers.values()} == {2, 6, 7}
            for m in markers.values():
                assert m["size_m"] == (.036 if m["id"] == 7 else .040)
                np.testing.assert_allclose(rig["corners_px"][str(m["id"])],
                                           m["corners_px_amodal"], atol=2.)
            rim = sim.hoop_state("red")["rim_center_world"]
            expected = cam.model.T_cam_world @ np.r_[rim, 1.]
            actual = np.array(rig["T_camera_base"]) @ rig["T_base_rim"]
            np.testing.assert_allclose(actual[:, 3], expected, atol=.006)
            sim.step(1 / cam.fps)
    finally:
        cam.release()


def test_rig_webcam_tracks_motion_and_release_without_state_input():
    from app.viewer import Viewer
    viewer = Viewer(offscreen=True, mechanism=True)
    try:
        viewer.start_practice()
        viewer.show_gt3d = False
        viewer.set_vision_tracking(True)
        assert viewer.preview_on
        sim, cam = viewer.sim, viewer.webcam
        drive = sim.launchers["red"]
        config = viewer.vision_pipeline.cfg["launcher"]
        marker = sim.product.mechanism["marker"]
        assert marker["size_m"] == config["size_m"] == .036
        assert marker["id"] == config["id"] == 7
        assert marker["size_m"] + 2 * marker["quiet_m"] == pytest.approx(.054)
        for yaw in (-30, 0, 30):
            drive.pose(yaw=yaw)
            sim.step(1 / cam.fps)
            viewer._capture()
            assert not cam.gt_enabled
            state = viewer.vision_state
            assert state["schema"] == 2
            assert state["launcher"]["yaw_deg"] == pytest.approx(yaw, abs=.75)
            assert state["launcher"]["ball_in_cup"] is True
            assert state["ball"]["observed"] and state["hoop"]["observed"]
            rim = cam.model.project(sim.hoop_state("red")["rim_center_world"])[0][0]
            assert [state["hoop"]["x_px"], state["hoop"]["y_px"]] == pytest.approx(rim, abs=3)

        drive.pose(yaw=0)
        assert sim.shot.release(sim.t)
        phases = []
        for _ in range(16):
            before = drive.state.shots
            sim.step(1 / cam.fps)
            viewer._capture()
            state = viewer.vision_state
            phases.append(state["launcher"]["lever"])
            assert (phases[-1] == "release") == (drive.state.shots > before)
            if sim.shot.phase(sim.t) == "in flight":
                assert state["launcher"]["ball_in_cup"] is False
        assert "press" in phases and phases.count("release") == 1
        assert phases[-1] == "rest" and state["ball"]["observed"]
        sim.step(1.1)
        viewer._capture()
        assert viewer.vision_state["launcher"]["ball_in_cup"] is True
    finally:
        viewer.canvas.close()
