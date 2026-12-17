import numpy as np
import pytest

from simulation.sim import Simulation


@pytest.fixture(scope="module")
def red_lane():
    return Simulation(with_renderer=False)


@pytest.fixture
def game(red_lane):
    red_lane.reset()
    red_lane.set_shooting(True)
    return red_lane


def test_scores_at_descending_crossing_between_frames(game):
    shot = game.shot
    assert shot.release(game.t)
    assert shot.trajectory(shot.flight_s)[2] == pytest.approx(shot.neutral_rim[2])
    assert shot.trajectory(shot.flight_s - 0.01)[2] > shot.neutral_rim[2]
    # Within the opening at crossing time, well outside it at frame end.
    assert abs(game.hoop_offset("red", shot.flight_s)) < shot.clearance
    assert abs(game.hoop_offset("red", 1.1)) > shot.clearance
    game.step(1.1)
    assert (shot.last_result, shot.makes, shot.attempts) == ("make", 1, 1)
    game.step(0.1)
    assert shot.makes == 1


def test_stopped_motor_miss_pause_reload_and_rewind(game):
    shot = game.shot
    game.stop_motor()  # At the far end of the sweep
    assert shot.release(game.t)
    game.pause()
    game.step(1)
    assert np.allclose(shot.position(game.t), shot.cup)
    assert shot.last_result is None
    game.resume()
    game.step(shot.flight_s)
    assert shot.last_result == "miss"
    assert not shot.release(game.t)
    game.step(shot.end_s - shot.flight_s + 0.01)
    assert shot.phase(game.t) == "reloading"
    assert shot.position(game.t) is None
    assert not shot.release(game.t)
    game.step(shot.reload_s)
    assert shot.release(game.t)
    game.set_time(0.0)
    assert (shot.phase(game.t), shot.attempts, shot.makes) == ("loaded", 0, 0)


def test_viewer_releases_from_rendered_observations():
    from app.viewer import Viewer

    viewer = Viewer(size=(800, 600), offscreen=True)
    viewer.set_auto_shooting(True)
    viewer.show_gt3d = False
    sim = viewer.sim
    shot = sim.shot
    try:
        viewer.playing = False
        sim.set_manual_position(0.0)
        for _ in range(4):
            viewer._capture()
            sim.single_step(0.05)
        assert shot.attempts == 0
        viewer.playing = True
        # With the neutral hoop and a missing ball, hold even after warm-up.
        sim.renderer.set_ball_position(None)
        viewer._capture()
        assert shot.attempts == 0
        for _ in range(15):
            sim.step(0.05)
            viewer._capture()
        assert not viewer.webcam.gt_enabled
        assert (shot.attempts, shot.makes) == (1, 1)

        sim.reset()  # Restore the moving hoop and rewind vision on the next frame.
        for _ in range(9):
            viewer._capture()
            sim.step(0.10)
        # The measured long sweep still leaves clearance at the 10 Hz release.
        assert (shot.attempts, shot.makes, shot.contact) == (1, 1, None)
        sim.reset()
        for _ in range(24):
            viewer._capture()
            sim.step(1 / 30)
        assert (shot.attempts, shot.makes) == (1, 1)

        # Keep the original 10 Hz rim-contact case as a custom faster stroke.
        sim.set_motion_config(dict(sim.motion_cfg, center_m=0, travel_m=.060, home_side="left",
                                   strokes=[dict(amplitude=1., out=.80, hold=.06, back=.16, dwell=.18)]))
        sim.reset()
        for _ in range(9):
            viewer._capture()
            sim.step(.10)
        assert (shot.attempts, shot.makes, shot.contact) == (1, 0, "rim")
        viewer.set_vision_tracking(False)
        assert sim.shot is None
        assert np.allclose(sim.renderer.nodes["ball_00"].local.position,
                           sim.product.part("ball_00").matrix[:3, 3])
    finally:
        viewer.canvas.close()


def test_reference_dimensions_time_and_energy(game):
    shot = game.shot
    assert shot.axis[0] - shot.neutral_rim[0] == pytest.approx(.230)
    assert shot.cup - shot.neutral_rim == pytest.approx([.2558, 0, -.1053], abs=5e-5)
    assert game.product.cup_centers["blue"] == pytest.approx(shot.cup * [-1, -1, 1])
    assert shot.clearance == pytest.approx(.012)
    assert shot.speed == pytest.approx(2.184, abs=.001)
    assert shot.flight_s == pytest.approx(.362, abs=.001)
    assert shot.apex[2] == pytest.approx(.282, abs=.001)
    assert shot.velocity[2] - shot.gravity * shot.flight_s < 0
    assert abs(shot.crossing[0] - shot.neutral_rim[0]) < .001
    # Conservation of mechanical energy in free flight.
    v = shot.velocity - [0, 0, shot.gravity * shot.flight_s]
    assert v @ v + 2 * shot.gravity * (shot.crossing[2] - shot.cup[2]) == pytest.approx(shot.speed**2)


def test_mass_scaling_and_fixed_force(game):
    shot = game.shot
    load = shot.ball_load()
    assert load["mass_g"] == 3.0
    assert load["kinetic_J"] == pytest.approx(.007152, abs=.000001)
    assert load["mean_force_N"] == pytest.approx(.835, abs=.001)
    assert load["work_J"] == pytest.approx(load["mean_force_N"] * shot.stroke)
    assert shot.energy_from_force(load["mean_force_N"]) == pytest.approx(1)
    assert shot.energy_from_force(load["mean_force_N"], mass_g=4) < 1
    double = shot.ball_load(mass_g=6)
    for field in ("kinetic_J", "work_J", "impulse_Ns", "mean_force_N"):
        assert double[field] == pytest.approx(2 * load[field])
    with pytest.raises(ValueError):
        shot.ball_load(mass_g=0)
    with pytest.raises(ValueError):
        shot.energy_from_force(.001)


def test_missing_mass_reports_per_gram(game, monkeypatch):
    monkeypatch.setitem(game.product_cfg["balls"], "mass_g", None)
    assert game.shot.ball_load()["per_gram"]
    with pytest.raises(ValueError):
        game.shot.energy_from_force(1)


def test_geometry_does_not_retarget_velocity(game):
    other = Simulation(with_renderer=False, overrides={
        "product": {"hoop": {"rim": {"top_z": .18, "clearance_to_board": .028}}}})
    other.set_shooting(True)
    assert other.shot.velocity == pytest.approx(game.shot.velocity)
    assert other.shot.flight_s < game.shot.flight_s
    other.set_manual_position(0)
    other.shot.release(0)
    other.step(.6)
    assert other.shot.last_result == "miss"


@pytest.mark.parametrize("energy, contact", [
    (.35, "court"), (.94, "rim"), (1, None), (1.03, "rim"), (1.06, "rim"), (1.15, "backboard")
])
def test_clean_pass_and_contacts_across_frame_rates(game, energy, contact):
    shot = game.shot
    try:
        for dt in (1.0, 1/15, 1/120):
            game.reset()
            game.set_manual_position(0)
            shot.configure(0, energy)
            shot.release(0)
            if energy == .35:
                assert shot.flight_s is None and shot.crossing is None
            if energy == 1.03:
                # Center fits at top plane, but the trailing surface clips the band.
                assert abs(shot.crossing[0] - shot.neutral_rim[0]) < shot.clearance
            while game.t < .6:
                game.step(dt)
            assert shot.contact == contact
            assert shot.last_result == ("make" if contact is None else "miss")
            assert shot.makes == int(contact is None)
    finally:
        shot.configure(0, 1)


def test_manual_press_rotates_loaded_cup_and_returns_to_release(game):
    shot = game.shot
    try:
        shot.configure(5, 1)
        assert shot.cup[1] > 0 and shot.velocity[1] < 0
        assert shot.release(0, wind_up=True)
        assert not shot.release(.1)
        game.step(shot.press_s)
        assert shot.phase(game.t) == "pressing"
        assert shot.cup[2] - shot.position(game.t)[2] == pytest.approx(shot.lift)
        assert 0 < shot.lift < shot.stroke < game.product_cfg["launcher"]["arm"]["max_drop"]
        game.step(shot.fired_at - game.t)
        assert shot.position(game.t) == pytest.approx(shot.cup)
        assert shot.lever_angle(game.t) == 0
    finally:
        shot.configure(0, 1)


def test_timing_against_observations(game):
    from scripts.check_launch import observations
    data = np.array(list(observations()))
    assert len(data) == 30
    assert np.median(data[:, 1]) == pytest.approx(.361, abs=.001)
    assert np.mean(np.abs(data[20:, 1] - game.shot.flight_s)) < .007


def test_swivel_distance_is_horizontal_and_independent_of_yaw(game):
    shot = game.shot
    game.set_manual_position(.0275)
    rim = game.hoop_state("red")["rim_center_world"]
    assert rim[2] == pytest.approx(.170)
    assert np.linalg.norm((shot.axis - rim)[:2]) == pytest.approx(.23164, abs=.00001)
    assert shot.swivel_distances(0) == pytest.approx((.230, .230))
    for offset in (.0275, -.0275):
        assert shot.swivel_distances(offset) == pytest.approx((.230, .23164), abs=.00001)
    assert game.product_cfg["tower"]["height"] == pytest.approx(.2275)
    hp = game.product_cfg["hoop"]
    assert hp["board_height"] + hp["board_bottom_z"] == pytest.approx(.230)
    try:
        shot.configure(-7, 1)
        assert shot.axis[0] - rim[0] == pytest.approx(.230)
        assert shot.swivel_distances(.0275) == pytest.approx((.230, .23164), abs=.00001)
        assert shot.cup[0] - rim[0] < .2558
    finally:
        shot.configure(0, 1)
