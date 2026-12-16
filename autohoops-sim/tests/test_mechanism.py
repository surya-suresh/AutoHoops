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
    P = load_yaml("configs/product.yaml")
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
