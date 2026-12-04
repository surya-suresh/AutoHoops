"""Rendered pixels vs analytic ground truth (see scripts/validate_projection.py for the full sweep)."""
import numpy as np
import cv2
import pytest

from simulation.camera import SimulatedCamera
from simulation.renderer import SEMANTIC_IDS
from simulation.ground_truth import _bbox_from_mask


@pytest.mark.parametrize("over,tol", [({"distortion": {"enabled": False}}, 0.55),
                                      ({"distortion": {"enabled": True, "coeffs": [-0.3, 0.1, 0.001, 0, 0]}}, 1.5)])
def test_rim_mask_matches_projection(sim, over, tol):
    sim.set_time(0.4)
    cam = SimulatedCamera("configs/camera.yaml", sim=sim, mode="external", overrides=over)
    cam.read()
    gt = cam.ground_truth["hoops"]["red"]
    plan = cam._render_plan()
    ids = sim.renderer.render_ids(cam.model, plan["width"], plan["height"], plan["K"], only={SEMANTIC_IDS["rim_red"]})
    if plan["map1"] is not None:
        ids = cv2.remap(ids, plan["map1"], plan["map2"], cv2.INTER_NEAREST)
    b = _bbox_from_mask(ids == SEMANTIC_IDS["rim_red"])
    assert np.max(np.abs(np.array(b) - np.array(gt["bbox_rim_amodal"]))) <= tol
