import numpy as np
import pytest

from simulation.motion import HoopMotion
from simulation.config import load_yaml


@pytest.fixture
def cfg():
    return load_yaml("configs/hoop_motion.yaml")


def test_frame_rate_independent(cfg):
    m = HoopMotion(cfg)
    t = 3.7
    # the position is an analytic function of time: identical however we got there
    assert abs(m.position(t) - m.position(sum([t / 1000] * 1000))) < 1e-9


def test_within_travel(cfg):
    m = HoopMotion(cfg)
    _, s = m.sample(0, 20, 0.004)
    half = cfg["travel_m"] / 2
    assert s.min() >= -half - 1e-9 and s.max() <= half + 1e-9


@pytest.mark.parametrize("mode", ["cam_strokes", "random_strokes", "sinusoidal", "triangle", "constant_speed_bounce"])
def test_velocity_matches_position(cfg, mode):
    cfg = dict(cfg, mode=mode)
    m = HoopMotion(cfg)
    for t in np.linspace(0.13, 7.9, 25):
        st = m.state(t)
        fd = (m.position(t + 1e-3) - m.position(t - 1e-3)) / 2e-3
        assert st["velocity_mps"] == pytest.approx(fd, abs=0.02)


def test_random_strokes_seeded(cfg):
    a = HoopMotion(dict(cfg, mode="random_strokes", seed=3))
    b = HoopMotion(dict(cfg, mode="random_strokes", seed=3))
    c = HoopMotion(dict(cfg, mode="random_strokes", seed=4))
    ts = np.linspace(0, 30, 400)
    pa = [a.position(t) for t in ts]
    # query b out of order: stroke k depends only on (seed, k)
    pb = [b.position(t) for t in ts[::-1]][::-1]
    assert pa == pb
    assert pa != [c.position(t) for t in ts]


def test_period_and_speed_scale(cfg):
    m1 = HoopMotion(cfg)
    m2 = HoopMotion(dict(cfg, speed_scale=2.0))
    assert m2.period == pytest.approx(m1.period / 2)
    assert m2.position(0.4) == pytest.approx(m1.position(0.8))
