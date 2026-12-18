import numpy as np
import pytest

from simulation.motion import HoopMotion, hoop_replay
from simulation.config import CONFIG_DIR, load_yaml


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
    assert s.min() >= m.center - half - 1e-9 and s.max() <= m.center + half + 1e-9
    assert s.min() == pytest.approx(-0.027, abs=1e-5)
    assert s.max() == pytest.approx(0.038, abs=1e-4)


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


def test_measured_cam_direction_rebound_and_wrap(cfg):
    m = HoopMotion(cfg)
    assert m.period == pytest.approx(2.831)
    assert m.position(0) == pytest.approx(m.home_position())
    assert m.state(.35)["direction"] == -1
    assert m.state(1.23)["velocity_mps"] > .45
    assert m.position(1.306) > m.position(1.5) + .003
    assert m.position(2.25) == pytest.approx(.003, abs=.001)
    assert m.state(2.5)["direction"] == 1
    assert m.state(m.period)["direction"] == 0
    flipped = HoopMotion(dict(cfg, home_side="left", travel_m=m.travel / 2))
    for t in np.linspace(0, m.period, 100):
        assert m.position(t + m.period) == pytest.approx(m.position(t))
        assert flipped.position(t) - m.center == pytest.approx((m.center - m.position(t)) / 2)


@pytest.mark.parametrize("clip,frames,phase", [("1032", 550, -.544), ("1033", 877, .085)])
def test_cam_matches_recordings_and_exact_replay(cfg, clip, frames, phase):
    # one start-time adjustment per recording, with no per-stroke retiming.
    t, observed = np.loadtxt(CONFIG_DIR / "hoop" / f"IMG_{clip}.csv", delimiter=",", skiprows=1).T
    assert len(t) == frames
    np.testing.assert_allclose(t, np.arange(frames) / 30, atol=1e-8)
    m = HoopMotion(dict(cfg, time_offset_s=phase))
    fitted = np.array([m.position(x) for x in t])
    error_mm = 1000 * np.abs(fitted - observed)
    assert error_mm.mean() < 1.1
    assert np.percentile(error_mm, 95) < 3.3
    assert np.sqrt(np.mean(error_mm ** 2)) < 1.8
    replay = HoopMotion({**cfg, **hoop_replay(clip)})
    np.testing.assert_allclose([replay.position(x) for x in t], observed, atol=1e-10)
    between = np.array([replay.position(x) for x in (t[1:] + t[:-1]) / 2])
    assert np.all(between >= np.minimum(observed[:-1], observed[1:]) - 1e-10)
    assert np.all(between <= np.maximum(observed[:-1], observed[1:]) + 1e-10)
    assert replay.position(t[-1] + 1) == pytest.approx(observed[-1])
