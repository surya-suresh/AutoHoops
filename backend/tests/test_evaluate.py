from backend.aim.hoop import HoopFollow
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
from backend.config import load_config
from backend.collection.evaluate import audit, predict, radius, score


class ForecastTests(unittest.TestCase):
    def test_finite_sample_rank(self):
        self.assertEqual(radius(range(1985)), (1787., 1788))
        with self.assertRaises(ValueError):
            radius(range(8))

    def test_no_gap_fill_or_extrapolation(self):
        t = np.array([0., .04, .3, .34])
        a, n = score(t, t, t, .02)
        self.assertEqual(n, 2)
        np.testing.assert_allclose(a[:, 3], [20, 320])

    def test_future_does_not_change_history(self):
        t = np.arange(140)/30
        cycle = HoopFollow(load_config("physical")["prediction"]).cycle
        y = np.array([cycle.offset(v) for v in t])
        cfg = load_config("physical")["prediction"]
        a = predict(t, y, cfg, .23)
        b = predict(t[:100], y[:100], cfg, .23)
        self.assertTrue(np.isfinite(b).any())
        np.testing.assert_allclose(a[:100], b)

    def test_duplicate_run_rejected(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"run.csv"
            p.write_text("time_s,hoop_source,hoop_deg\n" +
                         "".join(f"{i/30},tag,0\n" for i in range(150)))
            with self.assertRaisesRegex(ValueError, "Repeated run"):
                audit([p], [p], load_config("physical")["prediction"], .23, p.parent)

    def test_display_bridge_follows_cycle_and_joins_both_ends(self):
        from backend.collection.plot import bridges
        cfg = load_config("physical")["prediction"]
        cycle = HoopFollow(cfg).cycle
        t = np.r_[np.arange(16)*.032, .72+np.arange(16)*.032]
        mm = cycle.offset(t+.6)*1000
        (grid,curve), = bridges(t,mm,dict(prediction=cfg,max_gap_s=.075))
        np.testing.assert_allclose(curve[[0,-1]],mm[[15,16]])
        np.testing.assert_allclose(curve,cycle.offset(grid+.6)*1000,atol=.01)

    def test_no_display_bridge_for_long_gap_or_poor_fit(self):
        from backend.collection.plot import bridges
        cfg = load_config("physical")["prediction"]
        cycle = HoopFollow(cfg).cycle
        settings = dict(prediction=cfg,max_gap_s=.075)
        t = np.r_[np.arange(16)*.032, .92+np.arange(16)*.032]
        self.assertFalse(list(bridges(t,cycle.offset(t)*1000,settings)))
        t[16:] -= .2
        self.assertFalse(list(bridges(t,35*(-1.)**np.arange(len(t)),settings)))
