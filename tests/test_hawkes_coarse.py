from importlib.util import find_spec
import unittest

import numpy as np
from scipy.optimize import check_grad

from hawkes_tools.hawkes import HawkesCoarse, session_events
from hawkes_tools.hawkes.coarse import _edge_loss, _kernel


class TestHawkesCoarse(unittest.TestCase):
    def test_shared_against_original_two_session_profile(self):
        rng = np.random.default_rng(392)
        x = rng.binomial(1, .08, (550, 2, 2)).astype(float)
        x[2:, 1, 0] = np.maximum(x[2:, 1, 0], x[:-2, 0, 1] * rng.binomial(1, .52, 548))
        t, i, s = np.indices(x.shape)
        anchors = np.maximum(0, t - s)
        model = HawkesCoarse().fit(x, anchors=anchors)
        # Frozen independent reference from fit_shared on this synthetic fixture.
        np.testing.assert_allclose(model.retention_, .6262112316, atol=3e-5)
        np.testing.assert_allclose(model.adjacency_, [[.14170028, .05670260], [.19947414, 0]], atol=2e-5)
        np.testing.assert_allclose(model.baseline_, [[.05795855, .04831913], [.08764959, .07028814]], atol=2e-6)
        np.testing.assert_allclose(model.kernel_.sum(axis=-1), model.adjacency_)
        pred = model.predict(x, anchors=anchors)
        self.assertTrue(np.isnan(pred[20, :, 1]).all())
        expected = model.baseline_[1, 1] + np.sum(
            model.kernel_[1] * x[20:40][::-1].sum(2).T / 2)
        self.assertAlmostEqual(expected, pred[41, 1, 1])
        np.testing.assert_allclose(np.nanmean(model.relative_excess(x, anchors=anchors), axis=0),
                                   0, atol=1e-12)

    def test_unobserved_first_lag_cannot_create_an_edge_at_zero_retention(self):
        x = np.array([1, 0, 1, 2, 0, 0, 3, 0, 2])[:, None]
        mask = np.arange(len(x)) % 3 == 2
        fit = HawkesCoarse(2, decay=0).fit(x, mask=mask)
        self.assertEqual(fit.adjacency_[0, 0], 0.)
        self.assertTrue(np.isnan(fit.half_life_[0, 0]))
        np.testing.assert_allclose(fit.predict(x)[2:], 1.)

    def test_shared_refines_the_first_and_last_grid_intervals(self):
        # Select only the third bin of each triple. The exact optimum
        # fits every target with a unit intercept and two known lag masses.
        for first, second in [(10, 1), (50, 49), (10, 0), (10, 10)]:
            with self.subTest(first=first, second=second):
                x = np.array([[j, i, 1 + first*i + second*j]
                              for i in range(3) for j in range(3)]).reshape(-1, 1)
                mask = np.arange(len(x)) % 3 == 2
                model = HawkesCoarse(history=2).fit(x, mask=mask)
                np.testing.assert_allclose(model.retention_, second/first, atol=1e-5)
                np.testing.assert_allclose(model.predict(x)[mask], x[mask], atol=2e-4)

    @unittest.skipUnless(find_spec("pandas"), "requires pandas")
    def test_labeled_inputs_preserve_time_and_node_order(self):
        import pandas as pd

        x = pd.DataFrame(np.arange(30).reshape(15, 2) % 3 + 1, columns=["a", "b"])
        model = HawkesCoarse(history=2, decay=.5).fit(x)
        np.testing.assert_allclose(model.predict(x), model.predict(x.to_numpy()))
        with self.assertRaisesRegex(ValueError, "training order"):
            model.predict(x.iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "increasing"):
            model.fit(x.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "nodes"):
            session_events(x, x.iloc[:, ::-1])
        with self.assertRaisesRegex(ValueError, "bins"):
            session_events(x, x.iloc[::-1])
        with self.assertRaisesRegex(ValueError, "bins"):
            model.fit(x, mask=x.iloc[::-1, 0] > 0)
        with self.assertRaisesRegex(ValueError, "nodes"):
            model.predict(x, anchors=x.iloc[:, ::-1])

    def test_missing_and_closed_sessions_and_excluded_future(self):
        x = np.random.default_rng(7).poisson(.35, (120, 2)).astype(float)
        mask = np.arange(len(x)) < 80
        m = HawkesCoarse(4, decay=.5).fit(x, mask=mask)
        self.assertEqual(HawkesCoarse(**m.get_params()).decay, .5)
        control = m.predict(x)
        x[80:] += 2
        np.testing.assert_allclose(m.predict(x)[:81], control[:81])
        other = HawkesCoarse(4, decay=.5).fit(x, mask=mask)
        np.testing.assert_allclose(m.stationary_intensity_, other.stationary_intensity_)
        x[20, 1] = np.nan
        p = m.predict(x)
        self.assertTrue(np.isfinite(p[[20, 25]]).all())
        self.assertTrue(np.isnan(p[21:25]).all())
        anchors = np.indices(x.shape)[0]
        anchors[20, 1] = -1
        self.assertTrue(np.isfinite(m.predict(x, anchors=anchors)[21:25]).all())

    def test_edge_gradient_boundaries_and_fit(self):
        np.testing.assert_allclose(_kernel(np.array([0., 1.]), 3)[0],
                                   [[1., 0., 0.], [1/3, 1/3, 1/3]])
        rng = np.random.default_rng(2)
        data = (rng.random((20, 2, 5)), np.arange(20) % 2, rng.poisson(.3, 20), 2)
        error = check_grad(lambda b: _edge_loss(b, *data)[0], lambda b: _edge_loss(b, *data)[1],
                           np.array([2., 3., .25, .6, .65, .3]))
        self.assertLess(error, 5e-5)
        x = rng.poisson(.3, (200, 2))
        x[1:, 1] += x[:-1, 0]
        model = HawkesCoarse(5, "per_edge").fit(x)
        self.assertGreater(model.adjacency_[1, 0], .65)
        self.assertLess(model.retention_[1, 0], .3)

    def test_threshold_uses_past_and_strict_comparison(self):
        o = np.ones((9, 1))
        c = o.copy()
        c[4] = 1.2
        flags, scale = session_events(o, c, window=3)
        self.assertTrue(np.isnan(flags[:4]).all())
        self.assertEqual(scale[4, 0], 0.)
        np.testing.assert_array_equal(flags[4, 0], [1., 0.])
        self.assertAlmostEqual(scale[5, 0], np.log(1.2) / np.sqrt(3))

    def test_validation(self):
        x = np.zeros((50, 1))
        for data in (x - 1, x + .1, x + np.inf, x + 1j, x[:8], x.ravel()):
            with self.assertRaises(ValueError):
                HawkesCoarse().fit(data)
        with self.assertRaises(ValueError):
            HawkesCoarse().fit(x, anchors=np.arange(1, 51)[:, None])
        with self.assertRaises(ValueError):
            HawkesCoarse(decay=1.1).fit(x)
        with self.assertRaises(RuntimeError):
            HawkesCoarse().predict(x)
        m = HawkesCoarse().fit(x)
        self.assertTrue(np.isnan(m.half_life_).all())
        self.assertTrue(np.all(m.predict(x)[20:] > 0))
