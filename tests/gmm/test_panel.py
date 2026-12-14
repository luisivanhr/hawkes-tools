"""Cross-check the joint solver against bivariate routines and direct sums."""

import numpy as np
import pandas as pd
import pytest

from hawkes_tools.gmm import HawkesGMM, MomentSet, SharedVariance, simulate_pair, simulate_panel
from hawkes_tools.gmm._panel import panel_moments
from hawkes_tools.gmm._sharing import ParameterMap
from hawkes_tools.gmm._theory import evaluator
from hawkes_tools.gmm.selection import empirical
from hawkes_tools.gmm.two_asset._samples_2015 import moment_rows, preidentify_marks
from hawkes_tools.gmm.two_asset.appendix_b import close_moments, variation_moments

RATES = np.array([27., 31., 33.])
NEG = np.array([.6, .35, .54])
THETA = np.array([12., 4., 1., 2., 3., 1., .21, .34, .38, .05, -.03])


def parameters(stochastic):
    return dict(decay=np.array([12., 19., 18.]), background=np.array([1., .7, .8]),
                excitation=np.array([[4., 1., 0.], [2., 3., 0.], [0., 0., 5.]]),
                drift=np.array([.05, -.03, .12]), sigma=np.array([.21, .34, .26]),
                correlation=np.array([[1., .38, 0.], [.38, 1., 0.], [0., 0., 1.]]),
                kappa=8., xi=2.4 if stochastic else 0., leverage=np.array([-.5, .25, 0.]))


@pytest.mark.parametrize("stochastic", [False, True])
def test_disconnected_third_asset_reduces_to_pair(stochastic):
    p = parameters(stochastic)
    lags = (1, 3, 10)
    v = SharedVariance(8., p["xi"], -.5, .25)
    actual = panel_moments(p, RATES, NEG, lags, 1/252)
    pair = close_moments(THETA, RATES[:2], NEG[:2], lags, v, second_intensity=(19., .7))
    for i, (got, expected) in enumerate(zip(actual, pair, strict=True)):
        subset = got[..., :2] if i in (0, 4) else got[..., :2, :2]
        np.testing.assert_allclose(subset, expected, rtol=1e-9, atol=1e-16)


def test_connected_panel_stationary_mean_and_permutation():
    p = parameters(True)
    p["excitation"][2, 0] = 2.
    p["excitation"][1, 2] = 3.
    a = panel_moments(p, RATES, NEG, [1, 4], .01)
    rate = np.linalg.solve(np.eye(3) - p["excitation"] / p["decay"][:, None], p["background"])
    np.testing.assert_allclose(a[0], .01*(p["drift"] + rate*(1-2*NEG)/RATES))
    perm = np.array([1, 2, 0])
    def reorder(v):
        return v[..., perm, :][..., perm]
    other = {k: reorder(v) if np.ndim(v) == 2 else v[perm] if np.ndim(v) else v
             for k, v in p.items()}
    b = panel_moments(other, RATES[perm], NEG[perm], [1, 4], .01)
    for i, (left, right) in enumerate(zip(a, b, strict=True)):
        np.testing.assert_allclose(right, left[..., perm] if i in (0, 4) else reorder(left),
                                   rtol=1e-9, atol=1e-16)


def test_registry_windows_and_empirical_order():
    assert [len(MomentSet.preset(k).names()) for k in
            ("compact", "sparse", "daily", "daily_sv", "day_parts")] == [25, 29, 21, 33, 57]
    rng = np.random.default_rng(8)
    x = rng.normal(size=(60, 2))
    rows, _ = empirical(x, MomentSet(squares=(1, 5), linear=(1, 5)).registry(), 1)
    old = moment_rows(x, (1, 5), include_linear=True, include_high_order=True)
    np.testing.assert_allclose(rows, old[:, np.r_[0:5, 21:25, 5:21]], atol=1e-13)
    menu = MomentSet(contemporaneous=(), squares=(), return_square=((2, 4),), pairs=((1, 0),))
    rows, _ = empirical(x, menu.registry(), 2)
    y, z = x[:, 1].copy(), x[:, 0]**2
    for seq in (y, z):
        for s in range(2):
            seq[s::2] -= seq[s::2].mean()
    np.testing.assert_allclose(rows[:, 0], (y[:-5]+y[1:-4])*(z[4:-1]+z[5:]))
    p = parameters(True)
    lag = panel_moments(p, RATES, NEG, [3, 4, 5], .01)[5][:, 0, 1, 0]
    result = evaluator(menu.registry(3), RATES, NEG, .01, "exact")(p)
    np.testing.assert_allclose(result, lag @ [1, 2, 1])


def test_variation_and_leading_targets():
    p = parameters(True)
    p = {k: v[:2, :2] if np.ndim(v) == 2 else v[:2] if np.ndim(v) else v for k, v in p.items()}
    v = SharedVariance(8., 2.4, -.5, .25)
    menu = MomentSet(squares=((2, 4),), return_square=((2, 4),))
    reference = variation_moments(THETA, RATES[:2], NEG[:2], [(2, 4)], v, second_intensity=(19., .7))
    for target, count in [("variation", 17), ("leading", 9)]:
        result = evaluator(menu.registry(), RATES[:2], NEG[:2], 1/504, target)(p)
        np.testing.assert_allclose(result[:count], reference[:count], atol=1e-16)


def test_selected_groups_are_physical_ties():
    mapping = ParameterMap({"decay": [0, 0, 1], "leverage": True, "sigma": True,
                            "cross_excitation": True, "drift": [0, 1, 0]},
                           True, 1/252, np.ones(3), np.zeros(3), np.eye(3), 10)
    p = mapping.decode(mapping.start + np.linspace(.001, .1, len(mapping.names)))
    assert p["decay"][0] == p["decay"][1] != p["decay"][2]
    assert p["drift"][0] == p["drift"][2] != p["drift"][1]
    assert np.ptp(p["sigma"]) == np.ptp(p["leverage"]) == 0
    assert np.ptp(p["excitation"][~np.eye(3, dtype=bool)]) == 0
    assert np.linalg.eigvalsh(p["correlation"] - np.outer(p["leverage"], p["leverage"])).min() > 0
    assert p["xi"]**2 <= 2*p["kappa"]


@pytest.mark.parametrize("volatility", ["constant", "stochastic"])
def test_three_asset_fit_and_frozen_score(volatility):
    p = parameters(volatility == "stochastic")
    p["excitation"][1, 2] = 2.
    x, info = simulate_panel(**p, mark_rates=RATES, prob_negative=NEG, n_steps=900, seed=14)
    assert info["spectral_radius"] < 1
    data = pd.DataFrame(x, columns=list("ABC"))
    menu = MomentSet.preset("daily_sv").without("squares[0->1,width=1,lag=5]")
    fit = HawkesGMM(menu, volatility=volatility, shared={"decay": [0, 0, 1], "background": True},
                    weights={"third": .5}, max_nfev=2, marks=(RATES, NEG)).fit(data)
    assert HawkesGMM(**fit.get_params()).moment_names(3) == menu.names(3)
    assert fit.n_rows_ == 890
    assert fit.moment_names_ == menu.names(3) == tuple(fit.moment_table().index)
    assert fit.branching_ratio_ < 1
    assert (fit.parameters_["xi"] == 0) == (volatility == "constant")
    assert fit.score(data) == pytest.approx(-fit.objective_)
    assert fit.residuals_ @ fit.weight_matrix_ @ fit.residuals_ == pytest.approx(fit.objective_)
    assert len(fit.stages_) == 3
    assert not fit.converged_
    assert any("did not converge" in issue for issue in fit.fit_issues_)
    with pytest.raises(ValueError, match="order"):
        fit.score(data.iloc[:, ::-1])


def test_population_targets_recover_three_asset_parameters(monkeypatch):
    # Control for sampling error in the tutorial. Keep the ordinary start
    # and HAC scores and substitute only the exact target vector.
    from hawkes_tools.gmm import estimator

    truth = dict(decay=np.array([25., 25., 45.]), background=np.full(3, 4.),
                 excitation=np.array([[8., 1., 2.], [6., 8., 2.], [1., 4., 8.]]),
                 sigma=np.array([.085, .10, .09]), drift=np.zeros(3), correlation=np.eye(3),
                 kappa=8., xi=2., leverage=np.array([-.25, -.4, -.2]))
    rates, p = np.array([34., 31., 30.]), np.array([.85, .8, .75])
    x, _ = simulate_panel(**truth, mark_rates=rates, prob_negative=p, seed=17,
                          n_steps=60_000, dt=1/52)
    menu = MomentSet(squares=(1, 2, 5, (2, 8)), return_square=(1, 2, 5))

    def population(data, registry, period):
        rows, scores = empirical(data, registry, period)
        target = evaluator(registry, rates, p, 1/52, "exact")(truth)
        return np.broadcast_to(target, rows.shape), scores

    monkeypatch.setattr(estimator, "empirical", population)
    fit = HawkesGMM(menu, volatility="stochastic", dt=1/52, threshold=.04,
                    marks=(rates, p), shared={"decay": [0, 0, 1], "background": True,
                                             "self_excitation": True}).fit(x[:50_000])
    assert fit.converged_ and fit.rank_ == len(fit.free_parameters_) == 24
    assert not fit.fit_issues_
    for key, value in truth.items():
        np.testing.assert_allclose(fit.parameters_[key], value, rtol=1e-4, atol=1e-6)


def test_missing_covariance_and_leverage_conditions_are_diagnosed():
    x = np.random.default_rng(12).normal(0, .01, size=(250, 2))
    menu = MomentSet.preset("daily").without("covariance[0,1]")
    fit = HawkesGMM(menu, target="variation", volatility="stochastic",
                    max_nfev=2, marks=(RATES[:2], NEG[:2])).fit(x)
    assert any("correlations" in issue for issue in fit.fit_issues_)
    assert any("return_square" in issue for issue in fit.fit_issues_)
    assert any("rank" in issue for issue in fit.fit_issues_)
    fit.set_params(moments=MomentSet.preset("daily_sv")).fit(x)
    assert not any("correlations" in issue or "return_square" in issue for issue in fit.fit_issues_)


@pytest.mark.parametrize("invalid", [[1, 2, np.nan], [[0], [0], [1]], {1, 2, 3}, 1])
def test_group_labels_are_ordered_and_nonmissing(invalid):
    with pytest.raises(ValueError, match="group labels"):
        ParameterMap({"sigma": invalid}, False, 1/252, np.ones(3), np.zeros(3), np.eye(3), 10)


def test_calibration_and_simulation():
    x, _ = simulate_pair(seed=9, n_days=8000, prob_negative=(.65, .65))
    np.testing.assert_array_equal(x, simulate_pair(seed=9, n_days=8000, prob_negative=(.65, .65))[0])
    model = HawkesGMM(max_nfev=2, weighting="diagonal", n_starts=2).fit(x)
    ref = preidentify_marks(x)
    np.testing.assert_allclose(model.mark_rates_, ref["mark_rates"])
    np.testing.assert_allclose(model.probability_negative_, ref["prob_negative_raw"])
    assert len(model.stages_) == 4


def test_invalid_choices_are_actionable():
    for windows in [(1, (1, 1)), (0,), ((2, 1),), (True,), None, 1, {1, 2}]:
        with pytest.raises(ValueError):
            MomentSet(squares=windows)
    with pytest.raises(ValueError, match="pair"):
        MomentSet(pairs=(0, 1))
    with pytest.raises(ValueError, match="exclude"):
        MomentSet(exclude="mean[0]")
    with pytest.raises(ValueError, match="exclusions"):
        MomentSet().without("typo").names()
    with pytest.raises(ValueError, match="Pair"):
        MomentSet(pairs=((1, 3),)).names(3)
    data = np.random.default_rng(8).normal(0, .01, size=(200, 3))
    for args in [dict(shared=("typo",)), dict(volatility="wrong"), dict(target="variation"),
                 dict(weights={"typo": 1}), dict(moments=MomentSet(squares=())),
                 dict(weights={"fourth": [1.]}), dict(weights=[1.]), dict(bandwidth=True),
                 dict(shared={"background": [0, 1]}), dict(weighting="invalid")]:
        with pytest.raises(ValueError):
            HawkesGMM(**args, marks=(RATES, NEG)).fit(data)
    with pytest.raises(ValueError, match="fourth central moment"):
        HawkesGMM().fit(np.full((55, 2), .03))
    with pytest.raises(ValueError, match="variation"):
        HawkesGMM(marks=(RATES, NEG)).fit(np.full((55, 3), .01))
    with pytest.raises(ValueError, match="synchronized"):
        HawkesGMM().fit(data * np.nan)
    with pytest.raises(ValueError, match="subcritical"):
        simulate_panel(decay=1., background=1., excitation=np.eye(3), sigma=.1,
                       mark_rates=RATES, prob_negative=NEG, seed=1, n_steps=60)
