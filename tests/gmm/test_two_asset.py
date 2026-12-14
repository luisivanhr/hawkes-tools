from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
import pytest

from hawkes_tools.gmm import two_asset
from hawkes_tools.gmm.two_asset.empirical_moments import gmm_moment_registry
from hawkes_tools.gmm.two_asset.jump_distributions import (
    AsymmetricDoubleExponentialJump,
    JumpRateMode,
    JumpSizeSpecification,
)
from hawkes_tools.gmm.two_asset.parameters import expand_parameters
from hawkes_tools.gmm.two_asset.theoretical_moments import (
    MomentEvaluationMode,
    MomentFormulaMode,
    TheoreticalMomentConfiguration,
    evaluate_theoretical_moment_vector,
)


def test_fit_maps_arbitrary_labels_and_preserves_sparse_defaults(monkeypatch):
    index = pd.date_range("2024-01-01", periods=22)
    returns = pd.DataFrame({13: -np.arange(22), "market": np.arange(22)}, index=index)
    @dataclass(frozen=True)
    class FitResult:
        asset_1: object = None
        asset_2: object = None

    result = FitResult()

    def inspect_fit(*, returns, initial_parameters, **settings):
        pd.testing.assert_index_equal(returns.index, index)
        np.testing.assert_array_equal(returns.iloc[:, 0], np.arange(22))
        np.testing.assert_array_equal(returns.iloc[:, 1], -np.arange(22))
        assert initial_parameters is None
        lags = settings["squared_return_covariance_lags"]
        assert lags == (1, 5, 10, 15, 20)
        assert len(gmm_moment_registry(squared_return_covariance_lags=lags)) == 29
        assert settings["jump_rate_mode"] is JumpRateMode.MEAN_EXCESS_ABOVE_THRESHOLD
        assert settings["formula_mode"] is MomentFormulaMode.EXACT_POLYNOMIAL
        assert settings["max_stage3_rounds"] == 4
        assert settings["n_starts"] == 4
        assert settings["random_seed"] == 20260807
        return result

    monkeypatch.setattr(two_asset, "fit_three_stage", inspect_fit)
    assert two_asset.fit(returns, asset_1="market", asset_2=13) == FitResult(
        asset_1="market",
        asset_2=13,
    )

    hierarchical = returns.copy()
    hierarchical.columns = pd.MultiIndex.from_tuples(
        [(13, "return"), ("market", "return")],
    )
    assert two_asset.fit(
        hierarchical,
        asset_1=("market", "return"),
        asset_2=(13, "return"),
    ) == FitResult(asset_1=("market", "return"), asset_2=(13, "return"))

    duplicate = pd.concat([returns, returns[["market"]]], axis=1)
    with pytest.raises(ValueError, match="exactly one return column"):
        two_asset.fit(duplicate, asset_1="market", asset_2=13)


def test_walk_forward_preset_only_changes_optimal_round_count():
    default = two_asset.validated_sparse_lag_config()
    walk_forward = two_asset.walk_forward_config()

    assert default.max_stage3_rounds == 4
    assert walk_forward == replace(default, max_stage3_rounds=1)


def test_exact_moments_match_saved_research_and_sparse_onboarding():
    # Fixed-parameter moment parity with exact_gld_spx_lags_1_4_excess_final.json.
    parameters = two_asset.ConstantVolParameters(
        alpha=80.16347485221534,
        epsilon_1_from_1=69.09418396443313,
        epsilon_1_from_2=15.710402311339163,
        epsilon_2_from_1=0.697952198655965,
        epsilon_2_from_2=72.87018730099742,
        lambda_infinity=1.3973265376007742,
        mu_1=0.16519264250100463,
        mu_2=0.14624556996853558,
        rho=0.07919522018344986,
        sigma_1=0.15278033655088688,
        sigma_2=0.14912127517952914,
    )
    jumps = JumpSizeSpecification(
        asset_1=AsymmetricDoubleExponentialJump(
            probability_negative=0.5740843920724926,
            negative_rate=111.59350047555475,
            positive_rate=111.59350047555475,
        ),
        asset_2=AsymmetricDoubleExponentialJump(
            probability_negative=0.5598011377210041,
            negative_rate=81.59078670856529,
            positive_rate=81.59078670856529,
        ),
    )
    config = two_asset.compact_exact_config()
    conditions = gmm_moment_registry(
        squared_return_covariance_lags=config.squared_return_covariance_lags,
    )
    expanded = expand_parameters(reduced=parameters)
    evaluation = TheoreticalMomentConfiguration(
        mode=MomentEvaluationMode.STATIONARY_LIMIT,
        formula_mode=config.formula_mode,
    )
    moments = evaluate_theoretical_moment_vector(
        conditions=conditions,
        params=expanded,
        configuration=evaluation,
        jump_size_specification=jumps,
    )
    expected = (
        0.000460926359566312,
        0.000116798827848893,
        -3.28035833187143e-7,
        9.57370919212466e-8,
        0.000470438837322442,
        0.000111071592254068,
        -2.88042870661502e-7,
        1.19153816024296e-7,
        7.42969549877011e-6,
        1.00453014207882e-8,
        9.84167116862593e-9,
        9.64190776184292e-9,
        9.4459502656372e-9,
        6.90215106169721e-9,
        6.75428630008177e-9,
        6.60965759232006e-9,
        6.4681905956435e-9,
        7.40329072034472e-9,
        7.51973052067709e-9,
        7.62023325228028e-9,
        7.70577676653352e-9,
        1.31388705375015e-8,
        1.28006194895338e-8,
        1.24725848738359e-8,
        1.21543948794261e-8,
    )
    np.testing.assert_allclose(moments, expected, rtol=1e-9, atol=1e-14)

    # The original onboarding implementation evaluated these from the same
    # parameters and jump laws on its sparse grid.
    sparse_lags = two_asset.walk_forward_config().squared_return_covariance_lags
    sparse_conditions = gmm_moment_registry(
        squared_return_covariance_lags=sparse_lags,
    )
    lag_20_conditions = tuple(
        condition for condition in sparse_conditions
        if condition.name.endswith("_lag_20")
    )
    lag_20 = evaluate_theoretical_moment_vector(
        conditions=lag_20_conditions,
        params=expanded,
        configuration=evaluation,
        jump_size_specification=jumps,
    )
    np.testing.assert_allclose(
        lag_20,
        (6.78040590861726e-9, 4.58076460839443e-9,
         7.67131614824397e-9, 8.15246572092517e-9),
        rtol=1e-9,
        atol=1e-14,
    )
