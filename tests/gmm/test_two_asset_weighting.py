"""Tests for moment-contribution alignment and GMM weighting."""

import numpy as np
import pandas as pd
import pytest

from hawkes_tools.gmm.two_asset.empirical_moments import moment_registry
from hawkes_tools.gmm.two_asset.weighting import (
    build_hac_weighting,
    build_moment_contribution_matrix,
    newey_west_long_run_covariance,
)


def _return_frame() -> pd.DataFrame:
    index = pd.date_range(
        "2024-01-02",
        periods=8,
        freq="B",
        tz="America/New_York",
        name="date",
    )
    columns = pd.MultiIndex.from_tuples(
        [
            ("ASSET_2", "log_return"),
            ("ASSET_1", "log_return"),
        ],
        names=["symbol", None],
    )

    return pd.DataFrame(
        {
            ("ASSET_2", "log_return"): np.arange(1.0, 9.0),
            ("ASSET_1", "log_return"): np.arange(2.0, 10.0),
        },
        index=index,
        columns=columns,
    )


def test_full_contribution_matrix_uses_common_lag_four_sample() -> None:
    returns = _return_frame()
    conditions = moment_registry()

    result = build_moment_contribution_matrix(
        returns=returns,
        conditions=conditions,
    )

    assert result.frame.shape == (4, 20)
    assert result.frame.index.equals(returns.index[:4])
    assert tuple(result.frame.columns) == tuple(
        condition.name for condition in conditions
    )
    assert result.original_sample_size == 8
    assert result.rows_removed_for_alignment == 4
    assert result.valid_observations == (
        (8,) * 8
        + (7, 6, 5, 4)
        + (7, 6, 5, 4)
        + (8,) * 4
    )
    assert np.isfinite(result.values).all()


def test_contribution_alignment_rejects_internal_missing_gap() -> None:
    returns = _return_frame()
    returns.iloc[3, 0] = np.nan

    with pytest.raises(
        ValueError,
        match="HAC alignment must not compress missing dates",
    ):
        build_moment_contribution_matrix(
            returns=returns,
            conditions=moment_registry()[:2],
        )


def test_bandwidth_zero_matches_centered_population_covariance() -> None:
    contributions = build_moment_contribution_matrix(
        returns=_return_frame(),
        conditions=moment_registry()[:2],
    )
    values = contributions.values
    centered = values - values.mean(axis=0)
    expected = centered.T @ centered / len(values)

    result = newey_west_long_run_covariance(
        contributions=contributions,
        bandwidth=0,
    )

    np.testing.assert_allclose(
        result,
        expected,
        rtol=1e-13,
        atol=1e-13,
    )


def test_hac_weighting_scales_regularizes_and_inverts_covariance() -> None:
    contributions = build_moment_contribution_matrix(
        returns=_return_frame(),
        conditions=moment_registry()[:2],
    )

    result = build_hac_weighting(
        contributions=contributions,
        bandwidth=1,
        ridge=1e-6,
    )

    assert result.bandwidth == 1
    assert result.kernel == "bartlett"
    assert result.diagonal_shrinkage == pytest.approx(0.0)
    assert result.ridge == pytest.approx(1e-6)
    assert result.condition_names == tuple(
        condition.name
        for condition in contributions.conditions
    )
    np.testing.assert_allclose(
        np.diag(result.scaled_covariance),
        np.ones(2),
        rtol=1e-13,
        atol=1e-13,
    )
    np.testing.assert_allclose(
        result.weight_matrix,
        result.weight_matrix.T,
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        result.regularized_scaled_covariance
        @ result.inverse_scaled_covariance,
        np.eye(2),
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.linalg.eigvalsh(result.weight_matrix).min() > 0.0


def test_complete_hac_diagonal_shrinkage_is_diagonal_weighting() -> None:
    contributions = build_moment_contribution_matrix(
        returns=_return_frame(),
        conditions=moment_registry()[:2],
    )
    result = build_hac_weighting(
        contributions=contributions,
        bandwidth=1,
        diagonal_shrinkage=1.0,
        ridge=0.0,
    )

    np.testing.assert_allclose(
        result.shrunk_scaled_covariance,
        np.eye(2),
        rtol=0.0,
        atol=1e-15,
    )
    np.testing.assert_allclose(
        result.weight_matrix,
        np.diag(1.0 / result.moment_scales**2),
        rtol=1e-13,
        atol=1e-13,
    )
    assert result.shrunk_condition_number == pytest.approx(1.0)


def test_hac_condition_importance_changes_only_requested_moment() -> None:
    conditions = moment_registry()[:2]
    contributions = build_moment_contribution_matrix(
        returns=_return_frame(),
        conditions=conditions,
    )
    result = build_hac_weighting(
        contributions=contributions,
        bandwidth=1,
        ridge=1e-6,
        condition_importance={conditions[0].name: 9.0},
    )
    weighted_inverse_scales = np.array(
        [3.0, 1.0]
    ) / result.moment_scales
    expected_weight_matrix = (
        np.outer(weighted_inverse_scales, weighted_inverse_scales)
        * result.inverse_scaled_covariance
    )

    np.testing.assert_array_equal(
        result.moment_importance_weights,
        [9.0, 1.0],
    )
    np.testing.assert_allclose(
        result.weight_matrix,
        expected_weight_matrix,
        rtol=1e-13,
        atol=1e-13,
    )
