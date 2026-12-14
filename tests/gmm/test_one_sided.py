from dataclasses import fields

import numpy as np
import pandas as pd
import pytest

from hawkes_tools.gmm import one_sided
from hawkes_tools.gmm.one_sided._empirical_moments import moment_registry
from hawkes_tools.gmm.one_sided._parameters import (
    RestrictionMode,
    expand_reduced_parameters,
)
from hawkes_tools.gmm.one_sided._theoretical_moments import (
    TheoreticalMomentConfiguration,
    evaluate_theoretical_moment_vector,
)


def test_finite_start_moments_match_source_implementation():
    reduced = one_sided.ReducedModelParameters(
        sigma_upward=0.18,
        sigma_downward=0.22,
        rho=0.13,
        l_upward=25,
        l_downward=32,
        stationary_mean_intensity_upward=1.2,
        stationary_mean_intensity_downward=2.3,
        kappa=0.2,
        epsilon_upward_from_upward=17,
        epsilon_upward_from_downward=3,
        epsilon_downward_from_upward=5,
        epsilon_downward_from_downward=21,
    )
    params = expand_reduced_parameters(
        reduced=reduced, mode=RestrictionMode.PAPER_RESTRICTIONS
    )
    fitted_moments = evaluate_theoretical_moment_vector(
        conditions=moment_registry(),
        params=params,
        configuration=TheoreticalMomentConfiguration(
            mode=one_sided.MomentEvaluationMode.PAPER_FINITE_START,
            evaluation_time=0.5,
        ),
    )
    # Synthetic asymmetric parameters evaluated in the original implementation.
    expected = [
        4.34625787320984e-05,
        1.4888846702165072e-04,
        2.6696562903246267e-06,
        5.286398594949332e-07,
        4.4711633182788474e-05,
        2.0850515241463107e-04,
        -1.660825244913544e-06,
        3.618672978973523e-07,
        1.5756333435097691e-06,
        1.5370827955961397e-06,
        1.4995887084728876e-06,
        1.4631158189448712e-06,
        1.3750972898268765e-06,
        1.3245140833215152e-06,
        1.2761468619754135e-06,
        1.2298869342952656e-06,
        1.9700886588026147e-05,
        -5.8039560856352355e-08,
        6.3516131457409e-08,
        3.6631702539125285e-08,
    ]
    np.testing.assert_allclose(fitted_moments, expected, atol=1e-14, rtol=1e-8)


def test_three_stage_fit_accepts_arbitrary_column_labels():
    rng = np.random.default_rng(8)
    upward, downward = rng.normal(0.0, 0.008, (60, 2)).T
    returns = pd.DataFrame({2: downward, "irrelevant": "ignore", "blue": upward})
    fit_options = {
        "upward_asset": "blue",
        "downward_asset": 2,
        "stage2_optimizer_options": {"maxiter": 1},
        "stage3_n_starts": 1,
        "stage3_optimizer_options": {"maxiter": 1},
    }
    result = one_sided.fit(returns, **fit_options)
    explicit = one_sided.fit(
        returns,
        moment_evaluation=one_sided.MomentEvaluationMode.STATIONARY_LIMIT,
        stage2_drift_mode=one_sided.Stage2DriftMode.APPLY_STRUCTURAL_RESTRICTIONS,
        **fit_options,
    )

    assert result.theoretical_configuration.mode is one_sided.MomentEvaluationMode.STATIONARY_LIMIT
    assert result.stage2.drift_mode is one_sided.Stage2DriftMode.APPLY_STRUCTURAL_RESTRICTIONS
    assert result.stage2 == explicit.stage2
    assert result.stage3 == explicit.stage3
    assert result.upward_asset == "blue"
    assert result.downward_asset == 2
    assert len(fields(result.reduced_parameters)) == 12
    assert result.empirical_moments.values.shape == (20,)
    expected = [
        *[np.mean(upward**power) for power in range(1, 5)],
        *[np.mean(downward**power) for power in range(1, 5)],
        *[np.mean(upward[:-lag] * upward[lag:]) for lag in range(1, 5)],
        *[np.mean(downward[:-lag] * downward[lag:]) for lag in range(1, 5)],
        *[np.mean(downward**x * upward**y) for x in (1, 2) for y in (1, 2)],
    ]
    np.testing.assert_allclose(result.empirical_moments.values, expected, atol=1e-15)
    assert result.stage1.residuals == pytest.approx(np.zeros(5), abs=1e-15)
    assert result.weighting is not None
    assert len(result.stage2.optimizer_coordinates) == 9
    assert len(result.stage3.best_result.optimizer_coordinates) == 12
    assert np.isfinite(result.stage3.best_result.objective_value)
    params = result.model_parameters
    assert params.mu_upward == pytest.approx(-params.lambda_0_upward / params.l_upward)
    assert params.mu_downward == pytest.approx(params.lambda_0_downward / params.l_downward)
    assert params.delta_upward == pytest.approx(
        (params.epsilon_upward_from_upward + params.epsilon_upward_from_downward)
        / (1.0 - result.reduced_parameters.kappa)
    )


def test_fit_rejects_colliding_roles():
    returns = pd.DataFrame({"blue": np.arange(6, dtype=float)})
    with pytest.raises(ValueError, match="distinct columns"):
        one_sided.fit(returns, upward_asset="blue", downward_asset="blue")
