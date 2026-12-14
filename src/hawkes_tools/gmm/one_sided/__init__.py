"""Buccioli–Kokholm GMM for two assets with oppositely signed jumps."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass

import pandas as pd

from ._empirical_moments import DEFAULT_RETURN_COLUMNS, moment_registry
from ._model import ReturnCoordinate
from ._optimization import (
    GMMWeightingMethod,
    Stage2DriftMode,
    ThreeStageGMMEstimate,
    fit_three_stage_gmm,
)
from ._parameters import ModelParameters, ReducedModelParameters, RestrictionMode
from ._theoretical_moments import (
    MomentEvaluationMode,
    SampleEvaluationTimeMode,
    TheoreticalMomentConfiguration,
    evaluation_time_from_sample_size,
)

__all__ = [
    "FitResult",
    "GMMWeightingMethod",
    "ModelParameters",
    "MomentEvaluationMode",
    "ReducedModelParameters",
    "Stage2DriftMode",
    "fit",
]

_DEFAULT_INITIAL_PARAMETERS = ReducedModelParameters(
    sigma_upward=0.2,
    sigma_downward=0.2,
    rho=0.0,
    l_upward=30.0,
    l_downward=30.0,
    stationary_mean_intensity_upward=2.0,
    stationary_mean_intensity_downward=2.0,
    kappa=0.25,
    epsilon_upward_from_upward=15.0,
    epsilon_upward_from_downward=5.0,
    epsilon_downward_from_upward=5.0,
    epsilon_downward_from_downward=15.0,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FitResult(ThreeStageGMMEstimate):
    """Three-stage estimates and the input column labels assigned to each jump sign."""

    upward_asset: Hashable
    downward_asset: Hashable
    theoretical_configuration: TheoreticalMomentConfiguration

    @property
    def reduced_parameters(self) -> ReducedModelParameters:
        """Return the 12 free parameters from the best Stage 3 run."""
        return self.stage3.best_result.reduced_parameters

    @property
    def model_parameters(self) -> ModelParameters:
        """Return the expanded parameters from the best Stage 3 run."""
        return self.stage3.best_result.model_parameters


def fit(
    returns: pd.DataFrame,
    *,
    upward_asset: Hashable,
    downward_asset: Hashable,
    initial_parameters: ReducedModelParameters = _DEFAULT_INITIAL_PARAMETERS,
    year_fraction: float = 1.0 / 252.0,
    moment_evaluation: MomentEvaluationMode = MomentEvaluationMode.STATIONARY_LIMIT,
    truncation_threshold: float = 0.02,
    weighting: GMMWeightingMethod = GMMWeightingMethod.HAC,
    stage2_drift_mode: Stage2DriftMode = Stage2DriftMode.APPLY_STRUCTURAL_RESTRICTIONS,
    stage2_optimizer_options: Mapping[str, object] | None = None,
    stage3_n_starts: int = 5,
    stage3_random_seed: int = 0,
    stage3_optimizer_options: Mapping[str, object] | None = None,
) -> FitResult:
    """Fit the 20-moment, 12-parameter constant-volatility model.

    Supply daily decimal log returns in chronological order, with one row per
    observation period. Column labels select positive- and negative-exponential
    jump laws respectively. The default time step is one trading day.

    Stage 1 estimates diffusion from truncated returns, Stage 2 estimates jump
    and intensity parameters under the paper restrictions, and Stage 3 jointly
    fits all free parameters. Inspect the per-stage optimizer diagnostics to
    assess convergence. The optional finite-start convention evaluates the moments
    one return interval after the observed sample.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    if not returns.columns.is_unique:
        raise ValueError("returns columns must be unique")
    if len(returns) < 5:
        raise ValueError("at least five return rows are required for lag-four moments")

    try:
        positions = (
            returns.columns.get_loc(upward_asset),
            returns.columns.get_loc(downward_asset),
        )
    except KeyError as error:
        raise ValueError(f"return column {error.args[0]!r} is missing") from error
    if not all(pd.api.types.is_integer(position) for position in positions):
        raise ValueError("each asset must select a single complete column label")
    if positions[0] == positions[1]:
        raise ValueError("upward_asset and downward_asset must identify distinct columns")

    selected = returns.iloc[:, list(positions)].copy()
    if any(
        not pd.api.types.is_numeric_dtype(dtype)
        or pd.api.types.is_bool_dtype(dtype)
        or pd.api.types.is_complex_dtype(dtype)
        for dtype in selected.dtypes
    ):
        raise TypeError("return columns must contain real numeric values")
    selected.columns = pd.MultiIndex.from_tuples(
        [
            DEFAULT_RETURN_COLUMNS[ReturnCoordinate.UPWARD],
            DEFAULT_RETURN_COLUMNS[ReturnCoordinate.DOWNWARD],
        ]
    )

    evaluation_time = None
    if moment_evaluation is MomentEvaluationMode.PAPER_FINITE_START:
        evaluation_time = evaluation_time_from_sample_size(
            sample_size=len(returns),
            mode=SampleEvaluationTimeMode.STRICTLY_AFTER_LAST_OBSERVED_DAY,
            year_fraction=year_fraction,
        )
    configuration = TheoreticalMomentConfiguration(
        mode=moment_evaluation,
        year_fraction=year_fraction,
        evaluation_time=evaluation_time,
    )
    estimate = fit_three_stage_gmm(
        returns=selected,
        initial_reduced_parameters=initial_parameters,
        restriction_mode=RestrictionMode.PAPER_RESTRICTIONS,
        theoretical_configuration=configuration,
        conditions=moment_registry(),
        truncation_threshold=truncation_threshold,
        weighting_method=weighting,
        stage2_drift_mode=stage2_drift_mode,
        stage2_optimizer_options=stage2_optimizer_options,
        stage3_n_starts=stage3_n_starts,
        stage3_random_seed=stage3_random_seed,
        stage3_optimizer_options=stage3_optimizer_options,
    )
    return FitResult(
        upward_asset=upward_asset,
        downward_asset=downward_asset,
        theoretical_configuration=configuration,
        empirical_moments=estimate.empirical_moments,
        moment_contributions=estimate.moment_contributions,
        weighting=estimate.weighting,
        stage1=estimate.stage1,
        stage2=estimate.stage2,
        stage3=estimate.stage3,
        weighting_method=estimate.weighting_method,
    )
