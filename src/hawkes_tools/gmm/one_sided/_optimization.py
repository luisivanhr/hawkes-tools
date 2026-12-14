"""Stage-specific estimation and optimization utilities."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from enum import Enum
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ._empirical_moments import (
    DEFAULT_RETURN_COLUMNS,
    EmpiricalMomentVector,
    MomentCondition,
    moment_registry,
)
from ._model import ReturnCoordinate
from ._gmm import (
    gmm_residuals_from_optimizer_coordinates,
    gmm_residuals_from_model_parameters,
    hac_gmm_objective_from_optimizer_coordinates,
    identity_gmm_objective_from_optimizer_coordinates,
    identity_weighted_gmm_objective,
    weighted_gmm_objective,
)
from ._parameters import (
    JUMP_OPTIMIZER_COORDINATE_NAMES,
    OPTIMIZER_COORDINATE_NAMES,
    ModelParameters,
    ReducedModelParameters,
    RestrictionMode,
    expand_reduced_parameters,
    jump_optimizer_coordinates_from_reduced_parameters,
    optimizer_coordinates_from_reduced_parameters,
    reduced_parameters_from_optimizer_coordinates,
    reduced_parameters_from_jump_optimizer_coordinates,
)
from ._theoretical_moments import (
    TheoreticalMomentConfiguration,
)
from ._weighting import (
    HACWeighting,
    MomentContributionMatrix,
    build_hac_weighting,
    build_moment_contribution_matrix,
)


class DiffusionTruncationMode(Enum):
    """Supported interpretations of the paper's 2% truncation."""

    JOINT = "joint"
    SEPARATE = "separate"


class Stage2DriftMode(Enum):
    """Alternative readings of the article's Stage 2 drift treatment."""

    FIX_PRELIMINARY_DRIFTS = "fix_preliminary_drifts"
    APPLY_STRUCTURAL_RESTRICTIONS = (
        "apply_structural_restrictions"
    )


class GMMWeightingMethod(Enum):
    """Weighting alternatives exposed by the estimation pipeline."""

    IDENTITY = "identity"
    HAC = "hac"


DEFAULT_STAGE2_COORDINATE_BOUNDS: tuple[
    tuple[float, float], ...
] = (
    (float(np.log(1.0)), float(np.log(1_000.0))),
    (float(np.log(1.0)), float(np.log(1_000.0))),
    (float(np.log(1e-3)), float(np.log(500.0))),
    (float(np.log(1e-3)), float(np.log(500.0))),
    (
        float(np.log(1e-3 / (1.0 - 1e-3))),
        float(np.log(0.999 / (1.0 - 0.999))),
    ),
    (float(np.log(1e-8)), float(np.log(500.0))),
    (float(np.log(1e-8)), float(np.log(500.0))),
    (float(np.log(1e-8)), float(np.log(500.0))),
    (float(np.log(1e-8)), float(np.log(500.0))),
)

DEFAULT_STAGE3_COORDINATE_BOUNDS: tuple[
    tuple[float, float], ...
] = (
    (float(np.log(1e-3)), float(np.log(5.0))),
    (float(np.log(1e-3)), float(np.log(5.0))),
    (float(np.arctanh(-0.999)), float(np.arctanh(0.999))),
    *DEFAULT_STAGE2_COORDINATE_BOUNDS,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionTruncationMasks:
    """Date-aligned masks used by the preliminary diffusion fit."""

    upward: pd.Series
    downward: pd.Series
    cross_moment: pd.Series
    threshold: float
    mode: DiffusionTruncationMode


@dataclass(frozen=True, slots=True, kw_only=True)
class PreliminaryDiffusionMoments:
    """Truncated empirical moments used by the Stage 1 fit."""

    upward_mean: float
    downward_mean: float
    upward_second_raw: float
    downward_second_raw: float
    cross_raw: float

    upward_observations: int
    downward_observations: int
    cross_observations: int

    threshold: float
    truncation_mode: DiffusionTruncationMode

    @property
    def values(self) -> np.ndarray:
        """Return the five moments in estimation order."""
        return np.array(
            [
                self.upward_mean,
                self.downward_mean,
                self.upward_second_raw,
                self.downward_second_raw,
                self.cross_raw,
            ],
            dtype=float,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreliminaryDiffusionEstimate:
    """Exactly identified Stage 1 diffusion estimate and diagnostics."""

    mu_upward: float
    mu_downward: float
    sigma_upward: float
    sigma_downward: float
    rho: float

    year_fraction: float
    empirical_moments: PreliminaryDiffusionMoments
    theoretical_values: tuple[float, ...]
    residuals: tuple[float, ...]
    objective_value: float
    method: str = "closed_form_exactly_identified_gmm"


@dataclass(frozen=True, slots=True, kw_only=True)
class PreliminaryJumpEstimate:
    """Stage 2 jump/intensity estimate and optimizer diagnostics."""

    reduced_parameters: ReducedModelParameters
    model_parameters: ModelParameters
    optimizer_coordinates: tuple[float, ...]
    objective_value: float
    theoretical_values: tuple[float, ...]
    residuals: tuple[float, ...]
    success: bool
    status: int
    message: str
    iterations: int | None
    function_evaluations: int
    gradient_evaluations: int | None
    method: str
    restriction_mode: RestrictionMode
    drift_mode: Stage2DriftMode
    weighting_method: str
    objective_trajectory: tuple[float, ...]
    invalid_evaluations: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JointGMMEstimate:
    """Stage 3 joint estimate and optimizer diagnostics."""

    reduced_parameters: ReducedModelParameters
    model_parameters: ModelParameters
    optimizer_coordinates: tuple[float, ...]
    objective_value: float
    theoretical_values: tuple[float, ...]
    residuals: tuple[float, ...]
    success: bool
    status: int
    message: str
    iterations: int | None
    function_evaluations: int
    gradient_evaluations: int | None
    method: str
    restriction_mode: RestrictionMode
    weighting_method: str
    objective_trajectory: tuple[float, ...]
    invalid_evaluations: int


@dataclass(frozen=True, slots=True, kw_only=True)
class JointGMMMultistartEstimate:
    """Deterministic collection of Stage 3 local optimization runs."""

    best_result: JointGMMEstimate
    runs: tuple[JointGMMEstimate, ...]
    best_start_index: int
    random_seed: int
    jitter_scale: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ThreeStageGMMEstimate:
    """Outputs from the complete three-stage estimation pipeline."""

    empirical_moments: EmpiricalMomentVector
    moment_contributions: MomentContributionMatrix | None
    weighting: HACWeighting | None
    stage1: PreliminaryDiffusionEstimate
    stage2: PreliminaryJumpEstimate
    stage3: JointGMMMultistartEstimate
    weighting_method: GMMWeightingMethod


@dataclass(frozen=True, slots=True, kw_only=True)
class _LocalOptimizationOutcome:
    """Internal normalized result from one local optimizer run."""

    coordinates: tuple[float, ...]
    objective_value: float
    success: bool
    status: int
    message: str
    iterations: int | None
    function_evaluations: int
    gradient_evaluations: int | None
    objective_trajectory: tuple[float, ...]
    invalid_evaluations: int


def build_diffusion_truncation_masks(
    *,
    returns: pd.DataFrame,
    threshold: float = 0.02,
    mode: DiffusionTruncationMode = (
        DiffusionTruncationMode.SEPARATE
    ),
    column_map: Mapping[
        ReturnCoordinate,
        tuple[str, str],
    ] | None = None,
) -> DiffusionTruncationMasks:
    """Construct date-aligned masks for the preliminary diffusion fit."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("returns must not be empty")

    if not returns.index.is_unique:
        raise ValueError(
            "returns index must contain unique labels"
        )

    if not returns.index.is_monotonic_increasing:
        raise ValueError(
            "returns must be sorted chronologically"
        )

    if not returns.columns.is_unique:
        raise ValueError(
            "returns columns must be unique"
        )

    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be a real number")

    if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError(
            "threshold must be finite and lie strictly between 0 and 1"
        )

    if not isinstance(mode, DiffusionTruncationMode):
        raise TypeError(
            "mode must be a DiffusionTruncationMode"
        )

    effective_column_map = (
        DEFAULT_RETURN_COLUMNS
        if column_map is None
        else column_map
    )

    if not isinstance(effective_column_map, Mapping):
        raise TypeError("column_map must be a mapping")

    def return_series(
        coordinate: ReturnCoordinate,
    ) -> pd.Series:
        try:
            column = effective_column_map[coordinate]
        except KeyError as error:
            raise ValueError(
                f"column_map has no entry for {coordinate.name}"
            ) from error

        if (
            not isinstance(column, tuple)
            or len(column) != 2
            or any(
                not isinstance(level, str)
                for level in column
            )
        ):
            raise TypeError(
                "column_map values must be two-string tuples"
            )

        if column not in returns.columns:
            raise ValueError(
                f"returns is missing column {column}"
            )

        series = returns.loc[:, column]

        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(
                f"return column {column} must be numeric"
            )

        nonmissing_values = series.dropna().to_numpy(
            dtype=float,
        )

        if not np.isfinite(nonmissing_values).all():
            raise ValueError(
                f"return column {column} contains non-finite values"
            )

        return series

    upward_returns = return_series(ReturnCoordinate.UPWARD)
    downward_returns = return_series(ReturnCoordinate.DOWNWARD)

    upward_individual = (
        upward_returns.notna()
        & upward_returns.abs().le(threshold)
    )
    downward_individual = (
        downward_returns.notna()
        & downward_returns.abs().le(threshold)
    )
    cross_moment = upward_individual & downward_individual

    if mode is DiffusionTruncationMode.JOINT:
        upward = cross_moment.copy()
        downward = cross_moment.copy()
    else:
        upward = upward_individual
        downward = downward_individual

    return DiffusionTruncationMasks(
        upward=upward.rename("upward"),
        downward=downward.rename("downward"),
        cross_moment=cross_moment.rename("cross_moment"),
        threshold=float(threshold),
        mode=mode,
    )


def calculate_preliminary_diffusion_moments(
    *,
    returns: pd.DataFrame,
    threshold: float = 0.02,
    mode: DiffusionTruncationMode = (
        DiffusionTruncationMode.SEPARATE
    ),
    column_map: Mapping[
        ReturnCoordinate,
        tuple[str, str],
    ] | None = None,
) -> PreliminaryDiffusionMoments:
    """Calculate the five truncated Stage 1 empirical moments."""
    masks = build_diffusion_truncation_masks(
        returns=returns,
        threshold=threshold,
        mode=mode,
        column_map=column_map,
    )

    effective_column_map = (
        DEFAULT_RETURN_COLUMNS
        if column_map is None
        else column_map
    )

    upward_returns = returns.loc[
        :,
        effective_column_map[ReturnCoordinate.UPWARD],
    ]
    downward_returns = returns.loc[
        :,
        effective_column_map[ReturnCoordinate.DOWNWARD],
    ]

    upward_sample = upward_returns.loc[masks.upward]
    downward_sample = downward_returns.loc[masks.downward]

    cross_upward = upward_returns.loc[masks.cross_moment]
    cross_downward = downward_returns.loc[masks.cross_moment]

    if upward_sample.empty:
        raise ValueError(
            "no UPWARD observations survive truncation"
        )

    if downward_sample.empty:
        raise ValueError(
            "no DOWNWARD observations survive truncation"
        )

    if cross_upward.empty:
        raise ValueError(
            "no paired observations survive truncation"
        )

    return PreliminaryDiffusionMoments(
        upward_mean=float(upward_sample.mean()),
        downward_mean=float(downward_sample.mean()),
        upward_second_raw=float(
            upward_sample.pow(2).mean()
        ),
        downward_second_raw=float(
            downward_sample.pow(2).mean()
        ),
        cross_raw=float(
            (cross_upward * cross_downward).mean()
        ),
        upward_observations=len(upward_sample),
        downward_observations=len(downward_sample),
        cross_observations=len(cross_upward),
        threshold=masks.threshold,
        truncation_mode=masks.mode,
    )


def estimate_preliminary_diffusion(
    *,
    moments: PreliminaryDiffusionMoments,
    year_fraction: float = 1.0 / 252.0,
) -> PreliminaryDiffusionEstimate:
    """Solve the five exactly identified pure-diffusion moments."""
    if not isinstance(moments, PreliminaryDiffusionMoments):
        raise TypeError(
            "moments must be PreliminaryDiffusionMoments"
        )

    if (
        isinstance(year_fraction, bool)
        or not isinstance(year_fraction, Real)
    ):
        raise TypeError(
            "year_fraction must be a real number"
        )

    if not np.isfinite(year_fraction) or year_fraction <= 0.0:
        raise ValueError(
            "year_fraction must be finite and positive"
        )

    empirical_values = moments.values

    if not np.isfinite(empirical_values).all():
        raise ValueError(
            "preliminary empirical moments must be finite"
        )

    upward_variance = (
        moments.upward_second_raw - moments.upward_mean**2
    )
    downward_variance = (
        moments.downward_second_raw - moments.downward_mean**2
    )

    if upward_variance <= 0.0:
        raise ValueError(
            "truncated UPWARD variance must be positive"
        )

    if downward_variance <= 0.0:
        raise ValueError(
            "truncated DOWNWARD variance must be positive"
        )

    mu_upward = moments.upward_mean / year_fraction
    mu_downward = moments.downward_mean / year_fraction
    sigma_upward = float(
        np.sqrt(upward_variance / year_fraction)
    )
    sigma_downward = float(
        np.sqrt(downward_variance / year_fraction)
    )

    covariance = (
        moments.cross_raw
        - moments.upward_mean * moments.downward_mean
    )
    rho = covariance / (
        sigma_upward * sigma_downward * year_fraction
    )

    if not np.isfinite(rho) or not -1.0 < rho < 1.0:
        raise ValueError(
            "truncated diffusion correlation must lie "
            "strictly between -1 and 1"
        )

    theoretical_values_array = np.array(
        [
            mu_upward * year_fraction,
            mu_downward * year_fraction,
            sigma_upward**2 * year_fraction
            + (mu_upward * year_fraction) ** 2,
            sigma_downward**2 * year_fraction
            + (mu_downward * year_fraction) ** 2,
            rho * sigma_upward * sigma_downward * year_fraction
            + mu_upward * mu_downward * year_fraction**2,
        ],
        dtype=float,
    )
    residuals_array = (
        empirical_values - theoretical_values_array
    )
    objective_value = float(
        residuals_array @ residuals_array
    )

    return PreliminaryDiffusionEstimate(
        mu_upward=float(mu_upward),
        mu_downward=float(mu_downward),
        sigma_upward=sigma_upward,
        sigma_downward=sigma_downward,
        rho=float(rho),
        year_fraction=float(year_fraction),
        empirical_moments=moments,
        theoretical_values=tuple(
            float(value)
            for value in theoretical_values_array
        ),
        residuals=tuple(
            float(value)
            for value in residuals_array
        ),
        objective_value=objective_value,
    )


def stage2_model_parameters_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    preliminary_diffusion: PreliminaryDiffusionEstimate,
    restriction_mode: RestrictionMode,
    drift_mode: Stage2DriftMode = (
        Stage2DriftMode.FIX_PRELIMINARY_DRIFTS
    ),
) -> ModelParameters:
    """Expand Stage 2 coordinates while fixing Stage 1 diffusion values."""
    if not isinstance(
        preliminary_diffusion,
        PreliminaryDiffusionEstimate,
    ):
        raise TypeError(
            "preliminary_diffusion must be a "
            "PreliminaryDiffusionEstimate"
        )

    if not isinstance(drift_mode, Stage2DriftMode):
        raise TypeError(
            "drift_mode must be a Stage2DriftMode"
        )

    reduced = reduced_parameters_from_jump_optimizer_coordinates(
        coordinates=coordinates,
        sigma_upward=preliminary_diffusion.sigma_upward,
        sigma_downward=preliminary_diffusion.sigma_downward,
        rho=preliminary_diffusion.rho,
    )

    params = expand_reduced_parameters(
        reduced=reduced,
        mode=restriction_mode,
    )

    if drift_mode is Stage2DriftMode.FIX_PRELIMINARY_DRIFTS:
        params = replace(
            params,
            mu_upward=preliminary_diffusion.mu_upward,
            mu_downward=preliminary_diffusion.mu_downward,
        )

    return params


def stage2_gmm_residuals_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    preliminary_diffusion: PreliminaryDiffusionEstimate,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    drift_mode: Stage2DriftMode = (
        Stage2DriftMode.FIX_PRELIMINARY_DRIFTS
    ),
) -> np.ndarray:
    """Evaluate Stage 2 residuals with fixed diffusion parameters."""
    params = stage2_model_parameters_from_optimizer_coordinates(
        coordinates,
        preliminary_diffusion=preliminary_diffusion,
        restriction_mode=restriction_mode,
        drift_mode=drift_mode,
    )

    return gmm_residuals_from_model_parameters(
        params=params,
        empirical=empirical,
        theoretical_configuration=theoretical_configuration,
    )


def stage2_gmm_objective_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    preliminary_diffusion: PreliminaryDiffusionEstimate,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting | None = None,
    drift_mode: Stage2DriftMode = (
        Stage2DriftMode.FIX_PRELIMINARY_DRIFTS
    ),
) -> float:
    """Evaluate the Stage 2 identity- or HAC-weighted objective."""
    if (
        weighting is not None
        and empirical.names != weighting.condition_names
    ):
        raise ValueError(
            "empirical moment order must match HAC weighting order"
        )

    residuals = stage2_gmm_residuals_from_optimizer_coordinates(
        coordinates,
        preliminary_diffusion=preliminary_diffusion,
        empirical=empirical,
        restriction_mode=restriction_mode,
        theoretical_configuration=theoretical_configuration,
        drift_mode=drift_mode,
    )

    if weighting is None:
        return identity_weighted_gmm_objective(
            residuals=residuals,
        )

    return weighted_gmm_objective(
        residuals=residuals,
        weighting=weighting,
    )


def _validated_coordinate_bounds(
    bounds: tuple[tuple[float, float], ...] | None,
    *,
    coordinate_names: tuple[str, ...],
    stage_label: str,
) -> tuple[tuple[float, float], ...] | None:
    """Validate optional bounds against a named coordinate order."""
    if bounds is None:
        return None

    if not isinstance(bounds, tuple):
        raise TypeError(
            "coordinate_bounds must be a tuple or None"
        )

    expected_length = len(coordinate_names)

    if len(bounds) != expected_length:
        raise ValueError(
            "coordinate_bounds must contain one pair per "
            f"{stage_label} optimizer coordinate"
        )

    validated: list[tuple[float, float]] = []

    for name, bound in zip(
        coordinate_names,
        bounds,
        strict=True,
    ):
        if not isinstance(bound, tuple) or len(bound) != 2:
            raise TypeError(
                f"bound for {name} must be a two-value tuple"
            )

        lower, upper = bound

        if any(
            isinstance(value, bool)
            or not isinstance(value, Real)
            for value in bound
        ):
            raise TypeError(
                f"bound for {name} must contain real numbers"
            )

        if not isfinite(lower) or not isfinite(upper):
            raise ValueError(
                f"bound for {name} must be finite"
            )

        if lower >= upper:
            raise ValueError(
                f"lower bound for {name} must be less than "
                "its upper bound"
            )

        validated.append((float(lower), float(upper)))

    return tuple(validated)


def _validated_stage2_coordinate_bounds(
    bounds: tuple[tuple[float, float], ...] | None,
) -> tuple[tuple[float, float], ...] | None:
    """Validate optional bounds in Stage 2 coordinate order."""
    return _validated_coordinate_bounds(
        bounds,
        coordinate_names=JUMP_OPTIMIZER_COORDINATE_NAMES,
        stage_label="Stage 2",
    )


def _run_local_optimizer(
    *,
    raw_objective: Callable[[np.ndarray], float],
    initial_coordinates: np.ndarray,
    coordinate_names: tuple[str, ...],
    coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None,
    method: str,
    optimizer_options: Mapping[str, object] | None,
    invalid_objective_penalty: float,
) -> _LocalOptimizationOutcome:
    """Run one bounded local optimization with numerical penalties."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError(
            "method must be a nonempty string"
        )

    if (
        optimizer_options is not None
        and not isinstance(optimizer_options, Mapping)
    ):
        raise TypeError(
            "optimizer_options must be a mapping or None"
        )

    if (
        isinstance(invalid_objective_penalty, bool)
        or not isinstance(invalid_objective_penalty, Real)
    ):
        raise TypeError(
            "invalid_objective_penalty must be a real number"
        )

    if (
        not isfinite(invalid_objective_penalty)
        or invalid_objective_penalty <= 0.0
    ):
        raise ValueError(
            "invalid_objective_penalty must be finite and positive"
        )

    if initial_coordinates.shape != (len(coordinate_names),):
        raise ValueError(
            "initial_coordinates have an unexpected shape"
        )

    if coordinate_bounds is not None:
        for name, value, (lower, upper) in zip(
            coordinate_names,
            initial_coordinates,
            coordinate_bounds,
            strict=True,
        ):
            if not lower <= value <= upper:
                raise ValueError(
                    f"initial coordinate {name} lies outside "
                    "its configured bounds"
                )

    initial_objective = raw_objective(
        initial_coordinates
    )

    if initial_objective >= invalid_objective_penalty:
        raise ValueError(
            "invalid_objective_penalty must exceed the "
            "initial objective value"
        )

    objective_trajectory: list[float] = []
    invalid_evaluations = 0
    best_coordinates = initial_coordinates.copy()
    best_objective = float(initial_objective)

    def objective(coordinates: np.ndarray) -> float:
        nonlocal invalid_evaluations
        nonlocal best_coordinates
        nonlocal best_objective

        try:
            with np.errstate(
                over="raise",
                divide="raise",
                invalid="raise",
            ):
                value = raw_objective(coordinates)
        except (
            FloatingPointError,
            OverflowError,
            ValueError,
            np.linalg.LinAlgError,
        ):
            invalid_evaluations += 1
            value = float(invalid_objective_penalty)
        else:
            if value < best_objective:
                best_objective = float(value)
                best_coordinates = coordinates.copy()

        objective_trajectory.append(float(value))
        return float(value)

    default_options: dict[str, object] = {
        "maxiter": 500,
    }

    if method.upper() == "L-BFGS-B":
        default_options.update(
            {
                "ftol": 1e-10,
                "gtol": 1e-6,
                "maxls": 40,
            }
        )

    if optimizer_options is not None:
        default_options.update(dict(optimizer_options))

    optimizer_result = minimize(
        objective,
        initial_coordinates,
        method=method,
        bounds=coordinate_bounds,
        options=default_options,
    )
    reported_coordinates = np.asarray(
        optimizer_result.x,
        dtype=float,
    )
    used_best_fallback = False

    try:
        reported_objective = raw_objective(
            reported_coordinates
        )
    except (
        FloatingPointError,
        OverflowError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        final_coordinates = best_coordinates
        final_objective = best_objective
        used_best_fallback = True
    else:
        if best_objective < reported_objective:
            final_coordinates = best_coordinates
            final_objective = best_objective
        else:
            final_coordinates = reported_coordinates
            final_objective = float(reported_objective)

    message = str(optimizer_result.message)

    if used_best_fallback:
        message += (
            "; final optimizer coordinates were invalid, "
            "so the best valid evaluation was retained"
        )

    gradient_evaluations = getattr(
        optimizer_result,
        "njev",
        None,
    )
    iterations = getattr(
        optimizer_result,
        "nit",
        None,
    )

    return _LocalOptimizationOutcome(
        coordinates=tuple(
            float(value)
            for value in final_coordinates
        ),
        objective_value=float(final_objective),
        success=(
            bool(optimizer_result.success)
            and not used_best_fallback
        ),
        status=int(optimizer_result.status),
        message=message,
        iterations=(
            None if iterations is None else int(iterations)
        ),
        function_evaluations=int(optimizer_result.nfev),
        gradient_evaluations=(
            None
            if gradient_evaluations is None
            else int(gradient_evaluations)
        ),
        objective_trajectory=tuple(objective_trajectory),
        invalid_evaluations=invalid_evaluations,
    )


def estimate_preliminary_jumps(
    *,
    preliminary_diffusion: PreliminaryDiffusionEstimate,
    empirical: EmpiricalMomentVector,
    initial_reduced_parameters: ReducedModelParameters,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting | None = None,
    drift_mode: Stage2DriftMode = (
        Stage2DriftMode.FIX_PRELIMINARY_DRIFTS
    ),
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None = DEFAULT_STAGE2_COORDINATE_BOUNDS,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> PreliminaryJumpEstimate:
    """Estimate Stage 2 jump parameters with fixed Stage 1 diffusion."""
    if not isinstance(
        initial_reduced_parameters,
        ReducedModelParameters,
    ):
        raise TypeError(
            "initial_reduced_parameters must be a "
            "ReducedModelParameters"
        )

    if not isinstance(method, str) or not method.strip():
        raise ValueError(
            "method must be a nonempty string"
        )

    if (
        optimizer_options is not None
        and not isinstance(optimizer_options, Mapping)
    ):
        raise TypeError(
            "optimizer_options must be a mapping or None"
        )

    if (
        isinstance(invalid_objective_penalty, bool)
        or not isinstance(invalid_objective_penalty, Real)
    ):
        raise TypeError(
            "invalid_objective_penalty must be a real number"
        )

    if (
        not isfinite(invalid_objective_penalty)
        or invalid_objective_penalty <= 0.0
    ):
        raise ValueError(
            "invalid_objective_penalty must be finite and positive"
        )

    if weighting is not None:
        if not isinstance(weighting, HACWeighting):
            raise TypeError(
                "weighting must be a HACWeighting or None"
            )

        if empirical.names != weighting.condition_names:
            raise ValueError(
                "empirical moment order must match HAC weighting order"
            )

    validated_bounds = _validated_stage2_coordinate_bounds(
        coordinate_bounds,
    )
    initial_coordinates = (
        jump_optimizer_coordinates_from_reduced_parameters(
            reduced=initial_reduced_parameters,
        )
    )

    if validated_bounds is not None:
        for name, value, (lower, upper) in zip(
            JUMP_OPTIMIZER_COORDINATE_NAMES,
            initial_coordinates,
            validated_bounds,
            strict=True,
        ):
            if not lower <= value <= upper:
                raise ValueError(
                    f"initial coordinate {name} lies outside "
                    "its configured bounds"
                )

    initial_objective = (
        stage2_gmm_objective_from_optimizer_coordinates(
            initial_coordinates,
            preliminary_diffusion=preliminary_diffusion,
            empirical=empirical,
            restriction_mode=restriction_mode,
            theoretical_configuration=theoretical_configuration,
            weighting=weighting,
            drift_mode=drift_mode,
        )
    )

    if initial_objective >= invalid_objective_penalty:
        raise ValueError(
            "invalid_objective_penalty must exceed the "
            "initial objective value"
        )

    objective_trajectory: list[float] = []
    invalid_evaluations = 0
    best_coordinates = initial_coordinates.copy()
    best_objective = float(initial_objective)

    def objective(coordinates: np.ndarray) -> float:
        nonlocal invalid_evaluations
        nonlocal best_coordinates
        nonlocal best_objective

        try:
            with np.errstate(
                over="raise",
                divide="raise",
                invalid="raise",
            ):
                value = (
                    stage2_gmm_objective_from_optimizer_coordinates(
                        coordinates,
                        preliminary_diffusion=preliminary_diffusion,
                        empirical=empirical,
                        restriction_mode=restriction_mode,
                        theoretical_configuration=(
                            theoretical_configuration
                        ),
                        weighting=weighting,
                        drift_mode=drift_mode,
                    )
                )
        except (
            FloatingPointError,
            OverflowError,
            ValueError,
            np.linalg.LinAlgError,
        ):
            invalid_evaluations += 1
            value = float(invalid_objective_penalty)
        else:
            if value < best_objective:
                best_objective = float(value)
                best_coordinates = coordinates.copy()

        objective_trajectory.append(float(value))
        return float(value)

    default_options: dict[str, object] = {
        "maxiter": 500,
    }

    if method.upper() == "L-BFGS-B":
        default_options.update(
            {
                "ftol": 1e-10,
                "gtol": 1e-6,
                "maxls": 40,
            }
        )

    if optimizer_options is not None:
        default_options.update(dict(optimizer_options))

    optimizer_result = minimize(
        objective,
        initial_coordinates,
        method=method,
        bounds=validated_bounds,
        options=default_options,
    )

    reported_coordinates = np.asarray(
        optimizer_result.x,
        dtype=float,
    )
    used_best_fallback = False

    try:
        reported_objective = (
            stage2_gmm_objective_from_optimizer_coordinates(
                reported_coordinates,
                preliminary_diffusion=preliminary_diffusion,
                empirical=empirical,
                restriction_mode=restriction_mode,
                theoretical_configuration=(
                    theoretical_configuration
                ),
                weighting=weighting,
                drift_mode=drift_mode,
            )
        )
    except (
        FloatingPointError,
        OverflowError,
        ValueError,
        np.linalg.LinAlgError,
    ):
        final_coordinates = best_coordinates
        final_objective = best_objective
        used_best_fallback = True
    else:
        if best_objective < reported_objective:
            final_coordinates = best_coordinates
            final_objective = best_objective
        else:
            final_coordinates = reported_coordinates
            final_objective = float(reported_objective)

    final_model_parameters = (
        stage2_model_parameters_from_optimizer_coordinates(
            final_coordinates,
            preliminary_diffusion=preliminary_diffusion,
            restriction_mode=restriction_mode,
            drift_mode=drift_mode,
        )
    )
    final_reduced_parameters = (
        reduced_parameters_from_jump_optimizer_coordinates(
            coordinates=final_coordinates,
            sigma_upward=preliminary_diffusion.sigma_upward,
            sigma_downward=preliminary_diffusion.sigma_downward,
            rho=preliminary_diffusion.rho,
        )
    )
    final_residuals = (
        stage2_gmm_residuals_from_optimizer_coordinates(
            final_coordinates,
            preliminary_diffusion=preliminary_diffusion,
            empirical=empirical,
            restriction_mode=restriction_mode,
            theoretical_configuration=theoretical_configuration,
            drift_mode=drift_mode,
        )
    )
    final_theoretical_values = (
        empirical.values - final_residuals
    )
    message = str(optimizer_result.message)

    if used_best_fallback:
        message += (
            "; final optimizer coordinates were invalid, "
            "so the best valid evaluation was retained"
        )

    gradient_evaluations = getattr(
        optimizer_result,
        "njev",
        None,
    )
    iterations = getattr(
        optimizer_result,
        "nit",
        None,
    )

    return PreliminaryJumpEstimate(
        reduced_parameters=final_reduced_parameters,
        model_parameters=final_model_parameters,
        optimizer_coordinates=tuple(
            float(value)
            for value in final_coordinates
        ),
        objective_value=float(final_objective),
        theoretical_values=tuple(
            float(value)
            for value in final_theoretical_values
        ),
        residuals=tuple(
            float(value)
            for value in final_residuals
        ),
        success=(
            bool(optimizer_result.success)
            and not used_best_fallback
        ),
        status=int(optimizer_result.status),
        message=message,
        iterations=(
            None if iterations is None else int(iterations)
        ),
        function_evaluations=int(optimizer_result.nfev),
        gradient_evaluations=(
            None
            if gradient_evaluations is None
            else int(gradient_evaluations)
        ),
        method=method,
        restriction_mode=restriction_mode,
        drift_mode=drift_mode,
        weighting_method=(
            "identity"
            if weighting is None
            else "hac_newey_west_bartlett"
        ),
        objective_trajectory=tuple(objective_trajectory),
        invalid_evaluations=invalid_evaluations,
    )


def joint_gmm_objective_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting | None = None,
) -> float:
    """Evaluate the Stage 3 identity- or HAC-weighted objective."""
    if weighting is None:
        return identity_gmm_objective_from_optimizer_coordinates(
            coordinates,
            empirical=empirical,
            restriction_mode=restriction_mode,
            theoretical_configuration=theoretical_configuration,
        )

    return hac_gmm_objective_from_optimizer_coordinates(
        coordinates,
        empirical=empirical,
        restriction_mode=restriction_mode,
        theoretical_configuration=theoretical_configuration,
        weighting=weighting,
    )


def estimate_joint_gmm(
    *,
    empirical: EmpiricalMomentVector,
    initial_reduced_parameters: ReducedModelParameters,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting | None = None,
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None = DEFAULT_STAGE3_COORDINATE_BOUNDS,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> JointGMMEstimate:
    """Jointly estimate all reduced parameters in Stage 3."""
    if not isinstance(
        initial_reduced_parameters,
        ReducedModelParameters,
    ):
        raise TypeError(
            "initial_reduced_parameters must be a "
            "ReducedModelParameters"
        )

    if weighting is not None:
        if not isinstance(weighting, HACWeighting):
            raise TypeError(
                "weighting must be a HACWeighting or None"
            )

        if empirical.names != weighting.condition_names:
            raise ValueError(
                "empirical moment order must match HAC weighting order"
            )

    validated_bounds = _validated_coordinate_bounds(
        coordinate_bounds,
        coordinate_names=OPTIMIZER_COORDINATE_NAMES,
        stage_label="Stage 3",
    )
    initial_coordinates = (
        optimizer_coordinates_from_reduced_parameters(
            reduced=initial_reduced_parameters,
        )
    )

    def raw_objective(
        coordinates: np.ndarray,
    ) -> float:
        return joint_gmm_objective_from_optimizer_coordinates(
            coordinates,
            empirical=empirical,
            restriction_mode=restriction_mode,
            theoretical_configuration=theoretical_configuration,
            weighting=weighting,
        )

    optimizer_outcome = _run_local_optimizer(
        raw_objective=raw_objective,
        initial_coordinates=initial_coordinates,
        coordinate_names=OPTIMIZER_COORDINATE_NAMES,
        coordinate_bounds=validated_bounds,
        method=method,
        optimizer_options=optimizer_options,
        invalid_objective_penalty=(
            invalid_objective_penalty
        ),
    )
    final_coordinates = np.asarray(
        optimizer_outcome.coordinates,
        dtype=float,
    )
    final_reduced_parameters = (
        reduced_parameters_from_optimizer_coordinates(
            coordinates=final_coordinates,
        )
    )
    final_model_parameters = expand_reduced_parameters(
        reduced=final_reduced_parameters,
        mode=restriction_mode,
    )
    final_residuals = (
        gmm_residuals_from_optimizer_coordinates(
            final_coordinates,
            empirical=empirical,
            restriction_mode=restriction_mode,
            theoretical_configuration=theoretical_configuration,
        )
    )
    final_theoretical_values = (
        empirical.values - final_residuals
    )

    return JointGMMEstimate(
        reduced_parameters=final_reduced_parameters,
        model_parameters=final_model_parameters,
        optimizer_coordinates=(
            optimizer_outcome.coordinates
        ),
        objective_value=optimizer_outcome.objective_value,
        theoretical_values=tuple(
            float(value)
            for value in final_theoretical_values
        ),
        residuals=tuple(
            float(value)
            for value in final_residuals
        ),
        success=optimizer_outcome.success,
        status=optimizer_outcome.status,
        message=optimizer_outcome.message,
        iterations=optimizer_outcome.iterations,
        function_evaluations=(
            optimizer_outcome.function_evaluations
        ),
        gradient_evaluations=(
            optimizer_outcome.gradient_evaluations
        ),
        method=method,
        restriction_mode=restriction_mode,
        weighting_method=(
            "identity"
            if weighting is None
            else "hac_newey_west_bartlett"
        ),
        objective_trajectory=(
            optimizer_outcome.objective_trajectory
        ),
        invalid_evaluations=(
            optimizer_outcome.invalid_evaluations
        ),
    )


def estimate_joint_gmm_multistart(
    *,
    empirical: EmpiricalMomentVector,
    initial_reduced_parameters: ReducedModelParameters,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting | None = None,
    n_starts: int = 5,
    random_seed: int = 0,
    jitter_scale: float = 0.75,
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None = DEFAULT_STAGE3_COORDINATE_BOUNDS,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> JointGMMMultistartEstimate:
    """Run deterministic Stage 3 starts in optimizer-coordinate space."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, int):
        raise TypeError(
            "n_starts must be an integer"
        )

    if n_starts < 1:
        raise ValueError(
            "n_starts must be at least one"
        )

    if (
        isinstance(random_seed, bool)
        or not isinstance(random_seed, int)
    ):
        raise TypeError(
            "random_seed must be an integer"
        )

    if (
        isinstance(jitter_scale, bool)
        or not isinstance(jitter_scale, Real)
    ):
        raise TypeError(
            "jitter_scale must be a real number"
        )

    if not isfinite(jitter_scale) or jitter_scale <= 0.0:
        raise ValueError(
            "jitter_scale must be finite and positive"
        )

    validated_bounds = _validated_coordinate_bounds(
        coordinate_bounds,
        coordinate_names=OPTIMIZER_COORDINATE_NAMES,
        stage_label="Stage 3",
    )
    base_coordinates = (
        optimizer_coordinates_from_reduced_parameters(
            reduced=initial_reduced_parameters,
        )
    )
    rng = np.random.default_rng(random_seed)
    starts = [base_coordinates]

    for _ in range(1, n_starts):
        candidate = (
            base_coordinates
            + rng.normal(
                loc=0.0,
                scale=float(jitter_scale),
                size=base_coordinates.shape,
            )
        )

        if validated_bounds is not None:
            lower = np.fromiter(
                (
                    bound[0]
                    for bound in validated_bounds
                ),
                dtype=float,
            )
            upper = np.fromiter(
                (
                    bound[1]
                    for bound in validated_bounds
                ),
                dtype=float,
            )
            candidate = np.clip(
                candidate,
                lower,
                upper,
            )

        starts.append(candidate)

    runs: list[JointGMMEstimate] = []

    for start_coordinates in starts:
        start_parameters = (
            reduced_parameters_from_optimizer_coordinates(
                coordinates=start_coordinates,
            )
        )
        runs.append(
            estimate_joint_gmm(
                empirical=empirical,
                initial_reduced_parameters=start_parameters,
                restriction_mode=restriction_mode,
                theoretical_configuration=(
                    theoretical_configuration
                ),
                weighting=weighting,
                method=method,
                coordinate_bounds=validated_bounds,
                optimizer_options=optimizer_options,
                invalid_objective_penalty=(
                    invalid_objective_penalty
                ),
            )
        )

    best_start_index = min(
        range(len(runs)),
        key=lambda index: runs[index].objective_value,
    )

    return JointGMMMultistartEstimate(
        best_result=runs[best_start_index],
        runs=tuple(runs),
        best_start_index=best_start_index,
        random_seed=random_seed,
        jitter_scale=float(jitter_scale),
    )


def fit_three_stage_gmm(
    *,
    returns: pd.DataFrame,
    initial_reduced_parameters: ReducedModelParameters,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    conditions: tuple[MomentCondition, ...] | None = None,
    column_map: Mapping[
        ReturnCoordinate,
        tuple[str, str],
    ] | None = None,
    truncation_threshold: float = 0.02,
    truncation_mode: DiffusionTruncationMode = (
        DiffusionTruncationMode.SEPARATE
    ),
    weighting_method: GMMWeightingMethod = (
        GMMWeightingMethod.HAC
    ),
    hac_bandwidth: int | None = None,
    hac_ridge: float = 1e-8,
    hac_pseudoinverse_rcond: float = 1e-12,
    stage2_drift_mode: Stage2DriftMode = (
        Stage2DriftMode.FIX_PRELIMINARY_DRIFTS
    ),
    stage2_method: str = "L-BFGS-B",
    stage2_coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None = DEFAULT_STAGE2_COORDINATE_BOUNDS,
    stage2_optimizer_options: Mapping[
        str, object
    ] | None = None,
    stage3_n_starts: int = 5,
    stage3_random_seed: int = 0,
    stage3_jitter_scale: float = 0.75,
    stage3_method: str = "L-BFGS-B",
    stage3_coordinate_bounds: tuple[
        tuple[float, float], ...
    ] | None = DEFAULT_STAGE3_COORDINATE_BOUNDS,
    stage3_optimizer_options: Mapping[
        str, object
    ] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> ThreeStageGMMEstimate:
    """Fit the source-inspired three-stage GMM pipeline."""
    if not isinstance(weighting_method, GMMWeightingMethod):
        raise TypeError(
            "weighting_method must be a GMMWeightingMethod"
        )

    selected_conditions = (
        moment_registry()
        if conditions is None
        else conditions
    )
    empirical = EmpiricalMomentVector.from_returns(
        returns=returns,
        conditions=selected_conditions,
        column_map=column_map,
    )
    stage1_moments = (
        calculate_preliminary_diffusion_moments(
            returns=returns,
            threshold=truncation_threshold,
            mode=truncation_mode,
            column_map=column_map,
        )
    )
    stage1 = estimate_preliminary_diffusion(
        moments=stage1_moments,
        year_fraction=(
            theoretical_configuration.year_fraction
        ),
    )
    contributions: MomentContributionMatrix | None = None
    weighting: HACWeighting | None = None

    if weighting_method is GMMWeightingMethod.HAC:
        contributions = build_moment_contribution_matrix(
            returns=returns,
            conditions=selected_conditions,
            column_map=column_map,
        )
        weighting = build_hac_weighting(
            contributions=contributions,
            bandwidth=hac_bandwidth,
            ridge=hac_ridge,
            pseudoinverse_rcond=(
                hac_pseudoinverse_rcond
            ),
        )

    stage2 = estimate_preliminary_jumps(
        preliminary_diffusion=stage1,
        empirical=empirical,
        initial_reduced_parameters=(
            initial_reduced_parameters
        ),
        restriction_mode=restriction_mode,
        theoretical_configuration=(
            theoretical_configuration
        ),
        weighting=weighting,
        drift_mode=stage2_drift_mode,
        method=stage2_method,
        coordinate_bounds=stage2_coordinate_bounds,
        optimizer_options=stage2_optimizer_options,
        invalid_objective_penalty=(
            invalid_objective_penalty
        ),
    )
    stage3 = estimate_joint_gmm_multistart(
        empirical=empirical,
        initial_reduced_parameters=(
            stage2.reduced_parameters
        ),
        restriction_mode=restriction_mode,
        theoretical_configuration=(
            theoretical_configuration
        ),
        weighting=weighting,
        n_starts=stage3_n_starts,
        random_seed=stage3_random_seed,
        jitter_scale=stage3_jitter_scale,
        method=stage3_method,
        coordinate_bounds=stage3_coordinate_bounds,
        optimizer_options=stage3_optimizer_options,
        invalid_objective_penalty=(
            invalid_objective_penalty
        ),
    )

    return ThreeStageGMMEstimate(
        empirical_moments=empirical,
        moment_contributions=contributions,
        weighting=weighting,
        stage1=stage1,
        stage2=stage2,
        stage3=stage3,
        weighting_method=weighting_method,
    )
