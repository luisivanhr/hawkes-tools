"""Stage-1 diffusion estimation and shared local-optimizer utilities."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .coordinates import AssetCoordinate
from .empirical_moments import DEFAULT_RETURN_COLUMNS


class DiffusionTruncationMode(Enum):
    """Rules for applying the Stage-1 absolute-return threshold."""

    JOINT = "joint"
    SEPARATE = "separate"


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionTruncationMasks:
    """Date-aligned masks used by the preliminary diffusion fit."""

    asset_1: pd.Series
    asset_2: pd.Series
    cross_moment: pd.Series
    threshold: float
    mode: DiffusionTruncationMode


@dataclass(frozen=True, slots=True, kw_only=True)
class PreliminaryDiffusionMoments:
    """Five truncated moments used by the exactly identified Stage 1."""

    asset_1_mean: float
    asset_2_mean: float
    asset_1_second_raw: float
    asset_2_second_raw: float
    cross_raw: float
    asset_1_observations: int
    asset_2_observations: int
    cross_observations: int
    threshold: float
    truncation_mode: DiffusionTruncationMode

    @property
    def values(self) -> np.ndarray:
        """Return moments in asset-1-first estimation order."""
        return np.array(
            [
                self.asset_1_mean,
                self.asset_2_mean,
                self.asset_1_second_raw,
                self.asset_2_second_raw,
                self.cross_raw,
            ],
            dtype=float,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreliminaryDiffusionEstimate:
    """Closed-form Stage-1 diffusion estimate and diagnostics."""

    mu_1: float
    mu_2: float
    sigma_1: float
    sigma_2: float
    rho: float
    year_fraction: float
    empirical_moments: PreliminaryDiffusionMoments
    theoretical_values: tuple[float, ...]
    residuals: tuple[float, ...]
    objective_value: float
    method: str = "closed_form_exactly_identified_gmm"


@dataclass(frozen=True, slots=True, kw_only=True)
class _LocalOptimizationOutcome:
    """Normalized result from one local optimizer run."""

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


def _return_series(
    *,
    returns: pd.DataFrame,
    coordinate: AssetCoordinate,
    column_map: Mapping[AssetCoordinate, tuple[str, str]],
) -> pd.Series:
    """Select and validate one return series from the canonical frame."""
    try:
        column = column_map[coordinate]
    except KeyError as error:
        raise ValueError(
            f"column_map has no entry for {coordinate.name}"
        ) from error

    if (
        not isinstance(column, tuple)
        or len(column) != 2
        or any(not isinstance(level, str) for level in column)
    ):
        raise TypeError("column_map values must be two-string tuples")

    if column not in returns.columns:
        raise ValueError(f"returns is missing column {column}")

    series = returns.loc[:, column]

    if not pd.api.types.is_numeric_dtype(series):
        raise TypeError(f"return column {column} must be numeric")

    nonmissing = series.dropna().to_numpy(dtype=float)

    if not np.isfinite(nonmissing).all():
        raise ValueError(f"return column {column} contains non-finite values")

    return series


def build_diffusion_truncation_masks(
    *,
    returns: pd.DataFrame,
    threshold: float = 0.02,
    mode: DiffusionTruncationMode = DiffusionTruncationMode.SEPARATE,
    column_map: Mapping[AssetCoordinate, tuple[str, str]] | None = None,
) -> DiffusionTruncationMasks:
    """Construct chronological Stage-1 masks without compressing dates."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("returns must not be empty")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns index must be a DatetimeIndex")

    if not returns.index.is_unique:
        raise ValueError("returns index must contain unique timestamps")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("returns must be sorted chronologically")

    if not returns.columns.is_unique:
        raise ValueError("returns columns must be unique")

    if isinstance(threshold, bool) or not isinstance(threshold, Real):
        raise TypeError("threshold must be a real number")

    if not np.isfinite(threshold) or not 0.0 < threshold < 1.0:
        raise ValueError(
            "threshold must be finite and lie strictly between 0 and 1"
        )

    if not isinstance(mode, DiffusionTruncationMode):
        raise TypeError("mode must be a DiffusionTruncationMode")

    effective_map = DEFAULT_RETURN_COLUMNS if column_map is None else column_map

    if not isinstance(effective_map, Mapping):
        raise TypeError("column_map must be a mapping")

    asset_1_returns = _return_series(
        returns=returns,
        coordinate=AssetCoordinate.ASSET_1,
        column_map=effective_map,
    )
    asset_2_returns = _return_series(
        returns=returns,
        coordinate=AssetCoordinate.ASSET_2,
        column_map=effective_map,
    )
    asset_1_individual = (
        asset_1_returns.notna() & asset_1_returns.abs().le(threshold)
    )
    asset_2_individual = (
        asset_2_returns.notna() & asset_2_returns.abs().le(threshold)
    )
    cross_moment = asset_1_individual & asset_2_individual

    if mode is DiffusionTruncationMode.JOINT:
        asset_1 = cross_moment.copy()
        asset_2 = cross_moment.copy()
    else:
        asset_1 = asset_1_individual
        asset_2 = asset_2_individual

    return DiffusionTruncationMasks(
        asset_1=asset_1.rename("asset_1"),
        asset_2=asset_2.rename("asset_2"),
        cross_moment=cross_moment.rename("cross_moment"),
        threshold=float(threshold),
        mode=mode,
    )


def calculate_preliminary_diffusion_moments(
    *,
    returns: pd.DataFrame,
    threshold: float = 0.02,
    mode: DiffusionTruncationMode = DiffusionTruncationMode.SEPARATE,
    column_map: Mapping[AssetCoordinate, tuple[str, str]] | None = None,
) -> PreliminaryDiffusionMoments:
    """Calculate the first, second, and cross moments for Stage 1."""
    masks = build_diffusion_truncation_masks(
        returns=returns,
        threshold=threshold,
        mode=mode,
        column_map=column_map,
    )
    effective_map = DEFAULT_RETURN_COLUMNS if column_map is None else column_map
    asset_1_returns = returns.loc[
        :, effective_map[AssetCoordinate.ASSET_1]
    ]
    asset_2_returns = returns.loc[
        :, effective_map[AssetCoordinate.ASSET_2]
    ]
    asset_1_sample = asset_1_returns.loc[masks.asset_1]
    asset_2_sample = asset_2_returns.loc[masks.asset_2]
    paired_1 = asset_1_returns.loc[masks.cross_moment]
    paired_2 = asset_2_returns.loc[masks.cross_moment]

    if asset_1_sample.empty:
        raise ValueError("no asset-1 observations survive truncation")

    if asset_2_sample.empty:
        raise ValueError("no asset-2 observations survive truncation")

    if paired_1.empty:
        raise ValueError("no paired observations survive truncation")

    return PreliminaryDiffusionMoments(
        asset_1_mean=float(asset_1_sample.mean()),
        asset_2_mean=float(asset_2_sample.mean()),
        asset_1_second_raw=float(asset_1_sample.pow(2).mean()),
        asset_2_second_raw=float(asset_2_sample.pow(2).mean()),
        cross_raw=float((paired_1 * paired_2).mean()),
        asset_1_observations=len(asset_1_sample),
        asset_2_observations=len(asset_2_sample),
        cross_observations=len(paired_1),
        threshold=masks.threshold,
        truncation_mode=masks.mode,
    )


def estimate_preliminary_diffusion(
    *,
    moments: PreliminaryDiffusionMoments,
    year_fraction: float = 1.0 / 252.0,
) -> PreliminaryDiffusionEstimate:
    """Solve the five exactly identified pure-diffusion equations."""
    if not isinstance(moments, PreliminaryDiffusionMoments):
        raise TypeError("moments must be PreliminaryDiffusionMoments")

    if isinstance(year_fraction, bool) or not isinstance(year_fraction, Real):
        raise TypeError("year_fraction must be a real number")

    if not np.isfinite(year_fraction) or year_fraction <= 0.0:
        raise ValueError("year_fraction must be finite and positive")

    if not np.isfinite(moments.values).all():
        raise ValueError("preliminary empirical moments must be finite")

    variance_1 = moments.asset_1_second_raw - moments.asset_1_mean**2
    variance_2 = moments.asset_2_second_raw - moments.asset_2_mean**2

    if variance_1 <= 0.0:
        raise ValueError("truncated asset-1 variance must be positive")

    if variance_2 <= 0.0:
        raise ValueError("truncated asset-2 variance must be positive")

    mu_1 = moments.asset_1_mean / year_fraction
    mu_2 = moments.asset_2_mean / year_fraction
    sigma_1 = float(np.sqrt(variance_1 / year_fraction))
    sigma_2 = float(np.sqrt(variance_2 / year_fraction))
    covariance = (
        moments.cross_raw - moments.asset_1_mean * moments.asset_2_mean
    )
    rho = covariance / (sigma_1 * sigma_2 * year_fraction)

    if not np.isfinite(rho) or not -1.0 < rho < 1.0:
        raise ValueError(
            "truncated diffusion correlation must lie strictly between -1 and 1"
        )

    theoretical = np.array(
        [
            mu_1 * year_fraction,
            mu_2 * year_fraction,
            sigma_1**2 * year_fraction + (mu_1 * year_fraction) ** 2,
            sigma_2**2 * year_fraction + (mu_2 * year_fraction) ** 2,
            rho * sigma_1 * sigma_2 * year_fraction
            + mu_1 * mu_2 * year_fraction**2,
        ],
        dtype=float,
    )
    residuals = moments.values - theoretical

    return PreliminaryDiffusionEstimate(
        mu_1=float(mu_1),
        mu_2=float(mu_2),
        sigma_1=sigma_1,
        sigma_2=sigma_2,
        rho=float(rho),
        year_fraction=float(year_fraction),
        empirical_moments=moments,
        theoretical_values=tuple(float(value) for value in theoretical),
        residuals=tuple(float(value) for value in residuals),
        objective_value=float(residuals @ residuals),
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
        raise TypeError("coordinate_bounds must be a tuple or None")

    if len(bounds) != len(coordinate_names):
        raise ValueError(
            "coordinate_bounds must contain one pair per "
            f"{stage_label} optimizer coordinate"
        )

    validated: list[tuple[float, float]] = []

    for name, bound in zip(coordinate_names, bounds, strict=True):
        if not isinstance(bound, tuple) or len(bound) != 2:
            raise TypeError(f"bound for {name} must be a two-value tuple")

        lower, upper = bound

        if any(
            isinstance(value, bool) or not isinstance(value, Real)
            for value in bound
        ):
            raise TypeError(f"bound for {name} must contain real numbers")

        if not isfinite(lower) or not isfinite(upper):
            raise ValueError(f"bound for {name} must be finite")

        if lower >= upper:
            raise ValueError(
                f"lower bound for {name} must be less than its upper bound"
            )

        validated.append((float(lower), float(upper)))

    return tuple(validated)


def _run_local_optimizer(
    *,
    raw_objective: Callable[[np.ndarray], float],
    initial_coordinates: np.ndarray,
    coordinate_names: tuple[str, ...],
    coordinate_bounds: tuple[tuple[float, float], ...] | None,
    method: str,
    optimizer_options: Mapping[str, object] | None,
    invalid_objective_penalty: float,
) -> _LocalOptimizationOutcome:
    """Run one bounded local optimization with transparent penalties."""
    if not isinstance(method, str) or not method.strip():
        raise ValueError("method must be a nonempty string")

    if optimizer_options is not None and not isinstance(
        optimizer_options, Mapping
    ):
        raise TypeError("optimizer_options must be a mapping or None")

    if isinstance(invalid_objective_penalty, bool) or not isinstance(
        invalid_objective_penalty, Real
    ):
        raise TypeError("invalid_objective_penalty must be a real number")

    if (
        not isfinite(invalid_objective_penalty)
        or invalid_objective_penalty <= 0.0
    ):
        raise ValueError(
            "invalid_objective_penalty must be finite and positive"
        )

    if initial_coordinates.shape != (len(coordinate_names),):
        raise ValueError("initial_coordinates have an unexpected shape")

    if coordinate_bounds is not None:
        for name, value, (lower, upper) in zip(
            coordinate_names,
            initial_coordinates,
            coordinate_bounds,
            strict=True,
        ):
            if not lower <= value <= upper:
                raise ValueError(
                    f"initial coordinate {name} lies outside its configured bounds"
                )

    initial_objective = raw_objective(initial_coordinates)

    if initial_objective >= invalid_objective_penalty:
        raise ValueError(
            "invalid_objective_penalty must exceed the initial objective value"
        )

    objective_trajectory: list[float] = []
    invalid_evaluations = 0
    best_coordinates = initial_coordinates.copy()
    best_objective = float(initial_objective)

    def objective(coordinates: np.ndarray) -> float:
        nonlocal invalid_evaluations, best_coordinates, best_objective

        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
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

    options: dict[str, object] = {"maxiter": 500}

    if method.upper() == "L-BFGS-B":
        options.update({"ftol": 1e-10, "gtol": 1e-6, "maxls": 40})

    if optimizer_options is not None:
        options.update(dict(optimizer_options))

    result = minimize(
        objective,
        initial_coordinates,
        method=method,
        bounds=coordinate_bounds,
        options=options,
    )
    reported_coordinates = np.asarray(result.x, dtype=float)
    used_best_fallback = False

    try:
        reported_objective = raw_objective(reported_coordinates)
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

    message = str(result.message)

    if used_best_fallback:
        message += (
            "; final optimizer coordinates were invalid, so the best valid "
            "evaluation was retained"
        )

    iterations = getattr(result, "nit", None)
    gradient_evaluations = getattr(result, "njev", None)
    return _LocalOptimizationOutcome(
        coordinates=tuple(float(value) for value in final_coordinates),
        objective_value=float(final_objective),
        success=bool(result.success) and not used_best_fallback,
        status=int(result.status),
        message=message,
        iterations=None if iterations is None else int(iterations),
        function_evaluations=int(result.nfev),
        gradient_evaluations=(
            None
            if gradient_evaluations is None
            else int(gradient_evaluations)
        ),
        objective_trajectory=tuple(objective_trajectory),
        invalid_evaluations=invalid_evaluations,
    )
