"""Expanded parameters used by the four-state polynomial generator."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from math import isfinite
from numbers import Real

import numpy as np

from .jump_distributions import JumpSizeSpecification


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelParameters:
    """Continuous-time parameters in asset-1, asset-2 coordinate order."""

    mu_1: float
    mu_2: float
    sigma_1: float
    sigma_2: float
    rho: float

    l_1: float | None
    l_2: float | None

    lambda_0_1: float
    lambda_0_2: float
    lambda_bar_1: float
    lambda_bar_2: float
    delta_1: float
    delta_2: float

    epsilon_1_from_1: float
    epsilon_1_from_2: float
    epsilon_2_from_1: float
    epsilon_2_from_2: float

    def __post_init__(self) -> None:
        for parameter_field in fields(self):
            name = parameter_field.name
            value = getattr(self, name)

            if name in ("l_1", "l_2") and value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")

            if not isfinite(value):
                raise ValueError(f"{name} must be finite")

        for name in (
            "sigma_1",
            "sigma_2",
            "l_1",
            "l_2",
            "lambda_0_1",
            "lambda_0_2",
            "lambda_bar_1",
            "lambda_bar_2",
            "delta_1",
            "delta_2",
        ):
            value = getattr(self, name)

            if value is not None and value <= 0.0:
                raise ValueError(f"{name} must be positive")

        if (self.l_1 is None) != (self.l_2 is None):
            raise ValueError(
                "l_1 and l_2 must either both be provided or both be None"
            )

        for name in (
            "epsilon_1_from_1",
            "epsilon_1_from_2",
            "epsilon_2_from_1",
            "epsilon_2_from_2",
        ):
            if getattr(self, name) < 0.0:
                raise ValueError(f"{name} must be nonnegative")

        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must lie strictly between -1 and 1")

        if not isfinite(self.branching_ratio) or self.branching_ratio >= 1.0:
            raise ValueError("Hawkes stability condition is violated")

    @property
    def excitation_matrix(self) -> np.ndarray:
        """Return jump excitation in receiving-row, source-column order."""
        return np.array(
            [
                [self.epsilon_1_from_1, self.epsilon_1_from_2],
                [self.epsilon_2_from_1, self.epsilon_2_from_2],
            ],
            dtype=float,
        )

    @property
    def decay_matrix(self) -> np.ndarray:
        """Return the diagonal intensity mean-reversion matrix."""
        return np.diag([self.delta_1, self.delta_2]).astype(float)

    @property
    def branching_matrix(self) -> np.ndarray:
        """Return the integrated exponential Hawkes kernel."""
        return np.linalg.solve(self.decay_matrix, self.excitation_matrix)

    @property
    def branching_ratio(self) -> float:
        """Return the spectral radius controlling Hawkes stability."""
        return float(
            np.max(np.abs(np.linalg.eigvals(self.branching_matrix)))
        )


def hawkes_branching_matrix(*, params: ModelParameters) -> np.ndarray:
    """Return a defensive copy of the integrated excitation kernel."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    return params.branching_matrix.copy()


def stationary_mean_intensities(
    *,
    params: ModelParameters,
) -> tuple[float, float]:
    """Solve the two-dimensional stationary Hawkes mean system."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    baseline = np.array(
        [params.lambda_bar_1, params.lambda_bar_2],
        dtype=float,
    )
    means = np.linalg.solve(
        params.decay_matrix - params.excitation_matrix,
        params.decay_matrix @ baseline,
    )

    if not np.isfinite(means).all() or np.any(means <= 0.0):
        raise ValueError(
            "stationary mean intensities must be finite and positive"
        )

    return float(means[0]), float(means[1])


def with_zero_expected_return_drifts(
    *,
    params: ModelParameters,
    jump_size_specification: JumpSizeSpecification,
    stationary_mean_intensity_1: float,
    stationary_mean_intensity_2: float,
) -> ModelParameters:
    """Set drifts so both stationary expected log returns are zero."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    if not isinstance(jump_size_specification, JumpSizeSpecification):
        raise TypeError(
            "jump_size_specification must be a JumpSizeSpecification"
        )

    values = {
        "stationary_mean_intensity_1": stationary_mean_intensity_1,
        "stationary_mean_intensity_2": stationary_mean_intensity_2,
    }

    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")

    return replace(
        params,
        mu_1=(
            -stationary_mean_intensity_1
            * jump_size_specification.asset_1.raw_moment(1)
        ),
        mu_2=(
            -stationary_mean_intensity_2
            * jump_size_specification.asset_2.raw_moment(1)
        ),
    )
