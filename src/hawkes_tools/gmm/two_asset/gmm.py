"""Generalized method of moments residuals and objectives."""

from __future__ import annotations

import numpy as np

from .empirical_moments import EmpiricalMomentVector
from .jump_distributions import JumpSizeSpecification
from .model_parameters import ModelParameters
from .theoretical_moments import (
    TheoreticalMomentConfiguration,
    evaluate_theoretical_moment_vector,
)
from .weighting import HACWeighting


def _validated_residual_values(*, residuals: np.ndarray) -> np.ndarray:
    """Return a validated one-dimensional real residual vector."""
    if not isinstance(residuals, np.ndarray):
        raise TypeError("residuals must be a NumPy array")

    if residuals.ndim != 1:
        raise ValueError("residuals must be one-dimensional")

    if residuals.size == 0:
        raise ValueError("residuals must not be empty")

    if (
        not np.issubdtype(residuals.dtype, np.number)
        or np.iscomplexobj(residuals)
    ):
        raise TypeError("residuals must contain real numeric values")

    values = residuals.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("residuals must contain only finite values")

    return values


def gmm_residual_vector(
    *,
    empirical: EmpiricalMomentVector,
    theoretical_values: np.ndarray,
) -> np.ndarray:
    """Calculate empirical-minus-theoretical moment residuals."""
    if not isinstance(empirical, EmpiricalMomentVector):
        raise TypeError("empirical must be an EmpiricalMomentVector")

    if not isinstance(theoretical_values, np.ndarray):
        raise TypeError("theoretical_values must be a NumPy array")

    if theoretical_values.shape != empirical.values.shape:
        raise ValueError(
            "theoretical_values must have shape "
            f"{empirical.values.shape}"
        )

    if (
        not np.issubdtype(theoretical_values.dtype, np.number)
        or np.iscomplexobj(theoretical_values)
    ):
        raise TypeError(
            "theoretical_values must contain real numeric values"
        )

    values = theoretical_values.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError(
            "theoretical_values must contain only finite values"
        )

    residuals = empirical.values - values

    if not np.isfinite(residuals).all():
        raise ValueError("GMM residuals must contain only finite values")

    return residuals


def identity_weighted_gmm_objective(*, residuals: np.ndarray) -> float:
    """Return the unnormalized identity-weighted GMM criterion."""
    values = _validated_residual_values(residuals=residuals)
    objective = float(values @ values)

    if not np.isfinite(objective):
        raise ValueError("GMM objective is not finite")

    return objective


def weighted_gmm_objective(
    *,
    residuals: np.ndarray,
    weighting: HACWeighting,
) -> float:
    """Return the scaled, importance-adjusted HAC GMM criterion."""
    values = _validated_residual_values(residuals=residuals)

    if not isinstance(weighting, HACWeighting):
        raise TypeError("weighting must be a HACWeighting")

    if weighting.moment_scales.shape != values.shape:
        raise ValueError(
            "residuals must have the same length as the HAC moment vector"
        )

    if weighting.moment_importance_weights.shape != values.shape:
        raise ValueError(
            "residuals must have the same length as the HAC "
            "moment-importance vector"
        )

    scaled = values / weighting.moment_scales
    importance_scaled = (
        np.sqrt(weighting.moment_importance_weights) * scaled
    )
    objective = float(
        importance_scaled
        @ weighting.inverse_scaled_covariance
        @ importance_scaled
    )

    if not np.isfinite(objective):
        raise ValueError("GMM objective is not finite")

    tolerance = 1e-12 * max(1.0, float(importance_scaled @ importance_scaled))

    if objective < -tolerance:
        raise ValueError("HAC weighting produced a negative GMM objective")

    return max(objective, 0.0)


def gmm_residuals_from_model_parameters(
    *,
    params: ModelParameters,
    empirical: EmpiricalMomentVector,
    theoretical_configuration: TheoreticalMomentConfiguration,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate the full theoretical engine and form GMM residuals."""
    theoretical_values = evaluate_theoretical_moment_vector(
        conditions=empirical.conditions,
        params=params,
        configuration=theoretical_configuration,
        jump_size_specification=jump_size_specification,
    )
    return gmm_residual_vector(
        empirical=empirical,
        theoretical_values=theoretical_values,
    )
