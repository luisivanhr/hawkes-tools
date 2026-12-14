"""Generalized method of moments objective calculations."""

import numpy as np

from ._jump_distributions import (
    JumpSizeSpecification,
)
from ._parameters import (
    ModelParameters,
    RestrictionMode,
    expand_reduced_parameters,
    reduced_parameters_from_optimizer_coordinates,
)
from ._theoretical_moments import (
    TheoreticalMomentConfiguration,
    evaluate_theoretical_moment_vector,
)
from ._empirical_moments import (
    EmpiricalMomentVector,
)
from ._weighting import HACWeighting


def _validated_residual_values(
    *,
    residuals: np.ndarray,
) -> np.ndarray:
    """Validate a one-dimensional real GMM residual vector."""
    if not isinstance(residuals, np.ndarray):
        raise TypeError(
            "residuals must be a NumPy array"
        )

    if residuals.ndim != 1:
        raise ValueError(
            "residuals must be one-dimensional"
        )

    if residuals.size == 0:
        raise ValueError(
            "residuals must not be empty"
        )

    if (
        not np.issubdtype(residuals.dtype, np.number)
        or np.iscomplexobj(residuals)
    ):
        raise TypeError(
            "residuals must contain real numeric values"
        )

    values = residuals.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError(
            "residuals must contain only finite values"
        )

    return values


def gmm_residual_vector(
    *,
    empirical: EmpiricalMomentVector,
    theoretical_values: np.ndarray,
) -> np.ndarray:
    """Calculate empirical-minus-theoretical moment residuals."""
    if not isinstance(empirical, EmpiricalMomentVector):
        raise TypeError(
            "empirical must be an EmpiricalMomentVector"
        )

    if not isinstance(theoretical_values, np.ndarray):
        raise TypeError(
            "theoretical_values must be a NumPy array"
        )

    expected_shape = empirical.values.shape

    if theoretical_values.shape != expected_shape:
        raise ValueError(
            "theoretical_values must have shape "
            f"{expected_shape}"
        )

    if (
        not np.issubdtype(
            theoretical_values.dtype,
            np.number,
        )
        or np.iscomplexobj(theoretical_values)
    ):
        raise TypeError(
            "theoretical_values must contain real "
            "numeric values"
        )

    values = theoretical_values.astype(
        float,
        copy=False,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "theoretical_values must contain only "
            "finite values"
        )

    residuals = empirical.values - values

    if not np.isfinite(residuals).all():
        raise ValueError(
            "GMM residuals must contain only finite values"
        )

    return residuals


def identity_weighted_gmm_objective(
    *,
    residuals: np.ndarray,
) -> float:
    """Calculate the unnormalized identity-weighted GMM objective."""
    values = _validated_residual_values(
        residuals=residuals,
    )

    objective = float(values @ values)

    if not np.isfinite(objective):
        raise ValueError(
            "GMM objective is not finite"
        )

    return objective


def weighted_gmm_objective(
    *,
    residuals: np.ndarray,
    weighting: HACWeighting,
) -> float:
    """Calculate an unnormalized HAC-weighted GMM objective."""
    values = _validated_residual_values(
        residuals=residuals,
    )

    if not isinstance(weighting, HACWeighting):
        raise TypeError(
            "weighting must be a HACWeighting"
        )

    expected_shape = values.shape

    if weighting.moment_scales.shape != expected_shape:
        raise ValueError(
            "residuals must have the same length as "
            "the HAC moment vector"
        )

    if weighting.moment_importance_weights.shape != expected_shape:
        raise ValueError(
            "residuals must have the same length as "
            "the HAC moment-importance vector"
        )

    scaled_residuals = (
        values / weighting.moment_scales
    )
    importance_scaled_residuals = (
        np.sqrt(weighting.moment_importance_weights)
        * scaled_residuals
    )
    objective = float(
        importance_scaled_residuals
        @ weighting.inverse_scaled_covariance
        @ importance_scaled_residuals
    )

    if not np.isfinite(objective):
        raise ValueError(
            "GMM objective is not finite"
        )

    numerical_tolerance = 1e-12 * max(
        1.0,
        float(
            importance_scaled_residuals
            @ importance_scaled_residuals
        ),
    )

    if objective < -numerical_tolerance:
        raise ValueError(
            "HAC weighting produced a negative GMM objective"
        )

    return max(objective, 0.0)


def gmm_residuals_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
) -> np.ndarray:
    """Evaluate GMM residuals from unconstrained coordinates."""
    reduced = reduced_parameters_from_optimizer_coordinates(
        coordinates=coordinates,
    )

    params = expand_reduced_parameters(
        reduced=reduced,
        mode=restriction_mode,
    )

    return gmm_residuals_from_model_parameters(
        params=params,
        empirical=empirical,
        theoretical_configuration=theoretical_configuration,
    )


def gmm_residuals_from_model_parameters(
    *,
    params: ModelParameters,
    empirical: EmpiricalMomentVector,
    theoretical_configuration: TheoreticalMomentConfiguration,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate GMM residuals from fully expanded model parameters."""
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


def identity_gmm_objective_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
) -> float:
    """Evaluate the complete identity-weighted GMM objective."""
    residuals = gmm_residuals_from_optimizer_coordinates(
        coordinates,
        empirical=empirical,
        restriction_mode=restriction_mode,
        theoretical_configuration=theoretical_configuration,
    )

    return identity_weighted_gmm_objective(
        residuals=residuals,
    )


def hac_gmm_objective_from_optimizer_coordinates(
    coordinates: np.ndarray,
    *,
    empirical: EmpiricalMomentVector,
    restriction_mode: RestrictionMode,
    theoretical_configuration: TheoreticalMomentConfiguration,
    weighting: HACWeighting,
) -> float:
    """Evaluate the complete HAC-weighted GMM objective."""
    if not isinstance(weighting, HACWeighting):
        raise TypeError(
            "weighting must be a HACWeighting"
        )

    if empirical.names != weighting.condition_names:
        raise ValueError(
            "empirical moment order must match HAC weighting order"
        )

    residuals = gmm_residuals_from_optimizer_coordinates(
        coordinates,
        empirical=empirical,
        restriction_mode=restriction_mode,
        theoretical_configuration=theoretical_configuration,
    )

    return weighted_gmm_objective(
        residuals=residuals,
        weighting=weighting,
    )
