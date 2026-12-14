"""Parameters for the one-sided bivariate mutually exciting jump-diffusion."""

from enum import Enum

from dataclasses import dataclass, fields, replace
from numbers import Real
from math import isfinite
import numpy as np
from scipy.special import expit, logit

from ._jump_distributions import (
    JumpSizeSpecification,
)


class RestrictionMode(Enum):
    """Supported reduced-model restriction interpretations."""

    PAPER_RESTRICTIONS = "paper_restrictions"
    EXACT_STATIONARY_MEAN_RESTRICTIONS = (
        "exact_stationary_mean_restrictions"
    )


OPTIMIZER_COORDINATE_NAMES: tuple[str, ...] = (
    "log_sigma_upward",
    "log_sigma_downward",
    "atanh_rho",
    "log_l_upward",
    "log_l_downward",
    "log_stationary_mean_intensity_upward",
    "log_stationary_mean_intensity_downward",
    "logit_kappa",
    "log_epsilon_upward_from_upward",
    "log_epsilon_upward_from_downward",
    "log_epsilon_downward_from_upward",
    "log_epsilon_downward_from_downward",
)

JUMP_OPTIMIZER_COORDINATE_NAMES: tuple[str, ...] = (
    OPTIMIZER_COORDINATE_NAMES[3:]
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReducedModelParameters:
    """Free parameters of the final restricted model."""

    sigma_upward: float
    sigma_downward: float
    rho: float

    l_upward: float | None
    l_downward: float | None

    stationary_mean_intensity_upward: float
    stationary_mean_intensity_downward: float
    kappa: float

    epsilon_upward_from_upward: float
    epsilon_upward_from_downward: float
    epsilon_downward_from_upward: float
    epsilon_downward_from_downward: float

    def __post_init__(self) -> None:
        for parameter_field in fields(self):
            name = parameter_field.name
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")

            if not isfinite(value):
                raise ValueError(f"{name} must be finite")

        positive_parameters = (
            "sigma_upward",
            "sigma_downward",
            "l_upward",
            "l_downward",
            "stationary_mean_intensity_upward",
            "stationary_mean_intensity_downward",
        )

        for name in positive_parameters:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        excitation_parameters = (
            "epsilon_upward_from_upward",
            "epsilon_upward_from_downward",
            "epsilon_downward_from_upward",
            "epsilon_downward_from_downward",
        )

        for name in excitation_parameters:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

        if not -1 < self.rho < 1:
            raise ValueError(
                "rho must lie strictly between -1 and 1"
            )

        if not 0 < self.kappa < 1:
            raise ValueError(
                "kappa must lie strictly between 0 and 1"
            )


def reduced_parameters_from_optimizer_coordinates(
    *,
    coordinates: np.ndarray,
) -> ReducedModelParameters:
    """Transform an unconstrained optimizer vector into valid parameters."""
    if not isinstance(coordinates, np.ndarray):
        raise TypeError("coordinates must be a NumPy array")

    expected_shape = (
        len(OPTIMIZER_COORDINATE_NAMES),
    )

    if coordinates.shape != expected_shape:
        raise ValueError(
            f"coordinates must have shape {expected_shape}"
        )

    if (
        not np.issubdtype(coordinates.dtype, np.number)
        or np.iscomplexobj(coordinates)
    ):
        raise TypeError(
            "coordinates must contain real numeric values"
        )

    values = coordinates.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError(
            "coordinates must contain only finite values"
        )

    (
        log_sigma_upward,
        log_sigma_downward,
        atanh_rho,
        log_l_upward,
        log_l_downward,
        log_mean_upward,
        log_mean_downward,
        logit_kappa,
        log_epsilon_upward_from_upward,
        log_epsilon_upward_from_downward,
        log_epsilon_downward_from_upward,
        log_epsilon_downward_from_downward,
    ) = values

    return ReducedModelParameters(
        sigma_upward=float(np.exp(log_sigma_upward)),
        sigma_downward=float(np.exp(log_sigma_downward)),
        rho=float(np.tanh(atanh_rho)),
        l_upward=float(np.exp(log_l_upward)),
        l_downward=float(np.exp(log_l_downward)),
        stationary_mean_intensity_upward=float(
            np.exp(log_mean_upward)
        ),
        stationary_mean_intensity_downward=float(
            np.exp(log_mean_downward)
        ),
        kappa=float(expit(logit_kappa)),
        epsilon_upward_from_upward=float(
            np.exp(log_epsilon_upward_from_upward)
        ),
        epsilon_upward_from_downward=float(
            np.exp(log_epsilon_upward_from_downward)
        ),
        epsilon_downward_from_upward=float(
            np.exp(log_epsilon_downward_from_upward)
        ),
        epsilon_downward_from_downward=float(
            np.exp(log_epsilon_downward_from_downward)
        ),
    )


def optimizer_coordinates_from_reduced_parameters(
    *,
    reduced: ReducedModelParameters,
) -> np.ndarray:
    """Transform reduced parameters into optimizer coordinates."""
    if not isinstance(reduced, ReducedModelParameters):
        raise TypeError(
            "reduced must be ReducedModelParameters"
        )

    excitations = (
        reduced.epsilon_upward_from_upward,
        reduced.epsilon_upward_from_downward,
        reduced.epsilon_downward_from_upward,
        reduced.epsilon_downward_from_downward,
    )

    if any(excitation <= 0 for excitation in excitations):
        raise ValueError(
            "exact-zero excitations do not have finite "
            "logarithmic optimizer coordinates"
        )

    return np.array(
        [
            np.log(reduced.sigma_upward),
            np.log(reduced.sigma_downward),
            np.arctanh(reduced.rho),
            np.log(reduced.l_upward),
            np.log(reduced.l_downward),
            np.log(
                reduced.stationary_mean_intensity_upward
            ),
            np.log(
                reduced.stationary_mean_intensity_downward
            ),
            logit(reduced.kappa),
            np.log(reduced.epsilon_upward_from_upward),
            np.log(reduced.epsilon_upward_from_downward),
            np.log(reduced.epsilon_downward_from_upward),
            np.log(reduced.epsilon_downward_from_downward),
        ],
        dtype=float,
    )


def reduced_parameters_from_jump_optimizer_coordinates(
    *,
    coordinates: np.ndarray,
    sigma_upward: float,
    sigma_downward: float,
    rho: float,
) -> ReducedModelParameters:
    """Transform Stage 2 jump coordinates with fixed diffusion values."""
    if not isinstance(coordinates, np.ndarray):
        raise TypeError(
            "coordinates must be a NumPy array"
        )

    expected_shape = (
        len(JUMP_OPTIMIZER_COORDINATE_NAMES),
    )

    if coordinates.shape != expected_shape:
        raise ValueError(
            f"coordinates must have shape {expected_shape}"
        )

    if (
        not np.issubdtype(coordinates.dtype, np.number)
        or np.iscomplexobj(coordinates)
    ):
        raise TypeError(
            "coordinates must contain real numeric values"
        )

    values = coordinates.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError(
            "coordinates must contain only finite values"
        )

    fixed_values = {
        "sigma_upward": sigma_upward,
        "sigma_downward": sigma_downward,
        "rho": rho,
    }

    for name, value in fixed_values.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(
                f"{name} must be a real number"
            )

        if not isfinite(value):
            raise ValueError(
                f"{name} must be finite"
            )

    if sigma_upward <= 0.0:
        raise ValueError("sigma_upward must be positive")

    if sigma_downward <= 0.0:
        raise ValueError("sigma_downward must be positive")

    if not -1.0 < rho < 1.0:
        raise ValueError(
            "rho must lie strictly between -1 and 1"
        )

    complete_coordinates = np.concatenate(
        (
            np.array(
                [
                    np.log(sigma_upward),
                    np.log(sigma_downward),
                    np.arctanh(rho),
                ],
                dtype=float,
            ),
            values,
        )
    )

    return reduced_parameters_from_optimizer_coordinates(
        coordinates=complete_coordinates,
    )


def jump_optimizer_coordinates_from_reduced_parameters(
    *,
    reduced: ReducedModelParameters,
) -> np.ndarray:
    """Return only the jump/intensity optimizer coordinates."""
    complete_coordinates = (
        optimizer_coordinates_from_reduced_parameters(
            reduced=reduced,
        )
    )

    return complete_coordinates[3:].copy()


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelParameters:
    """Named continuous-time parameters for the four-state model."""

    mu_upward: float
    mu_downward: float
    sigma_upward: float
    sigma_downward: float
    rho: float

    l_upward: float
    l_downward: float

    lambda_0_upward: float
    lambda_0_downward: float
    lambda_bar_upward: float
    lambda_bar_downward: float
    delta_upward: float
    delta_downward: float

    epsilon_upward_from_upward: float
    epsilon_upward_from_downward: float
    epsilon_downward_from_upward: float
    epsilon_downward_from_downward: float

    def __post_init__(self) -> None:
        for parameter_field in fields(self):
            name = parameter_field.name
            value = getattr(self, name)

            if name in ("l_upward", "l_downward") and value is None:
                continue

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")

            if not isfinite(value):
                raise ValueError(f"{name} must be finite")

        positive_parameters = (
            "sigma_upward",
            "sigma_downward",
            "l_upward",
            "l_downward",
            "lambda_0_upward",
            "lambda_0_downward",
            "lambda_bar_upward",
            "lambda_bar_downward",
            "delta_upward",
            "delta_downward",
        )

        for name in positive_parameters:
            value = getattr(self, name)

            if value is not None and value <= 0:
                raise ValueError(f"{name} must be positive")

        if (self.l_upward is None) != (self.l_downward is None):
            raise ValueError(
                "l_upward and l_downward must either both be provided or both be None"
            )

        excitation_parameters = (
            "epsilon_upward_from_upward",
            "epsilon_upward_from_downward",
            "epsilon_downward_from_upward",
            "epsilon_downward_from_downward",
        )

        for name in excitation_parameters:
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")

        if not -1 < self.rho < 1:
            raise ValueError("rho must lie strictly between -1 and 1")

        branching_matrix = np.array(
            [
                [
                    self.epsilon_downward_from_downward / self.delta_downward,
                    self.epsilon_downward_from_upward / self.delta_downward,
                ],
                [
                    self.epsilon_upward_from_downward / self.delta_upward,
                    self.epsilon_upward_from_upward / self.delta_upward,
                ],
            ],
            dtype=float,
        )
        branching_radius = float(
            np.max(np.abs(np.linalg.eigvals(branching_matrix)))
        )

        if not isfinite(branching_radius) or branching_radius >= 1.0:
            raise ValueError("Hawkes stability condition is violated")


def hawkes_branching_matrix(
    *,
    params: ModelParameters,
) -> np.ndarray:
    """Return the integrated excitation kernel in downward-upward order."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    return np.array(
        [
            [
                params.epsilon_downward_from_downward / params.delta_downward,
                params.epsilon_downward_from_upward / params.delta_downward,
            ],
            [
                params.epsilon_upward_from_downward / params.delta_upward,
                params.epsilon_upward_from_upward / params.delta_upward,
            ],
        ],
        dtype=float,
    )


def stationary_mean_intensities(
    *,
    params: ModelParameters,
) -> tuple[float, float]:
    """Return stationary DOWNWARD and UPWARD intensities from the full mean system."""
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    decay = np.diag(
        np.array([params.delta_downward, params.delta_upward], dtype=float)
    )
    excitation = np.array(
        [
            [params.epsilon_downward_from_downward, params.epsilon_downward_from_upward],
            [params.epsilon_upward_from_downward, params.epsilon_upward_from_upward],
        ],
        dtype=float,
    )
    baseline = np.array(
        [params.lambda_bar_downward, params.lambda_bar_upward],
        dtype=float,
    )
    means = np.linalg.solve(
        decay - excitation,
        decay @ baseline,
    )

    if not np.isfinite(means).all() or np.any(means <= 0.0):
        raise ValueError(
            "stationary mean intensities must be finite and positive"
        )

    return float(means[0]), float(means[1])


def expand_reduced_parameters(
    *,
    reduced: ReducedModelParameters,
    mode: RestrictionMode,
) -> ModelParameters:
    """Expand reduced parameters under an explicit restriction mode."""
    if not isinstance(reduced, ReducedModelParameters):
        raise TypeError(
            "reduced must be ReducedModelParameters"
        )

    if not isinstance(mode, RestrictionMode):
        raise TypeError(
            "mode must be a RestrictionMode"
        )

    mean_upward = reduced.stationary_mean_intensity_upward
    mean_downward = reduced.stationary_mean_intensity_downward
    one_minus_kappa = 1.0 - reduced.kappa

    mu_upward = -mean_upward / reduced.l_upward
    mu_downward = mean_downward / reduced.l_downward

    lambda_bar_upward = reduced.kappa * mean_upward
    lambda_bar_downward = reduced.kappa * mean_downward

    if mode is RestrictionMode.PAPER_RESTRICTIONS:
        delta_upward = (
            reduced.epsilon_upward_from_upward
            + reduced.epsilon_upward_from_downward
        ) / one_minus_kappa

        delta_downward = (
            reduced.epsilon_downward_from_upward
            + reduced.epsilon_downward_from_downward
        ) / one_minus_kappa

    else:
        delta_upward = (
            reduced.epsilon_upward_from_upward * mean_upward
            + reduced.epsilon_upward_from_downward * mean_downward
        ) / (one_minus_kappa * mean_upward)

        delta_downward = (
            reduced.epsilon_downward_from_upward * mean_upward
            + reduced.epsilon_downward_from_downward * mean_downward
        ) / (one_minus_kappa * mean_downward)

    return ModelParameters(
        mu_upward=mu_upward,
        mu_downward=mu_downward,
        sigma_upward=reduced.sigma_upward,
        sigma_downward=reduced.sigma_downward,
        rho=reduced.rho,
        l_upward=reduced.l_upward,
        l_downward=reduced.l_downward,
        lambda_0_upward=mean_upward,
        lambda_0_downward=mean_downward,
        lambda_bar_upward=lambda_bar_upward,
        lambda_bar_downward=lambda_bar_downward,
        delta_upward=delta_upward,
        delta_downward=delta_downward,
        epsilon_upward_from_upward=reduced.epsilon_upward_from_upward,
        epsilon_upward_from_downward=reduced.epsilon_upward_from_downward,
        epsilon_downward_from_upward=reduced.epsilon_downward_from_upward,
        epsilon_downward_from_downward=reduced.epsilon_downward_from_downward,
    )
