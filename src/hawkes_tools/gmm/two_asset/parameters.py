"""Restrictions and optimizer coordinates for the constant-volatility model."""

from dataclasses import dataclass, fields
from enum import Enum
from math import isfinite
from numbers import Real

import numpy as np

from .model_parameters import ModelParameters


class CoordinateMode(Enum):
    """Optimizer coordinate systems available for diagnostic comparison."""

    DIRECT = "direct"
    TRANSFORMED = "transformed"


STAGE2_PARAMETER_NAMES: tuple[str, ...] = (
    "alpha",
    "epsilon_1_from_1",
    "epsilon_1_from_2",
    "epsilon_2_from_1",
    "epsilon_2_from_2",
    "lambda_infinity",
)

STAGE3_PARAMETER_NAMES: tuple[str, ...] = (
    *STAGE2_PARAMETER_NAMES,
    "sigma_1",
    "sigma_2",
    "rho",
    "mu_1",
    "mu_2",
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstantVolParameters:
    """The 11 free parameters of the bivariate empirical model."""

    alpha: float
    epsilon_1_from_1: float
    epsilon_1_from_2: float
    epsilon_2_from_1: float
    epsilon_2_from_2: float
    lambda_infinity: float
    sigma_1: float
    sigma_2: float
    rho: float
    mu_1: float
    mu_2: float

    def __post_init__(self) -> None:
        for parameter_field in fields(self):
            name = parameter_field.name
            value = getattr(self, name)

            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")

            if not isfinite(value):
                raise ValueError(f"{name} must be finite")

        for name in ("alpha", "lambda_infinity", "sigma_1", "sigma_2"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be positive")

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

        if self.branching_ratio >= 1.0:
            raise ValueError("Hawkes stability condition is violated")

    @property
    def excitation_matrix(self) -> np.ndarray:
        """Return the excitation matrix in asset_1-asset_2 order."""
        return np.array(
            [
                [self.epsilon_1_from_1, self.epsilon_1_from_2],
                [self.epsilon_2_from_1, self.epsilon_2_from_2],
            ],
            dtype=float,
        )

    @property
    def branching_matrix(self) -> np.ndarray:
        """Return the integrated exponential Hawkes kernel."""
        return self.excitation_matrix / self.alpha

    @property
    def branching_ratio(self) -> float:
        """Return the spectral radius of the branching matrix."""
        return float(
            np.max(np.abs(np.linalg.eigvals(self.branching_matrix)))
        )

    @property
    def stationary_mean_intensities(self) -> tuple[float, float]:
        """Return stationary ASSET_1 and ASSET_2 jump intensities."""
        means = np.linalg.solve(
            np.eye(2, dtype=float) - self.branching_matrix,
            np.full(2, self.lambda_infinity, dtype=float),
        )

        if not np.isfinite(means).all() or np.any(means <= 0.0):
            raise ValueError(
                "stationary mean intensities must be finite and positive"
            )

        return float(means[0]), float(means[1])


def expand_parameters(
    *,
    reduced: ConstantVolParameters,
) -> ModelParameters:
    """Expand the 11 free parameters into the generator parameter object."""
    if not isinstance(reduced, ConstantVolParameters):
        raise TypeError("reduced must be ConstantVolParameters")

    mean_1, mean_2 = reduced.stationary_mean_intensities

    return ModelParameters(
        mu_2=reduced.mu_2,
        mu_1=reduced.mu_1,
        sigma_2=reduced.sigma_2,
        sigma_1=reduced.sigma_1,
        rho=reduced.rho,
        l_2=None,
        l_1=None,
        lambda_0_2=mean_2,
        lambda_0_1=mean_1,
        lambda_bar_2=reduced.lambda_infinity,
        lambda_bar_1=reduced.lambda_infinity,
        delta_2=reduced.alpha,
        delta_1=reduced.alpha,
        epsilon_2_from_2=reduced.epsilon_2_from_2,
        epsilon_2_from_1=reduced.epsilon_2_from_1,
        epsilon_1_from_2=reduced.epsilon_1_from_2,
        epsilon_1_from_1=reduced.epsilon_1_from_1,
    )


def _validated_coordinates(
    *,
    coordinates: np.ndarray,
    expected_size: int,
) -> np.ndarray:
    """Validate an optimizer coordinate vector."""
    if not isinstance(coordinates, np.ndarray):
        raise TypeError("coordinates must be a NumPy array")

    if coordinates.shape != (expected_size,):
        raise ValueError(
            f"coordinates must have shape {(expected_size,)}"
        )

    if (
        not np.issubdtype(coordinates.dtype, np.number)
        or np.iscomplexobj(coordinates)
    ):
        raise TypeError("coordinates must contain real numeric values")

    values = coordinates.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("coordinates must contain only finite values")

    return values


def parameters_from_coordinates(
    *,
    coordinates: np.ndarray,
    mode: CoordinateMode,
) -> ConstantVolParameters:
    """Construct all 11 parameters from direct or transformed coordinates."""
    if not isinstance(mode, CoordinateMode):
        raise TypeError("mode must be an CoordinateMode")

    values = _validated_coordinates(
        coordinates=coordinates,
        expected_size=len(STAGE3_PARAMETER_NAMES),
    )

    if mode is CoordinateMode.DIRECT:
        economic_values = values
    else:
        economic_values = values.copy()
        economic_values[:8] = np.exp(economic_values[:8])
        economic_values[8] = np.tanh(economic_values[8])

    return ConstantVolParameters(
        **dict(
            zip(
                STAGE3_PARAMETER_NAMES,
                (float(value) for value in economic_values),
                strict=True,
            )
        )
    )


def stage2_parameters_from_coordinates(
    *,
    coordinates: np.ndarray,
    mode: CoordinateMode,
    sigma_1: float,
    sigma_2: float,
    rho: float,
    mu_1: float,
    mu_2: float,
) -> ConstantVolParameters:
    """Construct Stage 2 parameters with fixed continuous estimates."""
    if not isinstance(mode, CoordinateMode):
        raise TypeError("mode must be an CoordinateMode")

    values = _validated_coordinates(
        coordinates=coordinates,
        expected_size=len(STAGE2_PARAMETER_NAMES),
    )

    if mode is CoordinateMode.TRANSFORMED:
        values = np.exp(values)

    stage2_values = dict(
        zip(
            STAGE2_PARAMETER_NAMES,
            (float(value) for value in values),
            strict=True,
        )
    )

    return ConstantVolParameters(
        **stage2_values,
        sigma_1=sigma_1,
        sigma_2=sigma_2,
        rho=rho,
        mu_1=mu_1,
        mu_2=mu_2,
    )


def coordinates_from_parameters(
    *,
    parameters: ConstantVolParameters,
    mode: CoordinateMode,
) -> np.ndarray:
    """Return all 11 parameters in the requested coordinate system."""
    if not isinstance(parameters, ConstantVolParameters):
        raise TypeError("parameters must be ConstantVolParameters")

    if not isinstance(mode, CoordinateMode):
        raise TypeError("mode must be an CoordinateMode")

    values = np.fromiter(
        (
            getattr(parameters, name)
            for name in STAGE3_PARAMETER_NAMES
        ),
        dtype=float,
    )

    if mode is CoordinateMode.TRANSFORMED:
        if np.any(values[:8] <= 0.0):
            raise ValueError(
                "transformed coordinates require strictly positive "
                "excitation coefficients"
            )

        values[:8] = np.log(values[:8])
        values[8] = np.arctanh(values[8])

    return values


def stage2_coordinates_from_parameters(
    *,
    parameters: ConstantVolParameters,
    mode: CoordinateMode,
) -> np.ndarray:
    """Return the six Hawkes coordinates used in Stage 2."""
    complete = coordinates_from_parameters(
        parameters=parameters,
        mode=mode,
    )
    return complete[: len(STAGE2_PARAMETER_NAMES)].copy()


def reference_parameters(
    *,
    pair: str = "US_UK",
) -> ConstantVolParameters:
    """Return a Table 3 point-estimate fixture in paper asset order."""
    published: dict[str, tuple[float, ...]] = {
        "US_UK": (115.0, 95.5, 11.2, 23.8, 77.7, 0.50, 0.146, 0.149, 0.219, 0.164, 0.126),
        "US_JA": (116.8, 98.0, 10.0, 14.6, 92.6, 0.52, 0.150, 0.188, 0.357, 0.141, 0.052),
        "US_HK": (98.4, 78.7, 0.1, 20.0, 78.4, 2.15, 0.139, 0.162, 0.894, 0.206, 0.353),
        "US_MX": (118.9, 114.1, 0.0, 9.9, 108.3, 0.07, 0.179, 0.242, 0.603, 0.078, 0.161),
    }

    try:
        values = published[pair]
    except KeyError as error:
        raise ValueError(
            f"pair must be one of {tuple(published)}"
        ) from error

    return ConstantVolParameters(
        **dict(
            zip(
                STAGE3_PARAMETER_NAMES,
                values,
                strict=True,
            )
        )
    )
