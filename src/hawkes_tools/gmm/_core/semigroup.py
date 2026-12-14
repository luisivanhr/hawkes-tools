"""Polynomial-basis evaluation and semigroup calculations."""

from collections.abc import Mapping, Sequence
from math import prod

from scipy.sparse import spmatrix
from scipy.sparse.linalg import expm_multiply

import numpy as np

from .basis import Exponent


def evaluate_basis(
    exponents: tuple[Exponent, ...],
    state: Sequence[float],
) -> np.ndarray:
    """Evaluate every ordered basis monomial at one state."""
    if not exponents:
        raise ValueError("exponents must not be empty")

    n_variables = len(exponents[0])

    if len(state) != n_variables:
        raise ValueError(
            f"state must contain {n_variables} components"
        )

    if any(len(exponent) != n_variables for exponent in exponents):
        raise ValueError("all exponents must have the same length")

    return np.asarray(
        [
            prod(
                value**power
                for value, power in zip(
                    state,
                    exponent,
                    strict=True,
                )
            )
            for exponent in exponents
        ],
        dtype=float,
    )


def propagate_basis(
    generator_matrix: spmatrix,
    basis_values: np.ndarray,
    horizon: float,
) -> np.ndarray:
    """Compute exp(horizon * A) applied to a basis-value vector."""
    if not np.isfinite(horizon) or horizon < 0:
        raise ValueError("horizon must be finite and nonnegative")

    if generator_matrix.shape[0] != generator_matrix.shape[1]:
        raise ValueError("generator_matrix must be square")

    values = np.asarray(basis_values, dtype=float)

    if values.ndim != 1:
        raise ValueError("basis_values must be one-dimensional")

    if len(values) != generator_matrix.shape[0]:
        raise ValueError(
            "basis_values length must match the generator dimension"
        )

    if horizon == 0:
        return values.copy()

    return np.asarray(
        expm_multiply(
            horizon * generator_matrix,
            values,
        ),
        dtype=float,
    )


def propagate_selector(
    generator_matrix: spmatrix,
    selector: np.ndarray,
    horizon: float,
) -> np.ndarray:
    """Compute exp(horizon * A.T) applied to a selector vector."""
    return propagate_basis(
        generator_matrix=generator_matrix.transpose(),
        basis_values=selector,
        horizon=horizon,
    )


def selector_vector(
    target: Exponent,
    exponent_index: Mapping[Exponent, int],
) -> np.ndarray:
    """Construct the basis selector for one target monomial."""
    try:
        target_index = exponent_index[target]
    except KeyError as error:
        raise ValueError(
            f"target exponent {target} is not in the basis"
        ) from error

    selector = np.zeros(len(exponent_index), dtype=float)
    selector[target_index] = 1.0

    return selector


def stationary_basis_moments(
    *,
    generator_matrix: spmatrix,
    exponents: tuple[Exponent, ...],
) -> np.ndarray:
    """Solve for stationary moments in an ordered polynomial basis."""
    if not exponents:
        raise ValueError("exponents must not be empty")

    if len(exponents) != len(set(exponents)):
        raise ValueError("exponents must be unique")

    n_variables = len(exponents[0])

    if any(
        len(exponent) != n_variables
        for exponent in exponents
    ):
        raise ValueError(
            "all exponents must have the same length"
        )

    basis_size = len(exponents)

    if generator_matrix.shape != (
        basis_size,
        basis_size,
    ):
        raise ValueError(
            "generator_matrix shape must match "
            "the basis size"
        )

    constant_exponent = (0,) * n_variables

    try:
        constant_index = exponents.index(
            constant_exponent
        )
    except ValueError as error:
        raise ValueError(
            "exponents must contain the constant monomial"
        ) from error

    system = np.asarray(
        generator_matrix.toarray(),
        dtype=float,
    )

    if not np.isfinite(system).all():
        raise ValueError(
            "generator_matrix must contain finite values"
        )

    if not np.allclose(
        system[constant_index],
        0.0,
        rtol=0.0,
        atol=1e-14,
    ):
        raise ValueError(
            "the generator row for the constant "
            "monomial must be zero"
        )

    stationary_system = system.copy()
    right_hand_side = np.zeros(
        basis_size,
        dtype=float,
    )

    stationary_system[constant_index, :] = 0.0
    stationary_system[
        constant_index,
        constant_index,
    ] = 1.0
    right_hand_side[constant_index] = 1.0

    try:
        moments = np.linalg.solve(
            stationary_system,
            right_hand_side,
        )
    except np.linalg.LinAlgError as error:
        raise ValueError(
            "stationary moment system is singular"
        ) from error

    residual = system @ moments
    residual_scale = max(
        1.0,
        np.linalg.norm(system, ord=np.inf)
        * np.linalg.norm(moments, ord=np.inf),
    )

    if np.linalg.norm(
        residual,
        ord=np.inf,
    ) > 1e-10 * residual_scale:
        raise RuntimeError(
            "stationary moments do not satisfy "
            "the generator equations"
        )

    return moments
