"""Basis embeddings and semigroup operations for interval and lagged moments."""
import numpy as np
from scipy.sparse import csr_matrix, spmatrix

from .basis import Exponent, build_exponent_index
from .semigroup import propagate_basis, propagate_selector


def build_basis_embedding(
    source_exponents: tuple[Exponent, ...],
    target_exponents: tuple[Exponent, ...],
) -> csr_matrix:
    """Embed an ordered source basis into an ordered target basis."""
    if not source_exponents:
        raise ValueError("source_exponents must not be empty")

    if not target_exponents:
        raise ValueError("target_exponents must not be empty")

    n_variables = len(target_exponents[0])

    if any(
        len(exponent) != n_variables
        for exponent in target_exponents
    ):
        raise ValueError(
            "all target exponents must have the same length"
        )

    if any(
        len(exponent) != n_variables
        for exponent in source_exponents
    ):
        raise ValueError(
            "source and target exponents must have the same length"
        )

    if len(source_exponents) != len(set(source_exponents)):
        raise ValueError("source_exponents must be unique")

    target_index = build_exponent_index(target_exponents)

    row_indices: list[int] = []
    column_indices: list[int] = []

    for source_index, exponent in enumerate(source_exponents):
        try:
            target_row = target_index[exponent]
        except KeyError as error:
            raise ValueError(
                f"source exponent {exponent} is not in the target basis"
            ) from error

        row_indices.append(target_row)
        column_indices.append(source_index)

    data = [1.0] * len(source_exponents)

    return csr_matrix(
        (data, (row_indices, column_indices)),
        shape=(len(target_exponents), len(source_exponents)),
        dtype=float,
    )


def build_multiplication_lift(
    *,
    source_exponents: tuple[Exponent, ...],
    target_exponents: tuple[Exponent, ...],
    multiplier_index: int,
) -> csr_matrix:
    """Build L such that L @ H_target(s) = s_i * H_source(s)."""
    if not target_exponents:
        raise ValueError("target_exponents must not be empty")

    n_variables = len(target_exponents[0])

    if isinstance(multiplier_index, bool) or not isinstance(
        multiplier_index,
        int,
    ):
        raise TypeError("multiplier_index must be an integer")

    if not 0 <= multiplier_index < n_variables:
        raise ValueError("multiplier_index is out of bounds")

    multiplier = [0] * n_variables
    multiplier[multiplier_index] = 1

    return build_monomial_multiplication_lift(
        source_exponents=source_exponents,
        target_exponents=target_exponents,
        multiplier=tuple(multiplier),
    )


def build_monomial_multiplication_lift(
    *,
    source_exponents: tuple[Exponent, ...],
    target_exponents: tuple[Exponent, ...],
    multiplier: Exponent,
) -> csr_matrix:
    """Build L such that L @ H_target(s) = s**m * H_source(s)."""
    if not source_exponents:
        raise ValueError("source_exponents must not be empty")

    if not target_exponents:
        raise ValueError("target_exponents must not be empty")

    n_variables = len(target_exponents[0])

    if any(
        len(exponent) != n_variables
        for exponent in target_exponents
    ):
        raise ValueError(
            "all target exponents must have the same length"
        )

    if any(
        len(exponent) != n_variables
        for exponent in source_exponents
    ):
        raise ValueError(
            "source and target exponents must have the same length"
        )

    if not isinstance(multiplier, tuple):
        raise TypeError("multiplier must be an exponent tuple")

    if len(multiplier) != n_variables:
        raise ValueError(
            "multiplier and basis exponents must have the same length"
        )

    if any(
        isinstance(power, bool) or not isinstance(power, int)
        for power in multiplier
    ):
        raise TypeError("multiplier powers must be integers")

    if any(power < 0 for power in multiplier):
        raise ValueError("multiplier powers must be nonnegative")

    if len(source_exponents) != len(set(source_exponents)):
        raise ValueError("source_exponents must be unique")

    target_index = build_exponent_index(target_exponents)

    row_indices: list[int] = []
    column_indices: list[int] = []

    for source_row, source_exponent in enumerate(source_exponents):
        multiplied_exponent = tuple(
            source_power + multiplier_power
            for source_power, multiplier_power in zip(
                source_exponent,
                multiplier,
                strict=True,
            )
        )

        try:
            target_column = target_index[multiplied_exponent]
        except KeyError as error:
            raise ValueError(
                f"multiplied exponent {multiplied_exponent} "
                "is not in the target basis"
            ) from error

        row_indices.append(source_row)
        column_indices.append(target_column)

    data = [1.0] * len(source_exponents)

    return csr_matrix(
        (data, (row_indices, column_indices)),
        shape=(len(source_exponents), len(target_exponents)),
        dtype=float,
    )


def two_stage_raw_moment(
    *,
    return_generator_matrix: spmatrix,
    intensity_generator_matrix: spmatrix,
    intensity_embedding: spmatrix,
    selector: np.ndarray,
    initial_intensity_basis_values: np.ndarray,
    return_horizon: float,
    intensity_horizon: float,
) -> float:
    """Compute one raw moment using the two-stage semigroup construction."""
    expected_embedding_shape = (
        return_generator_matrix.shape[0],
        intensity_generator_matrix.shape[0],
    )

    if intensity_embedding.shape != expected_embedding_shape:
        raise ValueError(
            "intensity_embedding shape must equal "
            "(return basis size, intensity basis size)"
        )

    inner_coefficients = propagate_selector(
        generator_matrix=return_generator_matrix,
        selector=selector,
        horizon=return_horizon,
    )

    outer_intensity_moments = propagate_basis(
        generator_matrix=intensity_generator_matrix,
        basis_values=initial_intensity_basis_values,
        horizon=intensity_horizon,
    )

    embedded_intensity_moments = (
        intensity_embedding @ outer_intensity_moments
    )

    return float(
        inner_coefficients @ embedded_intensity_moments
    )


def lagged_price_product_from_operators(
    *,
    future_generator_matrix: spmatrix,
    outer_generator_matrix: spmatrix,
    multiplication_lift: spmatrix,
    future_selector: np.ndarray,
    initial_outer_basis_values: np.ndarray,
    lag_horizon: float,
    outer_horizon: float,
) -> float:
    """Compute a lagged raw price product from assembled operators."""
    expected_lift_shape = (
        future_generator_matrix.shape[0],
        outer_generator_matrix.shape[0],
    )

    if multiplication_lift.shape != expected_lift_shape:
        raise ValueError(
            "multiplication_lift shape must equal "
            "(future basis size, outer basis size)"
        )

    inner_coefficients = propagate_selector(
        generator_matrix=future_generator_matrix,
        selector=future_selector,
        horizon=lag_horizon,
    )

    outer_basis_moments = propagate_basis(
        generator_matrix=outer_generator_matrix,
        basis_values=initial_outer_basis_values,
        horizon=outer_horizon,
    )

    return float(
        inner_coefficients
        @ multiplication_lift
        @ outer_basis_moments
    )
