"""Tests for polynomial-generator coefficients and shared basis indexing."""

import pytest

from hawkes_tools.gmm._core.basis import build_exponent_index, generate_exponents
from hawkes_tools.gmm.two_asset.generator import (
    build_generator_matrix,
    build_generator_row,
)
from hawkes_tools.gmm.two_asset.model_parameters import ModelParameters


def _valid_parameters() -> ModelParameters:
    return ModelParameters(
        mu_2=0.02,
        mu_1=-0.03,
        sigma_2=0.2,
        sigma_1=0.3,
        rho=-0.4,
        l_2=50.0,
        l_1=40.0,
        lambda_0_2=1.0,
        lambda_0_1=2.0,
        lambda_bar_2=1.1,
        lambda_bar_1=2.2,
        delta_2=5.0,
        delta_1=6.0,
        epsilon_2_from_2=0.4,
        epsilon_2_from_1=0.3,
        epsilon_1_from_2=0.2,
        epsilon_1_from_1=0.1,
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            (2, 0, 0, 0),
            {
                (0, 0, 0, 0): 0.09,
                (1, 0, 0, 0): -0.06,
                (0, 0, 1, 0): 0.00125,
                (1, 0, 1, 0): -0.05,
            },
        ),
        (
            (1, 1, 0, 0),
            {
                (0, 0, 0, 0): -0.024,
                (1, 0, 0, 0): 0.02,
                (0, 1, 0, 0): -0.03,
                (1, 0, 0, 1): 0.02,
                (0, 1, 1, 0): -0.025,
            },
        ),
        (
            (0, 2, 0, 0),
            {
                (0, 0, 0, 0): 0.04,
                (0, 1, 0, 0): 0.04,
                (0, 0, 0, 1): 0.0008,
                (0, 1, 0, 1): 0.04,
            },
        ),
        (
            (0, 0, 2, 0),
            {
                (0, 0, 1, 0): 26.41,
                (0, 0, 0, 1): 0.04,
                (0, 0, 2, 0): -11.8,
                (0, 0, 1, 1): 0.4,
            },
        ),
        (
            (0, 0, 1, 1),
            {
                (0, 0, 1, 0): 5.53,
                (0, 0, 0, 1): 13.28,
                (0, 0, 2, 0): 0.3,
                (0, 0, 1, 1): -10.5,
                (0, 0, 0, 2): 0.2,
            },
        ),
        (
            (0, 0, 0, 2),
            {
                (0, 0, 1, 0): 0.09,
                (0, 0, 0, 1): 11.16,
                (0, 0, 1, 1): 0.6,
                (0, 0, 0, 2): -9.2,
            },
        ),
    ],
)
def test_complete_generator_row_matches_degree_two_diagnostics(
    source: tuple[int, int, int, int],
    expected: dict[tuple[int, int, int, int], float],
) -> None:
    coefficients = build_generator_row(
        source=source,
        params=_valid_parameters(),
    )

    assert coefficients == pytest.approx(expected)


@pytest.mark.parametrize(
    ("max_degree", "expected_size"),
    [
        (2, 15),
        (4, 70),
    ],
)
def test_generator_matrix_has_expected_sparse_shape(
    max_degree: int,
    expected_size: int,
) -> None:
    exponents = generate_exponents(
        max_degree=max_degree,
        n_variables=4,
    )

    matrix = build_generator_matrix(
        exponents=exponents,
        params=_valid_parameters(),
    )

    assert matrix.shape == (expected_size, expected_size)
    assert matrix.format == "csr"
    assert all(coefficient != 0.0 for coefficient in matrix.data)


def test_generator_matrix_places_each_row_at_basis_indices() -> None:
    exponents = generate_exponents(
        max_degree=2,
        n_variables=4,
    )
    exponent_index = build_exponent_index(exponents)
    matrix = build_generator_matrix(
        exponents=exponents,
        params=_valid_parameters(),
    )

    for source in exponents:
        row_index = exponent_index[source]
        sparse_row = matrix.getrow(row_index)
        actual = {
            exponents[column_index]: coefficient
            for column_index, coefficient in zip(
                sparse_row.indices,
                sparse_row.data,
                strict=True,
            )
        }

        assert actual == pytest.approx(
            build_generator_row(
                source=source,
                params=_valid_parameters(),
            )
        )
