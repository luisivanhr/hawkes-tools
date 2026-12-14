"""Tests for polynomial exponent-basis construction."""

import pytest

from hawkes_tools.gmm._core.basis import (
    build_exponent_index,
    generate_exponents,
    generate_restricted_exponents,
)


def test_generate_exponents_has_expected_order() -> None:
    assert generate_exponents(max_degree=2, n_variables=2) == (
        (0, 0),
        (1, 0),
        (0, 1),
        (2, 0),
        (1, 1),
        (0, 2),
    )


@pytest.mark.parametrize(
    ("max_degree", "n_variables", "expected_size"),
    [
        (2, 4, 15),
        (4, 3, 35),
        (4, 2, 15),
        (4, 4, 70),
    ],
)
def test_generate_exponents_has_expected_size(
    max_degree: int,
    n_variables: int,
    expected_size: int,
) -> None:
    exponents = generate_exponents(
        max_degree=max_degree,
        n_variables=n_variables,
    )

    assert len(exponents) == expected_size


def test_generate_exponents_degree_zero_is_constant() -> None:
    assert generate_exponents(max_degree=0, n_variables=4) == (
        (0, 0, 0, 0),
    )


def test_generate_exponents_satisfies_basis_invariants() -> None:
    max_degree = 4
    n_variables = 4
    exponents = generate_exponents(
        max_degree=max_degree,
        n_variables=n_variables,
    )

    assert len(exponents) == len(set(exponents))
    assert all(len(exponent) == n_variables for exponent in exponents)
    assert all(
        component >= 0
        for exponent in exponents
        for component in exponent
    )
    assert all(sum(exponent) <= max_degree for exponent in exponents)

    degrees = [sum(exponent) for exponent in exponents]
    assert degrees == sorted(degrees)

    for degree in range(max_degree + 1):
        degree_layer = [
            exponent for exponent in exponents if sum(exponent) == degree
        ]
        assert degree_layer == sorted(degree_layer, reverse=True)


def test_generate_restricted_exponents_embeds_intensity_basis() -> None:
    assert generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=(2, 3),
    ) == (
        (0, 0, 0, 0),
        (0, 0, 1, 0),
        (0, 0, 0, 1),
        (0, 0, 2, 0),
        (0, 0, 1, 1),
        (0, 0, 0, 2),
    )


def test_generate_restricted_exponents_stays_inside_full_basis() -> None:
    max_degree = 4
    restricted_exponents = generate_restricted_exponents(
        max_degree=max_degree,
        n_variables=4,
        active_indices=(0, 2, 3),
    )
    full_basis = set(
        generate_exponents(
            max_degree=max_degree,
            n_variables=4,
        )
    )

    assert set(restricted_exponents) <= full_basis
    assert all(exponent[1] == 0 for exponent in restricted_exponents)


def test_generate_restricted_exponents_rejects_out_of_range_index() -> None:
    with pytest.raises(
        ValueError,
        match="active index is outside the state dimension",
    ):
        generate_restricted_exponents(
            max_degree=2,
            n_variables=4,
            active_indices=(2, 4),
        )


@pytest.mark.parametrize(
    ("max_degree", "n_variables"),
    [
        (True, 4),
        (2, False),
        (2.0, 4),
        (2, 4.0),
    ],
)
def test_generate_exponents_rejects_non_integer_inputs(
    max_degree: object,
    n_variables: object,
) -> None:
    with pytest.raises(TypeError):
        generate_exponents(  # type: ignore[arg-type]
            max_degree=max_degree,
            n_variables=n_variables,
        )


@pytest.mark.parametrize(
    ("max_degree", "n_variables"),
    [
        (-1, 4),
        (2, 0),
    ],
)
def test_generate_exponents_rejects_out_of_range_inputs(
    max_degree: int,
    n_variables: int,
) -> None:
    with pytest.raises(ValueError):
        generate_exponents(
            max_degree=max_degree,
            n_variables=n_variables,
        )


def test_build_exponent_index_maps_each_exponent_to_its_position() -> None:
    exponents = ((0, 0), (1, 0), (0, 1))

    assert build_exponent_index(exponents) == {
        (0, 0): 0,
        (1, 0): 1,
        (0, 1): 2,
    }


def test_build_exponent_index_rejects_duplicate_exponents() -> None:
    exponents = ((0, 0), (1, 0), (0, 0))

    with pytest.raises(ValueError, match="exponents must be unique"):
        build_exponent_index(exponents)
