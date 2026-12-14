"""Tests for polynomial-basis evaluation and semigroup calculations."""

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.sparse import csr_matrix

from hawkes_tools.gmm._core.basis import (
    build_exponent_index,
    generate_exponents,
    generate_restricted_exponents,
)
from hawkes_tools.gmm.two_asset.generator import build_generator_matrix
from hawkes_tools.gmm.two_asset.model_parameters import ModelParameters
from hawkes_tools.gmm._core.semigroup import (
    evaluate_basis,
    propagate_basis,
    propagate_selector,
    selector_vector,
    stationary_basis_moments,
)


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


def _zero_excitation_parameters() -> ModelParameters:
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
        epsilon_2_from_2=0.0,
        epsilon_2_from_1=0.0,
        epsilon_1_from_2=0.0,
        epsilon_1_from_1=0.0,
    )


def _semigroup_inputs() -> tuple[csr_matrix, np.ndarray]:
    exponents = generate_exponents(
        max_degree=2,
        n_variables=4,
    )
    generator_matrix = build_generator_matrix(
        exponents=exponents,
        params=_valid_parameters(),
    )
    basis_values = evaluate_basis(
        exponents=exponents,
        state=(0.0, 0.0, 2.0, 1.0),
    )

    return generator_matrix, basis_values


def test_evaluate_basis_matches_ordered_monomials() -> None:
    exponents = generate_exponents(
        max_degree=2,
        n_variables=2,
    )

    values = evaluate_basis(
        exponents=exponents,
        state=(2.0, 3.0),
    )

    np.testing.assert_array_equal(
        values,
        np.array([1.0, 2.0, 3.0, 4.0, 6.0, 9.0]),
    )


def test_evaluate_basis_rejects_empty_exponents() -> None:
    with pytest.raises(ValueError, match="exponents must not be empty"):
        evaluate_basis(exponents=(), state=())


def test_evaluate_basis_rejects_wrong_state_dimension() -> None:
    exponents = generate_exponents(
        max_degree=1,
        n_variables=4,
    )

    with pytest.raises(ValueError, match="state must contain 4 components"):
        evaluate_basis(exponents=exponents, state=(1.0, 2.0, 3.0))


def test_evaluate_basis_rejects_inconsistent_exponent_lengths() -> None:
    exponents = ((0, 0), (1, 0, 0))

    with pytest.raises(
        ValueError,
        match="all exponents must have the same length",
    ):
        evaluate_basis(exponents=exponents, state=(2.0, 3.0))


def test_propagate_basis_at_zero_horizon_is_identity() -> None:
    generator_matrix, basis_values = _semigroup_inputs()

    propagated = propagate_basis(
        generator_matrix=generator_matrix,
        basis_values=basis_values,
        horizon=0.0,
    )

    np.testing.assert_array_equal(propagated, basis_values)
    assert propagated is not basis_values


def test_sparse_semigroup_action_matches_dense_exponential() -> None:
    generator_matrix, basis_values = _semigroup_inputs()
    horizon = 1.0 / 252.0

    propagated = propagate_basis(
        generator_matrix=generator_matrix,
        basis_values=basis_values,
        horizon=horizon,
    )
    expected = expm(
        (horizon * generator_matrix).toarray()
    ) @ basis_values

    np.testing.assert_allclose(
        propagated,
        expected,
        rtol=1e-12,
        atol=1e-12,
    )
    assert propagated[0] == pytest.approx(1.0)


def test_small_h_semigroup_derivative_matches_generator_action() -> None:
    generator_matrix, basis_values = _semigroup_inputs()
    horizon = 1e-7

    propagated = propagate_basis(
        generator_matrix=generator_matrix,
        basis_values=basis_values,
        horizon=horizon,
    )
    finite_difference = (propagated - basis_values) / horizon
    generator_action = generator_matrix @ basis_values

    np.testing.assert_allclose(
        finite_difference,
        generator_action,
        rtol=1e-5,
        atol=1e-7,
    )


def test_propagate_selector_uses_transpose_semigroup() -> None:
    generator_matrix = csr_matrix(
        [
            [0.0, 2.0],
            [0.0, 0.0],
        ]
    )
    selector = np.array([1.0, 0.0])

    propagated = propagate_selector(
        generator_matrix=generator_matrix,
        selector=selector,
        horizon=0.5,
    )

    np.testing.assert_allclose(
        propagated,
        np.array([1.0, 1.0]),
        rtol=0.0,
        atol=1e-14,
    )


def test_selector_and_basis_semigroup_actions_are_dual() -> None:
    generator_matrix, basis_values = _semigroup_inputs()
    exponents = generate_exponents(
        max_degree=2,
        n_variables=4,
    )
    selector = selector_vector(
        target=(2, 0, 0, 0),
        exponent_index=build_exponent_index(exponents),
    )
    horizon = 1.0 / 252.0

    moment_from_basis_action = selector @ propagate_basis(
        generator_matrix=generator_matrix,
        basis_values=basis_values,
        horizon=horizon,
    )
    moment_from_selector_action = propagate_selector(
        generator_matrix=generator_matrix,
        selector=selector,
        horizon=horizon,
    ) @ basis_values

    assert moment_from_selector_action == pytest.approx(
        moment_from_basis_action,
        rel=1e-12,
        abs=1e-12,
    )


def test_selector_vector_extracts_target_basis_entry() -> None:
    exponents = generate_exponents(
        max_degree=2,
        n_variables=4,
    )
    exponent_index = build_exponent_index(exponents)
    basis_values = np.arange(len(exponents), dtype=float)

    selector = selector_vector(
        target=(1, 0, 0, 0),
        exponent_index=exponent_index,
    )

    np.testing.assert_array_equal(
        selector,
        np.array(
            [0.0, 1.0] + [0.0] * (len(exponents) - 2)
        ),
    )
    assert selector @ basis_values == basis_values[1]


def test_selector_vector_rejects_missing_target() -> None:
    exponents = generate_exponents(
        max_degree=1,
        n_variables=4,
    )
    exponent_index = build_exponent_index(exponents)

    with pytest.raises(
        ValueError,
        match=r"target exponent \(2, 0, 0, 0\) is not in the basis",
    ):
        selector_vector(
            target=(2, 0, 0, 0),
            exponent_index=exponent_index,
        )


def test_stationary_intensity_moments_collapse_without_excitation() -> None:
    params = _zero_excitation_parameters()
    exponents = generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=(2, 3),
    )
    generator_matrix = build_generator_matrix(
        exponents=exponents,
        params=params,
    )

    moments = stationary_basis_moments(
        generator_matrix=generator_matrix,
        exponents=exponents,
    )
    expected = evaluate_basis(
        exponents=exponents,
        state=(
            0.0,
            0.0,
            params.lambda_bar_1,
            params.lambda_bar_2,
        ),
    )

    np.testing.assert_allclose(
        moments,
        expected,
        rtol=1e-13,
        atol=1e-13,
    )


def test_excited_stationary_moments_satisfy_coupled_mean_equations() -> None:
    params = _valid_parameters()
    exponents = generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=(2, 3),
    )
    exponent_index = build_exponent_index(exponents)
    generator_matrix = build_generator_matrix(
        exponents=exponents,
        params=params,
    )

    moments = stationary_basis_moments(
        generator_matrix=generator_matrix,
        exponents=exponents,
    )
    mean_system = np.array(
        [
            [
                params.delta_1 - params.epsilon_1_from_1,
                -params.epsilon_1_from_2,
            ],
            [
                -params.epsilon_2_from_1,
                params.delta_2 - params.epsilon_2_from_2,
            ],
        ]
    )
    mean_right_hand_side = np.array(
        [
            params.delta_1 * params.lambda_bar_1,
            params.delta_2 * params.lambda_bar_2,
        ]
    )
    expected_means = np.linalg.solve(
        mean_system,
        mean_right_hand_side,
    )

    mean_1 = moments[exponent_index[(0, 0, 1, 0)]]
    mean_2 = moments[exponent_index[(0, 0, 0, 1)]]
    second_x = moments[exponent_index[(0, 0, 2, 0)]]
    second_g = moments[exponent_index[(0, 0, 0, 2)]]

    np.testing.assert_allclose(
        [mean_1, mean_2],
        expected_means,
        rtol=1e-13,
        atol=1e-13,
    )
    assert second_x > mean_1**2
    assert second_g > mean_2**2
    np.testing.assert_allclose(
        generator_matrix @ moments,
        np.zeros(len(exponents)),
        rtol=0.0,
        atol=1e-12,
    )
