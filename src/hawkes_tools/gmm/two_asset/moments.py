"""Two-stage polynomial moment calculations."""

import numpy as np
from scipy.sparse import csr_matrix, spmatrix

from .._core.moments import (
    build_basis_embedding,
    build_multiplication_lift,
    build_monomial_multiplication_lift,
    two_stage_raw_moment,
    lagged_price_product_from_operators,
)
from .._core.basis import (
    Exponent,
    build_exponent_index,
    generate_restricted_exponents,
)
from .generator import build_generator_matrix
from .jump_distributions import (
    JumpSizeSpecification,
)
from .model_parameters import ModelParameters
from .coordinates import AssetCoordinate
from .._core.semigroup import (
    evaluate_basis,
    propagate_basis,
    propagate_selector,
    selector_vector,
    stationary_basis_moments,
)


def lagged_price_raw_product(
    *,
    earlier_coordinate: AssetCoordinate,
    future_coordinate: AssetCoordinate,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_earlier: float,
    lag_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a directional lagged raw log-price product."""
    for name, coordinate in (
        ("earlier_coordinate", earlier_coordinate),
        ("future_coordinate", future_coordinate),
    ):
        if not isinstance(coordinate, AssetCoordinate):
            raise TypeError(
                f"{name} must be a AssetCoordinate"
            )

    earlier_index = earlier_coordinate.value
    future_index = future_coordinate.value

    future_exponents = generate_restricted_exponents(
        max_degree=1,
        n_variables=4,
        active_indices=(future_index, 2, 3),
    )

    outer_active_indices = tuple(
        sorted(
            {
                earlier_index,
                future_index,
                2,
                3,
            }
        )
    )
    outer_exponents = generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=outer_active_indices,
    )

    future_generator_matrix = build_generator_matrix(
        exponents=future_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    outer_generator_matrix = build_generator_matrix(
        exponents=outer_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )

    multiplication_lift = build_multiplication_lift(
        source_exponents=future_exponents,
        target_exponents=outer_exponents,
        multiplier_index=earlier_index,
    )

    future_target = [0, 0, 0, 0]
    future_target[future_index] = 1

    future_selector = selector_vector(
        target=tuple(future_target),
        exponent_index=build_exponent_index(future_exponents),
    )

    initial_outer_basis_values = evaluate_basis(
        exponents=outer_exponents,
        state=conditioning_state,
    )

    return lagged_price_product_from_operators(
        future_generator_matrix=future_generator_matrix,
        outer_generator_matrix=outer_generator_matrix,
        multiplication_lift=multiplication_lift,
        future_selector=future_selector,
        initial_outer_basis_values=initial_outer_basis_values,
        lag_horizon=lag_horizon,
        outer_horizon=time_to_earlier,
    )


def lagged_return_raw_product(
    *,
    earlier_coordinate: AssetCoordinate,
    future_coordinate: AssetCoordinate,
    lag: int,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_first_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a directional uncentered lagged return product."""
    if isinstance(lag, bool) or not isinstance(lag, int):
        raise TypeError("lag must be an integer")

    if lag < 1:
        raise ValueError("lag must be positive")

    if not np.isfinite(return_horizon) or return_horizon <= 0:
        raise ValueError(
            "return_horizon must be finite and positive"
        )

    lag_horizon = lag * return_horizon
    time_to_first_end = (
        time_to_first_return + return_horizon
    )

    return (
        lagged_price_raw_product(
            earlier_coordinate=earlier_coordinate,
            future_coordinate=future_coordinate,
            params=params,
            conditioning_state=conditioning_state,
            time_to_earlier=time_to_first_end,
            lag_horizon=lag_horizon,
            jump_size_specification=jump_size_specification,
        )
        - lagged_price_raw_product(
            earlier_coordinate=earlier_coordinate,
            future_coordinate=future_coordinate,
            params=params,
            conditioning_state=conditioning_state,
            time_to_earlier=time_to_first_end,
            lag_horizon=lag_horizon - return_horizon,
            jump_size_specification=jump_size_specification,
        )
        - lagged_price_raw_product(
            earlier_coordinate=earlier_coordinate,
            future_coordinate=future_coordinate,
            params=params,
            conditioning_state=conditioning_state,
            time_to_earlier=time_to_first_return,
            lag_horizon=lag_horizon + return_horizon,
            jump_size_specification=jump_size_specification,
        )
        + lagged_price_raw_product(
            earlier_coordinate=earlier_coordinate,
            future_coordinate=future_coordinate,
            params=params,
            conditioning_state=conditioning_state,
            time_to_earlier=time_to_first_return,
            lag_horizon=lag_horizon,
            jump_size_specification=jump_size_specification,
        )
    )


def _lagged_powered_return_intensity_polynomial(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lag: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None,
) -> tuple[tuple[Exponent, ...], spmatrix, np.ndarray]:
    """Return coefficients conditional on first-interval intensities."""
    for name, coordinate in (
        ("earlier_coordinate", earlier_coordinate),
        ("future_coordinate", future_coordinate),
    ):
        if not isinstance(coordinate, AssetCoordinate):
            raise TypeError(f"{name} must be a AssetCoordinate")

    for name, power in (
        ("earlier_power", earlier_power),
        ("future_power", future_power),
    ):
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError(f"{name} must be an integer")

        if power < 1:
            raise ValueError(f"{name} must be positive")

    if isinstance(lag, bool) or not isinstance(lag, int):
        raise TypeError("lag must be an integer")

    if lag < 1:
        raise ValueError("lag must be positive")

    if not np.isfinite(return_horizon) or return_horizon <= 0:
        raise ValueError(
            "return_horizon must be finite and positive"
        )

    earlier_index = earlier_coordinate.value
    future_index = future_coordinate.value
    total_degree = earlier_power + future_power

    future_exponents = generate_restricted_exponents(
        max_degree=future_power,
        n_variables=4,
        active_indices=(future_index, 2, 3),
    )
    future_intensity_exponents = generate_restricted_exponents(
        max_degree=future_power,
        n_variables=4,
        active_indices=(2, 3),
    )
    outer_exponents = generate_restricted_exponents(
        max_degree=total_degree,
        n_variables=4,
        active_indices=(earlier_index, 2, 3),
    )
    outer_intensity_exponents = generate_restricted_exponents(
        max_degree=total_degree,
        n_variables=4,
        active_indices=(2, 3),
    )

    future_generator_matrix = build_generator_matrix(
        exponents=future_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    future_intensity_generator_matrix = build_generator_matrix(
        exponents=future_intensity_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    outer_generator_matrix = build_generator_matrix(
        exponents=outer_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    outer_intensity_generator_matrix = build_generator_matrix(
        exponents=outer_intensity_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )

    future_target = [0, 0, 0, 0]
    future_target[future_index] = future_power
    future_selector = selector_vector(
        target=tuple(future_target),
        exponent_index=build_exponent_index(future_exponents),
    )
    future_coefficients = propagate_selector(
        generator_matrix=future_generator_matrix,
        selector=future_selector,
        horizon=return_horizon,
    )
    future_intensity_embedding = build_basis_embedding(
        source_exponents=future_intensity_exponents,
        target_exponents=future_exponents,
    )
    future_intensity_coefficients = np.asarray(
        future_intensity_embedding.transpose()
        @ future_coefficients,
        dtype=float,
    )

    gap_coefficients = propagate_selector(
        generator_matrix=future_intensity_generator_matrix,
        selector=future_intensity_coefficients,
        horizon=(lag - 1) * return_horizon,
    )

    multiplier = [0, 0, 0, 0]
    multiplier[earlier_index] = earlier_power
    multiplication_lift = build_monomial_multiplication_lift(
        source_exponents=future_intensity_exponents,
        target_exponents=outer_exponents,
        multiplier=tuple(multiplier),
    )
    product_coefficients_at_first_end = np.asarray(
        multiplication_lift.transpose() @ gap_coefficients,
        dtype=float,
    )
    first_start_outer_coefficients = propagate_selector(
        generator_matrix=outer_generator_matrix,
        selector=product_coefficients_at_first_end,
        horizon=return_horizon,
    )
    outer_intensity_embedding = build_basis_embedding(
        source_exponents=outer_intensity_exponents,
        target_exponents=outer_exponents,
    )
    first_start_intensity_coefficients = np.asarray(
        outer_intensity_embedding.transpose()
        @ first_start_outer_coefficients,
        dtype=float,
    )

    return (
        outer_intensity_exponents,
        outer_intensity_generator_matrix,
        first_start_intensity_coefficients,
    )


def lagged_powered_return_raw_product(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lag: int,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_first_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a conditional lagged product of powered returns."""
    if len(conditioning_state) != 4:
        raise ValueError(
            "conditioning_state must contain "
            "(r_1, r_2, lambda_1, lambda_2)"
        )

    (
        intensity_exponents,
        intensity_generator_matrix,
        conditional_coefficients,
    ) = _lagged_powered_return_intensity_polynomial(
        earlier_coordinate=earlier_coordinate,
        earlier_power=earlier_power,
        future_coordinate=future_coordinate,
        future_power=future_power,
        lag=lag,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    initial_intensity_basis_values = evaluate_basis(
        exponents=intensity_exponents,
        state=(
            0.0,
            0.0,
            conditioning_state[2],
            conditioning_state[3],
        ),
    )
    first_start_intensity_moments = propagate_basis(
        generator_matrix=intensity_generator_matrix,
        basis_values=initial_intensity_basis_values,
        horizon=time_to_first_return,
    )

    return float(
        conditional_coefficients @ first_start_intensity_moments
    )


def _return_raw_moment_intensity_polynomial(
    *,
    target: Exponent,
    active_return_indices: tuple[int, ...],
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> tuple[tuple[Exponent, ...], spmatrix, np.ndarray]:
    """Return coefficients conditional on the interval-start intensities."""
    total_order = sum(target)

    return_exponents = generate_restricted_exponents(
        max_degree=total_order,
        n_variables=4,
        active_indices=(*active_return_indices, 2, 3),
    )
    intensity_exponents = generate_restricted_exponents(
        max_degree=total_order,
        n_variables=4,
        active_indices=(2, 3),
    )

    return_generator_matrix = build_generator_matrix(
        exponents=return_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    intensity_generator_matrix = build_generator_matrix(
        exponents=intensity_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )

    intensity_embedding = build_basis_embedding(
        source_exponents=intensity_exponents,
        target_exponents=return_exponents,
    )

    selector = selector_vector(
        target=target,
        exponent_index=build_exponent_index(return_exponents),
    )

    inner_coefficients = propagate_selector(
        generator_matrix=return_generator_matrix,
        selector=selector,
        horizon=return_horizon,
    )
    intensity_coefficients = np.asarray(
        intensity_embedding.transpose() @ inner_coefficients,
        dtype=float,
    )

    return (
        intensity_exponents,
        intensity_generator_matrix,
        intensity_coefficients,
    )


def _return_raw_moment(
    *,
    target: Exponent,
    active_return_indices: tuple[int, ...],
    params: ModelParameters,
    initial_intensities: tuple[float, float],
    return_horizon: float,
    intensity_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a raw return moment using the two-stage construction."""
    (
        intensity_exponents,
        intensity_generator_matrix,
        intensity_coefficients,
    ) = _return_raw_moment_intensity_polynomial(
        target=target,
        active_return_indices=active_return_indices,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    initial_intensity_basis_values = evaluate_basis(
        exponents=intensity_exponents,
        state=(
            0.0,
            0.0,
            *initial_intensities,
        ),
    )
    outer_intensity_moments = propagate_basis(
        generator_matrix=intensity_generator_matrix,
        basis_values=initial_intensity_basis_values,
        horizon=intensity_horizon,
    )

    return float(intensity_coefficients @ outer_intensity_moments)


def marginal_raw_moment(
    *,
    coordinate: AssetCoordinate,
    order: int,
    params: ModelParameters,
    return_horizon: float,
    intensity_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute one asset_1 or asset_2 marginal raw return moment."""
    if not isinstance(coordinate, AssetCoordinate):
        raise TypeError(
            "coordinate must be a AssetCoordinate"
        )

    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer")

    if order < 1:
        raise ValueError("order must be positive")

    target = [0, 0, 0, 0]
    target[coordinate.value] = order

    return _return_raw_moment(
        target=tuple(target),
        active_return_indices=(coordinate.value,),
        params=params,
        initial_intensities=(
            params.lambda_0_1,
            params.lambda_0_2,
        ),
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )


def conditional_return_raw_moment(
    *,
    coordinate: AssetCoordinate,
    order: int,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a return raw moment from an explicit conditioning state."""
    if not isinstance(coordinate, AssetCoordinate):
        raise TypeError(
            "coordinate must be a AssetCoordinate"
        )

    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer")

    if order < 1:
        raise ValueError("order must be positive")

    if len(conditioning_state) != 4:
        raise ValueError(
            "conditioning_state must contain "
            "(r_1, r_2, lambda_1, lambda_2)"
        )

    target = [0, 0, 0, 0]
    target[coordinate.value] = order

    return _return_raw_moment(
        target=tuple(target),
        active_return_indices=(coordinate.value,),
        params=params,
        initial_intensities=(
            conditioning_state[2],
            conditioning_state[3],
        ),
        return_horizon=return_horizon,
        intensity_horizon=time_to_return,
        jump_size_specification=jump_size_specification,
    )


def _validated_conditioning_intensities(
    conditioning_intensities: np.ndarray,
) -> np.ndarray:
    intensities = np.asarray(conditioning_intensities, dtype=float)
    if intensities.ndim != 2 or intensities.shape[1] != 2:
        raise ValueError(
            "conditioning_intensities must have shape (n_states, 2)"
        )
    if (
        intensities.shape[0] < 1
        or not np.isfinite(intensities).all()
        or np.any(intensities <= 0.0)
    ):
        raise ValueError(
            "conditioning_intensities must be finite, positive, and nonempty"
        )
    return intensities


def _evaluate_intensity_basis_over_states(
    *,
    exponents: tuple[Exponent, ...],
    intensities: np.ndarray,
) -> np.ndarray:
    powers = np.asarray(
        [(exponent[2], exponent[3]) for exponent in exponents],
        dtype=int,
    )
    return np.prod(
        intensities[:, np.newaxis, :] ** powers[np.newaxis, :, :],
        axis=2,
    )


def conditional_return_raw_moment_curve(
    *,
    coordinate: AssetCoordinate,
    order: int,
    params: ModelParameters,
    conditioning_intensities: np.ndarray,
    time_to_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate one conditional return moment over many intensity states."""
    if not isinstance(coordinate, AssetCoordinate):
        raise TypeError("coordinate must be a AssetCoordinate")
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer")
    if order < 1:
        raise ValueError("order must be positive")
    if not isinstance(params, ModelParameters):
        raise TypeError("params must be a ModelParameters")
    for name, value in (
        ("time_to_return", time_to_return),
        ("return_horizon", return_horizon),
    ):
        if not np.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and nonnegative")

    intensities = _validated_conditioning_intensities(
        conditioning_intensities
    )
    target = [0, 0, 0, 0]
    target[coordinate.value] = order
    (
        intensity_exponents,
        intensity_generator,
        moment_coefficients,
    ) = _return_raw_moment_intensity_polynomial(
        target=tuple(target),
        active_return_indices=(coordinate.value,),
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    coefficients_at_origin = propagate_selector(
        generator_matrix=intensity_generator,
        selector=moment_coefficients,
        horizon=time_to_return,
    )
    values = _evaluate_intensity_basis_over_states(
        exponents=intensity_exponents,
        intensities=intensities,
    ) @ coefficients_at_origin
    if not np.isfinite(values).all():
        raise RuntimeError("conditional return moments must be finite")
    return np.asarray(values, dtype=float)


def conditional_return_mean(
    *,
    coordinate: AssetCoordinate,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a return mean from an explicit conditioning state."""
    return conditional_return_raw_moment(
        coordinate=coordinate,
        order=1,
        params=params,
        conditioning_state=conditioning_state,
        time_to_return=time_to_return,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )


def contemporaneous_cross_raw_moment(
    *,
    asset_1_power: int,
    asset_2_power: int,
    params: ModelParameters,
    return_horizon: float,
    intensity_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute an uncentered contemporaneous asset_1-asset_2 return moment."""
    for name, power in (
        ("asset_1_power", asset_1_power),
        ("asset_2_power", asset_2_power),
    ):
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError(f"{name} must be an integer")

        if power < 1:
            raise ValueError(f"{name} must be positive")

    return _return_raw_moment(
        target=(asset_1_power, asset_2_power, 0, 0),
        active_return_indices=(
            AssetCoordinate.ASSET_1.value,
            AssetCoordinate.ASSET_2.value,
        ),
        params=params,
        initial_intensities=(
            params.lambda_0_1,
            params.lambda_0_2,
        ),
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )


def contemporaneous_covariance(
    *,
    params: ModelParameters,
    return_horizon: float,
    intensity_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute the centered contemporaneous asset_1-asset_2 covariance."""
    cross_raw = contemporaneous_cross_raw_moment(
        asset_1_power=1,
        asset_2_power=1,
        params=params,
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )
    mean_asset_1 = marginal_raw_moment(
        coordinate=AssetCoordinate.ASSET_1,
        order=1,
        params=params,
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )
    mean_asset_2 = marginal_raw_moment(
        coordinate=AssetCoordinate.ASSET_2,
        order=1,
        params=params,
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )

    return cross_raw - mean_asset_1 * mean_asset_2


def marginal_variance(
    *,
    coordinate: AssetCoordinate,
    params: ModelParameters,
    return_horizon: float,
    intensity_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a centered marginal return variance."""
    first_raw = marginal_raw_moment(
        coordinate=coordinate,
        order=1,
        params=params,
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )
    second_raw = marginal_raw_moment(
        coordinate=coordinate,
        order=2,
        params=params,
        return_horizon=return_horizon,
        intensity_horizon=intensity_horizon,
        jump_size_specification=jump_size_specification,
    )

    return second_raw - first_raw**2


def lagged_return_covariance(
    *,
    earlier_coordinate: AssetCoordinate,
    future_coordinate: AssetCoordinate,
    lag: int,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_first_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a directional centered lagged return covariance."""
    raw_product = lagged_return_raw_product(
        earlier_coordinate=earlier_coordinate,
        future_coordinate=future_coordinate,
        lag=lag,
        params=params,
        conditioning_state=conditioning_state,
        time_to_first_return=time_to_first_return,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    earlier_mean = conditional_return_mean(
        coordinate=earlier_coordinate,
        params=params,
        conditioning_state=conditioning_state,
        time_to_return=time_to_first_return,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    future_mean = conditional_return_mean(
        coordinate=future_coordinate,
        params=params,
        conditioning_state=conditioning_state,
        time_to_return=(
            time_to_first_return
            + lag * return_horizon
        ),
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    return raw_product - earlier_mean * future_mean


def conditional_lagged_powered_return_correlation_curve(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lags: tuple[int, ...],
    params: ModelParameters,
    conditioning_intensities: np.ndarray,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate a conditional correlation curve for powered returns.

    Row ``k`` conditions on ``conditioning_intensities[k]``. Column ``j``
    contains the correlation between a powered return over ``[t, t + tau]``
    and the other powered return over
    ``[t + lags[j] * tau, t + (lags[j] + 1) * tau]``. All semigroup
    coefficients are built once per lag and then evaluated over every state.

    The degree-four engine supports powers one and two. Power two gives the
    correlation of squared returns and therefore avoids sign cancellation.
    """
    for name, coordinate in (
        ("earlier_coordinate", earlier_coordinate),
        ("future_coordinate", future_coordinate),
    ):
        if not isinstance(coordinate, AssetCoordinate):
            raise TypeError(f"{name} must be a AssetCoordinate")

    for name, power in (
        ("earlier_power", earlier_power),
        ("future_power", future_power),
    ):
        if isinstance(power, bool) or not isinstance(power, int):
            raise TypeError(f"{name} must be an integer")
        if power < 1:
            raise ValueError(f"{name} must be positive")

    if max(
        2 * earlier_power,
        2 * future_power,
        earlier_power + future_power,
    ) > 4:
        raise ValueError(
            "powered-return correlations require polynomial degree at most four"
        )

    if not isinstance(params, ModelParameters):
        raise TypeError("params must be a ModelParameters")

    if not isinstance(lags, tuple):
        raise TypeError("lags must be a tuple of integers")

    if not lags:
        raise ValueError("lags must not be empty")

    if any(isinstance(lag, bool) or not isinstance(lag, int) for lag in lags):
        raise TypeError("lags must contain only integers")

    if any(lag < 1 for lag in lags):
        raise ValueError("lags must be positive")

    if len(lags) != len(set(lags)):
        raise ValueError("lags must be unique")

    if not np.isfinite(return_horizon) or return_horizon <= 0.0:
        raise ValueError("return_horizon must be finite and positive")

    intensities = _validated_conditioning_intensities(
        conditioning_intensities
    )

    def raw_moment_polynomial(
        coordinate: AssetCoordinate,
        order: int,
    ) -> tuple[tuple[Exponent, ...], spmatrix, np.ndarray]:
        target = [0, 0, 0, 0]
        target[coordinate.value] = order
        return _return_raw_moment_intensity_polynomial(
            target=tuple(target),
            active_return_indices=(coordinate.value,),
            params=params,
            return_horizon=return_horizon,
            jump_size_specification=jump_size_specification,
        )

    (
        earlier_moment_exponents,
        _,
        earlier_moment_coefficients,
    ) = raw_moment_polynomial(earlier_coordinate, earlier_power)
    (
        future_moment_exponents,
        future_moment_generator,
        future_moment_coefficients,
    ) = raw_moment_polynomial(future_coordinate, future_power)
    (
        earlier_square_exponents,
        _,
        earlier_square_coefficients,
    ) = raw_moment_polynomial(earlier_coordinate, 2 * earlier_power)
    (
        future_square_exponents,
        future_square_generator,
        future_square_coefficients,
    ) = raw_moment_polynomial(future_coordinate, 2 * future_power)

    basis_values: dict[tuple[Exponent, ...], np.ndarray] = {}

    def values_for(exponents: tuple[Exponent, ...]) -> np.ndarray:
        if exponents not in basis_values:
            basis_values[exponents] = _evaluate_intensity_basis_over_states(
                exponents=exponents,
                intensities=intensities,
            )
        return basis_values[exponents]

    earlier_moment = (
        values_for(earlier_moment_exponents) @ earlier_moment_coefficients
    )
    earlier_square = (
        values_for(earlier_square_exponents) @ earlier_square_coefficients
    )
    earlier_variance = earlier_square - earlier_moment**2

    variance_tolerance = 1.0e-10

    if np.any(earlier_variance < -variance_tolerance):
        raise RuntimeError("conditional earlier-return variance is negative")

    earlier_variance = np.maximum(earlier_variance, 0.0)
    correlations = np.empty((len(intensities), len(lags)), dtype=float)

    for column, lag in enumerate(lags):
        (
            raw_product_exponents,
            _,
            raw_product_coefficients,
        ) = _lagged_powered_return_intensity_polynomial(
            earlier_coordinate=earlier_coordinate,
            earlier_power=earlier_power,
            future_coordinate=future_coordinate,
            future_power=future_power,
            lag=lag,
            params=params,
            return_horizon=return_horizon,
            jump_size_specification=jump_size_specification,
        )

        future_horizon = lag * return_horizon
        future_moment_at_origin = propagate_selector(
            generator_matrix=future_moment_generator,
            selector=future_moment_coefficients,
            horizon=future_horizon,
        )
        future_square_at_origin = propagate_selector(
            generator_matrix=future_square_generator,
            selector=future_square_coefficients,
            horizon=future_horizon,
        )
        future_moment = (
            values_for(future_moment_exponents) @ future_moment_at_origin
        )
        future_square = (
            values_for(future_square_exponents) @ future_square_at_origin
        )
        future_variance = future_square - future_moment**2

        if np.any(future_variance < -variance_tolerance):
            raise RuntimeError(
                "conditional future powered-return variance is negative"
            )

        future_variance = np.maximum(future_variance, 0.0)
        raw_product = (
            values_for(raw_product_exponents) @ raw_product_coefficients
        )
        covariance = raw_product - earlier_moment * future_moment
        denominator = np.sqrt(earlier_variance * future_variance)

        if np.any(denominator <= 0.0):
            raise RuntimeError(
                "conditional powered-return correlation variance is zero"
            )

        correlation = covariance / denominator

        if not np.isfinite(correlation).all():
            raise RuntimeError(
                "conditional lagged powered-return correlations must be finite"
            )

        if np.any(np.abs(correlation) > 1.0 + 1.0e-8):
            raise RuntimeError("conditional lagged correlation exceeds one")

        correlations[:, column] = np.clip(correlation, -1.0, 1.0)

    return correlations


def conditional_lagged_return_correlation_curve(
    *,
    earlier_coordinate: AssetCoordinate,
    future_coordinate: AssetCoordinate,
    lags: tuple[int, ...],
    params: ModelParameters,
    conditioning_intensities: np.ndarray,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate a directional conditional lagged return-correlation curve."""
    return conditional_lagged_powered_return_correlation_curve(
        earlier_coordinate=earlier_coordinate,
        earlier_power=1,
        future_coordinate=future_coordinate,
        future_power=1,
        lags=lags,
        params=params,
        conditioning_intensities=conditioning_intensities,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )


def lagged_powered_return_covariance(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lag: int,
    params: ModelParameters,
    conditioning_state: tuple[float, float, float, float],
    time_to_first_return: float,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a conditional covariance between powered returns."""
    raw_product = lagged_powered_return_raw_product(
        earlier_coordinate=earlier_coordinate,
        earlier_power=earlier_power,
        future_coordinate=future_coordinate,
        future_power=future_power,
        lag=lag,
        params=params,
        conditioning_state=conditioning_state,
        time_to_first_return=time_to_first_return,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    earlier_moment = conditional_return_raw_moment(
        coordinate=earlier_coordinate,
        order=earlier_power,
        params=params,
        conditioning_state=conditioning_state,
        time_to_return=time_to_first_return,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    future_moment = conditional_return_raw_moment(
        coordinate=future_coordinate,
        order=future_power,
        params=params,
        conditioning_state=conditioning_state,
        time_to_return=(
            time_to_first_return + lag * return_horizon
        ),
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    return raw_product - earlier_moment * future_moment


def _stationary_return_raw_moment(
    *,
    target: Exponent,
    active_return_indices: tuple[int, ...],
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a raw return moment under stationary intensities."""
    total_order = sum(target)

    if total_order < 1:
        raise ValueError(
            "target must have positive total order"
        )

    return_exponents = generate_restricted_exponents(
        max_degree=total_order,
        n_variables=4,
        active_indices=(
            *active_return_indices,
            2,
            3,
        ),
    )
    intensity_exponents = generate_restricted_exponents(
        max_degree=total_order,
        n_variables=4,
        active_indices=(2, 3),
    )

    return_generator_matrix = build_generator_matrix(
        exponents=return_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    intensity_generator_matrix = build_generator_matrix(
        exponents=intensity_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )

    intensity_embedding = build_basis_embedding(
        source_exponents=intensity_exponents,
        target_exponents=return_exponents,
    )

    selector = selector_vector(
        target=target,
        exponent_index=build_exponent_index(
            return_exponents
        ),
    )

    stationary_intensity_moments = (
        stationary_basis_moments(
            generator_matrix=(
                intensity_generator_matrix
            ),
            exponents=intensity_exponents,
        )
    )

    return two_stage_raw_moment(
        return_generator_matrix=(
            return_generator_matrix
        ),
        intensity_generator_matrix=(
            intensity_generator_matrix
        ),
        intensity_embedding=intensity_embedding,
        selector=selector,
        initial_intensity_basis_values=(
            stationary_intensity_moments
        ),
        return_horizon=return_horizon,
        intensity_horizon=0.0,
    )


def stationary_marginal_raw_moment(
    *,
    coordinate: AssetCoordinate,
    order: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a stationary marginal raw return moment."""
    if not isinstance(coordinate, AssetCoordinate):
        raise TypeError(
            "coordinate must be a AssetCoordinate"
        )

    if isinstance(order, bool) or not isinstance(
        order,
        int,
    ):
        raise TypeError("order must be an integer")

    if order < 1:
        raise ValueError("order must be positive")

    target = [0, 0, 0, 0]
    target[coordinate.value] = order

    return _stationary_return_raw_moment(
        target=tuple(target),
        active_return_indices=(coordinate.value,),
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )


def stationary_contemporaneous_cross_raw_moment(
    *,
    asset_1_power: int,
    asset_2_power: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a stationary contemporaneous cross raw moment."""
    for name, power in (
        ("asset_1_power", asset_1_power),
        ("asset_2_power", asset_2_power),
    ):
        if isinstance(power, bool) or not isinstance(
            power,
            int,
        ):
            raise TypeError(f"{name} must be an integer")

        if power < 1:
            raise ValueError(f"{name} must be positive")

    return _stationary_return_raw_moment(
        target=(
            asset_1_power,
            asset_2_power,
            0,
            0,
        ),
        active_return_indices=(
            AssetCoordinate.ASSET_1.value,
            AssetCoordinate.ASSET_2.value,
        ),
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )


def stationary_lagged_powered_return_raw_product(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lag: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a stationary lagged product of powered returns."""
    (
        intensity_exponents,
        intensity_generator_matrix,
        conditional_coefficients,
    ) = _lagged_powered_return_intensity_polynomial(
        earlier_coordinate=earlier_coordinate,
        earlier_power=earlier_power,
        future_coordinate=future_coordinate,
        future_power=future_power,
        lag=lag,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    stationary_intensity_moments = stationary_basis_moments(
        generator_matrix=intensity_generator_matrix,
        exponents=intensity_exponents,
    )

    return float(
        conditional_coefficients @ stationary_intensity_moments
    )


def stationary_lagged_powered_return_covariance(
    *,
    earlier_coordinate: AssetCoordinate,
    earlier_power: int,
    future_coordinate: AssetCoordinate,
    future_power: int,
    lag: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a stationary covariance between powered returns."""
    raw_product = stationary_lagged_powered_return_raw_product(
        earlier_coordinate=earlier_coordinate,
        earlier_power=earlier_power,
        future_coordinate=future_coordinate,
        future_power=future_power,
        lag=lag,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    earlier_moment = stationary_marginal_raw_moment(
        coordinate=earlier_coordinate,
        order=earlier_power,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )
    future_moment = stationary_marginal_raw_moment(
        coordinate=future_coordinate,
        order=future_power,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
    )

    return raw_product - earlier_moment * future_moment


def stationary_lagged_return_raw_product(
    *,
    earlier_coordinate: AssetCoordinate,
    future_coordinate: AssetCoordinate,
    lag: int,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Compute a stationary uncentered lagged return product."""
    for name, coordinate in (
        ("earlier_coordinate", earlier_coordinate),
        ("future_coordinate", future_coordinate),
    ):
        if not isinstance(coordinate, AssetCoordinate):
            raise TypeError(
                f"{name} must be a AssetCoordinate"
            )

    if isinstance(lag, bool) or not isinstance(lag, int):
        raise TypeError("lag must be an integer")

    if lag < 1:
        raise ValueError("lag must be positive")

    if (
        not np.isfinite(return_horizon)
        or return_horizon <= 0
    ):
        raise ValueError(
            "return_horizon must be finite and positive"
        )

    earlier_index = earlier_coordinate.value
    future_index = future_coordinate.value

    future_exponents = generate_restricted_exponents(
        max_degree=1,
        n_variables=4,
        active_indices=(future_index, 2, 3),
    )

    outer_active_indices = tuple(
        sorted(
            {
                earlier_index,
                future_index,
                2,
                3,
            }
        )
    )
    outer_exponents = generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=outer_active_indices,
    )

    intensity_exponents = generate_restricted_exponents(
        max_degree=2,
        n_variables=4,
        active_indices=(2, 3),
    )

    future_generator_matrix = build_generator_matrix(
        exponents=future_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    outer_generator_matrix = build_generator_matrix(
        exponents=outer_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )
    intensity_generator_matrix = build_generator_matrix(
        exponents=intensity_exponents,
        params=params,
        jump_size_specification=jump_size_specification,
    )

    multiplication_lift = build_multiplication_lift(
        source_exponents=future_exponents,
        target_exponents=outer_exponents,
        multiplier_index=earlier_index,
    )

    future_target = [0, 0, 0, 0]
    future_target[future_index] = 1

    future_selector = selector_vector(
        target=tuple(future_target),
        exponent_index=build_exponent_index(
            future_exponents
        ),
    )

    stationary_intensity_moments = (
        stationary_basis_moments(
            generator_matrix=intensity_generator_matrix,
            exponents=intensity_exponents,
        )
    )

    intensity_embedding = build_basis_embedding(
        source_exponents=intensity_exponents,
        target_exponents=outer_exponents,
    )

    initial_outer_basis_moments = (
        intensity_embedding
        @ stationary_intensity_moments
    )

    def price_product(
        outer_horizon: float,
        lag_horizon: float,
    ) -> float:
        return lagged_price_product_from_operators(
            future_generator_matrix=(
                future_generator_matrix
            ),
            outer_generator_matrix=(
                outer_generator_matrix
            ),
            multiplication_lift=multiplication_lift,
            future_selector=future_selector,
            initial_outer_basis_values=(
                initial_outer_basis_moments
            ),
            lag_horizon=lag_horizon,
            outer_horizon=outer_horizon,
        )

    lag_horizon = lag * return_horizon

    return (
        price_product(
            return_horizon,
            lag_horizon,
        )
        - price_product(
            return_horizon,
            lag_horizon - return_horizon,
        )
        - price_product(
            0.0,
            lag_horizon + return_horizon,
        )
        + price_product(
            0.0,
            lag_horizon,
        )
    )
