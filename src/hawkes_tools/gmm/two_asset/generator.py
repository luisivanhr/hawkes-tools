"""Polynomial generator construction for the asset-1/asset-2 model."""

from math import comb

from scipy.sparse import csr_matrix

from .._core.basis import Exponent, build_exponent_index
from .jump_distributions import (
    JumpSizeDistribution,
    JumpSizeSpecification,
    NegativeExponentialJump,
    PositiveExponentialJump,
    one_sided_jump_size_specification,
)
from .model_parameters import ModelParameters


CoefficientMap = dict[Exponent, float]


def _add_coefficient(
    coefficients: CoefficientMap,
    target: Exponent,
    coefficient: float,
) -> None:
    """Accumulate one generator contribution for a target monomial."""
    if coefficient == 0.0:
        return

    coefficients[target] = coefficients.get(target, 0.0) + coefficient


def _add_continuous_contribution(
    source: Exponent,
    params: ModelParameters,
    coefficients: CoefficientMap,
) -> None:
    """Add the continuous generator terms for one source monomial."""
    a, b, c, d = source

    if a >= 1:
        _add_coefficient(
            coefficients,
            (a - 1, b, c, d),
            a * params.mu_1,
        )

    if b >= 1:
        _add_coefficient(
            coefficients,
            (a, b - 1, c, d),
            b * params.mu_2,
        )

    if c >= 1:
        _add_coefficient(
            coefficients,
            (a, b, c - 1, d),
            c * params.delta_1 * params.lambda_bar_1,
        )

    if d >= 1:
        _add_coefficient(
            coefficients,
            (a, b, c, d - 1),
            d * params.delta_2 * params.lambda_bar_2,
        )

    _add_coefficient(
        coefficients,
        source,
        -c * params.delta_1 - d * params.delta_2,
    )

    if a >= 2:
        _add_coefficient(
            coefficients,
            (a - 2, b, c, d),
            0.5 * params.sigma_1**2 * a * (a - 1),
        )

    if a >= 1 and b >= 1:
        _add_coefficient(
            coefficients,
            (a - 1, b - 1, c, d),
            params.rho * params.sigma_1 * params.sigma_2 * a * b,
        )

    if b >= 2:
        _add_coefficient(
            coefficients,
            (a, b - 2, c, d),
            0.5 * params.sigma_2**2 * b * (b - 1),
        )


def asset_1_jump_moment(order: int, rate: float) -> float:
    """Return the raw moment of the negative ASSET_1 jump size."""
    return NegativeExponentialJump(rate=rate).raw_moment(order)


def asset_2_jump_moment(order: int, rate: float) -> float:
    """Return the raw moment of the positive ASSET_2 jump size."""
    return PositiveExponentialJump(rate=rate).raw_moment(order)


def _resolved_jump_size_specification(
    *,
    params: ModelParameters,
    jump_size_specification: JumpSizeSpecification | None,
) -> JumpSizeSpecification:
    """Resolve an explicit jump-law override or the the one-sided reference model default."""
    if jump_size_specification is None:
        if params.l_2 is None or params.l_1 is None:
            raise ValueError(
                "an explicit jump_size_specification is required "
                "when l_2 and l_1 are absent"
            )

        return one_sided_jump_size_specification(
            l_2=params.l_2,
            l_1=params.l_1,
        )

    if not isinstance(
        jump_size_specification,
        JumpSizeSpecification,
    ):
        raise TypeError(
            "jump_size_specification must be a "
            "JumpSizeSpecification or None"
        )

    return jump_size_specification


def _add_asset_1_jump_contribution(
    source: Exponent,
    params: ModelParameters,
    coefficients: CoefficientMap,
    jump_distribution: JumpSizeDistribution | None = None,
) -> None:
    """Add the ASSET_1-jump generator terms for one source monomial."""
    a, b, c, d = source

    if jump_distribution is None and params.l_1 is None:
        raise ValueError(
            "an explicit ASSET_1 jump distribution is required "
            "when l_1 is absent"
        )

    effective_distribution = (
        NegativeExponentialJump(rate=params.l_1)
        if jump_distribution is None
        else jump_distribution
    )

    if not isinstance(
        effective_distribution,
        JumpSizeDistribution,
    ):
        raise TypeError(
            "jump_distribution must implement "
            "JumpSizeDistribution"
        )

    for i in range(a + 1):
        for r in range(c + 1):
            for s in range(d + 1):
                if (i, r, s) == (a, c, d):
                    continue

                target = (i, b, r + 1, s)

                coefficient = (
                    comb(a, i)
                    * comb(c, r)
                    * comb(d, s)
                    * effective_distribution.raw_moment(a - i)
                    * params.epsilon_1_from_1 ** (c - r)
                    * params.epsilon_2_from_1 ** (d - s)
                )

                _add_coefficient(
                    coefficients,
                    target,
                    coefficient,
                )


def _add_asset_2_jump_contribution(
    source: Exponent,
    params: ModelParameters,
    coefficients: CoefficientMap,
    jump_distribution: JumpSizeDistribution | None = None,
) -> None:
    """Add the ASSET_2-jump generator terms for one source monomial."""
    a, b, c, d = source

    if jump_distribution is None and params.l_2 is None:
        raise ValueError(
            "an explicit ASSET_2 jump distribution is required "
            "when l_2 is absent"
        )

    effective_distribution = (
        PositiveExponentialJump(rate=params.l_2)
        if jump_distribution is None
        else jump_distribution
    )

    if not isinstance(
        effective_distribution,
        JumpSizeDistribution,
    ):
        raise TypeError(
            "jump_distribution must implement "
            "JumpSizeDistribution"
        )

    for j in range(b + 1):
        for r in range(c + 1):
            for s in range(d + 1):
                if (j, r, s) == (b, c, d):
                    continue

                target = (a, j, r, s + 1)

                coefficient = (
                    comb(b, j)
                    * comb(c, r)
                    * comb(d, s)
                    * effective_distribution.raw_moment(b - j)
                    * params.epsilon_1_from_2 ** (c - r)
                    * params.epsilon_2_from_2 ** (d - s)
                )

                _add_coefficient(
                    coefficients,
                    target,
                    coefficient,
                )


def build_generator_row(
    source: Exponent,
    params: ModelParameters,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> CoefficientMap:
    """Build one complete row of the polynomial generator."""
    if len(source) != 4:
        raise ValueError("source exponent must contain four components")

    if any(exponent < 0 for exponent in source):
        raise ValueError("source exponents must be nonnegative")

    coefficients: CoefficientMap = {}
    effective_jump_sizes = _resolved_jump_size_specification(
        params=params,
        jump_size_specification=jump_size_specification,
    )

    _add_continuous_contribution(source, params, coefficients)
    _add_asset_1_jump_contribution(
        source,
        params,
        coefficients,
        effective_jump_sizes.asset_1,
    )
    _add_asset_2_jump_contribution(
        source,
        params,
        coefficients,
        effective_jump_sizes.asset_2,
    )

    source_degree = sum(source)

    if any(sum(target) > source_degree for target in coefficients):
        raise RuntimeError("generator produced a higher-degree monomial")

    return coefficients


def build_generator_matrix(
    exponents: tuple[Exponent, ...],
    params: ModelParameters,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> csr_matrix:
    """Assemble the row-wise sparse polynomial-generator matrix."""
    if not exponents:
        raise ValueError("exponents must not be empty")

    exponent_index = build_exponent_index(exponents)
    basis_size = len(exponents)
    effective_jump_sizes = _resolved_jump_size_specification(
        params=params,
        jump_size_specification=jump_size_specification,
    )

    row_indices: list[int] = []
    column_indices: list[int] = []
    data: list[float] = []

    for row_index, source in enumerate(exponents):
        coefficients = build_generator_row(
            source,
            params,
            effective_jump_sizes,
        )

        for target, coefficient in coefficients.items():
            try:
                column_index = exponent_index[target]
            except KeyError as error:
                raise ValueError(
                    f"basis is not closed under the generator; missing {target}"
                ) from error

            row_indices.append(row_index)
            column_indices.append(column_index)
            data.append(coefficient)

    matrix = csr_matrix(
        (data, (row_indices, column_indices)),
        shape=(basis_size, basis_size),
        dtype=float,
    )
    matrix.eliminate_zeros()

    return matrix
