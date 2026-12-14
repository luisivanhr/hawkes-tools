"""Polynomial generator construction for the one-sided bivariate model."""

from math import comb

from scipy.sparse import csr_matrix

from hawkes_tools.gmm._core.basis import Exponent, build_exponent_index
from ._jump_distributions import (
    JumpSizeDistribution,
    JumpSizeSpecification,
    NegativeExponentialJump,
    PositiveExponentialJump,
    buccioli_jump_size_specification,
)
from ._parameters import ModelParameters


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
            a * params.mu_downward,
        )

    if b >= 1:
        _add_coefficient(
            coefficients,
            (a, b - 1, c, d),
            b * params.mu_upward,
        )

    if c >= 1:
        _add_coefficient(
            coefficients,
            (a, b, c - 1, d),
            c * params.delta_downward * params.lambda_bar_downward,
        )

    if d >= 1:
        _add_coefficient(
            coefficients,
            (a, b, c, d - 1),
            d * params.delta_upward * params.lambda_bar_upward,
        )

    _add_coefficient(
        coefficients,
        source,
        -c * params.delta_downward - d * params.delta_upward,
    )

    if a >= 2:
        _add_coefficient(
            coefficients,
            (a - 2, b, c, d),
            0.5 * params.sigma_downward**2 * a * (a - 1),
        )

    if a >= 1 and b >= 1:
        _add_coefficient(
            coefficients,
            (a - 1, b - 1, c, d),
            params.rho * params.sigma_downward * params.sigma_upward * a * b,
        )

    if b >= 2:
        _add_coefficient(
            coefficients,
            (a, b - 2, c, d),
            0.5 * params.sigma_upward**2 * b * (b - 1),
        )


def downward_jump_moment(order: int, rate: float) -> float:
    """Return the raw moment of the negative DOWNWARD jump size."""
    return NegativeExponentialJump(rate=rate).raw_moment(order)


def upward_jump_moment(order: int, rate: float) -> float:
    """Return the raw moment of the positive UPWARD jump size."""
    return PositiveExponentialJump(rate=rate).raw_moment(order)


def _resolved_jump_size_specification(
    *,
    params: ModelParameters,
    jump_size_specification: JumpSizeSpecification | None,
) -> JumpSizeSpecification:
    """Resolve an explicit jump-law override or the Buccioli default."""
    if jump_size_specification is None:
        if params.l_upward is None or params.l_downward is None:
            raise ValueError(
                "an explicit jump_size_specification is required "
                "when l_upward and l_downward are absent"
            )

        return buccioli_jump_size_specification(
            l_upward=params.l_upward,
            l_downward=params.l_downward,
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


def _add_downward_jump_contribution(
    source: Exponent,
    params: ModelParameters,
    coefficients: CoefficientMap,
    jump_distribution: JumpSizeDistribution | None = None,
) -> None:
    """Add the DOWNWARD-jump generator terms for one source monomial."""
    a, b, c, d = source

    if jump_distribution is None and params.l_downward is None:
        raise ValueError(
            "an explicit DOWNWARD jump distribution is required "
            "when l_downward is absent"
        )

    effective_distribution = (
        NegativeExponentialJump(rate=params.l_downward)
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
                    * params.epsilon_downward_from_downward ** (c - r)
                    * params.epsilon_upward_from_downward ** (d - s)
                )

                _add_coefficient(
                    coefficients,
                    target,
                    coefficient,
                )


def _add_upward_jump_contribution(
    source: Exponent,
    params: ModelParameters,
    coefficients: CoefficientMap,
    jump_distribution: JumpSizeDistribution | None = None,
) -> None:
    """Add the UPWARD-jump generator terms for one source monomial."""
    a, b, c, d = source

    if jump_distribution is None and params.l_upward is None:
        raise ValueError(
            "an explicit UPWARD jump distribution is required "
            "when l_upward is absent"
        )

    effective_distribution = (
        PositiveExponentialJump(rate=params.l_upward)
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
                    * params.epsilon_downward_from_upward ** (c - r)
                    * params.epsilon_upward_from_upward ** (d - s)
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
    _add_downward_jump_contribution(
        source,
        params,
        coefficients,
        effective_jump_sizes.downward,
    )
    _add_upward_jump_contribution(
        source,
        params,
        coefficients,
        effective_jump_sizes.upward,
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
