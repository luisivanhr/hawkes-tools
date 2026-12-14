"""Polynomial-basis construction for ordered model state coordinates."""

from collections.abc import Iterator


Exponent = tuple[int, ...]


def _weak_compositions(total_degree: int, n_variables: int) -> Iterator[Exponent]:
    if n_variables == 1:
        yield (total_degree,)
        return

    for first_exponent in range(total_degree, -1, -1):
        remaining_degree = total_degree - first_exponent

        for remaining_exponents in _weak_compositions(
            remaining_degree,
            n_variables - 1,
        ):
            yield (first_exponent, *remaining_exponents)


def generate_exponents(
    max_degree: int,
    n_variables: int,
) -> tuple[Exponent, ...]:
    """Return a deterministic graded polynomial-exponent basis."""
    if isinstance(n_variables, bool) or not isinstance(n_variables, int):
        raise TypeError("n_variables must be an integer")

    if isinstance(max_degree, bool) or not isinstance(max_degree, int):
        raise TypeError("max_degree must be an integer")

    if n_variables < 1:
        raise ValueError("n_variables must be at least 1")

    if max_degree < 0:
        raise ValueError("max_degree must be nonnegative")

    return tuple(
        exponent
        for total_degree in range(max_degree + 1)
        for exponent in _weak_compositions(total_degree, n_variables)
    )


def build_exponent_index(
    exponents: tuple[Exponent, ...],
) -> dict[Exponent, int]:
    """Map each exponent tuple to its zero-based basis position."""
    if len(exponents) != len(set(exponents)):
        raise ValueError("exponents must be unique")

    return {
        exponent: index
        for index, exponent in enumerate(exponents)
    }


def generate_restricted_exponents(
    max_degree: int,
    n_variables: int,
    active_indices: tuple[int, ...],
) -> tuple[Exponent, ...]:
    """Generate a graded basis embedded in selected state coordinates."""
    if isinstance(n_variables, bool) or not isinstance(n_variables, int):
        raise TypeError("n_variables must be an integer")

    if n_variables < 1:
        raise ValueError("n_variables must be at least 1")

    if not active_indices:
        raise ValueError("active_indices must not be empty")

    if any(
        isinstance(index, bool) or not isinstance(index, int)
        for index in active_indices
    ):
        raise TypeError("active_indices must contain integers")

    if len(active_indices) != len(set(active_indices)):
        raise ValueError("active_indices must be unique")

    if tuple(sorted(active_indices)) != active_indices:
        raise ValueError("active_indices must be in increasing order")

    if any(
        index < 0 or index >= n_variables
        for index in active_indices
    ):
        raise ValueError("active index is outside the state dimension")

    reduced_exponents = generate_exponents(
        max_degree=max_degree,
        n_variables=len(active_indices),
    )

    embedded_exponents: list[Exponent] = []

    for reduced_exponent in reduced_exponents:
        embedded_exponent = [0] * n_variables

        for active_index, power in zip(
            active_indices,
            reduced_exponent,
            strict=True,
        ):
            embedded_exponent[active_index] = power

        embedded_exponents.append(tuple(embedded_exponent))

    return tuple(embedded_exponents)
