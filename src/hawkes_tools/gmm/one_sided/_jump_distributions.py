"""Jump-size distributions used by the polynomial generator."""

from dataclasses import dataclass, fields
from math import factorial, isfinite
from numbers import Real
from typing import Protocol, runtime_checkable



def _validate_order(order: int) -> None:
    """Validate a nonnegative raw-moment order."""
    if isinstance(order, bool) or not isinstance(order, int):
        raise TypeError("order must be an integer")

    if order < 0:
        raise ValueError("order must be nonnegative")


def _validate_numeric_dataclass(instance: object) -> None:
    """Validate finite real-valued fields on a parameter dataclass."""
    for parameter_field in fields(instance):
        name = parameter_field.name
        value = getattr(instance, name)

        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

        if not isfinite(value):
            raise ValueError(f"{name} must be finite")


@runtime_checkable
class JumpSizeDistribution(Protocol):
    """Contract required by the fixed-excitation polynomial generator."""

    def raw_moment(self, order: int) -> float:
        """Return the raw jump-size moment of the requested order."""


@dataclass(frozen=True, slots=True, kw_only=True)
class PositiveExponentialJump:
    """Positive exponential jump size used for UPWARD in Buccioli--Kokholm."""

    rate: float

    def __post_init__(self) -> None:
        _validate_numeric_dataclass(self)

        if self.rate <= 0.0:
            raise ValueError("rate must be positive")

    def raw_moment(self, order: int) -> float:
        """Return ``E[Z**order]`` for ``Z ~ Exp(rate)``."""
        _validate_order(order)
        return factorial(order) / self.rate**order


@dataclass(frozen=True, slots=True, kw_only=True)
class NegativeExponentialJump:
    """Negative exponential jump size used for DOWNWARD in Buccioli--Kokholm."""

    rate: float

    def __post_init__(self) -> None:
        _validate_numeric_dataclass(self)

        if self.rate <= 0.0:
            raise ValueError("rate must be positive")

    def raw_moment(self, order: int) -> float:
        """Return ``E[Z**order]`` for ``Z = -Exp(rate)``."""
        _validate_order(order)
        return (-1) ** order * factorial(order) / self.rate**order


@dataclass(frozen=True, slots=True, kw_only=True)
class JumpSizeSpecification:
    """Jump-size laws in semantic asset order."""

    downward: JumpSizeDistribution
    upward: JumpSizeDistribution

    def __post_init__(self) -> None:
        for name in ("downward", "upward"):
            distribution = getattr(self, name)

            if not isinstance(distribution, JumpSizeDistribution):
                raise TypeError(
                    f"{name} must implement JumpSizeDistribution"
                )


def buccioli_jump_size_specification(
    *,
    l_upward: float,
    l_downward: float,
) -> JumpSizeSpecification:
    """Build the paper's positive-UPWARD and negative-DOWNWARD jump laws."""
    return JumpSizeSpecification(
        downward=NegativeExponentialJump(rate=l_downward),
        upward=PositiveExponentialJump(rate=l_upward),
    )
