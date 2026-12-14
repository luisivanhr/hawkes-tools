"""Jump-size distributions used by the polynomial generator."""

from dataclasses import dataclass, fields
from enum import Enum
from math import factorial, isfinite
from numbers import Real
from typing import Protocol, runtime_checkable

import numpy as np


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
    """Positive exponential jump size used for ASSET_2 in the one-sided reference model."""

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
    """Negative exponential jump size used for ASSET_1 in the one-sided reference model."""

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
class AsymmetricDoubleExponentialJump:
    """Two-sided asymmetric double-exponential jump size.

    ``probability_negative`` is the probability of a negative jump.
    Conditional magnitudes on either side are exponentially distributed
    with their corresponding rates.
    """

    probability_negative: float
    negative_rate: float
    positive_rate: float

    def __post_init__(self) -> None:
        _validate_numeric_dataclass(self)

        if not 0.0 <= self.probability_negative <= 1.0:
            raise ValueError(
                "probability_negative must lie between 0 and 1"
            )

        if self.negative_rate <= 0.0:
            raise ValueError("negative_rate must be positive")

        if self.positive_rate <= 0.0:
            raise ValueError("positive_rate must be positive")

    def raw_moment(self, order: int) -> float:
        """Return the source's asymmetric double-exponential moment."""
        _validate_order(order)
        negative_probability = self.probability_negative
        positive_probability = 1.0 - negative_probability

        return factorial(order) * (
            positive_probability / self.positive_rate**order
            + negative_probability
            * (-1) ** order
            / self.negative_rate**order
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class JumpSizeSpecification:
    """Jump-size laws in semantic asset order."""

    asset_1: JumpSizeDistribution
    asset_2: JumpSizeDistribution

    def __post_init__(self) -> None:
        for name in ("asset_1", "asset_2"):
            distribution = getattr(self, name)

            if not isinstance(distribution, JumpSizeDistribution):
                raise TypeError(
                    f"{name} must implement JumpSizeDistribution"
                )


class JumpRateMode(Enum):
    """Interpretations of threshold-based tail-rate pre-identification."""

    LITERAL_MEAN_ABSOLUTE_EXCEEDANCE = (
        "literal_mean_absolute_exceedance"
    )
    MEAN_EXCESS_ABOVE_THRESHOLD = "mean_excess_above_threshold"


@dataclass(frozen=True, slots=True, kw_only=True)
class MarginalJumpEstimate:
    """One asset's fixed double-exponential law and diagnostics."""

    distribution: AsymmetricDoubleExponentialJump
    threshold: float
    rate_mode: JumpRateMode
    sample_size: int
    exceedance_count: int
    mean_absolute_exceedance: float
    mean_excess_above_threshold: float
    third_central_moment: float
    fourth_central_moment: float
    raw_probability_negative: float


@dataclass(frozen=True, slots=True, kw_only=True)
class JumpPreidentification:
    """Fixed jump-size laws pre-identified before the main GMM fit."""

    jump_size_specification: JumpSizeSpecification
    asset_1: MarginalJumpEstimate
    asset_2: MarginalJumpEstimate


def one_sided_jump_size_specification(
    *,
    l_2: float,
    l_1: float,
) -> JumpSizeSpecification:
    """Build positive-asset-2 and negative-asset-1 jump laws from tails."""
    return JumpSizeSpecification(
        asset_1=NegativeExponentialJump(rate=l_1),
        asset_2=PositiveExponentialJump(rate=l_2),
    )


def preidentify_marginal_jump(
    *,
    returns: np.ndarray,
    threshold: float = 0.02,
    rate_mode: JumpRateMode = (
        JumpRateMode.LITERAL_MEAN_ABSOLUTE_EXCEEDANCE
    ),
) -> MarginalJumpEstimate:
    """Apply the jump-law pre-identification described in Section 3.6.

    The negative-jump probability follows from the leading-order ratio of
    the third and fourth central return moments. The two rate modes expose
    the source ambiguity about whether the 2% threshold is subtracted when
    fitting the exponential tail magnitude.
    """
    if not isinstance(returns, np.ndarray):
        raise TypeError("returns must be a NumPy array")

    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")

    if returns.size == 0:
        raise ValueError("returns must not be empty")

    if (
        not np.issubdtype(returns.dtype, np.number)
        or np.iscomplexobj(returns)
    ):
        raise TypeError("returns must contain real numeric values")

    values = returns.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("returns must contain only finite values")

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
    ):
        raise TypeError("threshold must be a real number")

    if not isfinite(threshold) or threshold <= 0.0:
        raise ValueError("threshold must be finite and positive")

    if not isinstance(rate_mode, JumpRateMode):
        raise TypeError("rate_mode must be an JumpRateMode")

    absolute_exceedances = np.abs(values[np.abs(values) > threshold])

    if absolute_exceedances.size == 0:
        raise ValueError("no returns exceed the jump threshold")

    mean_absolute = float(np.mean(absolute_exceedances))
    mean_excess = float(np.mean(absolute_exceedances - threshold))

    if rate_mode is JumpRateMode.LITERAL_MEAN_ABSOLUTE_EXCEEDANCE:
        mean_magnitude = mean_absolute
    else:
        mean_magnitude = mean_excess

    if not isfinite(mean_magnitude) or mean_magnitude <= 0.0:
        raise ValueError("estimated exponential mean must be positive")

    rate = 1.0 / mean_magnitude
    centered = values - float(np.mean(values))
    third_central = float(np.mean(centered**3))
    fourth_central = float(np.mean(centered**4))

    if not isfinite(fourth_central) or fourth_central <= 0.0:
        raise ValueError("fourth central moment must be positive")

    raw_probability_negative = 0.5 * (
        1.0
        - 4.0 * third_central / (rate * fourth_central)
    )

    if not 0.0 <= raw_probability_negative <= 1.0:
        raise ValueError(
            "the leading-order moment ratio implies a negative-jump "
            "probability outside [0, 1]"
        )

    distribution = AsymmetricDoubleExponentialJump(
        probability_negative=float(raw_probability_negative),
        negative_rate=float(rate),
        positive_rate=float(rate),
    )

    return MarginalJumpEstimate(
        distribution=distribution,
        threshold=float(threshold),
        rate_mode=rate_mode,
        sample_size=int(values.size),
        exceedance_count=int(absolute_exceedances.size),
        mean_absolute_exceedance=mean_absolute,
        mean_excess_above_threshold=mean_excess,
        third_central_moment=third_central,
        fourth_central_moment=fourth_central,
        raw_probability_negative=float(raw_probability_negative),
    )


def preidentify_jump_size_specification(
    *,
    asset_1_returns: np.ndarray,
    asset_2_returns: np.ndarray,
    threshold: float = 0.02,
    rate_mode: JumpRateMode = (
        JumpRateMode.LITERAL_MEAN_ABSOLUTE_EXCEEDANCE
    ),
) -> JumpPreidentification:
    """Pre-identify both fixed jump-size laws in semantic asset order."""
    asset_1 = preidentify_marginal_jump(
        returns=asset_1_returns,
        threshold=threshold,
        rate_mode=rate_mode,
    )
    asset_2 = preidentify_marginal_jump(
        returns=asset_2_returns,
        threshold=threshold,
        rate_mode=rate_mode,
    )
    specification = JumpSizeSpecification(
        asset_1=asset_1.distribution,
        asset_2=asset_2.distribution,
    )

    return JumpPreidentification(
        jump_size_specification=specification,
        asset_1=asset_1,
        asset_2=asset_2,
    )


def fit_asymmetric_double_exponential_jump(
    *,
    jump_sizes: np.ndarray,
) -> AsymmetricDoubleExponentialJump:
    """Fit the two-sided law by conditional exponential MLEs.

    The input contains observed signed returns already classified as jumps.
    At least one strictly negative and one strictly positive observation are
    required. Zero is rejected because this continuous jump law has no atom
    at zero.
    """
    if not isinstance(jump_sizes, np.ndarray):
        raise TypeError("jump_sizes must be a NumPy array")

    if jump_sizes.ndim != 1:
        raise ValueError("jump_sizes must be one-dimensional")

    if jump_sizes.size == 0:
        raise ValueError("jump_sizes must not be empty")

    if (
        not np.issubdtype(jump_sizes.dtype, np.number)
        or np.iscomplexobj(jump_sizes)
    ):
        raise TypeError("jump_sizes must contain real numeric values")

    values = jump_sizes.astype(float, copy=False)

    if not np.isfinite(values).all():
        raise ValueError("jump_sizes must contain only finite values")

    if np.any(values == 0.0):
        raise ValueError("jump_sizes must be strictly nonzero")

    negative = values[values < 0.0]
    positive = values[values > 0.0]

    if negative.size == 0 or positive.size == 0:
        raise ValueError(
            "jump_sizes must contain both negative and positive values"
        )

    return AsymmetricDoubleExponentialJump(
        probability_negative=float(negative.size / values.size),
        negative_rate=float(
            negative.size / np.sum(-negative)
        ),
        positive_rate=float(
            positive.size / np.sum(positive)
        ),
    )
