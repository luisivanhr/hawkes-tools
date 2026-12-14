"""Theoretical evaluation of registered GMM moments."""

from dataclasses import dataclass
from enum import Enum
from math import comb
from numbers import Real

import numpy as np

from .empirical_moments import (
    MomentCondition,
    MomentKind,
)
from .jump_distributions import (
    JumpSizeSpecification,
)
from .coordinates import AssetCoordinate
from .moments import (
    contemporaneous_cross_raw_moment,
    lagged_powered_return_covariance,
    lagged_return_raw_product,
    marginal_raw_moment,
    stationary_contemporaneous_cross_raw_moment,
    stationary_lagged_powered_return_covariance,
    stationary_lagged_return_raw_product,
    stationary_marginal_raw_moment,
)
from .model_parameters import ModelParameters
from .model_parameters import stationary_mean_intensities


class MomentEvaluationMode(Enum):
    """Supported interpretations of the source moment formulas."""

    PAPER_FINITE_START = "paper_finite_start"
    STATIONARY_LIMIT = "stationary_limit"

class SampleEvaluationTimeMode(Enum):
    """Conventions mapping a return sample into the source time T."""

    NEXT_RETURN_START = "next_return_start"
    STRICTLY_AFTER_LAST_OBSERVED_DAY = (
        "strictly_after_last_observed_day"
    )


class MomentFormulaMode(Enum):
    """Exact polynomial moments or a leading-order tail approximation."""

    EXACT_POLYNOMIAL = "exact_polynomial"
    LEADING_ORDER_TAIL_MOMENTS = "leading_order_tail_moments"

@dataclass(frozen=True, slots=True, kw_only=True)
class TheoreticalMomentConfiguration:
    """Timing convention for model-implied GMM moments.

    ``evaluation_time`` is the source's annualized time ``T`` at which
    the theoretical return interval begins. It is required only for the
    finite-start mode.
    """

    mode: MomentEvaluationMode
    year_fraction: float = 1.0 / 252.0
    evaluation_time: float | None = None
    formula_mode: MomentFormulaMode = MomentFormulaMode.EXACT_POLYNOMIAL

    def __post_init__(self) -> None:
        if not isinstance(self.mode, MomentEvaluationMode):
            raise TypeError(
                "mode must be a MomentEvaluationMode"
            )

        if not isinstance(self.formula_mode, MomentFormulaMode):
            raise TypeError(
                "formula_mode must be a MomentFormulaMode"
            )

        if (
            self.formula_mode
            is MomentFormulaMode.LEADING_ORDER_TAIL_MOMENTS
            and self.mode is not MomentEvaluationMode.STATIONARY_LIMIT
        ):
            raise ValueError(
                "the leading-order formula mode requires "
                "stationary-limit evaluation"
            )

        if (
            isinstance(self.year_fraction, bool)
            or not isinstance(self.year_fraction, Real)
        ):
            raise TypeError(
                "year_fraction must be a real number"
            )

        if (
            not np.isfinite(self.year_fraction)
            or self.year_fraction <= 0
        ):
            raise ValueError(
                "year_fraction must be finite and positive"
            )

        if self.mode is MomentEvaluationMode.PAPER_FINITE_START:
            if self.evaluation_time is None:
                raise ValueError(
                    "evaluation_time is required in "
                    "paper_finite_start mode"
                )

            if (
                isinstance(self.evaluation_time, bool)
                or not isinstance(self.evaluation_time, Real)
            ):
                raise TypeError(
                    "evaluation_time must be a real number"
                )

            if (
                not np.isfinite(self.evaluation_time)
                or self.evaluation_time <= 0
            ):
                raise ValueError(
                    "evaluation_time must be finite and positive"
                )

        elif self.evaluation_time is not None:
            raise ValueError(
                "evaluation_time must be omitted in "
                "stationary_limit mode"
            )


def evaluation_time_from_sample_size(
    *,
    sample_size: int,
    mode: SampleEvaluationTimeMode,
    year_fraction: float = 1.0 / 252.0,
) -> float:
    """Calculate the source evaluation time T from a return count."""
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
    ):
        raise TypeError("sample_size must be an integer")

    if sample_size < 1:
        raise ValueError("sample_size must be positive")

    if not isinstance(mode, SampleEvaluationTimeMode):
        raise TypeError(
            "mode must be a SampleEvaluationTimeMode"
        )

    if (
        isinstance(year_fraction, bool)
        or not isinstance(year_fraction, Real)
    ):
        raise TypeError(
            "year_fraction must be a real number"
        )

    if (
        not np.isfinite(year_fraction)
        or year_fraction <= 0
    ):
        raise ValueError(
            "year_fraction must be finite and positive"
        )

    if mode is SampleEvaluationTimeMode.NEXT_RETURN_START:
        time_steps = sample_size
    else:
        time_steps = sample_size + 1

    return float(time_steps * year_fraction)


def _return_horizon(
    *,
    condition: MomentCondition,
    configuration: TheoreticalMomentConfiguration,
) -> float:
    """Convert a registry horizon from trading days to annual time."""
    return (
        condition.horizon_days
        * configuration.year_fraction
    )


def _central_moment_from_raw(
    *,
    order: int,
    raw_moments: tuple[float, ...],
) -> float:
    """Convert ordered raw moments zero through ``order`` to a central one."""
    if len(raw_moments) != order + 1:
        raise ValueError(
            "raw_moments must contain orders zero through order"
        )

    mean = raw_moments[1]

    return float(
        sum(
            comb(order, raw_order)
            * (-mean) ** (order - raw_order)
            * raw_moments[raw_order]
            for raw_order in range(order + 1)
        )
    )


def _paper_waiting_time(
    *,
    condition: MomentCondition,
    return_horizon: float,
    evaluation_time: float,
) -> float:
    """Calculate the source's waiting time from conditioning to ``T``."""
    if condition.kind in (
        MomentKind.OWN_LAGGED_RAW,
        MomentKind.LAGGED_POWER_COVARIANCE,
    ):
        conditioning_time = (
            condition.lag + 1
        ) * return_horizon
    else:
        conditioning_time = return_horizon

    waiting_time = evaluation_time - conditioning_time

    if waiting_time <= 0:
        raise ValueError(
            "evaluation_time must be later than the "
            "conditioning time for every moment"
        )

    return waiting_time


def _evaluate_paper_finite_start(
    *,
    condition: MomentCondition,
    params: ModelParameters,
    return_horizon: float,
    evaluation_time: float,
    jump_size_specification: JumpSizeSpecification | None,
) -> float:
    """Evaluate the source formula from a deterministic initial state."""
    waiting_time = _paper_waiting_time(
        condition=condition,
        return_horizon=return_horizon,
        evaluation_time=evaluation_time,
    )

    match condition.kind:
        case MomentKind.MARGINAL_RAW:
            return marginal_raw_moment(
                coordinate=condition.coordinates[0],
                order=condition.powers[0],
                params=params,
                return_horizon=return_horizon,
                intensity_horizon=waiting_time,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.MARGINAL_CENTRAL:
            order = condition.powers[0]
            raw_moments = (
                1.0,
                *(
                    marginal_raw_moment(
                        coordinate=condition.coordinates[0],
                        order=raw_order,
                        params=params,
                        return_horizon=return_horizon,
                        intensity_horizon=waiting_time,
                        jump_size_specification=jump_size_specification,
                    )
                    for raw_order in range(1, order + 1)
                ),
            )
            return _central_moment_from_raw(
                order=order,
                raw_moments=raw_moments,
            )

        case MomentKind.OWN_LAGGED_RAW:
            return lagged_return_raw_product(
                earlier_coordinate=condition.coordinates[0],
                future_coordinate=condition.coordinates[1],
                lag=condition.lag,
                params=params,
                conditioning_state=(
                    0.0,
                    0.0,
                    params.lambda_0_1,
                    params.lambda_0_2,
                ),
                time_to_first_return=waiting_time,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.LAGGED_POWER_COVARIANCE:
            return lagged_powered_return_covariance(
                earlier_coordinate=condition.coordinates[0],
                earlier_power=condition.powers[0],
                future_coordinate=condition.coordinates[1],
                future_power=condition.powers[1],
                lag=condition.lag,
                params=params,
                conditioning_state=(
                    0.0,
                    0.0,
                    params.lambda_0_1,
                    params.lambda_0_2,
                ),
                time_to_first_return=waiting_time,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.CONTEMPORANEOUS_CROSS_RAW:
            return contemporaneous_cross_raw_moment(
                asset_1_power=condition.powers[0],
                asset_2_power=condition.powers[1],
                params=params,
                return_horizon=return_horizon,
                intensity_horizon=waiting_time,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.CONTEMPORANEOUS_COVARIANCE:
            cross_raw = contemporaneous_cross_raw_moment(
                asset_1_power=1,
                asset_2_power=1,
                params=params,
                return_horizon=return_horizon,
                intensity_horizon=waiting_time,
                jump_size_specification=jump_size_specification,
            )
            asset_1_mean = marginal_raw_moment(
                coordinate=condition.coordinates[0],
                order=1,
                params=params,
                return_horizon=return_horizon,
                intensity_horizon=waiting_time,
                jump_size_specification=jump_size_specification,
            )
            asset_2_mean = marginal_raw_moment(
                coordinate=condition.coordinates[1],
                order=1,
                params=params,
                return_horizon=return_horizon,
                intensity_horizon=waiting_time,
                jump_size_specification=jump_size_specification,
            )
            return cross_raw - asset_1_mean * asset_2_mean

        case _:
            raise ValueError(
                f"unsupported moment kind: {condition.kind}"
            )


def _evaluate_stationary_limit(
    *,
    condition: MomentCondition,
    params: ModelParameters,
    return_horizon: float,
    jump_size_specification: JumpSizeSpecification | None,
    formula_mode: MomentFormulaMode,
) -> float:
    """Evaluate the exact stationary-limit counterpart of one moment."""
    match condition.kind:
        case MomentKind.MARGINAL_RAW:
            return stationary_marginal_raw_moment(
                coordinate=condition.coordinates[0],
                order=condition.powers[0],
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.MARGINAL_CENTRAL:
            order = condition.powers[0]

            if (
                formula_mode
                is MomentFormulaMode.LEADING_ORDER_TAIL_MOMENTS
                and order in (3, 4)
            ):
                if jump_size_specification is None:
                    raise ValueError(
                        "the leading-order formula mode requires "
                        "an explicit jump-size specification"
                    )

                mean_1, mean_2 = stationary_mean_intensities(
                    params=params,
                )

                if (
                    condition.coordinates[0]
                    is AssetCoordinate.ASSET_1
                ):
                    mean_intensity = mean_1
                    distribution = jump_size_specification.asset_1
                else:
                    mean_intensity = mean_2
                    distribution = jump_size_specification.asset_2

                return float(
                    mean_intensity
                    * distribution.raw_moment(order)
                    * return_horizon
                )

            raw_moments = (
                1.0,
                *(
                    stationary_marginal_raw_moment(
                        coordinate=condition.coordinates[0],
                        order=raw_order,
                        params=params,
                        return_horizon=return_horizon,
                        jump_size_specification=jump_size_specification,
                    )
                    for raw_order in range(1, order + 1)
                ),
            )
            return _central_moment_from_raw(
                order=order,
                raw_moments=raw_moments,
            )

        case MomentKind.OWN_LAGGED_RAW:
            return stationary_lagged_return_raw_product(
                earlier_coordinate=condition.coordinates[0],
                future_coordinate=condition.coordinates[1],
                lag=condition.lag,
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.LAGGED_POWER_COVARIANCE:
            return stationary_lagged_powered_return_covariance(
                earlier_coordinate=condition.coordinates[0],
                earlier_power=condition.powers[0],
                future_coordinate=condition.coordinates[1],
                future_power=condition.powers[1],
                lag=condition.lag,
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )

        case MomentKind.CONTEMPORANEOUS_CROSS_RAW:
            return (
                stationary_contemporaneous_cross_raw_moment(
                    asset_1_power=condition.powers[0],
                    asset_2_power=condition.powers[1],
                    params=params,
                    return_horizon=return_horizon,
                    jump_size_specification=jump_size_specification,
                )
            )

        case MomentKind.CONTEMPORANEOUS_COVARIANCE:
            cross_raw = stationary_contemporaneous_cross_raw_moment(
                asset_1_power=1,
                asset_2_power=1,
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )
            asset_1_mean = stationary_marginal_raw_moment(
                coordinate=condition.coordinates[0],
                order=1,
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )
            asset_2_mean = stationary_marginal_raw_moment(
                coordinate=condition.coordinates[1],
                order=1,
                params=params,
                return_horizon=return_horizon,
                jump_size_specification=jump_size_specification,
            )
            return cross_raw - asset_1_mean * asset_2_mean

        case _:
            raise ValueError(
                f"unsupported moment kind: {condition.kind}"
            )


def evaluate_theoretical_moment(
    *,
    condition: MomentCondition,
    params: ModelParameters,
    configuration: TheoreticalMomentConfiguration,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> float:
    """Evaluate one registered moment under an explicit source convention."""
    if not isinstance(condition, MomentCondition):
        raise TypeError(
            "condition must be a MomentCondition"
        )

    if not isinstance(params, ModelParameters):
        raise TypeError("params must be ModelParameters")

    if not isinstance(
        configuration,
        TheoreticalMomentConfiguration,
    ):
        raise TypeError(
            "configuration must be a "
            "TheoreticalMomentConfiguration"
        )

    if (
        jump_size_specification is not None
        and not isinstance(
            jump_size_specification,
            JumpSizeSpecification,
        )
    ):
        raise TypeError(
            "jump_size_specification must be a "
            "JumpSizeSpecification or None"
        )

    return_horizon = _return_horizon(
        condition=condition,
        configuration=configuration,
    )

    if (
        configuration.mode
        is MomentEvaluationMode.PAPER_FINITE_START
    ):
        if configuration.evaluation_time is None:
            raise RuntimeError(
                "finite-start configuration lost its "
                "evaluation_time"
            )

        return _evaluate_paper_finite_start(
            condition=condition,
            params=params,
            return_horizon=return_horizon,
            evaluation_time=configuration.evaluation_time,
            jump_size_specification=jump_size_specification,
        )

    return _evaluate_stationary_limit(
        condition=condition,
        params=params,
        return_horizon=return_horizon,
        jump_size_specification=jump_size_specification,
        formula_mode=configuration.formula_mode,
    )


def evaluate_theoretical_moment_vector(
    *,
    conditions: tuple[MomentCondition, ...],
    params: ModelParameters,
    configuration: TheoreticalMomentConfiguration,
    jump_size_specification: JumpSizeSpecification | None = None,
) -> np.ndarray:
    """Evaluate an ordered vector of theoretical moments."""
    if not isinstance(conditions, tuple):
        raise TypeError("conditions must be a tuple")

    if not conditions:
        raise ValueError("conditions must not be empty")

    return np.fromiter(
        (
            evaluate_theoretical_moment(
                condition=condition,
                params=params,
                configuration=configuration,
                jump_size_specification=jump_size_specification,
            )
            for condition in conditions
        ),
        dtype=float,
        count=len(conditions),
    )
