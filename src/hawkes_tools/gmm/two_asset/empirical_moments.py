"""Machine-readable specifications for empirical GMM moments."""

from dataclasses import dataclass
from enum import Enum

from collections.abc import Mapping

import numpy as np
import pandas as pd

from .coordinates import (
    CANONICAL_RETURN_COLUMNS,
    AssetCoordinate,
)


class MomentKind(Enum):
    """Supported families of GMM moment conditions."""

    MARGINAL_RAW = "marginal_raw"
    MARGINAL_CENTRAL = "marginal_central"
    OWN_LAGGED_RAW = "own_lagged_raw"
    CONTEMPORANEOUS_CROSS_RAW = "contemporaneous_cross_raw"
    CONTEMPORANEOUS_COVARIANCE = "contemporaneous_covariance"
    LAGGED_POWER_COVARIANCE = "lagged_power_covariance"


class CrossMomentMode(Enum):
    """Configurable interpretations of the source cross-moment set."""

    MIXED_TOTAL_ORDER_THREE = "mixed_total_order_three"
    SAME_ORDER_ONE_AND_TWO = "same_order_one_and_two"
    ALL_POWERS_ONE_AND_TWO = "all_powers_one_and_two"


class SquaredReturnCovarianceMode(Enum):
    """Optional experimental squared-return dependence blocks."""

    NONE = "none"
    OWN_ONLY = "own_only"
    ALL_DIRECTIONAL = "all_directional"

DEFAULT_RETURN_COLUMNS = CANONICAL_RETURN_COLUMNS


@dataclass(frozen=True, slots=True, kw_only=True)
class MomentCondition:
    """Complete specification of one component of the GMM moment vector."""

    name: str
    kind: MomentKind
    coordinates: tuple[AssetCoordinate, ...]
    powers: tuple[int, ...]
    lag: int
    horizon_days: int
    centered: bool
    mathematical_definition: str
    empirical_estimator: str
    theoretical_evaluator: str
    source_reference: str

    def __post_init__(self) -> None:
        text_fields = {
            "name": self.name,
            "mathematical_definition": self.mathematical_definition,
            "empirical_estimator": self.empirical_estimator,
            "theoretical_evaluator": self.theoretical_evaluator,
            "source_reference": self.source_reference,
        }

        for field_name, value in text_fields.items():
            if not isinstance(value, str):
                raise TypeError(f"{field_name} must be a string")

            if not value.strip():
                raise ValueError(f"{field_name} must not be empty")

        if not isinstance(self.kind, MomentKind):
            raise TypeError("kind must be a MomentKind")

        if not isinstance(self.coordinates, tuple):
            raise TypeError("coordinates must be a tuple")

        if not isinstance(self.powers, tuple):
            raise TypeError("powers must be a tuple")

        if not self.coordinates:
            raise ValueError("coordinates must not be empty")

        if len(self.coordinates) != len(self.powers):
            raise ValueError(
                "coordinates and powers must have the same length"
            )

        if any(
            not isinstance(coordinate, AssetCoordinate)
            for coordinate in self.coordinates
        ):
            raise TypeError(
                "coordinates must contain AssetCoordinate values"
            )

        if any(
            isinstance(power, bool) or not isinstance(power, int)
            for power in self.powers
        ):
            raise TypeError("powers must contain integers")

        if any(power < 1 for power in self.powers):
            raise ValueError("powers must be strictly positive")

        if isinstance(self.lag, bool) or not isinstance(self.lag, int):
            raise TypeError("lag must be an integer")

        if self.lag < 0:
            raise ValueError("lag must be nonnegative")

        if (
            isinstance(self.horizon_days, bool)
            or not isinstance(self.horizon_days, int)
        ):
            raise TypeError("horizon_days must be an integer")

        if self.horizon_days < 1:
            raise ValueError("horizon_days must be positive")

        if not isinstance(self.centered, bool):
            raise TypeError("centered must be a boolean")

        centered_kinds = (
            MomentKind.MARGINAL_CENTRAL,
            MomentKind.CONTEMPORANEOUS_COVARIANCE,
            MomentKind.LAGGED_POWER_COVARIANCE,
        )

        if self.kind in centered_kinds:
            if not self.centered:
                raise ValueError(
                    "central moments and covariances must be centered"
                )
        elif self.centered:
            raise ValueError(
                "raw moment conditions must be uncentered"
            )

        if self.kind is MomentKind.MARGINAL_RAW:
            if len(self.coordinates) != 1:
                raise ValueError(
                    "a marginal moment requires one coordinate"
                )

            if self.lag != 0:
                raise ValueError(
                    "a marginal moment must have lag zero"
                )

        elif self.kind is MomentKind.MARGINAL_CENTRAL:
            if len(self.coordinates) != 1:
                raise ValueError(
                    "a marginal central moment requires one coordinate"
                )

            if self.lag != 0:
                raise ValueError(
                    "a marginal central moment must have lag zero"
                )

            if self.powers[0] not in (2, 3, 4):
                raise ValueError(
                    "marginal central moments require order 2, 3, or 4"
                )

        elif self.kind is MomentKind.OWN_LAGGED_RAW:
            if (
                len(self.coordinates) != 2
                or self.coordinates[0] is not self.coordinates[1]
            ):
                raise ValueError(
                    "an own-lagged moment requires the same "
                    "coordinate twice"
                )

            if self.powers != (1, 1):
                raise ValueError(
                    "paper own-lagged moments require powers (1, 1)"
                )

            if self.lag < 1:
                raise ValueError(
                    "an own-lagged moment requires a positive lag"
                )

        elif self.kind is MomentKind.CONTEMPORANEOUS_CROSS_RAW:
            expected_coordinates = (
                AssetCoordinate.ASSET_1,
                AssetCoordinate.ASSET_2,
            )

            if self.coordinates != expected_coordinates:
                raise ValueError(
                    "cross moments must use (ASSET_1, ASSET_2) ordering"
                )

            if self.lag != 0:
                raise ValueError(
                    "a contemporaneous cross moment must have lag zero"
                )

        elif self.kind is MomentKind.CONTEMPORANEOUS_COVARIANCE:
            expected_coordinates = (
                AssetCoordinate.ASSET_1,
                AssetCoordinate.ASSET_2,
            )

            if self.coordinates != expected_coordinates:
                raise ValueError(
                    "contemporaneous covariance must use "
                    "(ASSET_1, ASSET_2) ordering"
                )

            if self.powers != (1, 1):
                raise ValueError(
                    "contemporaneous covariance requires powers (1, 1)"
                )

            if self.lag != 0:
                raise ValueError(
                    "a contemporaneous covariance must have lag zero"
                )

        elif self.kind is MomentKind.LAGGED_POWER_COVARIANCE:
            if len(self.coordinates) != 2:
                raise ValueError(
                    "a lagged power covariance requires two coordinates"
                )

            if self.powers != (2, 2):
                raise ValueError(
                    "the experimental squared-return block requires "
                    "powers (2, 2)"
                )

            if self.lag < 1:
                raise ValueError(
                    "a lagged power covariance requires a positive lag"
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class EmpiricalMomentEstimate:
    """One empirical moment value and its sample diagnostics."""

    condition: MomentCondition
    value: float
    sample_size: int
    valid_observations: int
    valid_lagged_pairs: int | None
    scaling: float = 1.0


def moment_registry(
    *,
    cross_mode: CrossMomentMode = (
        CrossMomentMode.ALL_POWERS_ONE_AND_TWO
    ),
    squared_return_covariance_mode: SquaredReturnCovarianceMode = (
        SquaredReturnCovarianceMode.NONE
    ),
    squared_return_covariance_lags: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[MomentCondition, ...]:
    """Build the ordered daily GMM moment registry from the sources."""
    if not isinstance(cross_mode, CrossMomentMode):
        raise TypeError("cross_mode must be a CrossMomentMode")

    if not isinstance(
        squared_return_covariance_mode,
        SquaredReturnCovarianceMode,
    ):
        raise TypeError(
            "squared_return_covariance_mode must be a "
            "SquaredReturnCovarianceMode"
        )

    if not isinstance(squared_return_covariance_lags, tuple):
        raise TypeError(
            "squared_return_covariance_lags must be a tuple"
        )

    if not squared_return_covariance_lags:
        raise ValueError(
            "squared_return_covariance_lags must not be empty"
        )

    if any(
        isinstance(lag, bool) or not isinstance(lag, int)
        for lag in squared_return_covariance_lags
    ):
        raise TypeError(
            "squared_return_covariance_lags must contain integers"
        )

    if any(lag < 1 for lag in squared_return_covariance_lags):
        raise ValueError(
            "squared_return_covariance_lags must be positive"
        )

    if len(squared_return_covariance_lags) != len(
        set(squared_return_covariance_lags)
    ):
        raise ValueError(
            "squared_return_covariance_lags must be unique"
        )

    conditions: list[MomentCondition] = []

    assets = (
        (AssetCoordinate.ASSET_2, "asset_2", "G"),
        (AssetCoordinate.ASSET_1, "asset_1", "X"),
    )

    for coordinate, asset_name, symbol in assets:
        for order in range(1, 5):
            conditions.append(
                MomentCondition(
                    name=f"{asset_name}_raw_moment_order_{order}",
                    kind=MomentKind.MARGINAL_RAW,
                    coordinates=(coordinate,),
                    powers=(order,),
                    lag=0,
                    horizon_days=1,
                    centered=False,
                    mathematical_definition=(
                        f"E[(R_{symbol},t)^{order}]"
                    ),
                    empirical_estimator="marginal_raw_moment",
                    theoretical_evaluator="marginal_raw_moment",
                    source_reference=(
                        "Article Section 3.2, Equation (10)"
                    ),
                )
            )

    for coordinate, asset_name, symbol in assets:
        for lag in range(1, 5):
            conditions.append(
                MomentCondition(
                    name=f"{asset_name}_own_lagged_raw_lag_{lag}",
                    kind=MomentKind.OWN_LAGGED_RAW,
                    coordinates=(coordinate, coordinate),
                    powers=(1, 1),
                    lag=lag,
                    horizon_days=1,
                    centered=False,
                    mathematical_definition=(
                        f"E[R_{symbol},t R_{symbol},t+{lag}]"
                    ),
                    empirical_estimator="own_lagged_raw_product",
                    theoretical_evaluator="lagged_return_raw_product",
                    source_reference=(
                        "Article Section 3.2; Thesis Chapter 1"
                    ),
                )
            )

    match cross_mode:
        case CrossMomentMode.MIXED_TOTAL_ORDER_THREE:
            cross_powers = [
                (1, 1),
                (1, 2),
                (2, 1),
            ]
            base_expected_size = 19

        case CrossMomentMode.SAME_ORDER_ONE_AND_TWO:
            cross_powers = [
                (1, 1),
                (2, 2),
            ]
            base_expected_size = 18

        case CrossMomentMode.ALL_POWERS_ONE_AND_TWO:
            cross_powers = [
                (1, 1),
                (1, 2),
                (2, 1),
                (2, 2),
            ]
            base_expected_size = 20

    for asset_1_power, asset_2_power in cross_powers:
        conditions.append(
            MomentCondition(
                name=(
                    "asset_1_asset_2_cross_raw_powers_"
                    f"{asset_1_power}_{asset_2_power}"
                ),
                kind=MomentKind.CONTEMPORANEOUS_CROSS_RAW,
                coordinates=(
                    AssetCoordinate.ASSET_1,
                    AssetCoordinate.ASSET_2,
                ),
                powers=(asset_1_power, asset_2_power),
                lag=0,
                horizon_days=1,
                centered=False,
                mathematical_definition=(
                    f"E[(R_X,t)^{asset_1_power} "
                    f"(R_G,t)^{asset_2_power}]"
                ),
                empirical_estimator="contemporaneous_cross_raw_moment",
                theoretical_evaluator=(
                    "contemporaneous_cross_raw_moment"
                ),
                source_reference=(
                    "Article Section 3.2; Thesis Chapter 1"
                ),
            )
        )

    match squared_return_covariance_mode:
        case SquaredReturnCovarianceMode.NONE:
            squared_pairs = ()

        case SquaredReturnCovarianceMode.OWN_ONLY:
            squared_pairs = tuple(
                (asset, asset)
                for asset in assets
            )

        case SquaredReturnCovarianceMode.ALL_DIRECTIONAL:
            squared_pairs = tuple(
                (earlier_asset, future_asset)
                for earlier_asset in assets
                for future_asset in assets
            )

    for earlier_asset, future_asset in squared_pairs:
        (
            earlier_coordinate,
            earlier_name,
            earlier_symbol,
        ) = earlier_asset
        (
            future_coordinate,
            future_name,
            future_symbol,
        ) = future_asset

        for lag in squared_return_covariance_lags:
            conditions.append(
                MomentCondition(
                    name=(
                        f"{earlier_name}_{future_name}_squared_return_"
                        f"covariance_lag_{lag}"
                    ),
                    kind=MomentKind.LAGGED_POWER_COVARIANCE,
                    coordinates=(
                        earlier_coordinate,
                        future_coordinate,
                    ),
                    powers=(2, 2),
                    lag=lag,
                    horizon_days=1,
                    centered=True,
                    mathematical_definition=(
                        f"Cov[(R_{earlier_symbol},t)^2, "
                        f"(R_{future_symbol},t+{lag})^2]"
                    ),
                    empirical_estimator="lagged_power_covariance",
                    theoretical_evaluator=(
                        "lagged_powered_return_covariance"
                    ),
                    source_reference=(
                        "Experimental identification block; not part "
                        "of the article's reported GMM moment set"
                    ),
                )
            )

    expected_size = (
        base_expected_size
        + len(squared_pairs)
        * len(squared_return_covariance_lags)
    )

    names = tuple(condition.name for condition in conditions)

    if len(names) != len(set(names)):
        raise RuntimeError(
            "paper moment registry contains duplicate names"
        )

    if len(conditions) != expected_size:
        raise RuntimeError(
            f"expected {expected_size} moment conditions, "
            f"received {len(conditions)}"
        )

    return tuple(conditions)


def gmm_moment_registry(
    *,
    squared_return_covariance_lags: tuple[int, ...] = (1, 2, 3, 4),
) -> tuple[MomentCondition, ...]:
    """Build the estimator's bivariate empirical moment recipe."""
    if not isinstance(squared_return_covariance_lags, tuple):
        raise TypeError(
            "squared_return_covariance_lags must be a tuple"
        )

    if not squared_return_covariance_lags:
        raise ValueError(
            "squared_return_covariance_lags must not be empty"
        )

    if any(
        isinstance(lag, bool) or not isinstance(lag, int)
        for lag in squared_return_covariance_lags
    ):
        raise TypeError(
            "squared_return_covariance_lags must contain integers"
        )

    if any(lag < 1 for lag in squared_return_covariance_lags):
        raise ValueError(
            "squared_return_covariance_lags must be positive"
        )

    if len(squared_return_covariance_lags) != len(
        set(squared_return_covariance_lags)
    ):
        raise ValueError(
            "squared_return_covariance_lags must be unique"
        )

    conditions: list[MomentCondition] = []
    assets = (
        (AssetCoordinate.ASSET_1, "asset_1", "1"),
        (AssetCoordinate.ASSET_2, "asset_2", "2"),
    )

    for coordinate, asset_name, symbol in assets:
        conditions.append(
            MomentCondition(
                name=f"{asset_name}_raw_moment_order_1",
                kind=MomentKind.MARGINAL_RAW,
                coordinates=(coordinate,),
                powers=(1,),
                lag=0,
                horizon_days=1,
                centered=False,
                mathematical_definition=f"E[R_{symbol},t]",
                empirical_estimator="marginal_raw_moment",
                theoretical_evaluator="marginal_raw_moment",
                source_reference=(
                    "the reference constant-volatility model, Equation (11) and "
                    "Section 4.2.2"
                ),
            )
        )

        for order in range(2, 5):
            conditions.append(
                MomentCondition(
                    name=(
                        f"{asset_name}_central_moment_order_{order}"
                    ),
                    kind=MomentKind.MARGINAL_CENTRAL,
                    coordinates=(coordinate,),
                    powers=(order,),
                    lag=0,
                    horizon_days=1,
                    centered=True,
                    mathematical_definition=(
                        f"E[(R_{symbol},t - E[R_{symbol},t])^{order}]"
                    ),
                    empirical_estimator="marginal_central_moment",
                    theoretical_evaluator="marginal_central_moment",
                    source_reference=(
                        "the reference constant-volatility model, Equation (11) and "
                        "Section 4.2.2"
                    ),
                )
            )

    conditions.append(
        MomentCondition(
            name="asset_1_asset_2_contemporaneous_covariance",
            kind=MomentKind.CONTEMPORANEOUS_COVARIANCE,
            coordinates=(
                AssetCoordinate.ASSET_1,
                AssetCoordinate.ASSET_2,
            ),
            powers=(1, 1),
            lag=0,
            horizon_days=1,
            centered=True,
            mathematical_definition=(
                "E[(R_1,t - E[R_1,t])(R_2,t - E[R_2,t])]"
            ),
            empirical_estimator="contemporaneous_covariance",
            theoretical_evaluator="contemporaneous_covariance",
            source_reference=(
                "the reference constant-volatility model, Equation (11) and "
                "Section 4.2.2"
            ),
        )
    )

    for earlier_asset in assets:
        for future_asset in assets:
            (
                earlier_coordinate,
                earlier_name,
                earlier_symbol,
            ) = earlier_asset
            (
                future_coordinate,
                future_name,
                future_symbol,
            ) = future_asset

            for lag in squared_return_covariance_lags:
                conditions.append(
                    MomentCondition(
                        name=(
                            f"{earlier_name}_{future_name}_squared_return_"
                            f"covariance_lag_{lag}"
                        ),
                        kind=MomentKind.LAGGED_POWER_COVARIANCE,
                        coordinates=(
                            earlier_coordinate,
                            future_coordinate,
                        ),
                        powers=(2, 2),
                        lag=lag,
                        horizon_days=1,
                        centered=True,
                        mathematical_definition=(
                            f"Cov[(R_{earlier_symbol},t)^2, "
                            f"(R_{future_symbol},t+{lag})^2]"
                        ),
                        empirical_estimator="lagged_power_covariance",
                        theoretical_evaluator=(
                            "lagged_powered_return_covariance"
                        ),
                        source_reference=(
                            "the reference constant-volatility model, Equation (11) and "
                            "Section 4.2.2"
                        ),
                    )
                )

    expected_size = 9 + 4 * len(squared_return_covariance_lags)
    names = tuple(condition.name for condition in conditions)

    if len(names) != len(set(names)):
        raise RuntimeError(
            "GMM moment registry contains duplicate names"
        )

    if len(conditions) != expected_size:
        raise RuntimeError(
            f"expected {expected_size} moment conditions, "
            f"received {len(conditions)}"
        )

    return tuple(conditions)


def empirical_moment_contributions(
    *,
    returns: pd.DataFrame,
    condition: MomentCondition,
    column_map: Mapping[
        AssetCoordinate,
        tuple[str, str],
    ] | None = None,
) -> pd.Series:
    """Return one date-aligned series of empirical moment contributions."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("returns must not be empty")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError(
            "returns index must be a DatetimeIndex"
        )

    if not returns.index.is_unique:
        raise ValueError(
            "returns index must contain unique timestamps"
        )

    if not returns.index.is_monotonic_increasing:
        raise ValueError(
            "returns must be sorted chronologically"
        )

    if not returns.columns.is_unique:
        raise ValueError(
            "returns columns must be unique"
        )

    if not isinstance(condition, MomentCondition):
        raise TypeError(
            "condition must be a MomentCondition"
        )

    effective_column_map = (
        DEFAULT_RETURN_COLUMNS
        if column_map is None
        else column_map
    )

    if not isinstance(effective_column_map, Mapping):
        raise TypeError("column_map must be a mapping")

    def return_series(
        coordinate: AssetCoordinate,
    ) -> pd.Series:
        try:
            column = effective_column_map[coordinate]
        except KeyError as error:
            raise ValueError(
                f"column_map has no entry for {coordinate.name}"
            ) from error

        if (
            not isinstance(column, tuple)
            or len(column) != 2
            or any(
                not isinstance(level, str)
                for level in column
            )
        ):
            raise TypeError(
                "column_map values must be two-string tuples"
            )

        if column not in returns.columns:
            raise ValueError(
                f"returns is missing column {column}"
            )

        series = returns.loc[:, column]

        if not pd.api.types.is_numeric_dtype(series):
            raise TypeError(
                f"return column {column} must be numeric"
            )

        nonmissing_values = (
            series.dropna().to_numpy(dtype=float)
        )

        if not np.isfinite(nonmissing_values).all():
            raise ValueError(
                f"return column {column} contains "
                "non-finite values"
            )

        return series

    if condition.kind is MomentKind.MARGINAL_CENTRAL:
        marginal = return_series(condition.coordinates[0])
        valid_marginal = marginal.dropna()

        if valid_marginal.empty:
            raise ValueError(
                f"moment {condition.name} has no valid observations"
            )

        observations = (
            marginal - valid_marginal.mean()
        ).pow(condition.powers[0])

    elif condition.kind is MomentKind.CONTEMPORANEOUS_COVARIANCE:
        asset_1 = return_series(condition.coordinates[0])
        asset_2 = return_series(condition.coordinates[1])
        paired = pd.concat([asset_1, asset_2], axis=1)
        valid_pairs = paired.dropna()

        if valid_pairs.empty:
            raise ValueError(
                f"moment {condition.name} has no valid observations"
            )

        observations = (
            asset_1 - valid_pairs.iloc[:, 0].mean()
        ) * (
            asset_2 - valid_pairs.iloc[:, 1].mean()
        )

    elif condition.kind in (
        MomentKind.OWN_LAGGED_RAW,
        MomentKind.LAGGED_POWER_COVARIANCE,
    ):
        if condition.lag >= len(returns):
            raise ValueError(
                "condition lag must be smaller than "
                "the return sample"
            )

        earlier = return_series(
            condition.coordinates[0]
        ).pow(condition.powers[0])

        future = return_series(
            condition.coordinates[1]
        ).shift(-condition.lag).pow(
            condition.powers[1]
        )

        if condition.kind is MomentKind.LAGGED_POWER_COVARIANCE:
            paired = pd.concat(
                [earlier, future],
                axis=1,
            )
            valid_pairs = paired.dropna()

            if valid_pairs.empty:
                raise ValueError(
                    f"moment {condition.name} has no valid observations"
                )

            observations = (
                earlier - valid_pairs.iloc[:, 0].mean()
            ) * (
                future - valid_pairs.iloc[:, 1].mean()
            )
        else:
            observations = earlier * future

    else:
        observations = pd.Series(
            1.0,
            index=returns.index,
            dtype=float,
        )

        for coordinate, power in zip(
            condition.coordinates,
            condition.powers,
            strict=True,
        ):
            observations = (
                observations
                * return_series(coordinate).pow(power)
            )

    valid_observations = observations.dropna()

    if valid_observations.empty:
        raise ValueError(
            f"moment {condition.name} has no valid observations"
        )

    observation_values = valid_observations.to_numpy(
        dtype=float,
    )

    if not np.isfinite(observation_values).all():
        raise ValueError(
            f"moment {condition.name} produced "
            "non-finite observations"
        )

    return observations.rename(condition.name)


def evaluate_empirical_moment(
    *,
    returns: pd.DataFrame,
    condition: MomentCondition,
    column_map: Mapping[
        AssetCoordinate,
        tuple[str, str],
    ] | None = None,
) -> EmpiricalMomentEstimate:
    """Evaluate one empirical moment without changing date alignment."""
    contributions = empirical_moment_contributions(
        returns=returns,
        condition=condition,
        column_map=column_map,
    )
    observations = contributions.dropna()
    valid_lagged_pairs = (
        len(observations)
        if condition.kind in (
            MomentKind.OWN_LAGGED_RAW,
            MomentKind.LAGGED_POWER_COVARIANCE,
        )
        else None
    )

    return EmpiricalMomentEstimate(
        condition=condition,
        value=float(observations.mean()),
        sample_size=len(returns),
        valid_observations=len(observations),
        valid_lagged_pairs=valid_lagged_pairs,
        scaling=1.0,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class EmpiricalMomentVector:
    """Ordered empirical GMM moment vector and diagnostics."""

    estimates: tuple[EmpiricalMomentEstimate, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.estimates, tuple):
            raise TypeError("estimates must be a tuple")

        if not self.estimates:
            raise ValueError("estimates must not be empty")

        if any(
            not isinstance(
                estimate,
                EmpiricalMomentEstimate,
            )
            for estimate in self.estimates
        ):
            raise TypeError(
                "estimates must contain "
                "EmpiricalMomentEstimate values"
            )

        names = self.names

        if len(names) != len(set(names)):
            raise ValueError(
                "empirical moment names must be unique"
            )

        sample_sizes = {
            estimate.sample_size
            for estimate in self.estimates
        }

        if len(sample_sizes) != 1:
            raise ValueError(
                "all empirical moments must come from "
                "the same input sample"
            )

    @classmethod
    def from_returns(
        cls,
        *,
        returns: pd.DataFrame,
        conditions: tuple[
            MomentCondition,
            ...,
        ] | None = None,
        column_map: Mapping[
            AssetCoordinate,
            tuple[str, str],
        ] | None = None,
    ) -> "EmpiricalMomentVector":
        """Evaluate an ordered registry against one return slice."""
        selected_conditions = (
            moment_registry()
            if conditions is None
            else conditions
        )

        if not isinstance(selected_conditions, tuple):
            raise TypeError(
                "conditions must be a tuple"
            )

        if not selected_conditions:
            raise ValueError(
                "conditions must not be empty"
            )

        estimates = tuple(
            evaluate_empirical_moment(
                returns=returns,
                condition=condition,
                column_map=column_map,
            )
            for condition in selected_conditions
        )

        return cls(estimates=estimates)

    @property
    def conditions(
        self,
    ) -> tuple[MomentCondition, ...]:
        """Return conditions in GMM vector order."""
        return tuple(
            estimate.condition
            for estimate in self.estimates
        )

    @property
    def names(self) -> tuple[str, ...]:
        """Return moment names in GMM vector order."""
        return tuple(
            estimate.condition.name
            for estimate in self.estimates
        )

    @property
    def values(self) -> np.ndarray:
        """Return unscaled empirical values in GMM vector order."""
        return np.fromiter(
            (
                estimate.value
                for estimate in self.estimates
            ),
            dtype=float,
            count=len(self.estimates),
        )

    @property
    def scalings(self) -> np.ndarray:
        """Return moment scaling factors in GMM vector order."""
        return np.fromiter(
            (
                estimate.scaling
                for estimate in self.estimates
            ),
            dtype=float,
            count=len(self.estimates),
        )

    def diagnostics_frame(self) -> pd.DataFrame:
        """Return labeled moment-by-moment diagnostics."""
        records = []

        for estimate in self.estimates:
            condition = estimate.condition

            records.append(
                {
                    "name": condition.name,
                    "kind": condition.kind.value,
                    "coordinates": tuple(
                        coordinate.name
                        for coordinate
                        in condition.coordinates
                    ),
                    "powers": condition.powers,
                    "lag": condition.lag,
                    "horizon_days": (
                        condition.horizon_days
                    ),
                    "centered": condition.centered,
                    "empirical_value": estimate.value,
                    "sample_size": estimate.sample_size,
                    "valid_observations": (
                        estimate.valid_observations
                    ),
                    "valid_lagged_pairs": (
                        estimate.valid_lagged_pairs
                    ),
                    "scaling": estimate.scaling,
                    "source_reference": (
                        condition.source_reference
                    ),
                }
            )

        return (
            pd.DataFrame.from_records(records)
            .set_index("name")
        )
