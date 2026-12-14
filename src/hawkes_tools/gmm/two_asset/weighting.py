"""Moment-contribution alignment and GMM weighting utilities."""

from collections.abc import Mapping

import pandas as pd

from .._core.weighting import (
    MomentContributionMatrix,
    HACWeighting,
    align_contributions,
    automatic_newey_west_bandwidth,
    newey_west_long_run_covariance,
    build_hac_weighting,
)
from .empirical_moments import (
    MomentCondition,
    empirical_moment_contributions,
    moment_registry,
)
from .coordinates import AssetCoordinate


def build_moment_contribution_matrix(
    *,
    returns: pd.DataFrame,
    conditions: tuple[MomentCondition, ...] | None = None,
    column_map: Mapping[
        AssetCoordinate,
        tuple[str, str],
    ] | None = None,
) -> MomentContributionMatrix:
    """Build a common contiguous contribution matrix for GMM weighting."""
    selected_conditions = (
        moment_registry()
        if conditions is None
        else conditions
    )

    if not isinstance(selected_conditions, tuple):
        raise TypeError("conditions must be a tuple")

    if not selected_conditions:
        raise ValueError("conditions must not be empty")

    if any(
        not isinstance(condition, MomentCondition)
        for condition in selected_conditions
    ):
        raise TypeError(
            "conditions must contain MomentCondition values"
        )

    names = tuple(
        condition.name
        for condition in selected_conditions
    )

    if len(names) != len(set(names)):
        raise ValueError(
            "condition names must be unique"
        )

    contribution_series = tuple(
        empirical_moment_contributions(
            returns=returns,
            condition=condition,
            column_map=column_map,
        )
        for condition in selected_conditions
    )
    return align_contributions(contribution_series, selected_conditions)
