"""Bivariate Hawkes jump-diffusion GMM with constant or shared CIR variance."""

from collections.abc import Hashable
from dataclasses import replace

import pandas as pd

from .config import (
    EstimationConfig,
    compact_exact_config,
    reference_config,
    validated_sparse_lag_config,
    walk_forward_config,
)
from .data import ReturnPairColumns, canonicalize_return_pair
from .optimization import ThreeStageEstimate, fit_three_stage
from .observation_methods import ObservationEstimate, fit_close_returns, fit_open_close
from .parameters import ConstantVolParameters
from .appendix_b import SharedVariance

__all__ = [
    "ConstantVolParameters",
    "SharedVariance",
    "EstimationConfig",
    "ThreeStageEstimate",
    "ObservationEstimate",
    "compact_exact_config",
    "fit",
    "fit_close_returns",
    "fit_open_close",
    "reference_config",
    "validated_sparse_lag_config",
    "walk_forward_config",
]


def fit(
    returns: pd.DataFrame,
    *,
    asset_1: Hashable,
    asset_2: Hashable,
    config: EstimationConfig | None = None,
    initial_parameters: ConstantVolParameters | None = None,
) -> ThreeStageEstimate:
    """Fit two selected log-return columns in the supplied asset order.

    The input index must be a sorted, unique DatetimeIndex. Rows are used
    as provided, with increments modeled at the configured year fraction.
    The default is the exact, 29-condition sparse-lag configuration.
    The result preserves the selected labels as `asset_1` and `asset_2`.
    """
    if config is None:
        config = validated_sparse_lag_config()

    canonical = canonicalize_return_pair(
        returns,
        columns=ReturnPairColumns(asset_1=asset_1, asset_2=asset_2),
    )
    options = config.estimator_kwargs()
    options["random_seed"] = options.pop("random_state")
    result = fit_three_stage(
        returns=canonical,
        initial_parameters=initial_parameters,
        **options,
    )
    return replace(result, asset_1=asset_1, asset_2=asset_2)
