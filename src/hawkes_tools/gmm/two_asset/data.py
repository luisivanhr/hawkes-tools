"""Map selected return columns to the model's ordered coordinates."""

from collections.abc import Hashable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .coordinates import CANONICAL_RETURN_COLUMNS, AssetCoordinate


@dataclass(frozen=True, slots=True, kw_only=True)
class ReturnPairColumns:
    """Columns mapped to the model's first and second asset coordinates."""

    asset_1: Hashable
    asset_2: Hashable


def canonicalize_return_pair(
    returns: pd.DataFrame,
    *,
    columns: ReturnPairColumns,
) -> pd.DataFrame:
    """Map an arbitrary ordered return pair to the model's canonical columns.

    The returned frame contains only the selected columns, ordered as asset 1
    and asset 2. Its index is preserved exactly. No observations are shifted,
    sorted, dropped, or otherwise realigned here.
    """
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("returns must contain at least one observation")

    if not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns index must be a DatetimeIndex")

    if not returns.index.is_unique:
        raise ValueError("returns index must contain unique timestamps")

    if not returns.index.is_monotonic_increasing:
        raise ValueError("returns index must be sorted chronologically")

    selected = (columns.asset_1, columns.asset_2)
    missing = tuple(column for column in selected if column not in returns.columns)

    if missing:
        raise ValueError(f"returns is missing selected columns {missing}")

    positions = tuple(returns.columns.get_loc(column) for column in selected)
    if not all(isinstance(position, (int, np.integer)) for position in positions):
        raise ValueError("each asset must identify exactly one return column")

    if positions[0] == positions[1]:
        raise ValueError("asset_1 and asset_2 must identify different columns")

    selected_returns = returns.iloc[:, list(positions)]
    if any(pd.api.types.is_complex_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
           for dtype in selected_returns.dtypes):
        raise ValueError("selected returns must be real numbers")
    values = selected_returns.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("selected returns must be finite")

    canonical_columns = pd.MultiIndex.from_tuples(
        (
            CANONICAL_RETURN_COLUMNS[AssetCoordinate.ASSET_1],
            CANONICAL_RETURN_COLUMNS[AssetCoordinate.ASSET_2],
        ),
        names=("symbol", None),
    )
    return pd.DataFrame(
        values,
        index=returns.index.copy(),
        columns=canonical_columns,
    )
