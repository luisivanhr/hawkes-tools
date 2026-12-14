"""HAC weights for aligned daily return moment contributions."""
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd


class NamedCondition(Protocol):
    @property
    def name(self) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class MomentContributionMatrix:
    """Common date-aligned contribution matrix and diagnostics."""

    frame: pd.DataFrame
    conditions: tuple[NamedCondition, ...]
    original_sample_size: int
    valid_observations: tuple[int, ...]
    rows_removed_for_alignment: int

    @property
    def values(self) -> np.ndarray:
        """Return aligned contributions as a dense numeric matrix."""
        return self.frame.to_numpy(dtype=float, copy=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class HACWeighting:
    """Regularized HAC weighting matrix and numerical diagnostics."""

    long_run_covariance: np.ndarray
    moment_scales: np.ndarray
    scaled_covariance: np.ndarray
    shrunk_scaled_covariance: np.ndarray
    regularized_scaled_covariance: np.ndarray
    inverse_scaled_covariance: np.ndarray
    moment_importance_weights: np.ndarray
    weight_matrix: np.ndarray
    condition_names: tuple[str, ...]
    bandwidth: int
    kernel: str
    diagonal_shrinkage: float
    ridge: float
    pseudoinverse_rcond: float
    rank: int
    raw_condition_number: float
    scaled_condition_number: float
    shrunk_condition_number: float
    regularized_condition_number: float


def align_contributions(
    contribution_series: tuple[pd.Series, ...],
    selected_conditions: tuple[NamedCondition, ...],
) -> MomentContributionMatrix:
    """Align score columns on one contiguous span of valid observations."""
    raw_frame = pd.concat(
        contribution_series,
        axis=1,
    )
    common_mask = raw_frame.notna().all(axis=1)
    common_positions = np.flatnonzero(
        common_mask.to_numpy()
    )

    if common_positions.size == 0:
        raise ValueError(
            "moment conditions have no common valid observations"
        )

    first_position = int(common_positions[0])
    last_position = int(common_positions[-1])
    expected_positions = np.arange(
        first_position,
        last_position + 1,
    )

    if not np.array_equal(
        common_positions,
        expected_positions,
    ):
        raise ValueError(
            "common moment contributions contain internal gaps; "
            "HAC alignment must not compress missing dates"
        )

    aligned_frame = raw_frame.iloc[
        first_position:last_position + 1
    ].copy()
    aligned_values = aligned_frame.to_numpy(
        dtype=float,
    )

    if not np.isfinite(aligned_values).all():
        raise ValueError(
            "aligned moment contributions must be finite"
        )

    return MomentContributionMatrix(
        frame=aligned_frame,
        conditions=selected_conditions,
        original_sample_size=len(raw_frame),
        valid_observations=tuple(
            int(series.notna().sum())
            for series in contribution_series
        ),
        rows_removed_for_alignment=(
            len(raw_frame) - len(aligned_frame)
        ),
    )


def automatic_newey_west_bandwidth(
    *,
    sample_size: int,
) -> int:
    """Return the common Newey-West plug-in bandwidth rule."""
    if (
        isinstance(sample_size, bool)
        or not isinstance(sample_size, int)
    ):
        raise TypeError("sample_size must be an integer")

    if sample_size < 2:
        raise ValueError(
            "sample_size must be at least two"
        )

    return int(
        np.floor(
            4.0 * (sample_size / 100.0) ** (2.0 / 9.0)
        )
    )


def newey_west_long_run_covariance(
    *,
    contributions: MomentContributionMatrix,
    bandwidth: int | None = None,
) -> np.ndarray:
    """Estimate a Bartlett-kernel long-run covariance matrix."""
    if not isinstance(
        contributions,
        MomentContributionMatrix,
    ):
        raise TypeError(
            "contributions must be a MomentContributionMatrix"
        )

    values = contributions.values
    sample_size, moment_count = values.shape

    if sample_size < 2:
        raise ValueError(
            "at least two aligned observations are required"
        )

    effective_bandwidth = (
        automatic_newey_west_bandwidth(
            sample_size=sample_size,
        )
        if bandwidth is None
        else bandwidth
    )

    if (
        isinstance(effective_bandwidth, bool)
        or not isinstance(effective_bandwidth, int)
    ):
        raise TypeError("bandwidth must be an integer")

    if not 0 <= effective_bandwidth < sample_size:
        raise ValueError(
            "bandwidth must lie between zero and "
            "sample_size - 1"
        )

    centered = values - values.mean(axis=0)
    covariance = centered.T @ centered / sample_size

    for lag in range(1, effective_bandwidth + 1):
        lagged_covariance = (
            centered[lag:].T @ centered[:-lag]
            / sample_size
        )
        kernel_weight = (
            1.0 - lag / (effective_bandwidth + 1.0)
        )
        covariance += kernel_weight * (
            lagged_covariance + lagged_covariance.T
        )

    covariance = 0.5 * (
        covariance + covariance.T
    )

    if covariance.shape != (
        moment_count,
        moment_count,
    ):
        raise RuntimeError(
            "HAC covariance has an unexpected shape"
        )

    if not np.isfinite(covariance).all():
        raise ValueError(
            "HAC covariance must contain only finite values"
        )

    return covariance


def build_hac_weighting(
    *,
    contributions: MomentContributionMatrix,
    bandwidth: int | None = None,
    diagonal_shrinkage: float = 0.0,
    ridge: float = 1e-8,
    pseudoinverse_rcond: float = 1e-12,
    condition_importance: Mapping[str, float] | None = None,
) -> HACWeighting:
    """Build a scaled, diagonally shrunk, regularized HAC weighting."""
    if (
        isinstance(diagonal_shrinkage, bool)
        or not isinstance(diagonal_shrinkage, (int, float))
    ):
        raise TypeError("diagonal_shrinkage must be a real number")

    if (
        not np.isfinite(diagonal_shrinkage)
        or not 0.0 <= diagonal_shrinkage <= 1.0
    ):
        raise ValueError(
            "diagonal_shrinkage must be finite and lie in [0, 1]"
        )

    if isinstance(ridge, bool) or not isinstance(ridge, (int, float)):
        raise TypeError("ridge must be a real number")

    if not np.isfinite(ridge) or ridge < 0.0:
        raise ValueError(
            "ridge must be finite and nonnegative"
        )

    if (
        isinstance(pseudoinverse_rcond, bool)
        or not isinstance(pseudoinverse_rcond, (int, float))
    ):
        raise TypeError(
            "pseudoinverse_rcond must be a real number"
        )

    if (
        not np.isfinite(pseudoinverse_rcond)
        or pseudoinverse_rcond <= 0.0
    ):
        raise ValueError(
            "pseudoinverse_rcond must be finite and positive"
        )

    effective_bandwidth = (
        automatic_newey_west_bandwidth(
            sample_size=len(contributions.frame),
        )
        if bandwidth is None
        else bandwidth
    )
    covariance = newey_west_long_run_covariance(
        contributions=contributions,
        bandwidth=effective_bandwidth,
    )
    diagonal = np.diag(covariance)

    if not np.isfinite(diagonal).all() or np.any(diagonal <= 0.0):
        raise ValueError(
            "HAC covariance diagonal must be finite and positive"
        )

    moment_scales = np.sqrt(diagonal)
    scale_outer = np.outer(
        moment_scales,
        moment_scales,
    )
    scaled_covariance = covariance / scale_outer
    scaled_covariance = 0.5 * (
        scaled_covariance + scaled_covariance.T
    )
    identity = np.eye(len(moment_scales))
    shrunk_scaled_covariance = (
        (1.0 - float(diagonal_shrinkage)) * scaled_covariance
        + float(diagonal_shrinkage) * identity
    )
    regularized_scaled_covariance = (
        shrunk_scaled_covariance
        + float(ridge) * identity
    )
    inverse_scaled_covariance = np.linalg.pinv(
        regularized_scaled_covariance,
        rcond=float(pseudoinverse_rcond),
        hermitian=True,
    )
    condition_names = tuple(
        condition.name
        for condition in contributions.conditions
    )
    moment_importance_weights = np.ones(
        len(condition_names),
        dtype=float,
    )

    if condition_importance is not None:
        if not isinstance(condition_importance, Mapping):
            raise TypeError(
                "condition_importance must be a mapping or None"
            )

        unknown_names = set(condition_importance) - set(condition_names)

        if unknown_names:
            raise ValueError(
                "condition_importance contains unknown moment names: "
                f"{sorted(unknown_names)}"
            )

        for index, name in enumerate(condition_names):
            if name not in condition_importance:
                continue

            importance = condition_importance[name]

            if isinstance(importance, bool) or not isinstance(
                importance,
                (int, float),
            ):
                raise TypeError(
                    "condition importance values must be real numbers"
                )

            if not np.isfinite(importance) or importance <= 0.0:
                raise ValueError(
                    "condition importance values must be finite and positive"
                )

            moment_importance_weights[index] = float(importance)

    weighted_inverse_scales = (
        np.sqrt(moment_importance_weights)
        / moment_scales
    )
    weight_matrix = (
        np.outer(weighted_inverse_scales, weighted_inverse_scales)
        * inverse_scaled_covariance
    )
    weight_matrix = 0.5 * (
        weight_matrix + weight_matrix.T
    )

    matrices = (
        scaled_covariance,
        shrunk_scaled_covariance,
        regularized_scaled_covariance,
        inverse_scaled_covariance,
        weight_matrix,
    )

    if any(not np.isfinite(matrix).all() for matrix in matrices):
        raise ValueError(
            "regularized HAC weighting matrices must be finite"
        )

    return HACWeighting(
        long_run_covariance=covariance,
        moment_scales=moment_scales,
        scaled_covariance=scaled_covariance,
        shrunk_scaled_covariance=shrunk_scaled_covariance,
        regularized_scaled_covariance=(
            regularized_scaled_covariance
        ),
        inverse_scaled_covariance=(
            inverse_scaled_covariance
        ),
        moment_importance_weights=moment_importance_weights,
        weight_matrix=weight_matrix,
        condition_names=condition_names,
        bandwidth=effective_bandwidth,
        kernel="bartlett",
        diagonal_shrinkage=float(diagonal_shrinkage),
        ridge=float(ridge),
        pseudoinverse_rcond=float(pseudoinverse_rcond),
        rank=int(np.linalg.matrix_rank(covariance)),
        raw_condition_number=float(
            np.linalg.cond(covariance)
        ),
        scaled_condition_number=float(
            np.linalg.cond(scaled_covariance)
        ),
        shrunk_condition_number=float(
            np.linalg.cond(shrunk_scaled_covariance)
        ),
        regularized_condition_number=float(
            np.linalg.cond(regularized_scaled_covariance)
        ),
    )
