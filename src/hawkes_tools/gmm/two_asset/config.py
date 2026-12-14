"""Named, immutable estimation configurations."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .jump_distributions import JumpRateMode
from .optimizer_core import DiffusionTruncationMode
from .parameters import CoordinateMode
from .theoretical_moments import MomentFormulaMode


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationConfig:
    """All reproducibility-sensitive settings for one three-stage fit."""

    squared_return_covariance_lags: tuple[int, ...]
    year_fraction: float = 1.0 / 252.0
    jump_threshold: float = 0.02
    jump_rate_mode: JumpRateMode = JumpRateMode.MEAN_EXCESS_ABOVE_THRESHOLD
    diffusion_truncation_threshold: float = 0.02
    diffusion_truncation_mode: DiffusionTruncationMode = (
        DiffusionTruncationMode.SEPARATE
    )
    coordinate_mode: CoordinateMode = CoordinateMode.DIRECT
    formula_mode: MomentFormulaMode = MomentFormulaMode.EXACT_POLYNOMIAL
    third_moment_weight: float = 1e4
    fourth_moment_weight: float = 1e8
    hac_bandwidth: int | None = None
    hac_diagonal_shrinkage: float = 0.0
    hac_ridge: float = 1e-8
    hac_pseudoinverse_rcond: float = 1e-12
    n_starts: int = 4
    random_state: int = 20260807
    jitter_scale: float = 0.25
    max_stage3_rounds: int = 1
    convergence_tolerance: float = 1e-4
    method: str = "L-BFGS-B"
    stage2_maxiter: int = 50
    stage3_maxiter: int = 60

    def estimator_kwargs(self) -> dict[str, object]:
        """Return constructor arguments without creating fitted state."""
        optimizer_common = {
            "ftol": 1e-10,
            "gtol": 1e-7,
            "maxls": 40,
        }
        return {
            "squared_return_covariance_lags": (
                self.squared_return_covariance_lags
            ),
            "year_fraction": self.year_fraction,
            "jump_threshold": self.jump_threshold,
            "jump_rate_mode": self.jump_rate_mode,
            "diffusion_truncation_threshold": (
                self.diffusion_truncation_threshold
            ),
            "diffusion_truncation_mode": self.diffusion_truncation_mode,
            "coordinate_mode": self.coordinate_mode,
            "formula_mode": self.formula_mode,
            "third_moment_weight": self.third_moment_weight,
            "fourth_moment_weight": self.fourth_moment_weight,
            "hac_bandwidth": self.hac_bandwidth,
            "hac_diagonal_shrinkage": self.hac_diagonal_shrinkage,
            "hac_ridge": self.hac_ridge,
            "hac_pseudoinverse_rcond": self.hac_pseudoinverse_rcond,
            "n_starts": self.n_starts,
            "random_state": self.random_state,
            "jitter_scale": self.jitter_scale,
            "max_stage3_rounds": self.max_stage3_rounds,
            "convergence_tolerance": self.convergence_tolerance,
            "method": self.method,
            "stage2_optimizer_options": {
                **optimizer_common,
                "maxiter": self.stage2_maxiter,
            },
            "stage3_optimizer_options": {
                **optimizer_common,
                "maxiter": self.stage3_maxiter,
            },
        }


def validated_sparse_lag_config() -> EstimationConfig:
    """Return the frozen configuration used in walk-forward validation."""
    return EstimationConfig(
        squared_return_covariance_lags=(1, 5, 10, 15, 20),
        max_stage3_rounds=4,
    )


def walk_forward_config() -> EstimationConfig:
    """Return the sparse exact preset with one optimal HAC round."""
    return replace(validated_sparse_lag_config(), max_stage3_rounds=1)


def reference_config() -> EstimationConfig:
    """Return the shorter-lag, leading-order reference configuration."""
    return EstimationConfig(
        squared_return_covariance_lags=(1, 2, 3, 4),
        jump_rate_mode=(
            JumpRateMode.LITERAL_MEAN_ABSOLUTE_EXCEEDANCE
        ),
        formula_mode=MomentFormulaMode.LEADING_ORDER_TAIL_MOMENTS,
        n_starts=3,
        random_state=0,
        jitter_scale=0.35,
        max_stage3_rounds=2,
        stage2_maxiter=40,
    )


def compact_exact_config() -> EstimationConfig:
    """Use the historical compact lag grid with exact threshold-excess moments.

    The legacy research fit used separate optimizer continuations. This preset
    reproduces its moment and jump-size specification.
    """
    return EstimationConfig(
        squared_return_covariance_lags=(1, 2, 3, 4),
        hac_bandwidth=9,
    )
