"""Three-stage GMM estimation for the reference constant-volatility model."""

from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from math import isfinite
from numbers import Real

import numpy as np
import pandas as pd

from .parameters import (
    STAGE2_PARAMETER_NAMES,
    STAGE3_PARAMETER_NAMES,
    CoordinateMode,
    ConstantVolParameters,
    coordinates_from_parameters,
    parameters_from_coordinates,
    stage2_coordinates_from_parameters,
    stage2_parameters_from_coordinates,
    expand_parameters,
)
from .empirical_moments import (
    DEFAULT_RETURN_COLUMNS,
    EmpiricalMomentVector,
    MomentKind,
    gmm_moment_registry,
)
from .gmm import (
    gmm_residuals_from_model_parameters,
    identity_weighted_gmm_objective,
    weighted_gmm_objective,
)
from .jump_distributions import (
    JumpPreidentification,
    JumpRateMode,
    JumpSizeSpecification,
    preidentify_jump_size_specification,
)
from .coordinates import AssetCoordinate
from .optimizer_core import (
    DiffusionTruncationMode,
    PreliminaryDiffusionEstimate,
    _run_local_optimizer,
    _validated_coordinate_bounds,
    calculate_preliminary_diffusion_moments,
    estimate_preliminary_diffusion,
)
from .model_parameters import ModelParameters
from .theoretical_moments import (
    MomentEvaluationMode,
    MomentFormulaMode,
    TheoreticalMomentConfiguration,
)
from .weighting import (
    HACWeighting,
    MomentContributionMatrix,
    build_hac_weighting,
    build_moment_contribution_matrix,
)


DIRECT_STAGE2_BOUNDS: tuple[tuple[float, float], ...] = (
    (1e-3, 500.0),
    (0.0, 500.0),
    (0.0, 500.0),
    (0.0, 500.0),
    (0.0, 500.0),
    (1e-4, 100.0),
)

DIRECT_STAGE3_BOUNDS: tuple[tuple[float, float], ...] = (
    *DIRECT_STAGE2_BOUNDS,
    (1e-4, 5.0),
    (1e-4, 5.0),
    (-0.999, 0.999),
    (-5.0, 5.0),
    (-5.0, 5.0),
)

TRANSFORMED_STAGE2_BOUNDS: tuple[tuple[float, float], ...] = tuple(
    (float(np.log(max(lower, 1e-10))), float(np.log(upper)))
    for lower, upper in DIRECT_STAGE2_BOUNDS
)

TRANSFORMED_STAGE3_BOUNDS: tuple[tuple[float, float], ...] = (
    *TRANSFORMED_STAGE2_BOUNDS,
    (float(np.log(1e-4)), float(np.log(5.0))),
    (float(np.log(1e-4)), float(np.log(5.0))),
    (float(np.arctanh(-0.999)), float(np.arctanh(0.999))),
    (-5.0, 5.0),
    (-5.0, 5.0),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class StageEstimate:
    """One normalized Stage 2 or Stage 3 optimizer result."""

    parameters: ConstantVolParameters
    model_parameters: ModelParameters
    optimizer_coordinates: tuple[float, ...]
    objective_value: float
    theoretical_values: tuple[float, ...]
    residuals: tuple[float, ...]
    success: bool
    status: int
    message: str
    iterations: int | None
    function_evaluations: int
    gradient_evaluations: int | None
    method: str
    coordinate_mode: CoordinateMode
    weighting_method: str
    objective_trajectory: tuple[float, ...]
    invalid_evaluations: int


@dataclass(frozen=True, slots=True, kw_only=True)
class MultistartEstimate:
    """Deterministic collection of local Stage 3 estimates."""

    best_result: StageEstimate
    runs: tuple[StageEstimate, ...]
    best_start_index: int
    random_seed: int
    jitter_scale: float


@dataclass(frozen=True, slots=True, kw_only=True)
class ThreeStageEstimate:
    """Complete three-stage estimation result and diagnostics."""

    empirical_moments: EmpiricalMomentVector
    jump_preidentification: JumpPreidentification
    moment_contributions: MomentContributionMatrix
    hac_weighting: HACWeighting
    stage1: PreliminaryDiffusionEstimate
    stage2: StageEstimate
    first_step_stage3: MultistartEstimate
    optimal_stage3_rounds: tuple[MultistartEstimate, ...]
    final_stage3: StageEstimate
    first_step_weights: tuple[float, ...]
    squared_return_covariance_lags: tuple[int, ...]
    coordinate_mode: CoordinateMode
    formula_mode: MomentFormulaMode
    convergence_tolerance: float
    asset_1: Hashable | None = None
    asset_2: Hashable | None = None


def first_step_weights(
    *,
    empirical: EmpiricalMomentVector,
    third_moment_weight: float = 1e4,
    fourth_moment_weight: float = 1e8,
) -> np.ndarray:
    """Build the paper-style identity matrix with extra high-order weights."""
    if not isinstance(empirical, EmpiricalMomentVector):
        raise TypeError("empirical must be an EmpiricalMomentVector")

    for name, value in (
        ("third_moment_weight", third_moment_weight),
        ("fourth_moment_weight", fourth_moment_weight),
    ):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number")

        if not isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")

    weights = np.ones(len(empirical.estimates), dtype=float)

    for index, condition in enumerate(empirical.conditions):
        if condition.kind is not MomentKind.MARGINAL_CENTRAL:
            continue

        if condition.powers == (3,):
            weights[index] = float(third_moment_weight)
        elif condition.powers == (4,):
            weights[index] = float(fourth_moment_weight)

    return weights


def _validated_first_step_weights(
    *,
    weights: np.ndarray | None,
    moment_count: int,
) -> np.ndarray | None:
    """Validate an optional diagonal first-step GMM weight vector."""
    if weights is None:
        return None

    if not isinstance(weights, np.ndarray):
        raise TypeError("first_step_weights must be a NumPy array or None")

    if weights.shape != (moment_count,):
        raise ValueError(
            f"first_step_weights must have shape {(moment_count,)}"
        )

    values = weights.astype(float, copy=False)

    if not np.isfinite(values).all() or np.any(values <= 0.0):
        raise ValueError(
            "first_step_weights must be finite and strictly positive"
        )

    return values


def _objective_from_residuals(
    *,
    residuals: np.ndarray,
    first_step_weights: np.ndarray | None,
    hac_weighting: HACWeighting | None,
) -> float:
    """Evaluate exactly one configured GMM quadratic form."""
    if first_step_weights is not None and hac_weighting is not None:
        raise ValueError(
            "first_step_weights and hac_weighting are mutually exclusive"
        )

    if hac_weighting is not None:
        return weighted_gmm_objective(
            residuals=residuals,
            weighting=hac_weighting,
        )

    if first_step_weights is None:
        return identity_weighted_gmm_objective(residuals=residuals)

    objective = float(residuals @ (first_step_weights * residuals))

    if not isfinite(objective) or objective < 0.0:
        raise ValueError("first-step GMM objective must be finite")

    return objective


def _validate_objective_inputs(
    *,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    theoretical_configuration: TheoreticalMomentConfiguration,
    first_step_weights: np.ndarray | None,
    hac_weighting: HACWeighting | None,
) -> np.ndarray | None:
    """Validate inputs shared by all objective evaluations."""
    if not isinstance(empirical, EmpiricalMomentVector):
        raise TypeError("empirical must be an EmpiricalMomentVector")

    if not isinstance(jump_size_specification, JumpSizeSpecification):
        raise TypeError(
            "jump_size_specification must be a JumpSizeSpecification"
        )

    if not isinstance(
        theoretical_configuration,
        TheoreticalMomentConfiguration,
    ):
        raise TypeError(
            "theoretical_configuration must be a "
            "TheoreticalMomentConfiguration"
        )

    if (
        theoretical_configuration.mode
        is not MomentEvaluationMode.STATIONARY_LIMIT
    ):
        raise ValueError(
            "the optimizer requires stationary-limit evaluation"
        )

    validated = _validated_first_step_weights(
        weights=first_step_weights,
        moment_count=len(empirical.estimates),
    )

    if hac_weighting is not None:
        if not isinstance(hac_weighting, HACWeighting):
            raise TypeError("hac_weighting must be a HACWeighting or None")

        if empirical.names != hac_weighting.condition_names:
            raise ValueError(
                "empirical moment order must match HAC weighting order"
            )

    if validated is not None and hac_weighting is not None:
        raise ValueError(
            "first_step_weights and hac_weighting are mutually exclusive"
        )

    return validated


def gmm_residuals(
    *,
    parameters: ConstantVolParameters,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    theoretical_configuration: TheoreticalMomentConfiguration,
) -> np.ndarray:
    """Evaluate the empirical-minus-model moment vector."""
    params = expand_parameters(reduced=parameters)

    return gmm_residuals_from_model_parameters(
        params=params,
        empirical=empirical,
        theoretical_configuration=theoretical_configuration,
        jump_size_specification=jump_size_specification,
    )


def _coordinate_bounds(
    *,
    stage: int,
    mode: CoordinateMode,
    coordinate_bounds: tuple[tuple[float, float], ...] | None,
) -> tuple[tuple[float, float], ...] | None:
    """Resolve direct or transformed optimizer defaults."""
    if stage not in (2, 3):
        raise ValueError("stage must be 2 or 3")

    if coordinate_bounds is not None:
        return coordinate_bounds

    if stage == 2:
        return (
            DIRECT_STAGE2_BOUNDS
            if mode is CoordinateMode.DIRECT
            else TRANSFORMED_STAGE2_BOUNDS
        )

    return (
        DIRECT_STAGE3_BOUNDS
        if mode is CoordinateMode.DIRECT
        else TRANSFORMED_STAGE3_BOUNDS
    )


def estimate_stage2(
    *,
    preliminary_diffusion: PreliminaryDiffusionEstimate,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    initial_parameters: ConstantVolParameters,
    theoretical_configuration: TheoreticalMomentConfiguration,
    coordinate_mode: CoordinateMode = (
        CoordinateMode.DIRECT
    ),
    first_step_weights: np.ndarray | None = None,
    hac_weighting: HACWeighting | None = None,
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[tuple[float, float], ...] | None = None,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> StageEstimate:
    """Fit the six Hawkes parameters with the continuous part fixed."""
    if not isinstance(preliminary_diffusion, PreliminaryDiffusionEstimate):
        raise TypeError(
            "preliminary_diffusion must be a PreliminaryDiffusionEstimate"
        )

    if not isinstance(initial_parameters, ConstantVolParameters):
        raise TypeError(
            "initial_parameters must be ConstantVolParameters"
        )

    if not isinstance(coordinate_mode, CoordinateMode):
        raise TypeError(
            "coordinate_mode must be an CoordinateMode"
        )

    validated_weights = _validate_objective_inputs(
        empirical=empirical,
        jump_size_specification=jump_size_specification,
        theoretical_configuration=theoretical_configuration,
        first_step_weights=first_step_weights,
        hac_weighting=hac_weighting,
    )
    bounds = _coordinate_bounds(
        stage=2,
        mode=coordinate_mode,
        coordinate_bounds=coordinate_bounds,
    )
    validated_bounds = _validated_coordinate_bounds(
        bounds,
        coordinate_names=STAGE2_PARAMETER_NAMES,
        stage_label="Stage 2 jump and excitation fit",
    )
    initial_coordinates = stage2_coordinates_from_parameters(
        parameters=initial_parameters,
        mode=coordinate_mode,
    )

    def parameters_from_coordinates(
        coordinates: np.ndarray,
    ) -> ConstantVolParameters:
        return stage2_parameters_from_coordinates(
            coordinates=coordinates,
            mode=coordinate_mode,
            sigma_1=preliminary_diffusion.sigma_1,
            sigma_2=preliminary_diffusion.sigma_2,
            rho=preliminary_diffusion.rho,
            mu_1=preliminary_diffusion.mu_1,
            mu_2=preliminary_diffusion.mu_2,
        )

    def raw_objective(coordinates: np.ndarray) -> float:
        residuals = gmm_residuals(
            parameters=parameters_from_coordinates(coordinates),
            empirical=empirical,
            jump_size_specification=jump_size_specification,
            theoretical_configuration=theoretical_configuration,
        )
        return _objective_from_residuals(
            residuals=residuals,
            first_step_weights=validated_weights,
            hac_weighting=hac_weighting,
        )

    outcome = _run_local_optimizer(
        raw_objective=raw_objective,
        initial_coordinates=initial_coordinates,
        coordinate_names=STAGE2_PARAMETER_NAMES,
        coordinate_bounds=validated_bounds,
        method=method,
        optimizer_options=optimizer_options,
        invalid_objective_penalty=invalid_objective_penalty,
    )
    final_coordinates = np.asarray(outcome.coordinates, dtype=float)
    parameters = parameters_from_coordinates(final_coordinates)
    model_parameters = expand_parameters(
        reduced=parameters,
    )
    residuals = gmm_residuals(
        parameters=parameters,
        empirical=empirical,
        jump_size_specification=jump_size_specification,
        theoretical_configuration=theoretical_configuration,
    )

    return StageEstimate(
        parameters=parameters,
        model_parameters=model_parameters,
        optimizer_coordinates=outcome.coordinates,
        objective_value=outcome.objective_value,
        theoretical_values=tuple(
            float(value) for value in empirical.values - residuals
        ),
        residuals=tuple(float(value) for value in residuals),
        success=outcome.success,
        status=outcome.status,
        message=outcome.message,
        iterations=outcome.iterations,
        function_evaluations=outcome.function_evaluations,
        gradient_evaluations=outcome.gradient_evaluations,
        method=method,
        coordinate_mode=coordinate_mode,
        weighting_method=(
            "hac_newey_west_bartlett"
            if hac_weighting is not None
            else "paper_style_first_step"
        ),
        objective_trajectory=outcome.objective_trajectory,
        invalid_evaluations=outcome.invalid_evaluations,
    )


def estimate_stage3(
    *,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    initial_parameters: ConstantVolParameters,
    theoretical_configuration: TheoreticalMomentConfiguration,
    coordinate_mode: CoordinateMode = (
        CoordinateMode.DIRECT
    ),
    first_step_weights: np.ndarray | None = None,
    hac_weighting: HACWeighting | None = None,
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[tuple[float, float], ...] | None = None,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> StageEstimate:
    """Jointly fit the model's 11 free bivariate parameters."""
    if not isinstance(initial_parameters, ConstantVolParameters):
        raise TypeError(
            "initial_parameters must be ConstantVolParameters"
        )

    if not isinstance(coordinate_mode, CoordinateMode):
        raise TypeError(
            "coordinate_mode must be an CoordinateMode"
        )

    validated_weights = _validate_objective_inputs(
        empirical=empirical,
        jump_size_specification=jump_size_specification,
        theoretical_configuration=theoretical_configuration,
        first_step_weights=first_step_weights,
        hac_weighting=hac_weighting,
    )
    bounds = _coordinate_bounds(
        stage=3,
        mode=coordinate_mode,
        coordinate_bounds=coordinate_bounds,
    )
    validated_bounds = _validated_coordinate_bounds(
        bounds,
        coordinate_names=STAGE3_PARAMETER_NAMES,
        stage_label="Stage 3 joint fit",
    )
    initial_coordinates = coordinates_from_parameters(
        parameters=initial_parameters,
        mode=coordinate_mode,
    )

    def stage3_parameters_from_coordinates(
        coordinates: np.ndarray,
    ) -> ConstantVolParameters:
        return parameters_from_coordinates(
            coordinates=coordinates,
            mode=coordinate_mode,
        )

    def raw_objective(coordinates: np.ndarray) -> float:
        residuals = gmm_residuals(
            parameters=stage3_parameters_from_coordinates(coordinates),
            empirical=empirical,
            jump_size_specification=jump_size_specification,
            theoretical_configuration=theoretical_configuration,
        )
        return _objective_from_residuals(
            residuals=residuals,
            first_step_weights=validated_weights,
            hac_weighting=hac_weighting,
        )

    outcome = _run_local_optimizer(
        raw_objective=raw_objective,
        initial_coordinates=initial_coordinates,
        coordinate_names=STAGE3_PARAMETER_NAMES,
        coordinate_bounds=validated_bounds,
        method=method,
        optimizer_options=optimizer_options,
        invalid_objective_penalty=invalid_objective_penalty,
    )
    final_coordinates = np.asarray(outcome.coordinates, dtype=float)
    parameters = stage3_parameters_from_coordinates(final_coordinates)
    model_parameters = expand_parameters(
        reduced=parameters,
    )
    residuals = gmm_residuals(
        parameters=parameters,
        empirical=empirical,
        jump_size_specification=jump_size_specification,
        theoretical_configuration=theoretical_configuration,
    )

    return StageEstimate(
        parameters=parameters,
        model_parameters=model_parameters,
        optimizer_coordinates=outcome.coordinates,
        objective_value=outcome.objective_value,
        theoretical_values=tuple(
            float(value) for value in empirical.values - residuals
        ),
        residuals=tuple(float(value) for value in residuals),
        success=outcome.success,
        status=outcome.status,
        message=outcome.message,
        iterations=outcome.iterations,
        function_evaluations=outcome.function_evaluations,
        gradient_evaluations=outcome.gradient_evaluations,
        method=method,
        coordinate_mode=coordinate_mode,
        weighting_method=(
            "hac_newey_west_bartlett"
            if hac_weighting is not None
            else "paper_style_first_step"
        ),
        objective_trajectory=outcome.objective_trajectory,
        invalid_evaluations=outcome.invalid_evaluations,
    )


def _jittered_stage3_start(
    *,
    base: ConstantVolParameters,
    coordinate_mode: CoordinateMode,
    rng: np.random.Generator,
    jitter_scale: float,
) -> ConstantVolParameters:
    """Generate one valid deterministic-random Stage 3 start."""
    base_coordinates = coordinates_from_parameters(
        parameters=base,
        mode=coordinate_mode,
    )
    bounds = (
        DIRECT_STAGE3_BOUNDS
        if coordinate_mode is CoordinateMode.DIRECT
        else TRANSFORMED_STAGE3_BOUNDS
    )
    lower = np.fromiter((bound[0] for bound in bounds), dtype=float)
    upper = np.fromiter((bound[1] for bound in bounds), dtype=float)

    for _ in range(200):
        if coordinate_mode is CoordinateMode.DIRECT:
            candidate = base_coordinates.copy()
            candidate[:8] *= np.exp(
                rng.normal(0.0, jitter_scale, size=8)
            )
            candidate[8:] += rng.normal(
                0.0,
                jitter_scale,
                size=3,
            )
        else:
            candidate = base_coordinates + rng.normal(
                0.0,
                jitter_scale,
                size=base_coordinates.shape,
            )

        candidate = np.clip(candidate, lower, upper)

        try:
            return parameters_from_coordinates(
                coordinates=candidate,
                mode=coordinate_mode,
            )
        except ValueError:
            continue

    raise RuntimeError("could not generate a stable Stage 3 start")


def estimate_stage3_multistart(
    *,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    initial_parameters: ConstantVolParameters,
    theoretical_configuration: TheoreticalMomentConfiguration,
    coordinate_mode: CoordinateMode = (
        CoordinateMode.DIRECT
    ),
    first_step_weights: np.ndarray | None = None,
    hac_weighting: HACWeighting | None = None,
    n_starts: int = 3,
    random_seed: int = 0,
    jitter_scale: float = 0.35,
    method: str = "L-BFGS-B",
    coordinate_bounds: tuple[tuple[float, float], ...] | None = None,
    optimizer_options: Mapping[str, object] | None = None,
    invalid_objective_penalty: float = 1e100,
) -> MultistartEstimate:
    """Run deterministic Stage 3 starts and retain the lowest objective."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, int):
        raise TypeError("n_starts must be an integer")

    if n_starts < 1:
        raise ValueError("n_starts must be at least one")

    if isinstance(random_seed, bool) or not isinstance(random_seed, int):
        raise TypeError("random_seed must be an integer")

    if isinstance(jitter_scale, bool) or not isinstance(jitter_scale, Real):
        raise TypeError("jitter_scale must be a real number")

    if not isfinite(jitter_scale) or jitter_scale <= 0.0:
        raise ValueError("jitter_scale must be finite and positive")

    rng = np.random.default_rng(random_seed)
    starts = [initial_parameters]

    for _ in range(1, n_starts):
        starts.append(
            _jittered_stage3_start(
                base=initial_parameters,
                coordinate_mode=coordinate_mode,
                rng=rng,
                jitter_scale=float(jitter_scale),
            )
        )

    runs = tuple(
        estimate_stage3(
            empirical=empirical,
            jump_size_specification=jump_size_specification,
            initial_parameters=start,
            theoretical_configuration=theoretical_configuration,
            coordinate_mode=coordinate_mode,
            first_step_weights=first_step_weights,
            hac_weighting=hac_weighting,
            method=method,
            coordinate_bounds=coordinate_bounds,
            optimizer_options=optimizer_options,
            invalid_objective_penalty=invalid_objective_penalty,
        )
        for start in starts
    )
    best_start_index = min(
        range(len(runs)),
        key=lambda index: runs[index].objective_value,
    )

    return MultistartEstimate(
        best_result=runs[best_start_index],
        runs=runs,
        best_start_index=best_start_index,
        random_seed=random_seed,
        jitter_scale=float(jitter_scale),
    )


def _default_initial_parameters(
    *,
    preliminary: PreliminaryDiffusionEstimate,
    preidentification: JumpPreidentification,
    year_fraction: float,
) -> ConstantVolParameters:
    """Construct a stable, data-scaled starting point."""
    years = preidentification.asset_1.sample_size * year_fraction
    asset_1_frequency = preidentification.asset_1.exceedance_count / years
    asset_2_frequency = preidentification.asset_2.exceedance_count / years
    alpha = 100.0

    return ConstantVolParameters(
        alpha=alpha,
        epsilon_1_from_1=0.65 * alpha,
        epsilon_1_from_2=0.03 * alpha,
        epsilon_2_from_1=0.08 * alpha,
        epsilon_2_from_2=0.60 * alpha,
        lambda_infinity=max(
            0.05,
            0.20 * min(asset_1_frequency, asset_2_frequency),
        ),
        sigma_1=preliminary.sigma_1,
        sigma_2=preliminary.sigma_2,
        rho=preliminary.rho,
        mu_1=preliminary.mu_1,
        mu_2=preliminary.mu_2,
    )


def _relative_parameter_change(
    *,
    previous: ConstantVolParameters,
    current: ConstantVolParameters,
) -> float:
    """Return a scale-safe maximum change across economic parameters."""
    old = np.fromiter(
        (
            getattr(previous, name)
            for name in STAGE3_PARAMETER_NAMES
        ),
        dtype=float,
    )
    new = np.fromiter(
        (
            getattr(current, name)
            for name in STAGE3_PARAMETER_NAMES
        ),
        dtype=float,
    )
    scale = np.maximum(1.0, np.abs(old))
    return float(np.max(np.abs(new - old) / scale))


def _estimate_optimal_stage3_rounds(
    *,
    empirical: EmpiricalMomentVector,
    jump_size_specification: JumpSizeSpecification,
    initial_parameters: ConstantVolParameters,
    theoretical_configuration: TheoreticalMomentConfiguration,
    coordinate_mode: CoordinateMode,
    hac_weighting: HACWeighting,
    n_starts: int,
    random_seed: int,
    jitter_scale: float,
    max_stage3_rounds: int,
    convergence_tolerance: float,
    method: str,
    stage3_optimizer_options: Mapping[str, object] | None,
) -> tuple[MultistartEstimate, ...]:
    """Continue the HAC fit from each preceding best result."""
    previous = initial_parameters
    rounds: list[MultistartEstimate] = []

    for round_index in range(max_stage3_rounds):
        round_result = estimate_stage3_multistart(
            empirical=empirical,
            jump_size_specification=jump_size_specification,
            initial_parameters=previous,
            theoretical_configuration=theoretical_configuration,
            coordinate_mode=coordinate_mode,
            hac_weighting=hac_weighting,
            n_starts=n_starts if round_index == 0 else 1,
            random_seed=random_seed + round_index + 1,
            jitter_scale=jitter_scale,
            method=method,
            optimizer_options=stage3_optimizer_options,
        )
        rounds.append(round_result)
        current = round_result.best_result.parameters
        change = _relative_parameter_change(
            previous=previous,
            current=current,
        )
        previous = current

        if (
            round_result.best_result.success
            and change <= convergence_tolerance
        ):
            break

    return tuple(rounds)


def fit_three_stage(
    *,
    returns: pd.DataFrame,
    squared_return_covariance_lags: tuple[int, ...] = (1, 2, 3, 4),
    year_fraction: float = 1.0 / 252.0,
    jump_threshold: float = 0.02,
    jump_rate_mode: JumpRateMode = (
        JumpRateMode.LITERAL_MEAN_ABSOLUTE_EXCEEDANCE
    ),
    diffusion_truncation_threshold: float = 0.02,
    diffusion_truncation_mode: DiffusionTruncationMode = (
        DiffusionTruncationMode.SEPARATE
    ),
    initial_parameters: ConstantVolParameters | None = None,
    coordinate_mode: CoordinateMode = (
        CoordinateMode.DIRECT
    ),
    formula_mode: MomentFormulaMode = (
        MomentFormulaMode.LEADING_ORDER_TAIL_MOMENTS
    ),
    third_moment_weight: float = 1e4,
    fourth_moment_weight: float = 1e8,
    hac_bandwidth: int | None = None,
    hac_diagonal_shrinkage: float = 0.0,
    hac_ridge: float = 1e-8,
    hac_pseudoinverse_rcond: float = 1e-12,
    n_starts: int = 3,
    random_seed: int = 0,
    jitter_scale: float = 0.35,
    max_stage3_rounds: int = 2,
    convergence_tolerance: float = 1e-4,
    method: str = "L-BFGS-B",
    stage2_optimizer_options: Mapping[str, object] | None = None,
    stage3_optimizer_options: Mapping[str, object] | None = None,
) -> ThreeStageEstimate:
    """Run jump pre-identification and all three estimation stages."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")

    if returns.empty:
        raise ValueError("returns must not be empty")

    if not isinstance(formula_mode, MomentFormulaMode):
        raise TypeError("formula_mode must be a MomentFormulaMode")

    if (
        isinstance(max_stage3_rounds, bool)
        or not isinstance(max_stage3_rounds, int)
    ):
        raise TypeError("max_stage3_rounds must be an integer")

    if max_stage3_rounds < 1:
        raise ValueError("max_stage3_rounds must be at least one")

    if (
        isinstance(convergence_tolerance, bool)
        or not isinstance(convergence_tolerance, Real)
    ):
        raise TypeError("convergence_tolerance must be a real number")

    if not isfinite(convergence_tolerance) or convergence_tolerance <= 0.0:
        raise ValueError(
            "convergence_tolerance must be finite and positive"
        )

    asset_1_series = returns.loc[
        :, DEFAULT_RETURN_COLUMNS[AssetCoordinate.ASSET_1]
    ].dropna()
    asset_2_series = returns.loc[
        :, DEFAULT_RETURN_COLUMNS[AssetCoordinate.ASSET_2]
    ].dropna()
    preidentification = (
        preidentify_jump_size_specification(
            asset_1_returns=asset_1_series.to_numpy(dtype=float),
            asset_2_returns=asset_2_series.to_numpy(dtype=float),
            threshold=jump_threshold,
            rate_mode=jump_rate_mode,
        )
    )
    conditions = gmm_moment_registry(
        squared_return_covariance_lags=(
            squared_return_covariance_lags
        ),
    )
    empirical = EmpiricalMomentVector.from_returns(
        returns=returns,
        conditions=conditions,
    )
    contributions = build_moment_contribution_matrix(
        returns=returns,
        conditions=conditions,
    )
    stage1_moments = calculate_preliminary_diffusion_moments(
        returns=returns,
        threshold=diffusion_truncation_threshold,
        mode=diffusion_truncation_mode,
    )
    stage1 = estimate_preliminary_diffusion(
        moments=stage1_moments,
        year_fraction=year_fraction,
    )
    starting_parameters = (
        _default_initial_parameters(
            preliminary=stage1,
            preidentification=preidentification,
            year_fraction=year_fraction,
        )
        if initial_parameters is None
        else replace(
            initial_parameters,
            sigma_1=stage1.sigma_1,
            sigma_2=stage1.sigma_2,
            rho=stage1.rho,
            mu_1=stage1.mu_1,
            mu_2=stage1.mu_2,
        )
    )
    configuration = TheoreticalMomentConfiguration(
        mode=MomentEvaluationMode.STATIONARY_LIMIT,
        year_fraction=year_fraction,
        formula_mode=formula_mode,
    )
    gmm_first_step_weights = first_step_weights(
        empirical=empirical,
        third_moment_weight=third_moment_weight,
        fourth_moment_weight=fourth_moment_weight,
    )
    stage2 = estimate_stage2(
        preliminary_diffusion=stage1,
        empirical=empirical,
        jump_size_specification=(
            preidentification.jump_size_specification
        ),
        initial_parameters=starting_parameters,
        theoretical_configuration=configuration,
        coordinate_mode=coordinate_mode,
        first_step_weights=gmm_first_step_weights,
        method=method,
        optimizer_options=stage2_optimizer_options,
    )
    first_step_stage3 = estimate_stage3_multistart(
        empirical=empirical,
        jump_size_specification=(
            preidentification.jump_size_specification
        ),
        initial_parameters=stage2.parameters,
        theoretical_configuration=configuration,
        coordinate_mode=coordinate_mode,
        first_step_weights=gmm_first_step_weights,
        n_starts=n_starts,
        random_seed=random_seed,
        jitter_scale=jitter_scale,
        method=method,
        optimizer_options=stage3_optimizer_options,
    )
    hac_weighting = build_hac_weighting(
        contributions=contributions,
        bandwidth=hac_bandwidth,
        diagonal_shrinkage=hac_diagonal_shrinkage,
        ridge=hac_ridge,
        pseudoinverse_rcond=hac_pseudoinverse_rcond,
    )
    optimal_rounds = _estimate_optimal_stage3_rounds(
        empirical=empirical,
        jump_size_specification=preidentification.jump_size_specification,
        initial_parameters=first_step_stage3.best_result.parameters,
        theoretical_configuration=configuration,
        coordinate_mode=coordinate_mode,
        hac_weighting=hac_weighting,
        n_starts=n_starts,
        random_seed=random_seed,
        jitter_scale=jitter_scale,
        max_stage3_rounds=max_stage3_rounds,
        convergence_tolerance=convergence_tolerance,
        method=method,
        stage3_optimizer_options=stage3_optimizer_options,
    )
    final_stage3 = optimal_rounds[-1].best_result

    return ThreeStageEstimate(
        empirical_moments=empirical,
        jump_preidentification=preidentification,
        moment_contributions=contributions,
        hac_weighting=hac_weighting,
        stage1=stage1,
        stage2=stage2,
        first_step_stage3=first_step_stage3,
        optimal_stage3_rounds=tuple(optimal_rounds),
        final_stage3=final_stage3,
        first_step_weights=tuple(
            float(value) for value in gmm_first_step_weights
        ),
        squared_return_covariance_lags=(
            squared_return_covariance_lags
        ),
        coordinate_mode=coordinate_mode,
        formula_mode=formula_mode,
        convergence_tolerance=float(convergence_tolerance),
    )
