"""Staged bivariate GMM with fixed mark laws and either fixed or estimated drifts."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.optimize import least_squares


PARAMETER_NAMES = ("alpha", "beta11", "beta12", "beta21", "beta22", "lambda", "sigma1", "sigma2", "rho")
COORDINATE_NAMES = ("log_alpha", "log_A11", "log_A12", "log_A21", "log_A22", "log_lambda",
                    "log_sigma1", "log_sigma2", "rho")
LOWER = np.r_[np.log(0.1), np.full(4, -13.0), np.log([1e-4, 1e-5, 1e-5]), -0.999]
UPPER = np.r_[np.log(2500.0), np.full(4, 5.0), np.log([150., 4., 4.]), 0.999]
SV_NAMES = ("kappa", "xi", "leverage_1", "leverage_2")
SV_COORDINATES = ("log_kappa", "variance_cv", "leverage_1", "partial_leverage_2")


def pack_stationary_moments(means, covariance, squared_lags, linear_lags=None):
    """Pack five same-interval conditions, then C-ordered (lag, earlier, later) terms."""
    prefix = np.r_[means, covariance[0, 0], covariance[1, 1], covariance[0, 1]]
    terms = (prefix, np.asarray(squared_lags).ravel())
    if linear_lags is not None:
        terms += (np.asarray(linear_lags).ravel(),)
    return np.concatenate(terms)


def _radius(entries):
    a, b, c, d = entries
    return (a + d + np.hypot(a - d, 2 * np.sqrt(b * c))) / 2


def _physical(z):
    alpha, *positive = np.exp(z[:8])
    a = np.asarray(positive[:4])
    beta = alpha * a / (1 + _radius(a))
    return np.r_[alpha, beta, positive[4:], z[8:]]


def _coordinates(theta):
    alpha, *beta = theta[:5]
    beta = np.asarray(beta)
    return np.r_[np.log(alpha), np.log(beta / (alpha - _radius(beta))), np.log(theta[5:8]), theta[8:]]


def _shared_physical(z):
    theta = _physical(z[:11])
    log_k, cv, lev1, conditional = z[11:]
    k = np.exp(log_k)
    rho = theta[8]
    lev2 = rho*lev1 + np.sqrt((1-rho**2)*(1-lev1**2))*conditional
    return np.r_[theta, k, cv*np.sqrt(2*k), lev1, lev2]


def _weights(covariance, eigen_floor):
    covariance = (covariance + covariance.T) / 2
    diagonal = np.diag(covariance)
    if np.any(diagonal <= 0):
        raise ValueError("Every selected moment needs strictly positive HAC variance")
    scales = np.sqrt(diagonal)
    correlation = covariance / np.outer(scales, scales)
    eigenvalues, vectors = np.linalg.eigh(correlation)
    minimum = eigen_floor * eigenvalues[-1]
    if eigenvalues[0] < -1e-8 * eigenvalues[-1]:
        raise ValueError("HAC covariance is not positive semidefinite")
    regularized = np.maximum(eigenvalues, minimum)
    whitener = (vectors.T / np.sqrt(regularized)[:, None]) / scales[None, :]
    return scales, whitener, {
        "hac_standard_deviations": scales.tolist(),
        "standardized_hac_eigenvalues": eigenvalues.tolist(),
        "standardized_eigenvalue_floor": float(minimum),
        "regularized_directions": int(np.sum(eigenvalues < minimum)),
        "effective_weight_condition_number": float(regularized[-1] / regularized[0]),
    }


@dataclass
class StudyFit:
    theta: np.ndarray
    coordinates: np.ndarray
    predicted: np.ndarray
    residuals: np.ndarray
    objective: float
    converged: bool
    stage1: dict
    stages: list[dict]
    weighting: dict
    continuation: dict
    identification: dict
    branching_ratio: float
    stationary_intensities: np.ndarray
    near_bounds: tuple[str, ...]
    moment_indices: np.ndarray
    lags: tuple

    def as_dict(self):
        parameter_names = PARAMETER_NAMES + (("mu1", "mu2") if len(self.theta) >= 11 else ())
        coordinate_names = COORDINATE_NAMES + (("mu1", "mu2") if len(self.theta) >= 11 else ())
        if len(self.theta) == 15:
            parameter_names += SV_NAMES
            coordinate_names += SV_COORDINATES
        return {
            "parameters": dict(zip(parameter_names, self.theta.tolist())),
            "coordinates": dict(zip(coordinate_names, self.coordinates.tolist())),
            "predicted": self.predicted.tolist(),
            "residuals": self.residuals.tolist(),
            "objective": self.objective,
            "converged": self.converged,
            "stage1": self.stage1, "stages": self.stages,
            "weighting": self.weighting, "continuation": self.continuation, "identification": self.identification,
            "branching_ratio": self.branching_ratio,
            "stationary_intensities": self.stationary_intensities.tolist(),
            "near_bounds": list(self.near_bounds),
            "moment_indices": self.moment_indices.tolist(),
            "lags": list(self.lags),
        }


def fit_staged(
    predict, observed, covariance, diffusion, lags, *, moment_indices=None,
    fixed_drifts=None, mark_means=None, dt=1/252,
    starts=(2, 2, 2), max_nfev=(100, 120, 140), seed=137,
    eigen_floor=1e-7, first_step_multiplier=None, callback=None, progress_every=50,
    initial_mu=None, hac_continuations=2, shared_variance=False,
):
    """Fit truncated diffusion, six Hawkes coordinates, then joint GMM.

    predict(theta) returns the full theory vector. observed/covariance are
    already in selected order and moment_indices select from the full prediction.
    diffusion is the externally computed truncated (annual sigma1, sigma2, rho).
    Start budgets cover fixed-diffusion, joint diagonal, and joint HAC passes.
    Fixed drifts and signed mean marks are optional annual starting diagnostics.
    Pass initial_mu=(mu1, mu2) to hold two annual drifts at truncated estimates
    in Stage 2, then estimate them jointly in Stage 3. The predictor then receives
    eleven parameters with the drifts at the end. Keep fixed_drifts=None in this
    case. The sample HAC matrix remains fixed across all starts and passes.
    Restart the winning HAC pass up to hac_continuations times and report its stability
    separately from the termination status of the selected optimizer run.
    """
    observed = np.asarray(observed, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    diffusion = np.asarray(diffusion, dtype=float)
    lags = tuple(lags)
    indices = np.arange(observed.size) if moment_indices is None else np.asarray(moment_indices)
    estimated_drift = initial_mu is not None
    if estimated_drift:
        initial_mu = np.asarray(initial_mu, dtype=float)
        if fixed_drifts is not None or initial_mu.shape != (2,) or not np.isfinite(initial_mu).all() or np.any(np.abs(initial_mu) >= 5.):
            raise ValueError("Initial drifts must be two finite annual values in (-5, 5), with no fixed drifts")
    n_parameters = 11 if estimated_drift else 9
    coordinate_names = COORDINATE_NAMES + (("mu1", "mu2") if estimated_drift else ())
    lower = np.r_[LOWER, -5., -5.] if estimated_drift else LOWER
    upper = np.r_[UPPER, 5., 5.] if estimated_drift else UPPER
    physical = _physical
    if shared_variance:
        if not estimated_drift:
            raise ValueError("The shared-variance fit estimates both drifts")
        n_parameters += 4
        coordinate_names += SV_COORDINATES
        # A stationary CV <= 1 enforces the CIR Feller condition.
        lower = np.r_[lower, np.log(.1), 0., -.999, -.999]
        upper = np.r_[upper, np.log(2500.), 1., .999, .999]
        physical = _shared_physical
    if (
        observed.ndim != 1 or len(observed) < n_parameters or not np.isfinite(observed).all()
        or covariance.shape != (len(observed), len(observed)) or not np.isfinite(covariance).all()
        or np.shape(indices) != observed.shape or indices.dtype.kind not in "iu"
        or np.any(indices < 0) or len(np.unique(indices)) != len(indices)
    ):
        raise ValueError("Expected aligned finite moments, HAC covariance and distinct prediction indices")
    if diffusion.shape != (3,) or not np.isfinite(diffusion).all() or np.any(diffusion[:2] <= 0):
        raise ValueError("Expected two positive annual diffusion scales and one finite correlation")
    if (np.any(np.log(diffusion[:2]) < LOWER[6:8]) or np.any(np.log(diffusion[:2]) > UPPER[6:8])
            or not LOWER[8] < diffusion[2] < UPPER[8]):
        raise ValueError("Truncated diffusion starting values must be in the optimizer domain")
    if (len(starts) != 3 or len(max_nfev) != 3 or
            any(not isinstance(x, (int, np.integer)) or x < 1 for x in (*starts, *max_nfev))
            or not np.isfinite(dt) or dt <= 0 or not 0 < eigen_floor < 1
            or not isinstance(progress_every, (int, np.integer)) or progress_every < 1
            or not isinstance(hac_continuations, (int, np.integer)) or hac_continuations < 0):
        raise ValueError("Invalid stage budget, time width, progress interval, HAC floor, or continuation count")
    if not lags or any(not np.isfinite(lag) or lag <= 0 for lag in lags):
        raise ValueError("Positive lag horizons are required for the starting decay scale")
    scales, hac_whitener, weight_info = _weights(covariance, eigen_floor)
    multiplier = np.ones(len(observed)) if first_step_multiplier is None else np.asarray(first_step_multiplier, float)
    if multiplier.shape != observed.shape or not np.isfinite(multiplier).all() or np.any(multiplier <= 0):
        raise ValueError("First-step moment weights must be positive and aligned")
    diagonal_weight = np.sqrt(multiplier) / scales
    weight_info["first_step_objective_multipliers"] = multiplier.tolist()

    alpha = np.clip(1 / (dt * max(lags)), 0.5, 300.0)
    common_baseline = 1.0
    baseline_drifts = initial_mu if estimated_drift else fixed_drifts
    if baseline_drifts is not None and mark_means is not None:
        drift, marks = np.asarray(baseline_drifts, float), np.asarray(mark_means, float)
        if (drift.shape != (2,) or marks.shape != (2,) or not np.isfinite(drift).all()
                or not np.isfinite(marks).all()):
            raise ValueError("Expected two finite annual drifts and two finite signed mean marks")
        if 0 in indices and 1 in indices:
            sample_means = np.array([observed[np.flatnonzero(indices == i)[0]] for i in (0, 1)])
            informative = marks != 0
            stationary_rates = (sample_means / dt - drift)[informative] / marks[informative]
            positive = stationary_rates[stationary_rates > 0]
            if positive.size:
                common_baseline = np.clip(np.median(positive) * 0.6, 0.01, 25.0)
    # Generic excitation fractions and data/clock-derived scales supply a blind start.
    initial = np.r_[alpha, alpha * np.array([0.32, 0.06, 0.09, 0.23]), common_baseline, diffusion]
    if estimated_drift:
        initial = np.r_[initial, initial_mu]
    initial_z = _coordinates(initial)
    if shared_variance:
        initial_z = np.r_[initial_z, np.log(10.), .5, -.2, -.1]
        initial = physical(initial_z)
    rng = np.random.default_rng(seed)
    stages = []
    start_clock = perf_counter()

    def report(row):
        if callback is not None:
            callback({"elapsed_seconds": perf_counter() - start_clock, **row})

    def theoretical(z):
        value = np.asarray(predict(physical(z)), dtype=float)
        if value.ndim != 1 or indices.max() >= len(value):
            raise TypeError("Prediction must be a flat vector covering the selected moment indices")
        value = value[indices]
        if not np.isfinite(value).all():
            raise ArithmeticError("Non-finite theoretical moments")
        return value

    theoretical(initial_z)
    stage1 = {"sigma1": float(diffusion[0]), "sigma2": float(diffusion[1]), "rho": float(diffusion[2]),
              "initial_theta": initial.tolist(), "optimizer_seed": seed, "joint_drift_estimation": estimated_drift}
    if baseline_drifts is not None:
        stage1["drifts"] = np.asarray(baseline_drifts, float).tolist()
    report({"event": "stage1", "stage": "truncated_diffusion", **stage1})

    nested_z = None
    if shared_variance:
        # Same moments, mark laws and HAC objective at xi=0. Include that
        # solution among the joint starts so a worse local basin cannot hide it.
        nested = fit_staged(lambda t: predict(np.r_[t, 10., 0., 0., 0.]),
                            observed, covariance, diffusion, lags, moment_indices=indices,
                            mark_means=mark_means, dt=dt, starts=starts, max_nfev=max_nfev,
                            seed=seed, eigen_floor=eigen_floor, first_step_multiplier=multiplier,
                            initial_mu=initial_mu, hac_continuations=hac_continuations)
        nested_z = np.r_[nested.coordinates, np.log(10.), 0., -.2, -.1]
        weight_info["nested_constant_objective"] = nested.objective

    def run_pass(label, anchor, free, weight, n_starts, budget):
        best = None
        stage_rows = []
        nested_starts = 2 if label == "joint_hac" and nested_z is not None else 0
        for number in range(n_starts + nested_starts):
            lo, hi = lower[free], upper[free]
            candidate = anchor[free].copy()
            distance = np.minimum(candidate - lo, hi - candidate)
            reset = np.zeros(len(free), dtype=bool)
            if number >= n_starts:
                candidate = nested_z[free].copy()
                candidate[12] = .1 if number > n_starts else 0.
            elif number:
                # Keep the winner continuation as start 1. Give dispersed starts
                # a way to leave a weak, clipped coordinate inherited from it.
                reset = distance < 0.05 * (hi - lo)
                candidate[reset] = (candidate[reset] + initial_z[free][reset]) / 2
                perturb = rng.normal(0., 0.6 if label == "hawkes_diagonal" else 0.30, len(free))
                if label == "hawkes_diagonal":
                    perturb[0] += (-1 if number % 2 else 1) * np.log(3.)
                candidate += perturb
            candidate = np.clip(candidate, lo + 1e-7, hi - 1e-7)
            calls = rejected = 0

            def extend(z):
                full = anchor.copy()
                full[free] = z
                return full

            def residual(z):
                nonlocal calls, rejected
                calls += 1
                try:
                    difference = theoretical(extend(z)) - observed
                    value = difference * weight if weight.ndim == 1 else weight @ difference
                    if not np.isfinite(value).all():
                        raise ArithmeticError("Non-finite weighted moments")
                except (ArithmeticError, ValueError, np.linalg.LinAlgError):
                    rejected += 1
                    value = np.full_like(observed, 1e12)
                if calls % progress_every == 0:
                    report({"event": "progress", "stage": label, "start": number + 1,
                            "residual_calls": calls, "invalid_calls": rejected, "objective": float(value @ value)})
                return value

            start_info = {
                "initial_theta": physical(extend(candidate)).tolist(),
                "initial_near_bounds": [
                    coordinate_names[free[i]] for i in np.flatnonzero(np.minimum(candidate - lo, hi - candidate) < 1e-4)
                ],
                "boundary_coordinates_recentered": [coordinate_names[free[i]] for i in np.flatnonzero(reset)],
            }
            report({"event": "start", "stage": label, "start": number + 1, "max_nfev": budget, **start_info})
            fit = least_squares(
                residual, candidate, bounds=(lo, hi), max_nfev=budget, diff_step=2e-5,
                x_scale="jac", ftol=1e-8, xtol=1e-8, gtol=1e-8,
            )
            full = extend(fit.x)
            objective = float(fit.fun @ fit.fun)
            row = {
                "stage": label, "start": number + 1, "nfev": int(fit.nfev),
                "residual_calls": calls, "invalid_calls": rejected, "objective": objective,
                "converged": bool(fit.success and objective < 1e23), "status": int(fit.status),
                "message": fit.message, "optimality": float(fit.optimality),
                "active_bounds": [coordinate_names[free[i]] for i in np.flatnonzero(fit.active_mask)],
                **start_info,
                "theta": physical(full).tolist(), "coordinates": full.tolist(),
                "free_coordinates": [coordinate_names[i] for i in free],
            }
            stages.append(row)
            stage_rows.append(row)
            report({"event": "finish", **row})
            if best is None or objective < best[2]["objective"]:
                best = full, fit, row
        best_z, _, selected_row = best
        for row in stage_rows:
            row["objective_excess_over_pass_winner"] = row["objective"] - selected_row["objective"]
            row["coordinate_sup_distance_from_pass_winner"] = float(
                np.max(np.abs(np.asarray(row["coordinates"]) - best_z))
            )
        if best[2]["objective"] >= 1e23:
            raise ArithmeticError(f"All optimizer starts produced invalid moments in {label}")
        return best

    hawkes, _, hawkes_row = run_pass("hawkes_diagonal", initial_z, np.arange(6), diagonal_weight, starts[0], max_nfev[0])
    joint, _, joint_row = run_pass("joint_diagonal", hawkes, np.arange(n_parameters), diagonal_weight, starts[1], max_nfev[1])
    optimum, fit, selected = run_pass("joint_hac", joint, np.arange(n_parameters), hac_whitener, starts[2], max_nfev[2])
    continuation_rows = []
    stable = False
    for iteration in range(1, hac_continuations + 1):
        next_z, next_fit, next_row = run_pass(
            f"joint_hac_restart_{iteration}", optimum, np.arange(n_parameters), hac_whitener, 1, max_nfev[2],
        )
        sup_change = float(np.max(np.abs(next_z - optimum)))
        objective_change = float(abs(next_row["objective"] - selected["objective"]))
        objective_tolerance = 1e-12 + 1e-7 * abs(selected["objective"])
        accepted = next_row["objective"] <= selected["objective"]
        stable = sup_change <= 1e-4 and objective_change <= objective_tolerance
        diagnostic = {
            "round": iteration, "coordinate_sup_change": sup_change,
            "absolute_objective_change": objective_change, "objective_change_tolerance": objective_tolerance,
            "optimizer_converged": next_row["converged"], "stable": stable, "accepted": accepted,
        }
        continuation_rows.append(diagnostic)
        report({"event": "continuation", **diagnostic})
        if accepted:
            optimum, fit, selected = next_z, next_fit, next_row
        if stable:
            break
    continuation = {
        "enabled": hac_continuations > 0,
        "stabilized": stable if hac_continuations else None,
        "rounds": continuation_rows,
        "coordinate_change_tolerance": 1e-4,
        "maximum_rounds": hac_continuations,
    }
    for stage_row, label in ((hawkes_row, "stage2"), (joint_row, "stage3_first_step"), (selected, "stage3_hac")):
        stage_row["selected_as"] = label

    singular = np.linalg.svd(fit.jac, compute_uv=False)
    rank = int(np.count_nonzero(singular > max(1e-10, 1e-6 * singular[0])))
    theta = physical(optimum)
    predicted = theoretical(optimum)
    boundary = np.minimum(optimum - lower, upper - optimum)
    branching = theta[1:5].reshape(2, 2) / theta[0]
    return StudyFit(
        theta=theta, coordinates=optimum, predicted=predicted, residuals=predicted - observed,
        objective=selected["objective"], converged=selected["converged"],
        stage1=stage1,
        stages=stages, weighting=weight_info, continuation=continuation,
        identification={
            "rank": rank, "singular_values": singular.tolist(),
            "condition_number": float(singular[0] / singular[-1]) if singular[-1] > 0 else np.inf,
            "relative_rank_tolerance": 1e-6, "coordinate_count": n_parameters,
            "coordinate_space": "optimizer coordinates, HAC-whitened residuals",
        },
        branching_ratio=float(_radius(branching.ravel())),
        stationary_intensities=np.linalg.solve(np.eye(2) - branching, np.full(2, theta[5])),
        near_bounds=tuple(name for name, d in zip(coordinate_names, boundary) if d < 1e-4),
        moment_indices=indices, lags=lags,
    )
