"""Configurable GMM for synchronously observed marked Hawkes jump-diffusions."""

from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits

from ..base import BaseEstimator
from ._sharing import ParameterMap
from ._theory import evaluator
from .selection import MomentSet, empirical, _integer
from .two_asset._samples_2015 import hac_covariance
from .two_asset._staged_2015 import _weights


def _data(returns):
    if isinstance(returns, pd.DataFrame):
        if (not returns.index.is_monotonic_increasing or not returns.index.is_unique
                or not returns.columns.is_unique):
            raise ValueError("Use increasing, unique dates and unique asset labels")
        labels = tuple(returns.columns)
    else:
        labels = None
    values = np.asarray(returns)
    if values.ndim != 2 or values.shape[1] < 2 or values.dtype.kind not in "iuf":
        raise ValueError("Expected a real return matrix with at least two columns")
    if not np.isfinite(values).all():
        raise ValueError("Use finite synchronized returns. Missing bins cannot be skipped silently")
    return values.astype(float), labels if labels is not None else tuple(range(values.shape[1]))


def _calibrate(x, threshold, dt, marks, excess):
    n = x.shape[1]
    if marks is None:
        tail = np.abs(x) > threshold
        if np.any(tail.sum(axis=0) == 0):
            raise ValueError("Each asset needs a threshold exceedance or supply explicit marks")
        size = np.abs(x) - (threshold if excess else 0.)
        rates = tail.sum(axis=0) / (tail * size).sum(axis=0)
        y = x - x.mean(axis=0)
        fourth = (y**4).mean(axis=0)
        if np.any(np.ptp(x, axis=0) == 0) or np.any(fourth <= 0):
            raise ValueError("Each asset needs a positive fourth central moment")
        probabilities = (1 - 4 * (y**3).mean(axis=0) / (rates * fourth)) / 2
    else:
        rates, probabilities = (np.asarray(v, float).copy() for v in marks)
    if (rates.shape != (n,) or probabilities.shape != (n,)
            or not np.isfinite([rates, probabilities]).all() or np.any(rates <= 0)
            or np.any((probabilities < 0) | (probabilities > 1))):
        raise ValueError("Check mark calibration. Supply positive rates and sign probabilities in [0, 1]")
    clean = x[(np.abs(x) <= threshold).all(axis=1)]
    if len(clean) < 2 or np.any(np.ptp(clean, axis=0) == 0) or np.any(clean.std(axis=0) <= 0):
        raise ValueError("Need variation on jointly truncated rows. Check units and threshold")
    return (rates, probabilities, clean.std(axis=0)/np.sqrt(dt),
            clean.mean(axis=0)/dt, np.corrcoef(clean.T))


class HawkesGMM(BaseEstimator):
    """Fit one joint return model using named moment conditions.

    Pass a MomentSet or 'compact', 'daily', 'sparse', 'daily_sv' or 'day_parts'.
    The default is sparse for constant volatility and daily_sv for stochastic.
    shared takes family names or a mapping to group labels. For example,
    shared={'decay': ('a','a','b'), 'background': True} fits two decays
    and one background to three columns. Unlisted families are untied.

    Input rows are synchronous decimal log returns. dt and all rates use the
    same time unit. marks=(rates, probability_negative) fixes sign and size
    laws. Otherwise the threshold identifies them on the training data.
    For prices and the original staged estimators see two_asset and one_sided.
    """

    def __init__(self, moments=None, *, volatility="constant", shared=("decay", "background"),
                 dt=1/252, threshold=.02, marks=None, excess=False, target="exact",
                 period=1, weighting="hac", weights=None, bandwidth=None, eigen_floor=1e-7,
                 n_starts=1, max_nfev=100, random_state=0):
        self.moments = moments
        self.volatility = volatility
        self.shared = shared
        self.dt = dt
        self.threshold = threshold
        self.marks = marks
        self.excess = excess
        self.target = target
        self.period = period
        self.weighting = weighting
        self.weights = weights
        self.bandwidth = bandwidth
        self.eigen_floor = eigen_floor
        self.n_starts = n_starts
        self.max_nfev = max_nfev
        self.random_state = random_state

    def get_params(self, deep=True):
        """Return constructor options only, including after fitting."""
        return {k: v for k, v in super().get_params(deep).items() if not k.endswith("_")}

    def _menu(self):
        if self.volatility not in ("constant", "stochastic"):
            raise ValueError("volatility must be 'constant' or 'stochastic'")
        if isinstance(self.moments, MomentSet):
            return self.moments
        if self.moments is None:
            return MomentSet.preset("daily_sv" if self.volatility == "stochastic" else "sparse")
        return MomentSet.preset(self.moments)

    def moment_names(self, n_assets=2):
        """List conditions in criterion order before fitting."""
        return self._menu().names(n_assets)

    def _weighting(self, registry, scores):
        if self.weighting not in ("hac", "identity", "diagonal"):
            raise ValueError("weighting must be 'hac', 'identity' or 'diagonal'")
        if self.bandwidth is not None and (not _integer(self.bandwidth) or self.bandwidth < 0):
            raise ValueError("bandwidth must be a nonnegative integer")
        covariance = hac_covariance(scores, self.bandwidth)
        scales, whitening, diagnostics = _weights(covariance, self.eigen_floor)
        multipliers = self.weights if self.weights is not None else {}
        if not isinstance(multipliers, Mapping):
            raise ValueError("weights must map moment or family names to positive scalars")
        keys = {attr for m in registry for attr in (m.family, m.name)}
        if set(multipliers) - keys:
            raise ValueError(f"Unknown weight names {set(multipliers) - keys}")
        if any(np.ndim(v) != 0 for v in multipliers.values()):
            raise ValueError("Use one positive scalar per weight")
        factors = np.array([multipliers.get(m.name, multipliers.get(m.family, 1.))
                            for m in registry], float)
        if not np.isfinite(factors).all() or np.any(factors <= 0):
            raise ValueError("Use positive weights. Remove unwanted moments with without()")
        diagonal = np.diag(np.sqrt(factors) / scales)
        final = {"hac": whitening * np.sqrt(factors), "diagonal": diagonal,
                 "identity": np.diag(np.sqrt(factors))}[self.weighting]
        return diagonal, final, diagnostics

    def fit(self, returns):
        """Calibrate marks and diffusion, fit jumps, then optimize all free groups.

        Inspect fit_issues_ for termination, local rank and boundary diagnostics.
        A successful optimizer exit alone cannot establish identification.
        """
        x, labels = _data(returns)
        if not isinstance(self.excess, (bool, np.bool_)):
            raise ValueError("excess must be True or False")
        if (not np.isfinite([self.dt, self.threshold, self.eigen_floor]).all()
                or min(self.dt, self.threshold) <= 0 or not 0 < self.eigen_floor < 1):
            raise ValueError("Use positive dt and threshold and 0 < eigen_floor < 1")
        if (not all(_integer(v) and v > 0 for v in (self.max_nfev, self.n_starts, self.period))
                or self.period > len(x)//2):
            raise ValueError("Use positive integer budgets and at least two full periods")
        registry = self._menu().registry(x.shape[1])
        rows, scores = empirical(x, registry, self.period)
        rates, probs, sigma, drift, corr = _calibrate(
            x, self.threshold, self.dt, self.marks, self.excess)
        mapping = ParameterMap(self.shared, self.volatility == "stochastic", self.dt,
                               sigma, drift, corr, max(m.lag for m in registry))
        if len(registry) < len(mapping.names):
            raise ValueError(f"{len(registry)} moments for {len(mapping.names)} free parameters. "
                             "Add conditions or share more parameters")
        theory = evaluator(registry, rates, probs, self.dt, self.target)
        diagonal, weight, diagnostics = self._weighting(registry, scores)
        observed = rows.mean(axis=0)
        rng = np.random.default_rng(self.random_state)
        stages = []
        best = None

        def solve(z, active, W, stage):
            def residual(u):
                point = z.copy()
                point[active] = u
                return W @ (theory(mapping.decode(point)) - observed)

            result = least_squares(residual, z[active], bounds=mapping.bounds[:, active],
                                   max_nfev=self.max_nfev, x_scale="jac", ftol=1e-9, xtol=1e-9)
            fitted = z.copy()
            fitted[active] = result.x
            stages.append(dict(stage=stage, start=start, objective=2*result.cost,
                               nfev=result.nfev, success=result.success, message=result.message))
            return fitted, result

        with threadpool_limits(limits=1, user_api="blas"):
            for start in range(self.n_starts):
                z = mapping.start.copy()
                if start:
                    z[mapping.jump] += rng.normal(0, .6, mapping.jump.sum())
                    z = np.clip(z, mapping.bounds[0]+1e-8, mapping.bounds[1]-1e-8)
                z, _ = solve(z, mapping.jump, diagonal, "jumps")
                z, result = solve(z, slice(None), diagonal, "joint_diagonal")
                if self.weighting != "diagonal":
                    z, result = solve(z, slice(None), weight, "joint_" + self.weighting)
                if best is None or result.cost < best[1].cost:
                    best = z, result, start
            z, result, winner = best
            parameters = mapping.decode(z)
            predicted = theory(parameters)

        self.parameters_ = parameters
        self.assets_ = labels
        self.mark_rates_, self.probability_negative_ = rates, probs
        self.adjacency_ = parameters["excitation"] / parameters["decay"][:, None]
        self.branching_ratio_ = float(np.max(np.abs(np.linalg.eigvals(self.adjacency_))))
        self.stationary_intensity_ = np.linalg.solve(np.eye(len(labels)) - self.adjacency_,
                                                     parameters["background"])
        self.n_rows_ = len(rows)
        self.registry_ = registry
        self.period_ = self.period
        self.moment_names_ = tuple(m.name for m in registry)
        self.empirical_, self.theoretical_ = observed, predicted
        self.residuals_ = observed - predicted
        self.weight_matrix_ = weight.T @ weight
        self._whitener = weight
        self.weight_diagnostics_ = diagnostics
        self.objective_ = 2 * result.cost
        self.converged_ = bool(result.success)
        self.stages_, self.best_start_ = tuple(stages), winner
        self.free_parameters_ = mapping.names
        self.singular_values_ = np.linalg.svd(result.jac, compute_uv=False)
        self.rank_ = int(np.sum(self.singular_values_ > max(1e-10, 1e-6*self.singular_values_[0])))
        self.near_bounds_ = tuple(name for name, distance in zip(
            mapping.names, np.min(np.abs(mapping.bounds-z), axis=0)) if distance < 1e-4)
        issues = []
        if not self.converged_:
            issues.append(f"Final stage did not converge. {result.message}")
        if self.rank_ < len(mapping.names):
            issues.append(f"Weighted Jacobian rank {self.rank_} of {len(mapping.names)}.")
        if self.near_bounds_:
            issues.append("Parameters near bounds include " + ", ".join(self.near_bounds_) + ".")
        # Some omissions make identification impossible regardless of sample
        # size. A finite-difference Jacobian alone can miss these cases.
        n = len(labels)
        if sum(m.family == "covariance" for m in registry) < n*(n-1)//2:
            issues.append("Include every contemporaneous covariance to identify all correlations.")
        if self.target == "variation" and self.volatility == "stochastic":
            sources = {m.i for m in registry if m.family == "return_square"}
            groups = mapping.indices["leverage"]
            if set(groups) - {groups[i] for i in sources}:
                issues.append("Include an earlier return for each leverage group in return_square.")
        self.fit_issues_ = tuple(issues)
        return self

    def moment_table(self):
        """Labeled raw discrepancies. HAC mixes conditions, so report raw residuals."""
        if not hasattr(self, "registry_"):
            raise RuntimeError("Call fit first")
        return pd.DataFrame({"empirical": self.empirical_, "model": self.theoretical_,
                             "residual": self.residuals_}, index=self.moment_names_)

    def score(self, returns):
        """Negative GMM discrepancy using frozen training parameters and weights."""
        if not hasattr(self, "registry_"):
            raise RuntimeError("Call fit first")
        x, labels = _data(returns)
        if labels != self.assets_:
            raise ValueError("Use the same assets in training order")
        if len(x) < 2*self.period_:
            raise ValueError("Need at least two full periods")
        rows, _ = empirical(x, self.registry_, self.period_)
        error = self._whitener @ (rows.mean(axis=0) - self.theoretical_)
        return -float(error @ error)
