"""Explicit observation conventions for restricted bivariate Hawkes GMM."""
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ._interval_2015 import day_parts, interval_moments, observation_rows
from ._samples_2015 import hac_covariance, hac_scores, moment_rows, preidentify_marks, truncated_diffusion
from ._staged_2015 import StudyFit, fit_staged, pack_stationary_moments
from ._stationary_2015 import leading_order_tail_moments, stationary_moments
from .data import ReturnPairColumns, canonicalize_return_pair
from .appendix_b import SharedVariance, close_moments, variation_moments


@dataclass(frozen=True)
class ObservationEstimate:
    """Ordered asset labels, observation convention, fixed mark laws and staged fit."""

    asset_1: Hashable
    asset_2: Hashable
    method: str
    alignment: str
    year_fraction: float
    conditions: tuple[tuple[int, int], ...]
    observations: int
    moment_rows: int
    mark_rates: np.ndarray
    probability_negative: np.ndarray
    estimate: StudyFit

    @property
    def shared_variance(self) -> SharedVariance | None:
        """Stationary unit-mean factor, or None for the constant diffusion fit."""
        return SharedVariance(*self.estimate.theta[11:]) if len(self.estimate.theta) == 15 else None


def _shared_mode(volatility):
    if volatility not in ("constant", "stochastic"):
        raise ValueError("volatility must be 'constant' or 'stochastic'")
    return volatility == "stochastic"


def _return_to_power_rows(x, conditions):
    """Earlier sum of returns against later sum of squares, centered per width."""
    sums = np.vstack([np.zeros(2), x.cumsum(axis=0)])
    squares = np.vstack([np.zeros(2), (x*x).cumsum(axis=0)])
    n = len(x) - max(k+w-1 for w,k in conditions)
    blocks = []
    for w,k in conditions:
        earlier = sums[w:] - sums[:-w]
        later = squares[w:] - squares[:-w]
        earlier -= earlier.mean(axis=0)
        later -= later.mean(axis=0)
        blocks.append((earlier[:n,:,None]*later[k:k+n,None,:]).reshape(n,4))
    return np.column_stack(blocks)


def fit_close_returns(returns: pd.DataFrame, *, asset_1: Hashable, asset_2: Hashable,
                      seed: int = 20261127, volatility: Literal["constant", "stochastic"] = "constant") -> ObservationEstimate:
    """Fast 21-condition close-to-close research fit used for the country panel.

    Pass finite log returns on the pair's common sessions. Lags are 1, 5 and 10
    sessions with the original 20-session common row alignment.
    """
    columns = ReturnPairColumns(asset_1=asset_1, asset_2=asset_2)
    x = canonicalize_return_pair(returns, columns=columns).to_numpy()
    dt = 1/252
    lags = (1, 5, 10, 20)
    rows = moment_rows(x, lags, include_linear=True, include_high_order=True)
    # Five contemporaneous, twelve squared-return lags and four marginal tails.
    selected = np.r_[0:17, 37:41]
    shared = _shared_mode(volatility)
    scores = hac_scores(x, rows, include_high_order=True)[:, selected]
    observed_rows = rows[:, selected]
    if shared:
        mixed = _return_to_power_rows(x, [(1,k) for k in lags])[:,:12]
        observed_rows = np.column_stack((observed_rows, mixed))
        scores = np.column_stack((scores, mixed))
    covariance = hac_covariance(scores)
    marks = preidentify_marks(x)
    rates, p = marks["mark_rates"], marks["prob_negative_raw"]
    preliminary = truncated_diffusion(x, dt=dt)

    def predict(theta):
        if shared:
            mean, cov, squares, _, tails, mixed = close_moments(
                theta[:11], rates, p, lags[:3], SharedVariance(*theta[11:]), dt)
            return np.r_[pack_stationary_moments(mean, cov, squares), tails.ravel(),
                         mixed[:,0].ravel()]
        moments = stationary_moments(theta[:9], rates, lags, dt, theta[9:], p)
        tails = leading_order_tail_moments(theta[:9], rates, dt, p)
        return np.r_[pack_stationary_moments(*moments), tails.ravel()]

    fitted = fit_staged(predict, observed_rows.mean(axis=0), covariance,
                        [*preliminary["sigma"], preliminary["rho"]], lags,
                        moment_indices=None if shared else selected, shared_variance=shared,
                        dt=dt, initial_mu=preliminary["mu"], mark_means=(1-2*p)/rates,
                        seed=seed, hac_continuations=16)
    return ObservationEstimate(asset_1, asset_2, "close_returns", "as_supplied", dt,
                               tuple((1,k) for k in lags[:3]), len(x), len(rows), rates, p, fitted)


def _selected_prices(panel, asset_1, asset_2):
    if not isinstance(panel, pd.DataFrame) or not isinstance(panel.index, pd.DatetimeIndex):
        raise ValueError("Open and close panels need a DatetimeIndex of local session dates")
    if (panel.index.hasnans or not panel.index.normalize().is_unique
            or not panel.index.is_monotonic_increasing):
        raise ValueError("Session dates must be unique, sorted and nonmissing")
    try:
        positions = [panel.columns.get_loc(asset) for asset in (asset_1, asset_2)]
    except KeyError as error:
        raise ValueError(f"Missing price column {error.args[0]!r}") from error
    if not all(isinstance(i, (int, np.integer)) for i in positions) or positions[0] == positions[1]:
        raise ValueError("Select two distinct, uniquely identified price columns")
    selected = panel.iloc[:, positions]
    if any(pd.api.types.is_complex_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)
           for dtype in selected.dtypes):
        raise ValueError("Selected prices must be real numbers")
    result = selected.astype(float)
    observed = result.to_numpy()
    if np.isinf(observed).any() or (observed <= 0).any():
        raise ValueError("Quoted index prices must be finite and positive")
    return result


def fit_open_close(opens: pd.DataFrame, closes: pd.DataFrame, *, asset_1: Hashable, asset_2: Hashable,
                   alignment: Literal["asset_1_later", "asset_2_later", "synchronous"],
                   conditions: Sequence[tuple[int, int]], tail_weights: tuple[float, float] = (1e4,1e8),
                   seed: int = 2015, volatility: Literal["constant", "stochastic"] = "constant") -> ObservationEstimate:
    """Fit paper-style day/night data using the Appendix B interval-variation target.

    Supply daily opens and closes on the same local-session date index. Choose
    each (width, start-to-start lag) in day parts from the pair's correlogram.
    One day part is 1/504 year. Widths cannot overlap their lagged windows.
    Sample variation sums squared observed parts inside each window. The first
    stage uses identity weights with extra third/fourth moment multipliers.
    The default multipliers are library settings. The paper omits their values.
    """
    o = _selected_prices(opens, asset_1, asset_2)
    c = _selected_prices(closes, asset_1, asset_2)
    if alignment == "asset_2_later":
        parts = day_parts(o.iloc[:, ::-1], c.iloc[:, ::-1], clock="A later").iloc[:, ::-1]
    elif alignment in ("synchronous", "asset_1_later"):
        parts = day_parts(o, c, clock="synchronous" if alignment == "synchronous" else "A later")
    else:
        raise ValueError("Unknown day/night alignment")
    conditions = tuple(tuple(pair) for pair in conditions)
    weights = np.asarray(tail_weights, float)
    if weights.shape != (2,) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Supply positive objective weights for powers three and four")
    x = parts.to_numpy()
    dt = 1/504
    rows, scores = observation_rows(x, conditions)
    shared = _shared_mode(volatility)
    if shared:
        mixed = _return_to_power_rows(x, conditions)
        rows, scores = np.column_stack((rows,mixed)), np.column_stack((scores,mixed))
    covariance = hac_covariance(scores)
    marks = preidentify_marks(x)
    rates, p = marks["mark_rates"], marks["prob_negative_raw"]
    preliminary = truncated_diffusion(x, dt=dt)
    first_weights = np.ones(rows.shape[1])
    first_weights[5:9] = np.repeat(weights, 2)
    # The common optimizer standardizes by the HAC diagonal. Cancel that
    # standardization here to recover the requested first-step objective.
    def predict(t):
        if shared:
            return variation_moments(t[:11], rates, p, conditions, SharedVariance(*t[11:]), dt)
        return interval_moments(t, rates, p, conditions, dt)

    fitted = fit_staged(predict, rows.mean(axis=0),
                        covariance, [*preliminary["sigma"], preliminary["rho"]],
                        [lag for _,lag in conditions], dt=dt, initial_mu=preliminary["mu"],
                        mark_means=(1-2*p)/rates, seed=seed, hac_continuations=16,
                        first_step_multiplier=first_weights*np.diag(covariance), shared_variance=shared)
    return ObservationEstimate(asset_1, asset_2, "open_close", alignment, dt, conditions, len(x),
                               len(rows), rates, p, fitted)
