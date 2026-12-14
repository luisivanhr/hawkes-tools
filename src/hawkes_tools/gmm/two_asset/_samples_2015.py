"""Daily empirical moments, jump-law estimates and HAC weights."""

import numpy as np


def _return_array(returns):
    values = np.asarray(returns, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("returns must be a nonempty finite array with two columns")
    return values


def moment_rows(
    returns,
    lags,
    *,
    include_linear=False,
    include_high_order=False,
    interval_days=1,
):
    """Build one aligned row per usable source interval.

    Column order is means A/B, variances A/B, covariance AB, then lag-major
    squared-return products with earlier asset first and later asset second.
    Optional linear-return products use the same order, followed by optional
    marginal third A/B and fourth A/B centered powers. All lag columns share
    the support imposed by the largest lag. With wider intervals, lag variables
    use nonoverlapping sums and daily contemporaneous contributions are
    averaged within the source block.
    """
    x = _return_array(returns)
    lags = tuple(lags)
    if (
        any(not isinstance(lag, (int, np.integer)) or lag < 1 for lag in lags)
        or len(set(lags)) != len(lags)
        or not isinstance(interval_days, (int, np.integer))
        or interval_days < 1
    ):
        raise ValueError("lags must be distinct positive integers and interval_days positive")
    block_count = len(x) // interval_days
    n = block_count - max(lags, default=0)
    if n < 2:
        raise ValueError("at least two aligned observations are required")
    x = x[: block_count * interval_days]
    centered = x - x.mean(axis=0)
    daily = np.column_stack((x, centered**2, centered[:, 0] * centered[:, 1]))
    contemporaneous = daily.reshape(block_count, interval_days, -1).mean(axis=1)[:n]
    blocks = x.reshape(block_count, interval_days, 2).sum(axis=1)
    powers = [blocks**2]
    if include_linear:
        powers.append(blocks)
    columns = [contemporaneous]
    for values in powers:
        values = values - values.mean(axis=0)
        source = values[:n]
        columns.extend(
            (source[:, :, None] * values[lag : lag + n, None, :]).reshape(n, 4)
            for lag in lags
        )
    if include_high_order:
        high = np.column_stack((centered**3, centered**4))
        columns.append(high.reshape(block_count, interval_days, -1).mean(axis=1)[:n])
    return np.column_stack(columns)


def hac_covariance(rows, bandwidth=None):
    """Bartlett/Newey–West long-run covariance from a common aligned sample.

    The rolling-sum cross-product equals the full lag-sum formula after zero
    padding, avoiding one matrix multiply per lag. Denominator is N, rather
    than N minus the lag. Automatic bandwidth is a stated implementation choice.
    """
    x = np.asarray(rows, dtype=float)
    if x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("at least two finite aligned moment rows are required")
    n = len(x)
    q = int(4 * (n / 100) ** (2.0 / 9.0)) if bandwidth is None else bandwidth
    if not isinstance(q, (int, np.integer)) or q < 0:
        raise ValueError("bandwidth must be a nonnegative integer")
    q = min(q, n - 1)
    z = x - x.mean(axis=0)
    cumulative = np.empty((n + 1, x.shape[1]))
    cumulative[0] = 0.0
    np.cumsum(z, axis=0, out=cumulative[1:])
    endpoints = np.arange(1, n + q + 1)
    sums = cumulative[np.minimum(endpoints, n)] - cumulative[np.maximum(endpoints - q - 1, 0)]
    return sums.T @ sums / (n * (q + 1))


def truncated_diffusion(returns, threshold=0.02, dt=1.0 / 252.0):
    """Fit continuous mean, volatility and rho on jointly truncated rows."""
    x = _return_array(returns)
    if not np.isfinite([threshold, dt]).all() or min(threshold, dt) <= 0:
        raise ValueError("threshold and dt must be finite and positive")
    truncated = x[(np.abs(x) <= threshold).all(axis=1)]
    if len(truncated) < 2:
        raise ValueError("insufficient jointly truncated observations")
    covariance = np.cov(truncated, rowvar=False, ddof=0) / dt
    sigma = np.sqrt(np.diag(covariance))
    if np.any(sigma <= 0):
        raise ValueError("truncated sample must have positive marginal variances")
    return {
        "mu": truncated.mean(axis=0) / dt,
        "sigma": sigma,
        "rho": covariance[0, 1] / np.prod(sigma),
        "n_truncated": len(truncated),
    }


def preidentify_marks(returns, threshold=0.02, *, excess=False, clip_probability=False):
    """Equal signed exponential rates and negative sign probabilities from returns.

    Use mean absolute exceedances (literal paper reading) or mean excess over
    threshold as a sensitivity. Leading-order m3/m4 gives p = (1 - 4 m3/(rate*m4))/2.
    """
    x = _return_array(returns)
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    magnitude = np.abs(x)
    selected = magnitude > threshold
    counts = selected.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("each asset needs at least one absolute threshold exceedance")
    mean_magnitude = ((magnitude - (threshold if excess else 0)) * selected).sum(axis=0) / counts
    rate = 1.0 / mean_magnitude
    centered = x - x.mean(axis=0)
    third = np.mean(centered**3, axis=0)
    fourth = np.mean(centered**4, axis=0)
    if np.any(fourth <= 0):
        raise ValueError("each asset needs a positive fourth central moment")
    raw_probability = (1.0 - 4.0 * third / (rate * fourth)) / 2.0
    if not clip_probability and np.any((raw_probability < 0) | (raw_probability > 1)):
        raise ValueError(f"leading-order mark probability is outside [0, 1]: {raw_probability}")
    return {
        "mark_rates": rate,
        "prob_negative": np.clip(raw_probability, 0.0, 1.0),
        "prob_negative_raw": raw_probability,
        "exceedances": counts,
    }

def hac_scores(returns, rows, *, include_high_order=False, interval_days=1):
    """Apply central-moment plug-in influence corrections for HAC estimation.

    Observed moments are unchanged. The corrected scores account for the fitted
    sample means but treat mark and truncation calibrations as fixed.
    """
    scores = np.asarray(rows, dtype=float)
    if not include_high_order:
        return scores
    if scores.ndim != 2 or scores.shape[1] < 9:
        raise ValueError("rows must have at least nine columns including high-order moments")
    if not isinstance(interval_days, (int, np.integer)) or interval_days < 1:
        raise ValueError("interval_days must be a positive integer")
    x = _return_array(returns)
    block_count = len(x) // interval_days
    if len(scores) > block_count:
        raise ValueError("scores exceed the number of return blocks")
    x = x[: block_count * interval_days]
    centered = x - x.mean(axis=0)
    source = centered.reshape(block_count, interval_days, 2).mean(axis=1)[: len(scores)]
    adjusted = scores.copy()
    adjusted[:, -4:-2] -= 3 * np.mean(centered**2, axis=0) * source
    adjusted[:, -2:] -= 4 * np.mean(centered**3, axis=0) * source
    return adjusted
