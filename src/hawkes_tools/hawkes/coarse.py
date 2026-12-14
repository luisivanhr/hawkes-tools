"""Finite-history, discrete-time Hawkes regression for observed counts."""

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gammaln

from ..base import BaseEstimator
from ..linear_model import ModelPoisReg


def _positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _check_labels(data, **aligned):
    """Check labeled time series without requiring pandas for array users."""
    if not hasattr(data, "columns") or not hasattr(data, "index"):
        return None
    if (not data.index.is_unique or not data.index.is_monotonic_increasing
            or not data.columns.is_unique):
        raise ValueError("Use increasing, unique bins and unique node labels")
    for name, other in aligned.items():
        index = getattr(other, "index", None)
        if hasattr(index, "equals") and not data.index.equals(index):
            raise ValueError(f"{name} must have matching bins in the same order")
        if hasattr(other, "columns") and not data.columns.equals(other.columns):
            raise ValueError(f"{name} must have matching nodes in the same order")
    return tuple(data.columns)


def session_events(opens, closes, *, window=252, sigma=2.0):
    """Return (flags, daily_scale) from aligned positive price matrices.

    The last axis of flags is (day, night). Each row is a session date.
    A missing quote or incomplete preceding window leaves the flag unknown.
    For different trading calendars call per venue before aligning the flags.
    """
    window = _positive_int(window, "window")
    _check_labels(opens, closes=closes)
    if np.iscomplexobj(opens) or np.iscomplexobj(closes):
        raise ValueError("prices must be real")
    o, c = np.asarray(opens, float), np.asarray(closes, float)
    if o.ndim != 2 or c.shape != o.shape or not o.size:
        raise ValueError("opens and closes must match in shape (dates, nodes)")
    if any(np.isinf(v).any() or np.any(v <= 0) for v in (o, c)):
        raise ValueError("prices must be positive or NaN")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be positive")
    day = np.log(c / o)
    night = np.full_like(day, np.nan)
    night[1:] = np.log(o[1:] / c[:-1])
    scale = np.full_like(day, np.nan)
    if len(day) > window:
        energy = day**2 + night**2
        windows = np.lib.stride_tricks.sliding_window_view(energy[:-1], window, axis=0)
        scale[window:] = np.sqrt(windows.mean(axis=-1))
    returns = np.stack((day, night), axis=-1)
    cutoff = sigma * scale[:, :, None]
    known = np.isfinite(returns) & np.isfinite(cutoff)
    return np.where(known, np.abs(returns) > cutoff, np.nan), scale


def _design(counts, history, anchors):
    if np.iscomplexobj(counts):
        raise ValueError("counts must be real")
    x = np.asarray(counts, float)
    if x.ndim not in (2, 3) or not x.size:
        raise ValueError("counts must have shape (bins, nodes[, sessions])")
    if x.ndim == 2:
        x = x[:, :, None]
    observed = x[~np.isnan(x)]
    if not np.isfinite(observed).all() or np.any(observed < 0) or np.any(observed % 1):
        raise ValueError("counts must be nonnegative integers or NaN")
    time = np.arange(len(x))[:, None, None]
    if anchors is None:
        a = np.broadcast_to(time, x.shape)
    else:
        a = np.asarray(anchors)
        if a.ndim == 2 and x.shape[2] == 1:
            a = a[:, :, None]
        if a.dtype.kind not in "iu" or a.shape != x.shape or (a > time).any() or (a < -1).any():
            raise ValueError("anchors must match counts and lie between -1 and the current bin")
        a = a.astype(int)
    # Index -1 marks a closed session. It contributes no source event.
    daily = np.where(a == -1, 0, x).sum(axis=2)
    padded = np.pad(daily, ((history, 0), (0, 0)), constant_values=np.nan)
    past = np.lib.stride_tricks.sliding_window_view(padded[:-1], history, axis=0)
    past = past[:, :, ::-1] / x.shape[2]
    valid = (a >= history) & np.isfinite(past).all(axis=(1, 2))[a]
    return x, a, past, valid


def _kernel(q, history):
    """Normalized lag masses and derivatives, including both boundary values."""
    k = np.arange(history)
    powers = q[..., None] ** k
    derivatives = k * q[..., None] ** np.maximum(0, k - 1)
    total = powers.sum(axis=-1, keepdims=True)
    weights = powers / total
    return weights, (derivatives - weights * derivatives.sum(axis=-1, keepdims=True)) / total


def _edge_loss(theta, past, session, y, parts):
    weights, q = np.split(theta[parts:], 2)
    kernel, derivative = _kernel(q, past.shape[-1])
    design = np.einsum("ijk,jk->ij", past, kernel)
    rate = .05 * theta[session] + design @ weights
    residual = 1 - y / rate
    dq = np.einsum("ijk,jk->ij", past, derivative)
    gradient = np.r_[.05 * np.bincount(session, residual, minlength=parts),
                     design.T @ residual, weights * (dq.T @ residual)]
    return (rate - y * np.log(rate) + gammaln(y + 1)).sum(), gradient


def _per_edge(data, start, q, rng):
    past, session, y, parts = data
    n = past.shape[1]
    bounds = [(2e-9, None)] * parts + [(0., None)] * n + [(0., 1.)] * n

    def solve(x):
        result = minimize(_edge_loss, x, args=data, jac=True, method="L-BFGS-B",
                          bounds=bounds, options=dict(ftol=2e-13, gtol=1e-6, maxiter=1500, maxls=60))
        if not result.success:
            raise RuntimeError(result.message)
        return result

    initial = np.r_[start[:parts], np.maximum(.01, start[parts:])]
    trials = [solve(np.r_[start, np.full(n, q)])]
    for seed in [np.full(n, v) for v in (2**(-1/5), .2, .98)] + list(rng.random((3, n))):
        trials.append(solve(np.r_[initial, seed]))
    best = min(trials, key=lambda r: r.fun)
    # At zero mass the decay gradient vanishes. Scan one-sided mass scores.
    for _ in range(n):
        inactive = np.flatnonzero(best.x[parts:parts+n] <= 1e-8)
        if not len(inactive):
            break
        grid = np.linspace(0., 1., 41)
        trial = best.x.copy()
        slopes = []
        for value in grid:
            trial[parts+n+inactive] = value
            slopes.append(_edge_loss(trial, *data)[1][parts+inactive])
        active = np.min(slopes, axis=0) < -1e-4
        if not active.any():
            break
        trial = best.x.copy()
        trial[parts+n+inactive[active]] = grid[np.argmin(slopes, axis=0)[active]]
        trial[parts+inactive[active]] = .001
        update = solve(trial)
        if update.fun >= best.fun - 1e-9:
            break
        best = update
    return best.x


class HawkesCoarse(BaseEstimator):
    """Nonnegative Poisson quasi-likelihood regression on binned events.

    decay='shared' profiles one retention q in [0, 1]. 'per_edge' learns
    q separately per ordered pair. A number fixes q. Use history=20 for
    the weekday study. Each session receives an equal share of kernel mass.
    Rows of adjacency_ index receivers, columns index sources.
    """

    def __init__(self, history=20, decay="shared", random_state=0):
        self.history = history
        self.decay = decay
        self.random_state = random_state

    def get_params(self, deep=True):
        """Return constructor options only, including after fitting."""
        return {k: v for k, v in super().get_params(deep).items() if not k.endswith("_")}

    def fit(self, counts, *, anchors=None, mask=None):
        """Fit (bins, nodes[, sessions]). Optional mask selects target rows only.

        anchors[t, i, s] is the first excluded source bin, default t.
        Use -1 for a closed session, NaN counts for unknown observations.
        """
        h = _positive_int(self.history, "history")
        labels = _check_labels(counts, anchors=anchors, mask=mask)
        x, a, past, eligible = _design(counts, h, anchors)
        if mask is not None:
            m = np.asarray(mask)
            if m.shape == (len(x),):
                m = m[:, None, None]
            if m.shape == x.shape[:2] and x.shape[2] == 1:
                m = m[:, :, None]
            if m.dtype.kind != "b" or m.shape not in ((len(x), 1, 1), x.shape):
                raise ValueError("mask must be boolean, one per bin or matching counts")
            eligible &= m
        eligible &= np.isfinite(x)
        _, n, parts = x.shape
        groups = []
        for i in range(n):
            t, s = np.nonzero(eligible[:, i])
            if len(np.unique(s)) != parts:
                raise ValueError(f"Insufficient training history for all sessions of node {i}")
            groups.append((past[a[t, i, s]], s, x[t, i, s], parts))

        fitted = {}

        def profile(q):
            if q in fitted:
                return fitted[q][0]
            warm = fitted[min(fitted, key=lambda v: abs(v - q))][1] if fitted else None
            mass = _kernel(np.asarray(q), h)[0]
            coefficients, total = [], 0.
            for i, (history, session, y, _) in enumerate(groups):
                design = np.column_stack((.05 * np.eye(parts)[session], history @ mass))
                model = ModelPoisReg(link="identity", fit_intercept=False).fit(design, y)
                rates = np.bincount(session, y) / np.bincount(session)
                initial = (warm[i] if warm is not None else
                           np.r_[np.maximum(.0001, rates)/.05, np.full(n, .025)])

                def objective(b):
                    return len(y) * model.loss(b), len(y) * model.grad(b)

                result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                                  bounds=[(2e-9, None)] * parts + [(0., None)] * n,
                                  options=dict(ftol=1e-13, gtol=1e-7, maxiter=800, maxls=50))
                if not result.success:
                    raise RuntimeError(f"Node {i} at q={q:g}: {result.message}")
                coefficients.append(result.x)
                total += result.fun
            fitted[q] = total, np.stack(coefficients)
            return total

        if isinstance(self.decay, str) and self.decay in ("shared", "per_edge"):
            grid = (0., .25, .5, .7, .8, 2**(-1/5), .95, 1.)
            losses = [profile(q) for q in grid]
            # An endpoint can win the grid even when the optimum lies
            # strictly inside the first or last interval. Keep the exact
            # endpoints as candidates alongside the refined minima.
            for i, loss in enumerate(losses):
                left, right = max(0, i-1), min(len(grid)-1, i+1)
                if h > 1 and loss == min(losses[left:right+1]) < max(losses):
                    result = minimize_scalar(profile, bounds=(grid[left], grid[right]),
                                             method="bounded", options={"xatol": 1e-5})
                    if not result.success:
                        raise RuntimeError(result.message)
        elif (isinstance(self.decay, (int, float, np.integer, np.floating))
              and not isinstance(self.decay, bool) and 0 <= self.decay <= 1):
            profile(float(self.decay))
        else:
            raise ValueError("decay must be 'shared', 'per_edge' or a retention in [0, 1]")

        q = min(fitted, key=profile)
        params = fitted[q][1]
        retention = np.full((n, n), q)
        if self.decay == "per_edge" and h > 1:
            rng = np.random.default_rng(self.random_state)
            params = np.stack([_per_edge(group, params[i], q, rng)
                               for i, group in enumerate(groups)])
            retention = params[:, parts+n:]

        self.node_labels_ = labels
        self.history_ = h
        self.baseline_ = .05 * params[:, :parts]
        self.adjacency_ = params[:, parts:parts+n]
        # A zero design column leaves the starting weight unconstrained.
        # At q=0 only the first lag is exposed, even if older events exist.
        lag_mass = _kernel(retention, h)[0]
        for i, (history, *_) in enumerate(groups):
            exposed = np.any(history.any(axis=0) & (lag_mass[i] > 0), axis=1)
            self.adjacency_[i, ~exposed] = 0.
        self.retention_ = retention
        with np.errstate(divide="ignore"):
            half = np.log(.5) / np.log(retention)
        self.half_life_ = np.where((self.adjacency_ <= 1e-8) | (h == 1), np.nan,
                                   np.where(retention == 1, np.inf, half))
        self.kernel_ = self.adjacency_[:, :, None] * lag_mass
        mu = self.predict(x, anchors=a)
        self.stationary_intensity_ = np.nanmean(np.where(eligible, mu, np.nan), axis=0)
        self.n_observations_ = eligible.sum(axis=0)
        return self

    def predict(self, counts, *, anchors=None):
        """Replay one-step conditional means with frozen coefficients and supplied history."""
        if not hasattr(self, "kernel_"):
            raise RuntimeError("Call fit before predict")
        labels = _check_labels(counts, anchors=anchors)
        if labels is not None and self.node_labels_ is not None and labels != self.node_labels_:
            raise ValueError("Supply nodes in training order")
        x, a, past, valid = _design(counts, self.history_, anchors)
        if x.shape[1:] != self.baseline_.shape:
            raise ValueError("Node and session dimensions must match training")
        propagation = np.einsum("tjk,ijk->ti", past, self.kernel_)
        mu = self.baseline_ + propagation[a, np.arange(x.shape[1])[None, :, None]]
        mu[~valid] = np.nan
        return mu[:, :, 0] if np.ndim(counts) == 2 else mu

    def relative_excess(self, counts, *, anchors=None):
        """Fractional departure from each node/session's training mean fitted count."""
        mu = self.predict(counts, anchors=anchors)
        reference = self.stationary_intensity_
        if mu.ndim == 2:
            reference = reference[:, 0]
        return (mu - reference) / reference
