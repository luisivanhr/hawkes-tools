"""Synthetic observations for the two-asset Hawkes jump-diffusion."""

import numpy as np


TABLE_1B_THETA = (20.0, 17.0, 1.0, 13.0, 7.0, 0.40, 0.14, 0.17, 0.39)
TABLE_1B_MU = (0.21, 0.20)
TABLE_1B_MARK_RATES = (1.0 / 0.031, 1.0 / 0.027)


def simulate_pair(
    theta=TABLE_1B_THETA,
    *,
    seed,
    n_days=12_600,
    mu=TABLE_1B_MU,
    mark_rates=TABLE_1B_MARK_RATES,
    prob_negative=(1.0, 1.0),
    dt=1.0 / 252.0,
    burn_years=10.0,
    variance=None,
    variance_substeps=16,
):
    """Simulate marked clusters and independent correlated diffusion increments.

    An immigrant or offspring of type j produces a Poisson(beta[i,j]/alpha)
    number of type-i children, with independent Exp(alpha) delays. This
    generates the exact path conditional on starting at baseline before burn-in.
    """
    from .two_asset import SharedVariance

    if variance is None:
        variance = SharedVariance(1., 0.)
    alpha, b11, b12, b21, b22, baseline, sigma1, sigma2, rho = theta
    return simulate_panel(
        decay=alpha, background=baseline, excitation=[[b11, b12], [b21, b22]],
        sigma=[sigma1, sigma2], correlation=[[1., rho], [rho, 1.]], drift=mu,
        mark_rates=mark_rates, prob_negative=prob_negative, seed=seed, n_steps=n_days,
        dt=dt, burn=burn_years, kappa=variance.kappa, xi=variance.xi,
        leverage=variance.leverage(rho), variance_substeps=variance_substeps,
    )


def simulate_panel(*, decay, background, excitation, sigma, mark_rates, prob_negative,
                   seed, n_steps, correlation=None, drift=0., dt=1/252, burn=10.,
                   kappa=1., xi=0., leverage=0., variance_substeps=16):
    """Simulate synchronized log returns from a stable marked Hawkes panel.

    Rows of excitation are receivers. Decay is per receiver. Times and burn
    use the units of dt. Use xi=0 for constant volatility. Otherwise the
    stationary shared CIR factor uses full-truncation Euler substeps.
    Returns a matrix and event diagnostics. Discard the burn period.
    """
    beta = np.asarray(excitation, float)
    if beta.ndim != 2 or len(beta) < 2 or beta.shape[0] != beta.shape[1]:
        raise ValueError("Supply a square excitation matrix for at least two assets")
    n = len(beta)

    def vector(x):
        return np.broadcast_to(np.asarray(x, float), (n,))

    decay, background, sigma, rates, negative, drift, leverage = map(
        vector, (decay, background, sigma, mark_rates, prob_negative, drift, leverage))
    corr = np.eye(n) if correlation is None else np.asarray(correlation, float)
    if (corr.shape != (n, n) or not np.isfinite(corr).all() or not np.allclose(corr, corr.T)
            or not np.allclose(corr.diagonal(), 1.)):
        raise ValueError("Supply a correlation matrix with unit diagonal")
    joint = np.block([[corr, leverage[:, None]], [leverage[None, :], np.ones((1, 1))]])
    if (not np.isfinite(np.r_[beta.ravel(), decay, background, sigma, rates, negative,
                              drift, dt, burn, kappa, xi, leverage]).all()
            or np.linalg.eigvalsh(joint).min() < -1e-12
            or np.min(beta) < 0 or np.min(background) < 0
            or np.min(np.r_[decay, sigma, rates, dt, kappa]) <= 0 or min(xi, burn) < 0
            or np.any((negative < 0) | (negative > 1))
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1
                   for v in (n_steps, variance_substeps))):
        raise ValueError("Invalid panel parameters or Brownian correlations")
    rng = np.random.default_rng(seed)
    branching = beta / decay[:, None]
    radius = float(np.max(np.abs(np.linalg.eigvals(branching))))
    if radius >= 1:
        raise ValueError("Hawkes branching matrix must be subcritical")
    horizon = n_steps * dt
    generations = [
        rng.uniform(-burn, horizon, size=rng.poisson(base * (horizon + burn)))
        for base in background
    ]
    times = [[] for _ in range(n)]
    while any(generation.size for generation in generations):
        children = [[] for _ in range(n)]
        for source, generation in enumerate(generations):
            times[source].append(generation[generation >= 0])
            for receiver in range(n):
                counts = rng.poisson(branching[receiver, source], size=generation.size)
                parents = np.repeat(generation, counts)
                offspring = parents + rng.exponential(1.0 / decay[receiver], size=parents.size)
                children[receiver].append(offspring[offspring < horizon])
        generations = [np.concatenate(receiver_children) for receiver_children in children]

    covariance = np.outer(sigma, sigma) * corr
    if xi == 0:
        returns = rng.multivariate_normal(drift * dt, covariance * dt, size=n_steps)
    else:
        # Stationary CIR start, full-truncation Euler inside each interval.
        step = dt / variance_substeps
        shocks = rng.multivariate_normal(np.zeros(n+1), joint, size=n_steps*variance_substeps)
        shape = 2*kappa/xi**2
        u = rng.gamma(shape, 1/shape)
        amplitudes = np.empty(len(shocks))
        for j, noise in enumerate(shocks[:,n]):
            current = max(u,0.)
            amplitudes[j] = np.sqrt(current*step)
            u += kappa*(1-current)*step + xi*amplitudes[j]*noise
        increments = shocks[:,:n]*amplitudes[:,None]
        returns = increments.reshape(n_steps,variance_substeps,n).sum(axis=1)*sigma + drift*dt
    event_counts = np.empty(n, dtype=int)
    negative_counts = np.empty(n, dtype=int)
    occupied_days = np.empty(n, dtype=int)
    for asset in range(n):
        events = np.concatenate(times[asset]) if times[asset] else np.empty(0)
        signs = np.where(rng.random(events.size) < negative[asset], -1.0, 1.0)
        marks = signs * rng.exponential(1.0 / rates[asset], size=events.size)
        day_index = np.minimum((events / dt).astype(int), n_steps - 1)
        returns[:, asset] += np.bincount(day_index, weights=marks, minlength=n_steps)
        event_counts[asset] = events.size
        negative_counts[asset] = np.count_nonzero(signs < 0)
        occupied_days[asset] = np.unique(day_index).size
    diagnostics = {
        "events": event_counts,
        "negative_events": negative_counts,
        "days_with_event": occupied_days,
        "annual_event_rates": event_counts / horizon,
        "stationary_event_rates": np.linalg.solve(np.eye(n) - branching, background),
        "spectral_radius": radius,
    }
    return returns, diagnostics
