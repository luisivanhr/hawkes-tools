"""Appendix B bivariate Hawkes model with proportional square-root variances.

Write V_i = sigma_i**2 U, with E[U]=1, dU=kappa(1-U)dt+xi sqrt(U)dB.
Thus theta_i=sigma_i**2 and eta_1=theta_1*xi in the paper's units.
"""
from dataclasses import dataclass

import numpy as np

from ._interval_2015 import interval_moments
from ._stationary_2015 import stationary_moments


@dataclass(frozen=True)
class SharedVariance:
    kappa: float
    xi: float
    leverage_1: float = 0.
    leverage_2: float = 0.

    def __post_init__(self):
        if (not np.isfinite([self.kappa, self.xi, self.leverage_1, self.leverage_2]).all()
                or self.kappa <= 0 or self.xi < 0
                or max(abs(self.leverage_1), abs(self.leverage_2)) > 1):
            raise ValueError("Invalid CIR parameters or leverage correlations")

    def leverage(self, price_correlation):
        l = np.array([self.leverage_1, self.leverage_2])
        if (not np.isfinite(price_correlation) or abs(price_correlation) > 1
                or (price_correlation - l.prod())**2 > np.prod(1-l*l) + 1e-14):
            raise ValueError("The three Brownian correlations must be positive semidefinite")
        return l


def close_moments(theta, rates, probabilities, lags, variance, dt=1/252, *, second_intensity=None):
    """Exact stationary close-return moments. First eleven parameters follow fit_close_returns.

    Returns means, same-interval covariance, lagged squared- and linear-return
    covariances, marginal central powers 3 and 4, and both mixed-power lag directions.
    Lag arrays index earlier market first. The Brownian system is independent of jumps.
    Optional second_intensity=(decay_2, background_2) relaxes the empirical equality restrictions.
    """
    theta = np.asarray(theta, float)
    if theta.shape != (11,):
        raise ValueError("Expected eleven bivariate parameters")
    lags = tuple(lags)
    lev = variance.leverage(theta[8])
    means, cov, squares, linear, tails, mixed = stationary_moments(
        theta[:9], rates, lags, dt, theta[9:], probabilities,
        include_high_order=True, include_mixed_lags=True, second_intensity=second_intensity)
    sigma = theta[6:8]
    k, xi = variance.kappa, variance.xi
    z = k*dt
    decay = np.exp(-z)
    f = -np.expm1(-z)/k
    # j = integral_0^dt F(s)ds; h = integral_0^dt exp(-k(dt-s)) F(s)ds.
    # Evaluate cancellations with series near zero.
    if z < .001:
        j = dt**2*(.5-z/6+z*z/24-z**3/120)
        h = dt**2*(.5-z/3+z*z/8-z**3/30)
        j_minus_h_over_k = dt**3*(1/6-z/12+z*z/40-z**3/180)
    else:
        j, h = (dt-f)/k, (f-dt*decay)/k
        j_minus_h_over_k = (j-h)/k
    var_u = xi**2/(2*k)
    leverage_shock = lev*xi
    # E[D_i U_end] and Cov(D_i²,U_end) for the zero-mean diffusion return.
    cov_d_u = sigma*leverage_shock*f
    cov_d2_u = sigma**2*(var_u*f + 2*leverage_shock**2*h)
    future = np.exp(-z*(np.asarray(lags)-1))[:, None, None]*f
    mixed[:, 0] += future*np.outer(cov_d_u, sigma**2)
    squares += future*np.outer(cov_d2_u + 2*means*cov_d_u, sigma**2)
    tails[0] += 3*sigma**3*leverage_shock*j
    tails[1] += 6*sigma**4*(var_u*j + 2*leverage_shock**2*j_minus_h_over_k)
    return means, cov, squares, linear, tails, mixed


def variation_moments(theta, rates, probabilities, conditions, variance, dt=1/504, *, second_intensity=None):
    """Paper-style QV moments followed by Cov(earlier return, later QV) per window pair.

    The marginal third and fourth moments retain the paper's leading-order targets.
    Leverage enters return-to-QV conditions; QV-to-QV alone cannot identify it.
    """
    conditions = tuple(conditions)
    base = interval_moments(theta, rates, probabilities, conditions, dt, second_intensity=second_intensity)
    sigma = np.asarray(theta[6:8])
    lev = variance.leverage(theta[8])
    k, xi = variance.kappa, variance.xi
    qv = base[9:].reshape(-1,2,2)
    # Jump covariance of earlier signed return with future QV equals the
    # marked-count QV covariance with the earlier second mark replaced by its mean.
    ratio = (1-2*np.asarray(probabilities))*np.asarray(rates)/2
    mixed = qv*ratio[None,:,None]
    for i,(width, lag) in enumerate(conditions):
        integral = (-np.expm1(-k*width*dt)/k)**2 * np.exp(-k*(lag-width)*dt)
        qv[i] += np.outer(sigma**2, sigma**2)*(xi**2/(2*k))*integral
        mixed[i] += np.outer(sigma*lev*xi, sigma**2)*integral
    return np.r_[base, mixed.ravel()]
