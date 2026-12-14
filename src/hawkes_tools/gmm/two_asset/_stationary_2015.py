"""Exact stationary marginal, contemporaneous, and lagged return moments."""

from itertools import product
from math import comb, factorial, hypot

import numpy as np
from scipy.linalg import expm, solve

DEFAULT_LAGS = (1, 2, 3, 4, 5, 10, 20)
DEFAULT_MARK_RATES = (1 / 0.031, 1 / 0.027)
DEFAULT_DRIFTS = (0.21, 0.20)
_INTENSITY_SCALE = 50.0

# Rows are monomials in scaled (R_1, R_2, lambda_1, lambda_2). Keep only
# those needed for E[R_i^p lambda^b] with p=1,2, optionally the third
# and fourth marginal powers, and E[R_1 R_2].
# The backward generator preserves this subspace.
_BASIS = tuple(
    (r1, r2, l1, l2)
    for r1, r2, l1, l2 in product(range(5), repeat=4)
    if r1 + r2 + l1 + l2 <= 4
    and (not (r1 and r2) or (r1, r2, l1, l2) == (1, 1, 0, 0))
)
_INDEX = {exponent: index for index, exponent in enumerate(_BASIS)}
_SIZE = len(_BASIS)
_INTENSITY = np.array([
    i for i, (r1, r2, _, _) in enumerate(_BASIS) if r1 == 0 and r2 == 0
])
_INTENSITY_2 = np.array([i for i in _INTENSITY if sum(_BASIS[i]) <= 2])
_RETURN_ROWS = np.array([[_INDEX[(1, 0, 0, 0)], _INDEX[(0, 1, 0, 0)]],
                          [_INDEX[(2, 0, 0, 0)], _INDEX[(0, 2, 0, 0)]]])
_CROSS_ROW = _INDEX[(1, 1, 0, 0)]
_HIGH_ROWS = np.array([[_INDEX[(3, 0, 0, 0)], _INDEX[(0, 3, 0, 0)]],
                       [_INDEX[(4, 0, 0, 0)], _INDEX[(0, 4, 0, 0)]]])
_MIXED_ROWS = np.array([
    [[_INDEX[(power, 0, *_BASIS[idx][2:])] for idx in _INTENSITY_2],
     [_INDEX[(0, power, *_BASIS[idx][2:])] for idx in _INTENSITY_2]]
    for power in (1, 2)
])


def _continuous_terms():
    terms = []
    derivatives = (
        ((1, 0, 0, 0), 0),  # drift of R1
        ((0, 1, 0, 0), 1),  # drift of R2
        ((2, 0, 0, 0), 2),  # diffusion of R1
        ((0, 2, 0, 0), 3),  # diffusion of R2
        ((1, 1, 0, 0), 4),  # common Brownian diffusion
        ((0, 0, 1, 0), 5),  # constant intensity drift
        ((0, 0, 0, 1), 5),
    )
    for row, basis in enumerate(_BASIS):
        for derivative, slot in derivatives:
            if all(degree >= order for degree, order in zip(basis, derivative)):
                col = _INDEX[tuple(degree - order for degree, order in zip(basis, derivative))]
                coefficient = np.prod([
                    factorial(degree) // factorial(degree - order)
                    for degree, order in zip(basis, derivative)
                ])
                terms.append((row * _SIZE + col, slot, coefficient))
        if basis[2] + basis[3]:
            terms.append((row * _SIZE + row, 6, basis[2] + basis[3]))
    return np.asarray(terms).T


def _jump_terms(source):
    terms = []
    for row, (r1, r2, l1, l2) in enumerate(_BASIS):
        mark_degree = (r1, r2)[source]
        for mark, shift1, shift2 in product(range(mark_degree + 1), range(l1 + 1), range(l2 + 1)):
            if mark == shift1 == shift2 == 0:
                continue
            col = _INDEX[(
                r1 - (mark if source == 0 else 0),
                r2 - (mark if source == 1 else 0),
                l1 - shift1 + (source == 0),
                l2 - shift2 + (source == 1),
            )]
            # Directional signs enter at evaluation. Magnitudes are Exp(1)
            # in scaled return units.
            coefficient = (
                comb(mark_degree, mark) * factorial(mark)
                * comb(l1, shift1) * comb(l2, shift2)
            )
            terms.append((row * _SIZE + col, shift1, shift2, coefficient, mark % 2))
    return np.asarray(terms).T


_CONTINUOUS = _continuous_terms()
_JUMPS = (_jump_terms(0), _jump_terms(1))
_TERM_POSITIONS = np.concatenate([_CONTINUOUS[0], _JUMPS[0][0], _JUMPS[1][0]])


def _generator(alpha, excitation, baseline, sigma, rho, mu, rates, probability_negative, dt,
               second_intensity=None):
    scale = _INTENSITY_SCALE
    scaled_sigma = sigma * rates
    continuous_values = np.array([
        mu[0] * rates[0], mu[1] * rates[1],
        0.5 * scaled_sigma[0]**2, 0.5 * scaled_sigma[1]**2,
        rho * scaled_sigma[0] * scaled_sigma[1], alpha * baseline / scale, -alpha,
    ])
    terms = [_CONTINUOUS[2] * continuous_values[_CONTINUOUS[1]]]
    for source, (_, power_1, power_2, coefficient, odd_mark) in enumerate(_JUMPS):
        terms.append(
            scale * coefficient * (excitation[0, source] / scale)**power_1
            * (excitation[1, source] / scale)**power_2
            * (1 - 2 * probability_negative[source] * odd_mark)
        )
    generator = dt * np.bincount(
        _TERM_POSITIONS, weights=np.concatenate(terms), minlength=_SIZE**2,
    ).reshape(_SIZE, _SIZE)
    if second_intensity is not None:
        alpha2, baseline2 = second_intensity
        for row, (x,y,l1,l2) in enumerate(_BASIS):
            if l2:
                generator[row,row] += dt*l2*(alpha-alpha2)
                generator[row,_INDEX[x,y,l1,l2-1]] += dt*l2*(alpha2*baseline2-alpha*baseline)/scale
    return generator


def _validated_parameters(theta, mark_rates, prob_negative, dt, second_intensity=None):
    theta = np.asarray(theta, dtype=float)
    rates = np.asarray(mark_rates, dtype=float)
    probability_negative = np.asarray(prob_negative, dtype=float)
    if theta.shape != (9,) or rates.shape != (2,) or probability_negative.shape != (2,):
        raise ValueError("Expected nine parameters and two mark rates and sign probabilities")
    if np.ndim(dt) != 0 or not all(np.all(np.isfinite(x)) for x in (theta, rates, dt)):
        raise ValueError("Parameters, mark rates and scalar dt must be finite")
    if not np.all((probability_negative >= 0) & (probability_negative <= 1)):
        raise ValueError("Negative sign probabilities must lie between zero and one")
    alpha, a, b, c, d, baseline, sigma1, sigma2, rho = theta
    if dt <= 0 or min(alpha, baseline, sigma1, sigma2, *rates) <= 0:
        raise ValueError("Rates, volatilities and dt must be positive")
    if min(a, b, c, d) < 0 or abs(rho) >= 1:
        raise ValueError("Excitation must be nonnegative and abs(rho) below one")
    if second_intensity is not None:
        if (np.shape(second_intensity) != (2,) or not np.isfinite(second_intensity).all()
                or min(second_intensity) <= 0):
            raise ValueError("Supply a positive second decay and background")
        c, d = np.array([c, d]) * (alpha / second_intensity[0])
    if (a + d + hypot(a - d, 2 * np.sqrt(b * c))) / 2 >= alpha:
        raise ValueError("The Hawkes system must be stable")
    return theta, rates, probability_negative


def leading_order_tail_moments(
    theta, mark_rates=DEFAULT_MARK_RATES, dt=1 / 252, prob_negative=(1.0, 1.0),
):
    """Return paper leading-order third/fourth moments (rows by power)."""
    theta, rates, probability_negative = _validated_parameters(
        theta, mark_rates, prob_negative, dt,
    )
    alpha, a, b, c, d, baseline = theta[:6]
    stationary_means = solve(
        np.array([[alpha - a, -b], [-c, alpha - d]]),
        np.full(2, alpha * baseline),
        check_finite=False,
    )
    jump_third = 6 * (1 - 2 * probability_negative) / rates**3
    jump_fourth = 24 / rates**4
    return dt * stationary_means * np.stack((jump_third, jump_fourth))


def stationary_moments(
    theta,
    mark_rates=DEFAULT_MARK_RATES,
    lags=DEFAULT_LAGS,
    dt=1 / 252,
    mu=DEFAULT_DRIFTS,
    prob_negative=(1.0, 1.0),
    *,
    include_high_order=False,
    include_mixed_lags=False,
    second_intensity=None,
):
    """Return exact stationary means and covariance arrays for two assets.

    Theta is (alpha, beta11, beta12, beta21, beta22, baseline, sigma1,
    sigma2, rho). beta[i,j] is the jump in intensity i when asset j
    jumps. Hawkes rates and diffusion parameters use the time unit of dt.
    Mark magnitudes have exponential laws with rates in inverse return units.
    The signs are negative with the respective probabilities in prob_negative.

    The return tuple contains means (2,), contemporaneous covariance
    (2,2), squared-return covariance (len(lags),2,2), and plain-return
    covariance (len(lags),2,2). Each lagged matrix indexes earlier asset
    by row and later asset by column. Squares are raw R**2. With
    include_high_order=True, append the third and fourth central
    marginal moments in an array of shape (2,2), ordered by power and asset.
    With include_mixed_lags=True, append Cov(R_i, R_j**2) and Cov(R_i**2, R_j)
    in shape (lag, power pairing, earlier asset, later asset), after any marginals.
    """
    theta, rates, probability_negative = _validated_parameters(
        theta, mark_rates, prob_negative, dt, second_intensity,
    )
    mu = np.asarray(mu, dtype=float)
    if mu.shape != (2,) or not np.isfinite(mu).all():
        raise ValueError("Expected two finite drifts")
    alpha, a, b, c, d, baseline, sigma1, sigma2, rho = theta
    lags = tuple(lags)
    if any(not isinstance(lag, (int, np.integer)) or lag < 1 for lag in lags):
        raise ValueError("Lags must be positive integers")

    generator = _generator(
        alpha, np.array([[a, b], [c, d]]), baseline, np.array([sigma1, sigma2]),
        rho, mu, rates, probability_negative, dt, second_intensity,
    )
    # Solve L m = 0 on the intensity-only basis with E[1] = 1.
    intensity = generator[np.ix_(_INTENSITY, _INTENSITY)]
    stationary = np.r_[1., solve(intensity[1:, 1:], -intensity[1:, 0], check_finite=False)]
    transition = expm(generator)
    # Returns start at zero. Only the intensity columns contribute at time zero.
    one_step = transition[:, _INTENSITY] @ stationary
    first, second = one_step[_RETURN_ROWS]
    cov = np.array([[second[0], one_step[_CROSS_ROW]], [one_step[_CROSS_ROW], second[1]]])
    cov -= np.outer(first, first)

    small_transition = transition[np.ix_(_INTENSITY_2, _INTENSITY_2)]
    conditional = transition[_RETURN_ROWS[:, :, None], _INTENSITY_2]
    stationary_small = stationary[np.searchsorted(_INTENSITY, _INTENSITY_2)]
    # Cov(R_i**p, q(lambda_end)) contracts the centered mixed moments
    # with the conditional polynomial for the later return. One-step
    # propagation over the gap is repeated exactly lag - 1 times.
    cross = one_step[_MIXED_ROWS] - one_step[_RETURN_ROWS][..., None] * stationary_small
    lagged = np.empty((len(lags), 2, 2, 2))
    if include_mixed_lags:
        mixed = np.empty_like(lagged)
    for index, lag in enumerate(lags):
        gap = np.linalg.matrix_power(small_transition, lag - 1)
        lagged[index] = cross @ gap.T @ conditional.transpose(0, 2, 1)
        if include_mixed_lags:
            mixed[index] = cross @ gap.T @ conditional[::-1].transpose(0, 2, 1)

    scale_outer = np.outer(rates, rates)
    result = (
        first / rates, cov / scale_outer,
        lagged[:, 1] / scale_outer**2, lagged[:, 0] / scale_outer,
    )
    if include_high_order:
        third, fourth = one_step[_HIGH_ROWS]
        central_third = third - 3 * first * second + 2 * first**3
        central_fourth = fourth - 4 * first * third + 6 * first**2 * second - 3 * first**4
        result += (np.stack((central_third / rates**3, central_fourth / rates**4)),)
    if include_mixed_lags:
        scale = np.stack((np.outer(rates, rates**2), np.outer(rates**2, rates)))
        result += (mixed / scale,)
    return result
