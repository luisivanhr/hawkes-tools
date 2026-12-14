"""Exact polynomial moments for synchronously observed multivariate returns.

Only the pure latent moments, marginal powers with latent factors and
contemporaneous return products are needed. Propagate one fourth-order
moment vector and use the much smaller degree-two transition for lags.
"""

from functools import lru_cache
from itertools import combinations, product
from math import comb, factorial

import numpy as np
from scipy.linalg import expm
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply, spsolve

from ._core.basis import generate_exponents

_SCALE = 50.


@lru_cache(maxsize=4)
def _structure(n, stochastic):
    """Compile monomials once. Every term is a coefficient times parameter factors."""
    latent = n + int(stochastic)
    state = n + latent
    zero = (0,) * n
    basis = [zero + b for b in generate_exponents(4, latent)]
    count = len(basis)
    for i in range(n):
        for p in range(1, 5):
            r = tuple(p if i == j else 0 for j in range(n))
            basis.extend(r + b for b in generate_exponents(4-p, latent))
    basis.extend(tuple(int(k in pair) for k in range(state)) for pair in combinations(range(n), 2))
    index = {b: i for i, b in enumerate(basis)}
    # Lookup table for the drift, covariance, mean reversion and jump factors.
    slots = {}
    rows, cols, coefficients, factors = [], [], [], []

    def slot(*args):
        return slots.setdefault(args, len(slots))

    def term(col, value, *keys):
        rows.append(row)
        cols.append(index[tuple(col)])
        coefficients.append(value)
        factors.append(keys)

    for row, b in enumerate(basis):
        for i, degree in enumerate(b):
            if not degree:
                continue
            col = list(b)
            col[i] -= 1
            if i < n:
                term(col, degree, slot("drift", i))
                if stochastic and b[-1]:
                    term(col, degree*b[-1], slot("leverage", i))
                for j in range(i, n):
                    value = comb(degree, 2) if i == j else degree*b[j]
                    if value:
                        lower = col.copy()
                        lower[j] -= 1
                        if stochastic:
                            lower[-1] += 1
                        term(lower, value, slot("cov", i, j))
            elif i < 2*n:
                term(col, degree, slot("immigration", i-n))
                term(b, -degree, slot("decay", i-n))
            else:
                term(col, degree, slot("kappa"))
                term(b, -degree, slot("kappa"))
                term(col, comb(degree, 2), slot("xi2"))

        # An event of source j adds its mark to return j and beta[:, j]
        # to intensities. Multiplying by lambda_j adds one latent power.
        for j in range(n):
            moving = [k for k in (j, *range(n, 2*n)) if b[k]]
            for orders in product(*(range(b[k]+1) for k in moving)):
                if not any(orders):
                    continue
                col = list(b)
                col[n+j] += 1
                value, keys = _SCALE, []
                for k, d in zip(moving, orders):
                    col[k] -= d
                    value *= comb(b[k], d)
                    if k == j:
                        value *= factorial(d)
                        if d % 2:
                            keys.append(slot("sign", j))
                    elif d:
                        keys.extend([slot("beta", k-n, j)] * d)
                term(col, value, *keys)
    lookup = np.full((len(rows), 4), len(slots), int)
    for i, keys in enumerate(factors):
        lookup[i, :len(keys)] = keys
    small = np.array([i for i, b in enumerate(basis) if sum(b) <= 2])
    latent2 = small[small < count]
    mixed = np.array([[[index[tuple(p if k == i else 0 for k in range(n)) + basis[l][n:]]
                        for l in latent2] for i in range(n)] for p in (1, 2)])
    high = np.array([[index[tuple(p if k == i else 0 for k in range(state))]
                      for i in range(n)] for p in (3, 4)])
    return (len(basis), count, small, latent2, mixed, high, tuple(slots),
            np.array(rows), np.array(cols), np.array(coefficients), lookup)


def panel_moments(params, rates, probability, lags, dt):
    """Same ordering as the independent two-asset close_moments evaluator."""
    n = len(rates)
    size, count, small, latent, mixed, high, slots, rows, cols, coef, lookup = _structure(
        n, params["xi"] != 0)
    sigma = rates * params["sigma"]
    values = dict(drift=rates * params["drift"], decay=params["decay"],
                  immigration=params["decay"] * params["background"] / _SCALE,
                  cov=np.outer(sigma, sigma) * params["correlation"],
                  leverage=sigma * params["xi"] * params["leverage"],
                  kappa=params["kappa"], xi2=params["xi"]**2,
                  beta=params["excitation"] / _SCALE, sign=1-2*probability)
    vector = np.array([np.asarray(values[key])[tuple(indices)] for key, *indices in slots] + [1.])
    weights = dt * coef * vector[lookup].prod(axis=1)
    G = coo_matrix((weights, (rows, cols)), shape=(size, size)).tocsr()
    initial = np.zeros(size)
    initial[0] = 1.
    initial[1:count] = spsolve(G[1:count, 1:count], -G[1:count, 0].toarray().ravel())
    end = expm_multiply(G, initial)
    raw = end[mixed[:, :, 0]]
    first, second = raw
    third, fourth = end[high]
    tails = np.stack(((third - 3*first*second + 2*first**3) / rates**3,
                      (fourth - 4*first*third + 6*first**2*second - 3*first**4) / rates**4))
    cov = np.diag(second)
    cov[np.triu_indices(n, 1)] = end[-n*(n-1)//2:]
    cov += np.triu(cov, 1).T
    cov = (cov - np.outer(first, first)) / np.outer(rates, rates)

    transition = expm(G[small][:, small].toarray())
    conditional = transition[np.searchsorted(small, mixed[:, :, 0]), :len(latent)]
    cross = end[mixed] - raw[:, :, None]*initial[latent]
    latent_step = transition[:len(latent), :len(latent)]
    products = np.empty((len(lags), 2, 2, n, n))
    for idx, lag in enumerate(lags):
        gap = np.linalg.matrix_power(latent_step, lag-1)
        for p, q in product(range(2), repeat=2):
            products[idx, p, q] = ((cross[p] @ gap.T @ conditional[q].T)
                                    / np.outer(rates**(p+1), rates**(q+1)))
    return (first/rates, cov, products[:, 1, 1], products[:, 0, 0], tails,
            products[:, (0, 1), (1, 0)])
