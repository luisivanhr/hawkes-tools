"""Translate one moment registry into matching theoretical targets."""

import numpy as np

from ._panel import panel_moments
from .two_asset.appendix_b import SharedVariance, close_moments, variation_moments


def _pair(params):
    p = params
    theta = np.r_[p["decay"][0], p["excitation"].ravel(), p["background"][0],
                  p["sigma"], p["correlation"][0, 1], p["drift"]]
    variance = SharedVariance(p["kappa"], p["xi"], *p["leverage"])
    return theta, variance, (p["decay"][1], p["background"][1])


def evaluator(registry, rates, probability, dt, target):
    windows = tuple(dict.fromkeys((m.width, m.lag) for m in registry if m.lag))
    if target == "variation":
        if len(rates) != 2 or any(m.family in ("linear", "square_return") for m in registry):
            raise ValueError("variation requires two assets and only squares or return_square lags")
        columns = []
        for m in registry:
            if m.lag:
                block = windows.index((m.width, m.lag))
                if m.family == "return_square":
                    block += len(windows)
                columns.append(9 + 4*block + 2*m.i + m.j)
            else:
                columns.append({"mean": 0, "variance": 2, "covariance": 4,
                                "third": 5, "fourth": 7}[m.family] + m.i)

        def variation(p):
            theta, variance, second = _pair(p)
            return variation_moments(theta, rates, probability, windows, variance,
                                     dt, second_intensity=second)[columns]
        return variation
    if target not in ("exact", "leading"):
        raise ValueError("target must be 'exact', 'leading' or 'variation'")

    # Sum all w² cross-products of disjoint windows using triangular multiplicities.
    lags = sorted({k + offset for w, k in windows for offset in range(1-w, w)})
    triangles = {(w, k): np.maximum(0, w - np.abs(np.asarray(lags)-k)) for w, k in windows}

    def returns(p):
        if len(rates) == 2:
            theta, variance, second = _pair(p)
            result = close_moments(theta, rates, probability, lags, variance, dt,
                                   second_intensity=second)
        else:
            result = panel_moments(p, rates, probability, lags, dt)
        mean, cov, squares, linear, tails, mixed = result
        if target == "leading":
            A = p["excitation"] / p["decay"][:, None]
            intensity = np.linalg.solve(np.eye(len(A)) - A, p["background"])
            tails = dt * intensity * np.stack((6*(1-2*probability)/rates**3, 24/rates**4))
        marginal = dict(mean=mean, variance=cov.diagonal(), third=tails[0], fourth=tails[1])
        lagged = dict(squares=squares, linear=linear, return_square=mixed[:, 0],
                      square_return=mixed[:, 1])
        out = []
        for m in registry:
            if m.lag:
                out.append(triangles[m.width, m.lag] @ lagged[m.family][:, m.i, m.j])
            elif m.family == "covariance":
                out.append(cov[m.i, m.j])
            else:
                out.append(marginal[m.family][m.i])
        return np.array(out)
    return returns
