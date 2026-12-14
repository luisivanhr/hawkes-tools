"""Map pooled optimizer coordinates to stationary physical parameters."""

from collections.abc import Mapping

import numpy as np
import pandas as pd


def _groups(shared, n, stochastic):
    available = {"decay", "background", "sigma", "drift", "self_excitation", "cross_excitation"}
    if stochastic:
        available.add("leverage")
    if isinstance(shared, str):
        shared = (shared,)
    if isinstance(shared, Mapping):
        spec = dict(shared)
    else:
        spec = dict.fromkeys(shared, True)
    unknown = set(spec) - available
    if unknown:
        raise ValueError(f"Unknown shared families {unknown}. Options are {sorted(available)}")
    for key, values in spec.items():
        size = n * (n-1) if key == "cross_excitation" else n
        if isinstance(values, (bool, np.bool_)):
            spec[key] = (0,) * size if values else tuple(range(size))
        else:
            if (not pd.api.types.is_list_like(values) or isinstance(values, (set, frozenset, Mapping))
                    or not hasattr(values, "__len__") or len(values) != size):
                raise ValueError(f"Supply {size} ordered group labels for {key}")
            if any(not pd.api.types.is_hashable(v) or np.any(pd.isna(v)) for v in values):
                raise ValueError(f"Use nonmissing, hashable group labels for {key}")
    return spec


class ParameterMap:
    """One coordinate per free group, including physical ties across unequal decays."""

    def __init__(self, shared, stochastic, dt, sigma, drift, corr, longest):
        n = self.n = len(sigma)
        self.stochastic = stochastic
        spec = _groups(shared, n, stochastic)
        self.indices = {}
        self.names = []
        bounds, initial = [], []

        def add(family, values, lower, upper):
            values = np.atleast_1d(values)
            labels = spec.get(family, range(len(values)))
            groups = {}
            for i, label in enumerate(labels):
                groups.setdefault(label, []).append(i)
            ids = np.empty(len(values), int)
            for members in groups.values():
                ids[members] = len(initial)
                self.names.append(f"{family}[{','.join(map(str, members))}]")
                initial.append(values[members].mean())
                bounds.append((lower, upper))
            self.indices[family] = ids

        alpha = np.clip(1 / (dt * max(1, longest)), .5, 300.)
        add("decay", np.full(n, np.log(alpha)), np.log(.1), np.log(2500.))
        add("background", np.zeros(n), np.log(1e-4), np.log(150.))
        add("self_excitation", np.full(n, np.log(.5 * alpha)), -13., 9.)
        add("cross_excitation", np.full(n*(n-1), np.log(.1 * alpha / (n-1))), -13., 9.)
        add("drift", drift, -5., 5.)
        add("sigma", np.log(sigma), np.log(1e-5), np.log(4.))
        self.lower = np.tril_indices(n, -1)
        # Normalize a unit-diagonal lower triangular factor row by row.
        chol = np.linalg.cholesky(.999 * corr + .001 * np.eye(n))
        add("correlation", (chol / chol.diagonal()[:, None])[self.lower], -25., 25.)
        if stochastic:
            add("kappa", np.log(10.), np.log(.1), np.log(2500.))
            add("variance_cv", .5, 0., 1.)
            add("leverage", np.full(n, -.2), -.999, .999)
        self.bounds = np.array(bounds).T
        self.start = np.clip(initial, self.bounds[0]+1e-8, self.bounds[1]-1e-8)
        self.names = tuple(self.names)
        self.jump = np.array([name.split("[")[0] in
                              ("decay", "background", "self_excitation", "cross_excitation")
                              for name in self.names])

    def decode(self, z):
        n = self.n

        def get(key):
            return z[self.indices[key]]

        decay = np.exp(get("decay"))
        raw = np.diag(np.exp(get("self_excitation")))
        raw[~np.eye(n, dtype=bool)] = np.exp(get("cross_excitation"))
        radius = np.max(np.abs(np.linalg.eigvals(raw / decay[:, None])))
        beta = raw / (1 + radius)
        L = np.eye(n)
        L[self.lower] = get("correlation")
        L /= np.linalg.norm(L, axis=1, keepdims=True)
        correlation = L @ L.T
        kappa, xi, lev = 1., 0., np.zeros(n)
        if self.stochastic:
            kappa = np.exp(get("kappa")[0])
            xi = get("variance_cv")[0] * np.sqrt(2*kappa)
            lev = get("leverage")
            other = np.sqrt(1 - lev**2)
            correlation = np.outer(lev, lev) + correlation * np.outer(other, other)
        return dict(decay=decay, background=np.exp(get("background")), excitation=beta,
                    drift=get("drift"), sigma=np.exp(get("sigma")), correlation=correlation,
                    kappa=kappa, xi=xi, leverage=lev)
