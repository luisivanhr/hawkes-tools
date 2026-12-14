"""A single ordered registry drives sample moments, model moments and weights."""

from collections.abc import Mapping, Set
from dataclasses import dataclass, replace
from itertools import combinations, product

import numpy as np

_MARGINAL = {"mean": 1, "variance": 2, "third": 3, "fourth": 4}
_LAGGED = {"squares": (2, 2), "linear": (1, 1),
           "return_square": (1, 2), "square_return": (2, 1)}
_STRICT = ((1, 2), (2, 5), (4, 10), (5, 20), (5, 35), (5, 50))


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _ordered(values, name):
    message = f"Supply an ordered sequence for {name}"
    if isinstance(values, (str, Mapping, Set)):
        raise ValueError(message)
    try:
        return tuple(values)
    except TypeError as exc:
        raise ValueError(message) from exc


@dataclass(frozen=True)
class Moment:
    """One condition. For lags, i is earlier and j is later, both zero-based."""

    family: str
    i: int
    j: int | None = None
    width: int = 1
    lag: int = 0

    @property
    def name(self):
        if self.family in _MARGINAL:
            return f"{self.family}[{self.i}]"
        if self.family == "covariance":
            return f"covariance[{self.i},{self.j}]"
        return f"{self.family}[{self.i}->{self.j},width={self.width},lag={self.lag}]"


@dataclass(frozen=True)
class MomentSet:
    """Build an immutable moment menu. Lags are start-to-start in observations.

    Choose contemporaneous families by name. For each lagged family supply
    integer lags or (width, lag) pairs. By default all ordered pairs enter.
    Pass pairs=((0, 1), (1, 0)) to use only cross directions at every lag.
    """

    contemporaneous: tuple = ("mean", "variance", "covariance", "third", "fourth")
    squares: tuple = (1, 5, 10, 15, 20)
    linear: tuple = ()
    return_square: tuple = ()
    square_return: tuple = ()
    pairs: tuple | None = None
    exclude: tuple = ()

    @classmethod
    def preset(cls, name):
        """Named menus choose conditions only. Estimator settings are independent."""
        menus = {
            "compact": cls(squares=(1, 2, 3, 4)),
            "sparse": cls(),
            "daily": cls(squares=(1, 5, 10)),
            "daily_sv": cls(squares=(1, 5, 10), return_square=(1, 5, 10)),
            "day_parts": cls(squares=_STRICT, return_square=_STRICT),
        }
        if name not in menus:
            raise ValueError(f"Unknown preset. Choose from {tuple(menus)}")
        return menus[name]

    def __post_init__(self):
        for attr in ("contemporaneous", "exclude"):
            items = _ordered(getattr(self, attr), attr)
            if not all(isinstance(item, str) for item in items):
                raise ValueError(f"Supply moment names for {attr}")
            if len(set(items)) != len(items):
                raise ValueError(f"Duplicate entries in {attr}")
            object.__setattr__(self, attr, items)
        for family in self.contemporaneous:
            if family not in (*_MARGINAL, "covariance"):
                raise ValueError(f"Unknown contemporaneous family {family!r}")
        for family in _LAGGED:
            entries = []
            for item in _ordered(getattr(self, family), family):
                if _integer(item):
                    item = (1, item)
                if (not isinstance(item, (tuple, list)) or len(item) != 2
                        or not all(map(_integer, item)) or not 1 <= item[0] <= item[1]):
                    raise ValueError(f"Use 1 <= width <= lag for {family}")
                entries.append(tuple(map(int, item)))
            if len(set(entries)) != len(entries):
                raise ValueError(f"Duplicate windows in {family}")
            object.__setattr__(self, family, tuple(entries))
        if self.pairs is not None:
            entries = tuple(_ordered(pair, "each pair") for pair in _ordered(self.pairs, "pairs"))
            if (not entries
                    or any(len(p) != 2 or not all(map(_integer, p)) or min(p) < 0 for p in entries)
                    or len(set(entries)) != len(entries)):
                raise ValueError("Supply distinct zero-based (earlier, later) pairs")
            object.__setattr__(self, "pairs", entries)

    def without(self, *names):
        """Drop individual conditions by the exact names returned by names()."""
        return replace(self, exclude=self.exclude + names)

    def registry(self, n_assets=2):
        if not _integer(n_assets) or n_assets < 2:
            raise ValueError("At least two assets are required")
        ids = range(n_assets)
        pairs = self.pairs or tuple(product(ids, repeat=2))
        if any(max(p) >= n_assets for p in pairs):
            raise ValueError("Pair index exceeds the number of assets")
        entries = []
        for family in self.contemporaneous:
            if family == "covariance":
                entries.extend(Moment(family, i, j) for i, j in combinations(ids, 2))
            else:
                entries.extend(Moment(family, i) for i in ids)
        for family in _LAGGED:
            for width, lag in getattr(self, family):
                entries.extend(Moment(family, i, j, width, lag) for i, j in pairs)
        unknown = set(self.exclude) - {m.name for m in entries}
        if unknown:
            raise ValueError(f"Unknown exclusions {unknown}. Check names() for this menu")
        kept = tuple(m for m in entries if m.name not in self.exclude)
        if not kept:
            raise ValueError("Select at least one moment")
        return kept

    def names(self, n_assets=2):
        """Preview the exact order of the columns used in the criterion."""
        return tuple(m.name for m in self.registry(n_assets))


def empirical(x, registry, period):
    """Return common-support rows and plug-in influence scores for Bartlett HAC."""
    n = len(x) - max(m.width + m.lag - 1 for m in registry)
    if n < 2:
        raise ValueError("Need at least two rows after aligning the selected windows")
    centered = x - x.mean(axis=0)
    windows = {}

    def block(power, width):
        key = power, width
        if key not in windows:
            values = x**power
            # Remove deterministic day/night differences before summing.
            for phase in range(period):
                v = values[phase::period]
                v -= v.mean(axis=0)
            prefix = np.vstack([np.zeros(x.shape[1]), np.cumsum(values, axis=0)])
            windows[key] = prefix[width:] - prefix[:-width]
        return windows[key]

    rows = np.empty((n, len(registry)))
    scores = np.empty_like(rows)
    for col, moment in enumerate(registry):
        f, i, j = moment.family, moment.i, moment.j
        correction = 0.
        if f == "mean":
            values = x[:n, i]
        elif f in _MARGINAL:
            p = _MARGINAL[f]
            values = centered[:n, i]**p
            if p >= 3:
                correction = p * np.mean(centered[:, i]**(p-1)) * centered[:n, i]
        elif f == "covariance":
            values = centered[:n, i] * centered[:n, j]
        else:
            p, q = _LAGGED[f]
            w, k = moment.width, moment.lag
            values = block(p, w)[:n, i] * block(q, w)[k:k+n, j]
        rows[:, col] = values
        scores[:, col] = values - correction
    return rows, scores
