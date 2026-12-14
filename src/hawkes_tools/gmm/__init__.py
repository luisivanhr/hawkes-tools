"""Hawkes jump-diffusion GMM. Install with pip install 'hawkes-tools[gmm]'."""

from .selection import Moment, MomentSet
from .simulation import simulate_pair, simulate_panel

try:
    from . import one_sided, two_asset
    from .estimator import HawkesGMM
    from .two_asset import SharedVariance
except ModuleNotFoundError as exc:
    if exc.name not in {"pandas", "threadpoolctl"}:
        raise
    raise ImportError("Install the GMM extra with pip install 'hawkes-tools[gmm]'") from exc

__all__ = ["HawkesGMM", "Moment", "MomentSet", "SharedVariance", "simulate_pair", "simulate_panel",
           "one_sided", "two_asset"]
