"""State-coordinate definitions for the two-asset model."""

from enum import Enum


class ReturnCoordinate(Enum):
    """Semantic return coordinates in state order (x, g, u, v)."""

    DOWNWARD = 0
    UPWARD = 1
