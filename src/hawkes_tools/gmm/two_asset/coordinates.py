"""State-coordinate definitions for the two-asset model."""

from enum import Enum


class AssetCoordinate(Enum):
    """Semantic return coordinates in state order ``(r1, r2, lambda1, lambda2)``."""

    ASSET_1 = 0
    ASSET_2 = 1


CANONICAL_RETURN_COLUMNS: dict[
    AssetCoordinate,
    tuple[str, str],
] = {
    AssetCoordinate.ASSET_1: ("ASSET_1", "log_return"),
    AssetCoordinate.ASSET_2: ("ASSET_2", "log_return"),
}
